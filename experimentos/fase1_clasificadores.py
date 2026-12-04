"""Comparación de clasificadores/regresores sobre un conjunto de descriptores fijo, y grilla de hiperparámetros.
python experimentos/fase1_clasificadores.py comparar "cl:a,cl:b" etiqueta
python experimentos/fase1_clasificadores.py grilla   "cl:a,cl:b" etiqueta
"""
import sys
import time
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, "experimentos")
from fase1_eval import evaluate, get_X  # noqa: E402
from fase1_lib import SexAware, ScaledSVC, targets, sex_col, with_sex, macro_f1, per_class_f1, AGE_MU, AGE_SD  # noqa: E402
from registro import age_to_stage  # noqa: E402

if __name__ == "__main__":
    mode, descs, tag = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
    rows = []
    if mode == "comparar":
        clfs = [("svm", {"C": 1.0, "pca": 256}), ("logreg", {"C": 0.05, "pca": 256}),
                ("rf", {"n": 500, "pca": 64}), ("lgbm", {"n": 400, "pca": 64}),
                ("mlp", {"hidden": (256,), "alpha": 1e-1, "pca": 256})]
        regs = [("ridge", {"alpha": 10.0, "pca": 256}), ("svr", {"C": 3.0, "pca": 256}),
                ("lgbm", {"n": 600, "pca": 64})]
        for c in clfs:
            o = evaluate(descs, clf=c, reg=None, exp=f"clf:{tag}:{c[0]}")
            rows.append(dict(tipo="clasificador", modelo=c[0], hp=str(c[1]), f1=o["f1_cls"], t=o["t_cls"],
                             **{f"f1_{i}": v for i, v in enumerate(o["f1c_cls"])}))
            print(rows[-1], flush=True)
        for r in regs:
            o = evaluate(descs, clf=None, reg=r, exp=f"reg:{tag}:{r[0]}")
            rows.append(dict(tipo="regresor+umbrales", modelo=r[0], hp=str(r[1]), f1=o["f1_age"], mae=o["mae"],
                             t=o["t_reg"], **{f"f1_{i}": v for i, v in enumerate(o["f1c_age"])}))
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(f"experimentos/tabla_clasificadores_{tag}.csv", index=False)
    elif mode == "grilla":
        # La PCA se ajusta una vez por dimensión y se reutiliza para toda la grilla de C/gamma (SVM) y C/eps (SVR)
        ytr, atr, _ = targets("train")
        yva, ava, sva = targets("valid")
        Xtr = with_sex(get_X(descs, "train"), sex_col("train"))
        Xva = with_sex(get_X(descs, "valid"), sex_col("valid"))
        for pca in [64, 128, 256, 512]:
            t0 = time.time()
            pre = SexAware(pca).fit(Xtr)
            Ztr, Zva = pre.transform(Xtr), pre.transform(Xva)
            pre_r = SexAware(pca, interact=True).fit(Xtr)
            sc = StandardScaler().fit(pre_r.transform(Xtr))
            Rtr, Rva = sc.transform(pre_r.transform(Xtr)), sc.transform(pre_r.transform(Xva))
            print(f"PCA {pca}: {time.time() - t0:.0f}s", flush=True)
            for C, gm in itertools.product([0.3, 1, 3, 10, 30], [0.25, 0.5, 1.0, 2.0]):
                p = ScaledSVC(C=C, gamma_mult=gm).fit(Ztr, ytr).predict(Zva)
                rows.append(dict(modelo="SVM RBF (clase)", pca=pca, C=C, gamma_mult=gm, eps=np.nan, f1=macro_f1(yva, p),
                                 **{f"f1_{i}": v for i, v in enumerate(per_class_f1(yva, p))}))
            for C, eps in itertools.product([0.3, 1, 3, 10, 30], [0.02, 0.1]):
                a = SVR(C=C, epsilon=eps).fit(Rtr, (atr - AGE_MU) / AGE_SD).predict(Rva) * AGE_SD + AGE_MU
                p = age_to_stage(a, sva)
                rows.append(dict(modelo="SVR (edad->etapa)", pca=pca, C=C, gamma_mult=1.0, eps=eps, f1=macro_f1(yva, p),
                                 mae=mean_absolute_error(ava, a), **{f"f1_{i}": v for i, v in enumerate(per_class_f1(yva, p))}))
            best = pd.DataFrame(rows).groupby("modelo").f1.max().round(4).to_dict()
            print(f"  PCA {pca} hecho en {time.time() - t0:.0f}s | mejores hasta ahora: {best}", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(f"experimentos/grilla_{tag}.csv", index=False)
        print(df.sort_values("f1", ascending=False).groupby("modelo").head(5).to_string())
