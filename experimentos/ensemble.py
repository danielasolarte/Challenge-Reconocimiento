"""Combina predicciones guardadas (Colab + fase 1) y elige reglas de decisión en valid (test nunca se usa para elegir).
python experimentos/ensemble.py            # importa experimentos/colab/**, evalúa modelos y ensembles, guarda la tabla

- Cada modelo aporta proba (N x 5) y age (meses) para valid y test.
- Ensemble = media de probabilidades y media de edades de sus miembros.
- Reglas: argmax | edad (umbrales oficiales) | edad + offsets | combinada (w*logP + (1-w)*logQ(edad) + sesgo).
  Las reglas con parámetros se ajustan en valid; el F1 honesto es el de validación cruzada dentro de valid (5 folds,
  repetida con 3 semillas). sobreajuste = F1 ajustado en todo valid - F1 por CV.
"""
import os
import sys
import glob
import shutil
import itertools

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "experimentos")
import decision as D  # noqa: E402
from registro import CATEGORIES, log_result  # noqa: E402

PRED = os.path.join("experimentos", "preds")
va_df = pd.read_csv("dataset/valid/valid.csv")
yv = np.array([CATEGORIES.index(l) for l in va_df.Labels])
sv = va_df.Sex.values
av_true = va_df.BoneAge.values


def importar_colab():
    """Copia preds/logs/checkpoints de experimentos/colab/**/ a experimentos/{preds,logs,checkpoints}."""
    n = 0
    for sub in ["preds", "logs", "checkpoints"]:
        os.makedirs(os.path.join("experimentos", sub), exist_ok=True)
        for f in glob.glob(os.path.join("experimentos", "colab", "**", sub, "*"), recursive=True):
            dst = os.path.join("experimentos", sub, os.path.basename(f))
            if not os.path.exists(dst) or os.path.getmtime(f) > os.path.getmtime(dst):
                shutil.copy2(f, dst)
                n += 1
    return n


def load(key, split):
    d = np.load(os.path.join(PRED, f"{key}_{split}.npz"))
    return d["proba"], d["age"]


def disponibles():
    keys = []
    for f in sorted(glob.glob(os.path.join(PRED, "*_valid.npz"))):
        k = os.path.basename(f)[:-len("_valid.npz")]
        if os.path.exists(os.path.join(PRED, f"{k}_test.npz")):
            d = np.load(f)
            if "proba" in d and "age" in d and len(d["age"]) == len(yv):
                keys.append(k)
    return keys


def ens(keys, split):
    Ps, As = zip(*[load(k, split) for k in keys])
    return np.mean(Ps, 0), np.mean(As, 0)


def cv_preds(P, a, seeds=(0, 1, 2)):
    out = {}
    for sd in seeds:
        preds = {}
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=sd).split(np.zeros(len(yv)), yv):
            r = D.all_rules(P[tr], a[tr], sv[tr], yv[tr], P[te], a[te], sv[te])
            for name, p in r.items():
                preds.setdefault(name, np.zeros(len(yv), int))[te] = p
        for name, p in preds.items():
            out.setdefault(name, []).append(D.f1m(yv, p))
    return {k: float(np.mean(v)) for k, v in out.items()}


def evaluar(nombre, keys):
    P, a = ens(keys, "valid")
    ins = D.all_rules(P, a, sv, yv, P, a, sv)
    cv = cv_preds(P, a)
    rows = []
    for regla, p in ins.items():
        rows.append(dict(modelo=nombre, n=len(keys), regla=regla, f1_cv=cv[regla], f1_ajustada=D.f1m(yv, p),
                         sobreajuste=D.f1m(yv, p) - cv[regla], mae=np.abs(a - av_true).mean(),
                         **{f"f1_{c}": v for c, v in zip(["Inf", "Pre", "PTe", "PTa", "Pos"], D.f1_score(yv, p, average=None, labels=range(5)))}))
    return rows


if __name__ == "__main__":
    print("archivos importados de experimentos/colab:", importar_colab())
    keys = disponibles()
    cnn = [k for k in keys if k.startswith(("effb", "cnxt")) and not k.endswith("_bestf1") and not k.startswith("smoke")]
    fase1 = [k for k in keys if k.startswith("fase1_") or k.startswith("nb_fase1")]
    print("CNN ajustadas:", cnn)
    print("fase 1:", fase1)
    rows = []
    otros = [k for k in keys if k not in cnn + fase1 and not k.startswith("smoke")]
    for k in cnn + fase1 + otros:
        rows += evaluar(k, [k])
    grupos = {}
    if len(cnn) > 1:
        grupos["ENS todas las CNN"] = cnn
        wrist = [k for k in cnn if "wrist" in k]
        full = [k for k in cnn if "full" in k]
        if len(wrist) > 1:
            grupos["ENS CNN muñeca"] = wrist
        if len(full) > 1:
            grupos["ENS CNN mano completa"] = full
        if wrist and full:
            grupos["ENS CNN muñeca + mano"] = wrist + full
        if fase1:
            grupos["ENS todas las CNN + fase 1"] = cnn + fase1[:1]
    for g, ks in grupos.items():
        rows += evaluar(g, ks)
    df = pd.DataFrame(rows).sort_values("f1_cv", ascending=False)
    df.to_csv("experimentos/tabla_ensemble.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(4).head(40).to_string(index=False))
