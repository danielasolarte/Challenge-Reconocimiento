"""Compara el método actual (ensemble de 9 CNN + fase 1, argmax; F1 valid 0.856) con candidatos que incluyen las CNN
reentrenadas con validación cruzada de 5 folds sobre train+valid (perfil D: EfficientNet-B0 muñeca; perfil E: ConvNeXt
mano completa). Test nunca se usa para elegir.

python experimentos/ensemble_cv.py

- Un modelo CV aporta, para cada imagen de train+valid, la predicción del fold que NO la vio (OOF), y para test la media
  de sus folds. En valid se compara sobre las mismas 931 imágenes que el método actual.
- Reglas: argmax / edad (0 parámetros); combinada sin sesgo (2), combinada (7), edad + offsets (8), cuyo F1 honesto se
  estima con CV dentro de valid (5 folds x 3 semillas), igual que en el notebook.
- Criterio de adopción (fijado antes de ver los resultados): un candidato con D/E reemplaza al actual solo si su F1 macro
  en valid (CV de la regla) supera 0.856 + 0.005; entre los que lo logran, la regla con menos parámetros y, a igualdad,
  el mayor F1. Un perfil CV incompleto (faltan folds) no es elegible: se reporta solo sobre las imágenes que cubre.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "experimentos")
import decision as D  # noqa: E402
from registro import CATEGORIES  # noqa: E402
from ensemble import importar_colab, load, ens, cv_preds, yv, sv, av_true  # noqa: E402

PRED = os.path.join("experimentos", "preds")
tr_df, va_df = pd.read_csv("dataset/train/train.csv"), pd.read_csv("dataset/valid/valid.csv")
ALL = np.concatenate([tr_df.Images.values, va_df.Images.values])
NV, NT = len(va_df), len(tr_df)
ACTUAL = ["effb0_full_s0", "effb0_wrist_s0", "effb0_full_s1", "cnxt_full_s0", "effb0_full512_s0", "effb0_wrist_s1_e14",
          "effb0_wrist384_s0_e14", "effb0_fingers_s0_e14", "effb0_full_s2_e14", "nb_fase1_cnn"]
N_PARAMS = {"argmax": 0, "edad": 0, "combinada_sin_sesgo": 2, "combinada": 7, "edad+offsets": 8}
REF, DELTA = 0.856, 0.005


def cv_member(pref, n=5):
    """OOF sobre train+valid (alineado por nombre) y media de los folds en test; folds presentes y máscara de cobertura."""
    P, a, have = np.full((len(ALL), 5), np.nan), np.full(len(ALL), np.nan), []
    Pt, at = [], []
    for k in range(n):
        f = os.path.join(PRED, f"{pref}_f{k}_oof.npz")
        if not (os.path.exists(f) and os.path.exists(os.path.join(PRED, f"{pref}_f{k}_test.npz"))):
            continue
        d = np.load(f, allow_pickle=True)
        assert (ALL[d["idx"]] == d["images"].astype(str)).all()
        P[d["idx"]], a[d["idx"]] = d["proba"], d["age"]
        p_, a_ = load(f"{pref}_f{k}", "test")
        Pt.append(p_); at.append(a_)
        have.append(k)
    cov = ~np.isnan(a)
    return dict(P=P, a=a, cov=cov, folds=have, Pt=np.mean(Pt, 0), at=np.mean(at, 0))


def f1pc(y, p):
    return D.f1_score(y, p, average=None, labels=range(5), zero_division=0)


def fila(nombre, P, a, y, s, atrue, imagenes, completo):
    ins = D.all_rules(P, a, s, y, P, a, s)
    cv = cv_preds_any(P, a, s, y)
    out = []
    for regla, p in ins.items():
        out.append(dict(candidato=nombre, imagenes=imagenes, elegible=completo, regla=regla, params=N_PARAMS[regla],
                        f1_cv=cv[regla], f1_ajustada=D.f1m(y, p), mae=np.abs(a - atrue).mean(),
                        **{f"f1_{c}": v for c, v in zip(["Inf", "Pre", "PTe", "PTa", "Pos"], f1pc(y, p))}))
    return out


def cv_preds_any(P, a, s, y, seeds=(42, 43, 44)):   # mismas 3 particiones que el notebook (SEED=42)
    from sklearn.model_selection import StratifiedKFold
    out = {}
    for sd in seeds:
        preds = {}
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=sd).split(np.zeros(len(y)), y):
            for name, p in D.all_rules(P[tr], a[tr], s[tr], y[tr], P[te], a[te], s[te]).items():
                preds.setdefault(name, np.zeros(len(y), int))[te] = p
        for name, p in preds.items():
            out.setdefault(name, []).append(D.f1m(y, p))
    return {k: float(np.mean(v)) for k, v in out.items()}


if __name__ == "__main__":
    print("archivos importados de experimentos/colab:", importar_colab())
    Dm, Em = cv_member("cv_wrist"), cv_member("cv_cnxt")
    print("D folds:", Dm["folds"], "| E folds:", Em["folds"])
    dcompleto, ecompleto = len(Dm["folds"]) == 5, len(Em["folds"]) == 5
    vsl = slice(NT, NT + NV)
    Pact, aact = ens(ACTUAL, "valid")
    f_act = D.f1m(yv, Pact.argmax(1))
    print(f"método actual (argmax, 10 miembros): F1 valid {f_act:.4f}")

    # ---- OOF de D sobre train+valid (sin parámetros)
    y_all = np.concatenate([[CATEGORIES.index(l) for l in tr_df.Labels], yv])
    s_all = np.concatenate([tr_df.Sex.values, sv])
    oof = []
    for nom, M in [("D (EffNet-B0 muñeca, CV)", Dm), ("E (ConvNeXt mano, CV)", Em)]:
        c = M["cov"]
        for parte, m in [("train+valid", c), ("train", c & (np.arange(len(ALL)) < NT)), ("valid", c & (np.arange(len(ALL)) >= NT))]:
            oof.append(dict(modelo=nom, parte=parte, n=int(m.sum()), f1_argmax=D.f1m(y_all[m], M["P"][m].argmax(1)),
                            f1_edad=D.f1m(y_all[m], D.age_to_stage(M["a"][m], s_all[m])),
                            mae=np.abs(M["a"][m] - np.concatenate([tr_df.BoneAge.values, av_true])[m]).mean()))
    oof = pd.DataFrame(oof)
    print("\nOOF de los perfiles CV:\n" + oof.round(4).to_string(index=False))

    rows = []
    # ---- todas las imágenes de valid (931): actual vs candidatos con D
    PD_, aD_ = Dm["P"][vsl], Dm["a"][vsl]
    cands = {"Actual: 9 CNN + fase 1 (10)": (Pact, aact, True),
             "D sola (5 folds)": (PD_, aD_, dcompleto),
             "Actual + D (11)": ((Pact * 10 + PD_) / 11, (aact * 10 + aD_) / 11, dcompleto)}
    for nom, (P, a, ok) in cands.items():
        rows += fila(nom, P, a, yv, sv, av_true, NV, ok)
    # ---- subconjunto de valid cubierto por E (informativo si E está incompleto)
    me = Em["cov"][vsl]
    if me.any():
        PE_, aE_ = Em["P"][vsl][me], Em["a"][vsl][me]
        sub = {"Actual (subconjunto E)": (Pact[me], aact[me], True),
               "Actual + D (subconjunto E)": ((Pact[me] * 10 + PD_[me]) / 11, (aact[me] * 10 + aD_[me]) / 11, dcompleto),
               "E sola": (PE_, aE_, ecompleto),
               "Actual + D + E (12)": ((Pact[me] * 10 + PD_[me] + PE_) / 12, (aact[me] * 10 + aD_[me] + aE_) / 12, dcompleto and ecompleto)}
        for nom, (P, a, ok) in sub.items():
            rows += fila(nom, P, a, yv[me], sv[me], av_true[me], int(me.sum()), ok)
    df = pd.DataFrame(rows)
    # referencia = método actual (argmax) sobre las MISMAS imágenes de cada fila
    ref = df[df.candidato.isin(["Actual: 9 CNN + fase 1 (10)", "Actual (subconjunto E)"]) & (df.regla == "argmax")].set_index("imagenes").f1_cv
    df["f1_actual_mismas_imgs"] = df.imagenes.map(ref)
    df["delta_vs_ref"] = df.f1_cv - df.f1_actual_mismas_imgs
    df.to_csv("experimentos/tabla_ensemble_cv.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n" + df.round(4).to_string(index=False))

    # ---- criterio de adopción
    eleg = df[df.elegible & (df.imagenes == NV) & df.candidato.str.contains("D") & (df.delta_vs_ref >= DELTA - 1e-12)]
    if len(eleg):
        g = eleg.sort_values(["params", "f1_cv"], ascending=[True, False]).iloc[0]
        print(f"\nADOPTAR: {g.candidato} / {g.regla} (F1 {g.f1_cv:.4f}, +{g.f1_cv - REF:.4f})")
    else:
        print(f"\nNINGÚN candidato con D/E alcanza {REF + DELTA:.3f}: se mantiene el método actual")

    # ---- registro (F1 en las 931 imágenes de valid, predicciones fuera de fold; argmax, sin parámetros)
    from registro import log_result
    log_result("colab_D_cv_wrist", "EffNet-B0 muñeca 320, CV 5 folds train+valid (OOF en valid)", "14 épocas, EMA última, semillas 10-14",
               yv, PD_.argmax(1), 0, f"argmax; OOF train+valid F1={oof.f1_argmax[0]:.4f}; no adoptado (criterio +{DELTA})")
    log_result("ens_actual_mas_D", "Ensemble actual (10) + D (11 miembros)", "media de probabilidades", yv,
               ((Pact * 10 + PD_) / 11).argmax(1), 0, f"argmax; no adoptado (criterio +{DELTA})")
