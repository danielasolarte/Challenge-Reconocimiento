"""Reglas de decisión a partir de (probabilidades de clase P, edad predicha a, sexo s).

  argmax      : argmax(P)
  edad        : etapa = umbrales oficiales(a, s)
  edad+off    : umbrales oficiales + offsets (meses) por sexo/umbral, ajustados sobre OOF
  combinada   : argmax( w*log P + (1-w)*log Q(a, s; sigma) + b ),  Q = prob. de cada etapa si edad ~ N(a, sigma)
                w, sigma y el sesgo por clase b se ajustan sobre OOF

Para predicciones sin OOF (CNN de Colab) se estima el sobreajuste con validación cruzada dentro de valid.
"""
import numpy as np
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

TH = {"F": np.array([2, 7, 13, 15]) * 12.0, "M": np.array([3, 9, 14, 17]) * 12.0}


def f1m(y, p):
    """F1 macro sobre las 5 etapas (idéntico a sklearn: F1 = 2TP / (2TP + FP + FN), 0 si no hay casos), vectorizado."""
    cm = np.bincount(np.asarray(y) * 5 + np.asarray(p), minlength=25).reshape(5, 5)
    tp = np.diag(cm)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def age_to_stage(a, s, off=None):
    a, s = np.asarray(a, float), np.asarray(s)
    out = np.zeros(len(a), int)
    for sx in ("F", "M"):
        m = s == sx
        th = TH[sx] + (0 if off is None else np.asarray(off[sx]))
        out[m] = np.searchsorted(th, a[m], side="right")
    return out


def age_proba(a, s, sigma, off=None):
    P = np.zeros((len(a), 5))
    for sx in ("F", "M"):
        m = s == sx
        th = TH[sx] + (0 if off is None else np.asarray(off[sx]))
        edges = np.concatenate([[-np.inf], th, [np.inf]])
        P[m] = np.diff(norm.cdf((edges[None, :] - a[m, None]) / sigma), axis=1)
    return np.clip(P, 1e-6, 1)


def tune_offsets(a, s, y, grid=np.arange(-12, 12.1, 1.0), rounds=2):
    off = {"F": np.zeros(4), "M": np.zeros(4)}
    best = f1m(y, age_to_stage(a, s, off))
    for _ in range(rounds):
        for sx in ("F", "M"):
            for j in range(4):
                for g in grid:
                    t = {k: v.copy() for k, v in off.items()}
                    t[sx][j] = g
                    if np.any(np.diff(TH[sx] + t[sx]) <= 0):
                        continue
                    f = f1m(y, age_to_stage(a, s, t))
                    if f > best + 1e-9:
                        best, off = f, t
    return off, best


def combined_scores(P, a, s, w, sigma, b=None):
    S = w * np.log(np.clip(P, 1e-6, 1)) + (1 - w) * np.log(age_proba(a, s, sigma))
    return S + (0 if b is None else b)


def tune_bias(S, y, grid=np.arange(-1.5, 1.51, 0.1), rounds=2):
    b = np.zeros(5)
    best = f1m(y, (S + b).argmax(1))
    for _ in range(rounds):
        for j in range(5):
            for g in grid:
                t = b.copy()
                t[j] = g
                f = f1m(y, (S + t).argmax(1))
                if f > best + 1e-9:
                    best, b = f, t
    return b, best


def tune_combined(P, a, s, y, ws=(0, 0.25, 0.5, 0.75, 1.0), sigmas=(6, 9, 12, 16, 20), bias=True):
    best = (-1, None)
    for w in ws:
        for sg in sigmas:
            S = combined_scores(P, a, s, w, sg)
            f = f1m(y, S.argmax(1))
            if f > best[0]:
                best = (f, (w, sg))
    w, sg = best[1]
    b = tune_bias(combined_scores(P, a, s, w, sg), y)[0] if bias else np.zeros(5)
    return dict(w=w, sigma=sg, b=b)


def apply_combined(P, a, s, prm):
    return combined_scores(P, a, s, prm["w"], prm["sigma"], prm["b"]).argmax(1)


def all_rules(P_fit, a_fit, s_fit, y_fit, P_ev, a_ev, s_ev):
    """Ajusta los parámetros en (fit) y devuelve las predicciones de cada regla en (ev)."""
    out = {}
    if P_ev is not None:
        out["argmax"] = P_ev.argmax(1)
    if a_ev is not None:
        out["edad"] = age_to_stage(a_ev, s_ev)
        off, _ = tune_offsets(a_fit, s_fit, y_fit)
        out["edad+offsets"] = age_to_stage(a_ev, s_ev, off)
    if P_ev is not None and a_ev is not None:
        prm = tune_combined(P_fit, a_fit, s_fit, y_fit)
        out["combinada"] = apply_combined(P_ev, a_ev, s_ev, prm)
        prm0 = tune_combined(P_fit, a_fit, s_fit, y_fit, bias=False)
        out["combinada_sin_sesgo"] = apply_combined(P_ev, a_ev, s_ev, prm0)
    return out


def cv_within(P, a, s, y, k=5, seed=0):
    """Estimación honesta cuando solo hay predicciones de valid: ajusta en k-1 folds y predice el fold restante."""
    folds = StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
    preds = {}
    for tr, te in folds:
        r = all_rules(None if P is None else P[tr], None if a is None else a[tr], s[tr], y[tr],
                      None if P is None else P[te], None if a is None else a[te], s[te])
        for k_, v in r.items():
            preds.setdefault(k_, np.zeros(len(y), int))[te] = v
    return {k_: f1m(y, v) for k_, v in preds.items()}
