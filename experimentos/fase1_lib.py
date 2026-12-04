"""Funciones comunes de la fase 1 (descriptores precomputados + modelos sklearn)."""
import os
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, mean_absolute_error

from preproc import load_meta
from registro import CATEGORIES, TH, age_to_stage

CL = os.path.join("features_cache", "clasicos")
CN = os.path.join("features_cache", "cnn")
PRED = os.path.join("experimentos", "preds")
os.makedirs(PRED, exist_ok=True)

_meta = None


def meta():
    global _meta
    if _meta is None:
        _meta = load_meta()
    return _meta


def targets(split):
    m = meta()[meta().split == split]
    y = np.array([CATEGORIES.index(l) for l in m.Labels]) if split != "test" else None
    age = m.BoneAge.values.astype(float)
    sex = m.Sex.values
    return y, age, sex


def load_desc(name, split):
    """name: 'cl:<desc>' (clásicos), 'cnn:<tag>:full', 'cnn:<tag>:kp' (17xD aplanado) o 'cnn:<tag>:kpmean'."""
    kind, rest = name.split(":", 1)
    if kind == "cl":
        return np.load(os.path.join(CL, f"{split}_{rest}.npy")).astype(np.float32)
    tag, part = rest.rsplit(":", 1)
    if part == "full":
        return np.load(os.path.join(CN, f"{split}_{tag}_full.npy")).astype(np.float32)
    K = np.load(os.path.join(CN, f"{split}_{tag}_kp.npy")).astype(np.float32)
    if part == "kp":
        return K.reshape(len(K), -1)
    if part == "kpgroups":  # promedio por grupos anatómicos: DIP, PIP, MCP (dedos), pulgar, carpo, radio
        groups = [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11], [12, 13, 14], [15], [16]]
        return np.concatenate([K[:, g].mean(1) for g in groups], 1)
    raise ValueError(name)


def build(descs, split, sex_w=1.0):
    X = np.hstack([load_desc(d, split) for d in descs])
    _, _, sex = targets(split)
    if sex_w:
        X = np.hstack([X, (sex == "M").astype(np.float32)[:, None] * sex_w])
    return X


def sex_col(split):
    return (targets(split)[2] == "M").astype(np.float32)


# ------------------------------------------------------------------ modelos
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402


class SexAware(BaseEstimator, TransformerMixin):
    """Entrada [X, sexo] (sexo en la última columna). Estandariza y reduce X con PCA, y luego vuelve a añadir
    el sexo (y opcionalmente las interacciones Z*sexo, para que la relación aspecto->edad dependa del sexo)."""

    def __init__(self, pca=256, scale=True, interact=False, sex_w=1.0):
        self.pca, self.scale, self.interact, self.sex_w = pca, scale, interact, sex_w

    def fit(self, X, y=None):
        Z = X[:, :-1]
        self.sc_ = StandardScaler().fit(Z) if self.scale else None
        Z = self.sc_.transform(Z) if self.scale else Z
        self.p_ = PCA(self.pca, random_state=0).fit(Z) if self.pca and Z.shape[1] > self.pca else None
        Z = self.p_.transform(Z) if self.p_ is not None else Z
        self.zsd_ = Z.std(0).mean() + 1e-8
        return self

    def transform(self, X):
        Z, s = X[:, :-1], X[:, -1:]
        Z = self.sc_.transform(Z) if self.scale else Z
        Z = self.p_.transform(Z) if self.p_ is not None else Z
        out = [Z, s * self.sex_w * self.zsd_]
        if self.interact:
            out.append(Z * (s - 0.5) * 2)
        return np.hstack(out)


class ScaledSVC(SVC):
    """SVC con gamma = gamma_mult * 'scale' (= gamma_mult / (n_features * var(X)))."""

    def __init__(self, C=1.0, gamma_mult=1.0, class_weight="balanced", probability=False, random_state=0):
        super().__init__(C=C, gamma="scale", class_weight=class_weight, probability=probability,
                         random_state=random_state)
        self.gamma_mult = gamma_mult

    def fit(self, X, y, sample_weight=None):
        self.gamma = self.gamma_mult / (X.shape[1] * X.var())
        return super().fit(X, y, sample_weight)


def make_clf(kind, d=None, **hp):
    pre = SexAware(hp.get("pca", 256), scale=kind not in ("rf", "lgbm") or hp.get("pca", 256) > 0,
                   sex_w=hp.get("sex_w", 1.0))
    if kind == "svm":
        est = ScaledSVC(C=hp.get("C", 1.0), gamma_mult=hp.get("gamma_mult", 1.0), probability=hp.get("proba", False))
    elif kind == "logreg":
        est = LogisticRegression(C=hp.get("C", 0.1), class_weight="balanced", max_iter=3000)
    elif kind == "rf":
        est = RandomForestClassifier(hp.get("n", 500), max_features=hp.get("mf", "sqrt"),
                                     min_samples_leaf=hp.get("leaf", 2), class_weight="balanced_subsample",
                                     n_jobs=8, random_state=0)
    elif kind == "lgbm":
        from lightgbm import LGBMClassifier
        est = LGBMClassifier(n_estimators=hp.get("n", 400), learning_rate=hp.get("lr", 0.05),
                             num_leaves=hp.get("leaves", 15), subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                             class_weight="balanced", n_jobs=8, random_state=0, verbose=-1)
    elif kind == "mlp":
        est = MLPClassifier(hp.get("hidden", (256,)), alpha=hp.get("alpha", 1e-2), max_iter=400,
                            early_stopping=True, random_state=0)
    else:
        raise ValueError(kind)
    return make_pipeline(pre, est)


def make_reg(kind, d=None, **hp):
    pre = SexAware(hp.get("pca", 256), interact=hp.get("interact", True), sex_w=hp.get("sex_w", 1.0))
    if kind == "ridge":
        est = make_pipeline(StandardScaler(), Ridge(alpha=hp.get("alpha", 10.0)))
    elif kind == "svr":
        est = make_pipeline(StandardScaler(), SVR(C=hp.get("C", 3.0), epsilon=hp.get("eps", 0.05), gamma=hp.get("gamma", "scale")))
    elif kind == "lgbm":
        from lightgbm import LGBMRegressor
        pre = SexAware(hp.get("pca", 256), interact=False, sex_w=1.0)
        est = LGBMRegressor(n_estimators=hp.get("n", 600), learning_rate=hp.get("lr", 0.03),
                            num_leaves=hp.get("leaves", 15), subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                            n_jobs=8, random_state=0, verbose=-1)
    else:
        raise ValueError(kind)
    return make_pipeline(pre, est)


AGE_MU, AGE_SD = 130.0, 40.0  # normalización fija de la edad (meses)


def with_sex(X, s):
    return np.hstack([X, s[:, None].astype(np.float32)])


def macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=range(5))


def per_class_f1(y, p):
    return f1_score(y, p, average=None, labels=range(5))


def oof_folds(y, n=5, seed=0):
    return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def save_preds(name, split, proba=None, age=None):
    d = {}
    if proba is not None:
        d["proba"] = proba
    if age is not None:
        d["age"] = age
    np.savez(os.path.join(PRED, f"{name}_{split}.npz"), **d)


# ------------------------------------------------------------------ decisión: edad -> etapa
def tune_offsets(age_pred, sex, y, grid=np.arange(-12, 12.1, 1.0), rounds=2):
    """Ajusta por coordenadas un offset (meses) para cada umbral y sexo maximizando F1 macro (sobre OOF)."""
    off = {"F": np.zeros(4), "M": np.zeros(4)}
    best = macro_f1(y, age_to_stage(age_pred, sex, off))
    for _ in range(rounds):
        for s in ("F", "M"):
            for j in range(4):
                for g in grid:
                    trial = {k: v.copy() for k, v in off.items()}
                    trial[s][j] = g
                    th = TH[s] + trial[s]
                    if np.any(np.diff(th) <= 0):
                        continue
                    f = macro_f1(y, age_to_stage(age_pred, sex, trial))
                    if f > best + 1e-9:
                        best, off = f, trial
    return off, best


def stage_proba_from_age(age_pred, sex, sigma, offsets=None):
    """Probabilidad de cada etapa asumiendo edad ~ N(age_pred, sigma)."""
    from scipy.stats import norm
    P = np.zeros((len(age_pred), 5))
    for s in ("F", "M"):
        m = sex == s
        th = TH[s] + (0 if offsets is None else offsets[s])
        edges = np.concatenate([[-np.inf], th, [np.inf]])
        cdf = norm.cdf((edges[None, :] - age_pred[m, None]) / sigma)
        P[m] = np.diff(cdf, axis=1)
    return P


def tune_class_bias(logp, y, grid=np.arange(-1.5, 1.51, 0.1), rounds=2):
    """Sesgo aditivo por clase sobre log-probabilidades maximizando F1 macro (sobre OOF)."""
    b = np.zeros(5)
    best = macro_f1(y, (logp + b).argmax(1))
    for _ in range(rounds):
        for j in range(5):
            for g in grid:
                t = b.copy()
                t[j] = g
                f = macro_f1(y, (logp + t).argmax(1))
                if f > best + 1e-9:
                    best, b = f, t
    return b, best


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t
