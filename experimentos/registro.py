"""Utilidades de registro de experimentos (solo para scripts de experimentos/, no para el notebook final)."""
import os
import time
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

CATEGORIES = ["Infancia", "Prepubertad", "Pubertad temprana", "Pubertad tardia", "Pospubertad"]
CSV = os.path.join("experimentos", "resultados.csv")
TH = {"F": np.array([2, 7, 13, 15]) * 12.0, "M": np.array([3, 9, 14, 17]) * 12.0}  # en meses


def age_to_stage(age_months, sex, offsets=None):
    """Convierte edad ósea (meses) a índice de etapa (orden de CATEGORIES) con los umbrales oficiales."""
    age_months = np.asarray(age_months, float)
    sex = np.asarray(sex)
    out = np.zeros(len(age_months), int)
    for s in ("F", "M"):
        m = sex == s
        th = TH[s] + (0 if offsets is None else np.asarray(offsets[s]))
        out[m] = np.searchsorted(th, age_months[m], side="right")
    return out


def log_result(experimento, modelo, hiper, y_true, y_pred, tiempo_s, notas=""):
    """y_true / y_pred: índices en el orden de CATEGORIES."""
    f1m = f1_score(y_true, y_pred, average="macro", labels=range(5))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(5), zero_division=0)
    row = {"fecha": time.strftime("%Y-%m-%d %H:%M"), "experimento": experimento, "modelo_descriptor": modelo,
           "hiperparametros": json.dumps(hiper, ensure_ascii=False) if not isinstance(hiper, str) else hiper,
           "f1_macro_valid": round(f1m, 4)}
    for c, fi in zip(CATEGORIES, f):
        row[f"f1_{c}"] = round(fi, 4)
    row["acc_valid"] = round(float(np.mean(np.asarray(y_true) == np.asarray(y_pred))), 4)
    row["tiempo_s"] = round(tiempo_s, 1)
    row["notas"] = notas
    df = pd.DataFrame([row])
    if os.path.exists(CSV):
        old = pd.read_csv(CSV)
        best = old.f1_macro_valid.max()
        df = pd.concat([old, df], ignore_index=True)
    else:
        best = -1
    df.to_csv(CSV, index=False)
    flag = "  <-- NUEVO MEJOR" if f1m > best else ""
    print(f"[{experimento}] F1 macro valid = {f1m:.4f} | por clase: "
          + ", ".join(f"{c[:6]}={x:.3f}" for c, x in zip(CATEGORIES, f)) + flag)
    return f1m
