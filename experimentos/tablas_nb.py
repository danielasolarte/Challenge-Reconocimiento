"""Convierte las tablas producidas por los scripts de experimentos/ (mismo código y semillas que el notebook) al formato
que el notebook final carga desde features_cache/tablas/ cuando ENTRENAR=False.
python experimentos/tablas_nb.py
"""
import os
import json

import numpy as np
import pandas as pd

CAT = ["Infancia", "Prepubertad", "Pubertad temprana", "Pubertad tardia", "Pospubertad"]
TAB = os.path.join("features_cache", "tablas")
os.makedirs(TAB, exist_ok=True)
T0 = "efficientnet_b0_448x336_c112"
T1 = "convnext_tiny_448x336_c112"
DESC_SETS = {
    "HOG global 224x224, ppc 32, cpb 3 (sin CLAHE)": ["cl:hogG_224_32_3_p"],
    "HOG global 224x224, ppc 32, cpb 3 (con CLAHE)": ["cl:hogG_224_32_3_c"],
    "HOG global 256x192, ppc 16, cpb 2": ["cl:hogG_256x192_16_2_c"],
    "HOG global 256x192, ppc 32, cpb 2": ["cl:hogG_256x192_32_2_c"],
    "HOG global 256x192, ppc 16, 12 orientaciones": ["cl:hogG_256x192_16_2_o12_c"],
    "HOG local kp, ventana 48->32, ppc 8 (sin CLAHE)": ["cl:hogK_48_32_8_p"],
    "HOG local kp, ventana 48->32, ppc 8 (con CLAHE)": ["cl:hogK_48_32_8_c"],
    "HOG local kp, ventana 72->48, ppc 12": ["cl:hogK_72_48_12_c"],
    "HOG local kp, ventana 96->48, ppc 12": ["cl:hogK_96_48_12_c"],
    "LBP local kp (P=8, R=1, rejilla 2x2)": ["cl:lbpK_8_1_g2"],
    "LBP local kp (P=16, R=2, rejilla 2x2)": ["cl:lbpK_16_2_g2"],
    "LBP global (P=8, R=1, rejilla 4x4)": ["cl:lbpG_8_1_g4"],
    "LBP global (P=16, R=2, rejilla 4x4)": ["cl:lbpG_16_2_g4"],
    "Geometría de keypoints (coordenadas + distancias)": ["cl:geomK"],
    "Baseline preprocesado: HOG global + HOG local kp": ["cl:hogG_224_32_3_c", "cl:hogK_48_32_8_c"],
    "CNN EfficientNet-B0 (congelada): mano completa": [f"cnn:{T0}:full"],
    "CNN EfficientNet-B0: 17 recortes kp, promedio por grupo anatómico": [f"cnn:{T0}:kpgroups"],
    "CNN EfficientNet-B0: 17 recortes kp concatenados": [f"cnn:{T0}:kp"],
    "CNN EfficientNet-B0: mano completa + 17 recortes kp": [f"cnn:{T0}:full", f"cnn:{T0}:kp"],
    "CNN ConvNeXt-T (congelada): mano completa": [f"cnn:{T1}:full"],
    "CNN ConvNeXt-T: 17 recortes kp, promedio por grupo anatómico": [f"cnn:{T1}:kpgroups"],
    "CNN ConvNeXt-T: 17 recortes kp concatenados": [f"cnn:{T1}:kp"],
    "CNN ConvNeXt-T: mano completa + 17 recortes kp": [f"cnn:{T1}:full", f"cnn:{T1}:kp"],
}


def arr(s):
    return np.array([float(x) for x in str(s).strip("[]").split()])


# ---- descriptores
src = pd.concat([pd.read_csv(f) for f in ["experimentos/tabla_descriptores.csv", "experimentos/tabla_descriptores_cnn_effb0.csv",
                                           "experimentos/tabla_descriptores_cnn_convnext.csv"]])
src = src.drop_duplicates("descs", keep="last").set_index("descs")
rows = []
for nombre, d in DESC_SETS.items():
    r = src.loc["+".join(d)]
    rows.append({"descriptor": nombre, "dim": int(r.dim), "F1 macro SVM (clase)": r.f1_cls, "F1 macro Ridge (edad->etapa)": r.f1_age,
                 "MAE edad (meses)": r.mae, **{f"F1 {c}": v for c, v in zip(CAT, arr(r.f1c_cls))}})
pd.DataFrame(rows).to_csv(os.path.join(TAB, "descriptores.csv"), index=False)
print("descriptores:", len(rows))

# ---- clasificadores
NOM = {"svm": "SVM RBF", "logreg": "Regresión logística", "rf": "Random Forest", "lgbm": "LightGBM", "mlp": "MLP",
       "ridge": "Ridge", "svr": "SVR"}
rows = []
for tag, set_name in [("cnnB0", "CNN congelada (EffNet-B0, mano + 17 kp)"), ("clasico", "Clásicos (HOG kp + LBP kp + HOG global)")]:
    p = f"experimentos/tabla_clasificadores_{tag}.csv"
    if not os.path.exists(p):
        continue
    for _, r in pd.read_csv(p).iterrows():
        hp = str(r.hp)
        rows.append({"descriptores": set_name, "salida": "clase" if r.tipo == "clasificador" else "edad -> umbrales",
                     "modelo": NOM[r.modelo], "hiperparámetros": hp, "f1": r.f1,
                     **{f"F1 {c}": r[f"f1_{i}"] for i, c in enumerate(CAT)}, "seg": r.t,
                     **({"mae": r.mae} if "mae" in r and not pd.isna(r.get("mae")) else {})})
if rows:
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "clasificadores.csv"), index=False)
    print("clasificadores:", len(rows))

# ---- grilla
if os.path.exists("experimentos/grilla_cnnB0.csv"):
    pd.read_csv("experimentos/grilla_cnnB0.csv").to_csv(os.path.join(TAB, "grilla_cnn.csv"), index=False)
    print("grilla copiada")
if os.path.exists("experimentos/grilla_clasico.csv"):
    pd.read_csv("experimentos/grilla_clasico.csv").to_csv(os.path.join(TAB, "grilla_clasica.csv"), index=False)
    print("grilla clásica copiada")
