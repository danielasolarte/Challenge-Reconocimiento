"""Reproduce el baseline de la plantilla (HOG global + HOG local por keypoint + SVM) en valid.
Ejecutar desde la raíz:  python experimentos/baseline.py
Usa/crea el caché features_cache/ igual que la plantilla.
"""
import os
import sys
import time
import itertools

import cv2
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report

sys.path.insert(0, os.getcwd())
from utils.dataset import Dataset  # noqa: E402
from utils.shape import Shape  # noqa: E402
from utils.keypoints import KeypointsLocal  # noqa: E402
sys.path.insert(0, "experimentos")
from registro import CATEGORIES, log_result  # noqa: E402

t0 = time.time()
dataset = Dataset()
shape = Shape(image_size=(224, 224), orientations=9, pixels_per_cell=(32, 32), cells_per_block=(3, 3))
keypoints_local = KeypointsLocal(patch_size=64, resize_to=(32, 32), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))


def load_images(items):
    return [cv2.imread(path) for path, _, _ in items]


def extract_chunked(split, chunk=250):
    """Igual que la plantilla, pero por bloques para no cargar ~10 GB de imágenes a la vez.
    Escribe el caché con los mismos nombres de archivo que usan Shape y KeypointsLocal."""
    from utils.shape import read_pickle, write_pickle
    p_s = os.path.join("features_cache", f"{split}_shape_224_224_9_32_32_3_3.pkl")
    p_k = os.path.join("features_cache", f"{split}_kp_64_32_9.pkl")
    if os.path.exists(p_s) and os.path.exists(p_k):
        return read_pickle(p_s), read_pickle(p_k)
    items = getattr(dataset, split)
    kps = dataset.get_keypoints(items, getattr(dataset, f"{split}_rois"))
    S, K = [], []
    for i in range(0, len(items), chunk):
        ims = load_images(items[i:i + chunk])
        S.append(shape(ims))
        K.append(keypoints_local(ims, kps[i:i + chunk]))
        print(f"{split}: {min(i + chunk, len(items))}/{len(items)}", flush=True)
    S, K = np.vstack(S), np.vstack(K)
    os.makedirs("features_cache", exist_ok=True)
    write_pickle(S, p_s)
    write_pickle(K, p_k)
    return S, K


feats = {split: extract_chunked(split) for split in ["train", "valid", "test"]}

# Mismo LabelEncoder que la plantilla (orden alfabético); para el registro convertimos al orden de CATEGORIES
from sklearn.preprocessing import LabelEncoder  # noqa: E402
le = LabelEncoder().fit(dataset.categories)
ytr = le.transform([l for _, _, l in dataset.train])
yva = le.transform([l for _, _, l in dataset.valid])


def build_X(Xs, Xk, items, sex_weight):
    X = np.hstack([Xs, Xk]).astype(np.float32)
    if sex_weight > 0:
        sex = np.array([sex_weight if s == "M" else 0.0 for _, s, _ in items])[:, None]
        return np.hstack([X, sex]).astype(np.float32)
    return X


res = []
for C, sw, std in itertools.product([0.1, 1, 10, 100], [0, 1], [False, True]):
    Xtr = build_X(*feats["train"], dataset.train, sw)
    Xva = build_X(*feats["valid"], dataset.valid, sw)
    if std:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
    m = SVC(kernel="rbf", C=C, gamma="scale", class_weight="balanced", random_state=42, max_iter=5000).fit(Xtr, ytr)
    pred = m.predict(Xva)
    res.append({"C": C, "sex_weight": sw, "standardize": std, "f1_valid": f1_score(yva, pred, average="macro"), "pred": pred})

res = pd.DataFrame(res).sort_values("f1_valid", ascending=False).reset_index(drop=True)
res.drop(columns="pred").to_csv(os.path.join("features_cache", "tabla_grilla_baseline.csv"), index=False)
if os.environ.get("SOLO_TABLA"):
    sys.exit(0)
print(res.drop(columns="pred").head(8).to_string())
best = res.iloc[0]
print(classification_report(yva, best.pred, target_names=le.classes_, digits=3))

to_cat = {i: CATEGORIES.index(c) for i, c in enumerate(le.classes_)}
log_result("baseline_reproducido", "HOG global(224,ppc32,cpb3) + HOG kp(64->32,ppc8) [+sexo]; SVM RBF balanced",
           {"C": best.C, "sex_weight": int(best.sex_weight), "standardize": bool(best.standardize)},
           np.vectorize(to_cat.get)(yva), np.vectorize(to_cat.get)(best.pred), time.time() - t0,
           notas="grilla de la plantilla, 16 configs")
