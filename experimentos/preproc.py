"""Preprocesamiento derivado de la EDA (este mismo código se copiará dentro del notebook final).

1. Des-inversión: ~73 % de las radiografías tienen fondo claro y hueso oscuro. Se detecta comparando la
   mediana del borde de la imagen (fondo) con la mediana de la intensidad en los keypoints (hueso/articulación).
2. Normalización de contraste por imagen: estiramiento de percentiles 1-99 medidos dentro del bbox de la mano,
   seguido de CLAHE suave.
"""
import os

import cv2
import numpy as np


def kp_array(kps):
    return np.asarray(kps, dtype=np.float32).reshape(17, 3)[:, :2]


def is_inverted(g, kps):
    h, w = g.shape
    b = max(4, int(0.04 * min(h, w)))
    border = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()])
    vals = []
    for x, y in kp_array(kps):
        xi, yi = int(round(x)), int(round(y))
        if 3 <= xi < w - 3 and 3 <= yi < h - 3:
            vals.append(np.median(g[yi - 3:yi + 4, xi - 3:xi + 4]))
    ref = np.median(vals) if vals else np.median(g[h // 4:3 * h // 4, w // 4:3 * w // 4])
    return np.median(border) > ref


def preprocess(g, kps, bbox=None, clahe=True, clip=2.0, tiles=8):
    """g: imagen en gris uint8. Devuelve uint8 con hueso claro y contraste normalizado."""
    if is_inverted(g, kps):
        g = 255 - g
    h, w = g.shape
    if bbox is not None:
        x, y, bw, bh = [int(round(v)) for v in bbox]
        roi = g[max(0, y):min(h, y + bh), max(0, x):min(w, x + bw)]
        if roi.size < 0.1 * g.size:
            roi = g
    else:
        roi = g
    lo, hi = np.percentile(roi, [1, 99])
    g = np.clip((g.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)
    if clahe:
        g = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(g)
    return g


# ---------------------------------------------------------------------------------------------
# Caché de imágenes preprocesadas (sin CLAHE) a escala 0.75 (lado mayor 768) + tabla de metadatos.
# python experimentos/preproc.py
SCALE = 0.75
CACHE = os.path.join("features_cache", "prep768")


def load_meta():
    import json
    import pandas as pd
    rows = []
    for split in ["train", "valid", "test"]:
        df = pd.read_csv(os.path.join("dataset", split, f"{split}.csv"))
        with open(os.path.join("dataset", split, f"{split}_rois.json")) as f:
            coco = json.load(f)
        id2 = {im["id"]: im["file_name"] for im in coco["images"]}
        rois = {id2[a["image_id"]]: a for a in coco["annotations"]}
        for _, r in df.iterrows():
            a = rois[r.Images]
            rows.append(dict(split=split, Images=r.Images, Sex=r.Sex, BoneAge=r.get("BoneAge", np.nan),
                             Labels=r.get("Labels", None), kps=a["keypoints"], bbox=a["bbox"]))
    return pd.DataFrame(rows)


def _cache_one(args):
    split, name, kps, bbox = args
    out = os.path.join(CACHE, split, name)
    if os.path.exists(out):
        return
    g = cv2.imread(os.path.join("dataset", split, name), cv2.IMREAD_GRAYSCALE)
    p = preprocess(g, kps, bbox, clahe=False)
    p = cv2.resize(p, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(out, p)


if __name__ == "__main__":
    from multiprocessing import Pool
    meta = load_meta()
    for s in ["train", "valid", "test"]:
        os.makedirs(os.path.join(CACHE, s), exist_ok=True)
    with Pool(6) as p:
        p.map(_cache_one, list(zip(meta.split, meta.Images, meta.kps, meta.bbox)), chunksize=32)
    print("caché lista:", sum(len(os.listdir(os.path.join(CACHE, s))) for s in ["train", "valid", "test"]))
