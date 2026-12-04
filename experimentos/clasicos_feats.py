"""Extrae descriptores clásicos (HOG global/local en variantes, LBP, geometría de keypoints) desde la caché
preprocesada (features_cache/prep768). Una sola pasada por imagen; guarda features_cache/clasicos/{split}_{desc}.npy
Ejecutar desde la raíz:  python experimentos/clasicos_feats.py
"""
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

sys.path.insert(0, "experimentos")
from preproc import load_meta, CACHE, SCALE  # noqa: E402

OUT = os.path.join("features_cache", "clasicos")
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# ventana (lado, en px de la imagen a escala 768) por keypoint: dedos/pulgar pequeños, carpo y radio grandes
def windows(base):
    w = np.full(17, base, float)
    w[14] = base * 1.5   # base del pulgar
    w[15] = base * 2.5   # carpo
    w[16] = base * 2.0   # radio/cúbito distal
    return w


def patch(g, x, y, win, out):
    h, w = g.shape
    half = win / 2
    M = np.float32([[out / win, 0, -(x - half) * out / win], [0, out / win, -(y - half) * out / win]])
    return cv2.warpAffine(g, M, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def lbp_hist(p, P, R, grid=1):
    code = local_binary_pattern(p, P, R, method="uniform")
    nb = P + 2
    hs = []
    gh, gw = p.shape[0] // grid, p.shape[1] // grid
    for i in range(grid):
        for j in range(grid):
            c = code[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw]
            h_, _ = np.histogram(c, bins=nb, range=(0, nb))
            hs.append(h_ / max(1, c.size))
    return np.concatenate(hs)


def feats_one(args):
    split, name, kps = args
    g0 = cv2.imread(os.path.join(CACHE, split, name), cv2.IMREAD_GRAYSCALE)
    gc = CLAHE.apply(g0)
    k = np.asarray(kps, float).reshape(17, 3)[:, :2] * SCALE
    f = {}
    # --- HOG global
    for tag, g in [("p", g0), ("c", gc)]:
        f[f"hogG_224_32_3_{tag}"] = hog(cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA), 9, (32, 32), (3, 3))
    g256 = cv2.resize(gc, (192, 256), interpolation=cv2.INTER_AREA)
    f["hogG_256x192_16_2_c"] = hog(g256, 9, (16, 16), (2, 2))
    f["hogG_256x192_32_2_c"] = hog(g256, 9, (32, 32), (2, 2))
    f["hogG_256x192_16_2_o12_c"] = hog(g256, 12, (16, 16), (2, 2))
    # --- HOG local por keypoint (ventanas a escala 768: 48 ≈ 64 px del baseline a 1024)
    for tag, g in [("p", g0), ("c", gc)]:
        for base, out, ppc in [(48, 32, 8), (72, 48, 12), (96, 48, 12)]:
            if tag == "p" and base != 48:
                continue
            ws = windows(base) if base != 48 else np.full(17, 48.0)
            f[f"hogK_{base}_{out}_{ppc}_{tag}"] = np.concatenate(
                [hog(patch(g, x, y, w, out), 9, (ppc, ppc), (2, 2)) for (x, y), w in zip(k, ws)])
    # --- LBP local por keypoint (ventana 72 -> 64 px), P=8/R=1 y P=16/R=2, rejilla 2x2
    ws = windows(72)
    pats = [patch(gc, x, y, w, 64) for (x, y), w in zip(k, ws)]
    f["lbpK_8_1_g2"] = np.concatenate([lbp_hist(p, 8, 1, 2) for p in pats])
    f["lbpK_16_2_g2"] = np.concatenate([lbp_hist(p, 16, 2, 2) for p in pats])
    # --- LBP global, rejilla 4x4
    f["lbpG_8_1_g4"] = lbp_hist(g256, 8, 1, 4)
    f["lbpG_16_2_g4"] = lbp_hist(g256, 16, 2, 4)
    # --- geometría de keypoints: coordenadas normalizadas + distancias por pares relativas al tamaño de la mano
    c = k - k.mean(0)
    s = np.sqrt((c ** 2).sum(1).mean())
    c = c / s
    d = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))[np.triu_indices(17, 1)]
    f["geomK"] = np.concatenate([c.ravel(), d])
    return {kk: v.astype(np.float32) for kk, v in f.items()}


if __name__ == "__main__":
    t0 = time.time()
    meta = load_meta()
    os.makedirs(OUT, exist_ok=True)
    for split in ["train", "valid", "test"]:
        m = meta[meta.split == split]
        with Pool(6) as p:
            res = p.map(feats_one, list(zip(m.split, m.Images, m.kps)), chunksize=16)
        for key in res[0]:
            np.save(os.path.join(OUT, f"{split}_{key}.npy"), np.stack([r[key] for r in res]))
        print(split, "ok", f"{time.time() - t0:.0f}s", {k: v.shape[0] for k, v in res[0].items()}, flush=True)
        del res
