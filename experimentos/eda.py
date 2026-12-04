"""EDA del challenge. Ejecutar desde la raíz del repo:  python experimentos/eda.py
Guarda figuras en experimentos/figuras/ y una tabla por imagen en experimentos/eda_stats.csv.
"""
import os
import sys
import json
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.getcwd())
from utils.dataset import CATEGORIES  # noqa: E402

FIG = os.path.join("experimentos", "figuras")
os.makedirs(FIG, exist_ok=True)
TH = {"F": [2, 7, 13, 15], "M": [3, 9, 14, 17]}
KP_NAMES = ["mñ-DIP", "mñ-PIP", "mñ-MCP", "an-DIP", "an-PIP", "an-MCP", "md-DIP", "md-PIP", "md-MCP",
            "ix-DIP", "ix-PIP", "ix-MCP", "pu-IP", "pu-MCP", "pu-CMC", "carpo", "radio"]


def load_split(split):
    df = pd.read_csv(os.path.join("dataset", split, f"{split}.csv"))
    with open(os.path.join("dataset", split, f"{split}_rois.json")) as f:
        coco = json.load(f)
    id2 = {im["id"]: im["file_name"] for im in coco["images"]}
    rois = {id2[a["image_id"]]: a for a in coco["annotations"]}
    df["split"] = split
    df["bbox"] = [rois[n]["bbox"] if n in rois else None for n in df.Images]
    df["kps"] = [rois[n]["keypoints"] if n in rois else None for n in df.Images]
    return df


def stats(args):
    path, kps = args
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = g.shape
    b = max(4, int(0.04 * min(h, w)))
    border = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()])
    center = g[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    k = np.array(kps, dtype=float).reshape(17, 3)
    # intensidad en los keypoints (hueso/articulación), solo si caen dentro de la imagen
    vals = []
    for x, y, _ in k:
        xi, yi = int(round(x)), int(round(y))
        if 3 <= xi < w - 3 and 3 <= yi < h - 3:
            vals.append(np.median(g[yi - 3:yi + 4, xi - 3:xi + 4]))
    kp_int = float(np.median(vals)) if vals else np.nan
    # marcadores: componentes muy brillantes (o muy oscuros si está invertida) pequeños cerca de los bordes
    hist = np.bincount(g.ravel(), minlength=256)
    return dict(h=h, w=w, mean=float(g.mean()), std=float(g.std()), p01=float(np.percentile(g, 1)),
                p99=float(np.percentile(g, 99)), border_med=float(np.median(border)),
                center_med=float(np.median(center)), kp_int=kp_int, frac_sat=float((g >= 250).mean()),
                frac_black=float((g <= 5).mean()), hist=hist)


def main():
    df = pd.concat([load_split(s) for s in ["train", "valid", "test"]], ignore_index=True)
    df["path"] = [os.path.join("dataset", s, n) for s, n in zip(df.split, df.Images)]
    print("Imágenes por split:", df.split.value_counts().to_dict(), "| sin ROI:", df.kps.isna().sum())

    with Pool(8) as p:
        st = p.map(stats, list(zip(df.path, df.kps)), chunksize=32)
    hists = np.stack([s.pop("hist") for s in st])
    df = pd.concat([df, pd.DataFrame(st)], axis=1)
    df["aspect"] = df.w / df.h

    K = np.stack(df.kps.apply(lambda k: np.array(k, float).reshape(17, 3)).values)  # N,17,3
    xs, ys, vs = K[..., 0], K[..., 1], K[..., 2]
    df["kp_vis_min"] = vs.min(1)
    df["kp_out"] = ((xs < 0) | (ys < 0) | (xs >= df.w.values[:, None]) | (ys >= df.h.values[:, None])).sum(1)
    # mano espejada: meñique (kp 0-2) a la derecha del pulgar (kp 12-13)
    df["pinky_right"] = xs[:, 0:3].mean(1) > xs[:, 12:14].mean(1)
    # orientación: ángulo del vector radio(16) -> MCP del medio (8) respecto a la vertical (arriba = 0°)
    dx, dy = xs[:, 8] - xs[:, 16], ys[:, 8] - ys[:, 16]
    df["angle"] = np.degrees(np.arctan2(dx, -dy))
    # tamaño de la mano: distancia radio -> punta del dedo medio, relativa a la altura de la imagen
    df["hand_len_rel"] = np.hypot(xs[:, 6] - xs[:, 16], ys[:, 6] - ys[:, 16]) / df.h
    # invertida: fondo (borde) más claro que el hueso en los keypoints
    df["inverted"] = df.border_med > df.kp_int
    # bbox
    bb = np.stack(df.bbox.values)
    df["bbox_area_rel"] = bb[:, 2] * bb[:, 3] / (df.w * df.h)

    out = df.drop(columns=["bbox", "kps"])
    out.to_csv(os.path.join("experimentos", "eda_stats.csv"), index=False)

    # ---------------- resumen en texto ----------------
    print("\nTamaños: h", df.h.describe()[["min", "50%", "max"]].to_dict(), "| w", df.w.describe()[["min", "50%", "max"]].to_dict())
    print("Lado mayor = 1024:", (df[["h", "w"]].max(1) == 1024).mean().round(3), "| aspecto w/h:", df.aspect.describe()[["min", "25%", "50%", "75%", "max"]].round(2).to_dict())
    print("\nInvertidas (borde > hueso):", df.groupby("split").inverted.mean().round(3).to_dict())
    print(df[df.split != "test"].groupby("Labels").inverted.mean().round(3).to_dict())
    print("\nMano espejada (meñique a la derecha):", df.groupby("split").pinky_right.mean().round(3).to_dict())
    print("Ángulo |>15°|:", df.groupby("split").angle.apply(lambda a: (a.abs() > 15).mean()).round(3).to_dict(),
          "| |>30°|:", (df.angle.abs() > 30).mean().round(3), "| percentiles", np.percentile(df.angle, [1, 5, 50, 95, 99]).round(1))
    print("\nKeypoints: visibilidad única:", np.unique(vs), "| imágenes con kp fuera de la imagen:",
          df.groupby("split").kp_out.apply(lambda a: (a > 0).sum()).to_dict())
    print("Long. mano/altura:", np.percentile(df.hand_len_rel, [1, 5, 50, 95, 99]).round(2))
    print("Área bbox / imagen:", np.percentile(df.bbox_area_rel, [1, 5, 50, 95, 99]).round(2))
    print("Saturación >=250:", np.percentile(df.frac_sat, [50, 95, 99]).round(4), "| negro <=5:", np.percentile(df.frac_black, [50, 95, 99]).round(4))
    print("Contraste (p99-p01):", np.percentile(df.p99 - df.p01, [1, 5, 50, 95]).round(1))

    lab = df[df.split != "test"]
    # ---------------- figuras ----------------
    # 1. tamaños
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(df.h, 40); ax[0].set_title("Alto (px)")
    ax[1].hist(df.w, 40); ax[1].set_title("Ancho (px)")
    ax[2].hist(df.aspect, 40); ax[2].set_title("Relación de aspecto ancho/alto")
    plt.suptitle("Tamaños de imagen (train+valid+test)"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "eda_01_tamanos.png"), dpi=90); plt.close()

    # 2. edad ósea por sexo con umbrales
    fig, ax = plt.subplots(1, 2, figsize=(15, 4))
    for a, sx in zip(ax, "FM"):
        a.hist(lab[lab.Sex == sx].BoneAge / 12, bins=np.arange(0, 20, 0.25))
        for t in TH[sx]:
            a.axvline(t, color="r", ls="--")
        a.set_title(f"Edad ósea (años), sexo {sx}; umbrales en rojo"); a.set_xlabel("años")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "eda_02_edad_umbrales.png"), dpi=90); plt.close()

    # 3. histogramas de intensidad
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for inv, c in [(False, "tab:blue"), (True, "tab:orange")]:
        hm = hists[df.inverted.values == inv]
        hm = hm / hm.sum(1, keepdims=True)
        ax[0].plot(hm.mean(0), color=c, label=f"invertida={inv} (n={len(hm)})")
    ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("Histograma medio de intensidad")
    ax[1].scatter(df.kp_int, df.border_med, s=2, c=df.inverted.map({True: "tab:orange", False: "tab:blue"}))
    ax[1].plot([0, 255], [0, 255], "k--"); ax[1].set_xlabel("intensidad en keypoints (hueso)"); ax[1].set_ylabel("mediana del borde (fondo)")
    ax[1].set_title("Detección de invertidas")
    ax[2].hist(df.p99 - df.p01, 50); ax[2].set_title("Rango dinámico p99-p01")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "eda_03_intensidad.png"), dpi=90); plt.close()

    def grid(sub, fname, title, n=12, kp=False, cols=6):
        sub = sub.head(n)
        rows = int(np.ceil(len(sub) / cols))
        fig, ax = plt.subplots(rows, cols, figsize=(3 * cols, 3.6 * rows))
        ax = np.atleast_1d(ax).ravel()
        for a in ax:
            a.axis("off")
        for a, (_, r) in zip(ax, sub.iterrows()):
            g = cv2.imread(r.path, cv2.IMREAD_GRAYSCALE)
            a.imshow(g, cmap="gray", vmin=0, vmax=255)
            if kp:
                k = np.array(r.kps).reshape(17, 3)
                a.scatter(k[:, 0], k[:, 1], s=8, c="r")
                a.set_xlim(min(0, k[:, 0].min() - 10), max(r.w, k[:, 0].max() + 10))
                a.set_ylim(max(r.h, k[:, 1].max() + 10), min(0, k[:, 1].min() - 10))
            lb = r.Labels if isinstance(r.Labels, str) else "test"
            a.set_title(f"{r.Images} {r.split}\n{lb} {r.Sex}", fontsize=8)
        plt.suptitle(title); plt.tight_layout()
        plt.savefig(os.path.join(FIG, fname), dpi=70); plt.close()

    rng = np.random.RandomState(0)
    grid(df[df.inverted].sample(6, random_state=0)._append(df[~df.inverted].sample(6, random_state=0)),
         "eda_04_invertidas.png", "Fila 1: detectadas como invertidas | Fila 2: normales")
    # casos dudosos de inversión: borde ~ hueso
    df["inv_margin"] = (df.border_med - df.kp_int).abs()
    grid(df.sort_values("inv_margin"), "eda_05_inversion_dudosa.png", "Casos más dudosos de inversión (|borde - hueso| mínimo)")
    grid(df.sort_values("p99", ascending=True), "eda_06_bajo_contraste.png", "Menor p99 (imágenes oscuras / bajo contraste)")
    grid(df.reindex(df.angle.abs().sort_values(ascending=False).index), "eda_07_rotacion.png",
         "Mayor rotación (radio -> MCP del medio)", kp=True)
    grid(df[df.kp_out > 0].sort_values("kp_out", ascending=False), "eda_08_kp_fuera.png",
         "Keypoints fuera de la imagen", kp=True)
    grid(df.sort_values("hand_len_rel"), "eda_09_mano_pequena.png", "Mano más pequeña respecto a la imagen", kp=True)

    # ejemplos por clase
    fig, ax = plt.subplots(5, 6, figsize=(18, 21))
    for i, c in enumerate(CATEGORIES):
        sub = lab[lab.Labels == c].sample(6, random_state=1)
        for j, (_, r) in enumerate(sub.iterrows()):
            g = cv2.imread(r.path, cv2.IMREAD_GRAYSCALE)
            ax[i, j].imshow(g, cmap="gray"); ax[i, j].axis("off")
            ax[i, j].set_title(f"{c}\n{r.Sex} {r.BoneAge / 12:.1f} años", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "eda_10_ejemplos_por_clase.png"), dpi=60); plt.close()

    # layout de keypoints normalizado por bbox (manos espejadas reflejadas)
    bb = np.stack(df.bbox.values)
    nx = (xs - bb[:, [0]]) / bb[:, [2]]
    ny = (ys - bb[:, [1]]) / bb[:, [3]]
    nx = np.where(df.pinky_right.values[:, None], 1 - nx, nx)
    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    for i in range(17):
        ax[0].scatter(nx[:, i], ny[:, i], s=1, alpha=0.2)
        ax[0].text(np.median(nx[:, i]), np.median(ny[:, i]), f"{i}:{KP_NAMES[i]}", fontsize=8, weight="bold")
    ax[0].invert_yaxis(); ax[0].set_title("Keypoints normalizados por bbox (espejadas reflejadas)")
    ax[0].set_xlim(-0.3, 1.3); ax[0].set_ylim(1.5, -0.3)
    ax[1].hist(df.angle, 60); ax[1].set_title("Ángulo de la mano (°), radio -> MCP medio")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "eda_11_keypoints.png"), dpi=80); plt.close()

    # marcadores de texto: candidatos con muchos píxeles saturados en esquinas
    def corner_sat(r):
        g = cv2.imread(r.path, cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        ch, cw = int(0.2 * h), int(0.3 * w)
        cs = [g[:ch, :cw], g[:ch, -cw:], g[-ch:, :cw], g[-ch:, -cw:]]
        thr = 20 if r.inverted else 235
        return max(((c <= thr).mean() if r.inverted else (c >= thr).mean()) for c in cs)
    s = lab.sample(400, random_state=0).copy()
    s["corner"] = [corner_sat(r) for _, r in s.iterrows()]
    grid(s.sort_values("corner", ascending=False), "eda_12_marcadores.png", "Candidatos a marcador de texto (esquinas extremas)")
    print("\nMarcadores (esquina con >0.5% píxeles extremos) en muestra de 400:", (s.corner > 0.005).mean().round(3))
    print("Listo. Figuras en", FIG)


if __name__ == "__main__":
    main()
