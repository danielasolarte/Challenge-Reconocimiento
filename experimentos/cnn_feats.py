"""Embeddings de backbones timm preentrenados en ImageNet (sin reentrenar): mano completa + 17 recortes por keypoint.
Ejecutar desde la raíz:  python experimentos/cnn_feats.py efficientnet_b0.ra_in1k [H W CROP]
Guarda features_cache/cnn/{split}_{tag}_full.npy  [N, D]  y  {split}_{tag}_kp.npy  [N, 17, D] (float16).
"""
import os
import sys
import time

import cv2
import numpy as np
import torch
import timm
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "experimentos")
from preproc import load_meta, CACHE, SCALE  # noqa: E402
from clasicos_feats import windows, patch  # noqa: E402

torch.set_num_threads(8)
torch.manual_seed(0)
OUT = os.path.join("features_cache", "cnn")
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def letterbox(g, H, W):
    h, w = g.shape
    s = min(H / h, W / w)
    r = cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((H, W), np.uint8)
    y0, x0 = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def to_tensor(g):
    x = (np.repeat(g[..., None], 3, -1).astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class DS(Dataset):
    def __init__(self, meta, H, W, crop, base):
        self.m, self.H, self.W, self.crop, self.base = meta.reset_index(drop=True), H, W, crop, base
        self.clahe = None

    def __len__(self):
        return len(self.m)

    def __getitem__(self, i):
        if self.clahe is None:
            self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        r = self.m.iloc[i]
        g = self.clahe.apply(cv2.imread(os.path.join(CACHE, r.split, r.Images), cv2.IMREAD_GRAYSCALE))
        k = np.asarray(r.kps, float).reshape(17, 3)[:, :2] * SCALE
        full = to_tensor(letterbox(g, self.H, self.W))
        crops = torch.stack([to_tensor(patch(g, x, y, w, self.crop)) for (x, y), w in zip(k, windows(self.base))])
        return full, crops


def main():
    name = sys.argv[1]
    H, W, CROP = (int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (448, 336, 112)
    BASE = 72
    tag = f"{name.split('.')[0]}_{H}x{W}_c{CROP}"
    os.makedirs(OUT, exist_ok=True)
    model = timm.create_model(name, pretrained=True, num_classes=0).eval().to(memory_format=torch.channels_last)
    meta = load_meta()
    t0 = time.time()
    for split in ["train", "valid", "test"]:
        pf, pk = os.path.join(OUT, f"{split}_{tag}_full.npy"), os.path.join(OUT, f"{split}_{tag}_kp.npy")
        if os.path.exists(pf) and os.path.exists(pk):
            continue
        dl = DataLoader(DS(meta[meta.split == split], H, W, CROP, BASE), batch_size=8, num_workers=2,
                        persistent_workers=False)
        F, K = [], []
        with torch.inference_mode():
            for b, (full, crops) in enumerate(dl):
                F.append(model(full.to(memory_format=torch.channels_last)).numpy().astype(np.float16))
                n = crops.shape[0]
                K.append(model(crops.flatten(0, 1).to(memory_format=torch.channels_last)).numpy()
                         .reshape(n, 17, -1).astype(np.float16))
                if b % 50 == 0:
                    print(f"{split} {b * 8}/{len(dl.dataset)}  {time.time() - t0:.0f}s", flush=True)
        np.save(pf, np.concatenate(F))
        np.save(pk, np.concatenate(K))
        print(split, "listo", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
