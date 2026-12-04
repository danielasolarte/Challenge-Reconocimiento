"""Genera train_colab.ipynb (autocontenido para Google Colab con GPU T4).
python experimentos/build_colab_nb.py
Las celdas de código marcadas con "# @LIB" se reutilizan tal cual en el notebook final.
"""
import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# Fase 2: fine-tuning de una CNN en Google Colab (GPU T4)

**Antes de ejecutar**
1. Sube `dataset_colab.zip` (está en la raíz del repo, 2.1 GB) a tu Google Drive, en la carpeta `MyDrive/challenge_boneage/`.
2. En Colab: *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4*.
3. En la celda de configuración elige `PERFIL = "A"` (cuenta 1) o `PERFIL = "B"` (cuenta 2).
4. *Entorno de ejecución → Ejecutar todas*. Autoriza el acceso a Drive cuando lo pida.

**Perfiles** (cada uno escribe en su propia carpeta de Drive, `MyDrive/challenge_boneage/experimentos_<PERFIL>/`):
- **A**: EfficientNet-B0, 384×320 (mano completa, semillas 0 y 1) + EfficientNet-B0 sobre la región carpo/radio (320×320).
- **B**: ConvNeXt-Tiny (ImageNet-22k → 1k), 384×320 + EfficientNet-B0 a 512×416.
- **C** (cuenta 1, segunda tanda): EfficientNet-B0 con programa fijo de 14 épocas y el EMA de la última época como modelo final.
  Vistas: muñeca semilla 1 (320×320), muñeca 384×384, falanges guiadas por keypoints (384×384) y mano completa semilla 2.
  Escribe en `experimentos_C/`.
- **D** y **E**: validación cruzada de 5 folds sobre train+valid. D: EfficientNet-B0 con la vista de muñeca, 14 épocas.
  E: ConvNeXt-Tiny con la mano completa, 16 épocas.
  Cada fold guarda sus predicciones fuera de fold y las de test, en `experimentos_D/` y `experimentos_E/`.

**Qué hace.** Descomprime las imágenes y aplica el mismo preprocesamiento del notebook final (des-inversión, normalización de contraste y CLAHE).
Luego entrena, una tras otra, las configuraciones del perfil. Es una CNN preentrenada en ImageNet con el sexo como entrada adicional y dos cabezas:
regresión de la edad ósea (SmoothL1 sobre la edad normalizada) y clasificación de la etapa (CE con pesos por clase).
La parada temprana usa el F1 macro de validación. Al predecir se aplica TTA.

**Salidas (en `experimentos_<PERFIL>/`)**
- `preds/<run>_valid.npz` y `preds/<run>_test.npz`: `proba` (N×5, orden Infancia, Prepubertad, Pubertad temprana, Pubertad tardia, Pospubertad) y `age` (meses), en el orden de `valid.csv` / `test.csv`.
- `checkpoints/<run>.pt`: pesos EMA del mejor epoch.
- `logs/<run>.csv` (métricas por epoch) y `logs/<run>.json` (configuración y mejor resultado).

**Si Colab se desconecta**, vuelve a *Ejecutar todas*. Las configuraciones terminadas se saltan y la que estaba a medias se reanuda desde el último epoch guardado
(`checkpoints/<run>_last.pt`, que se borra al terminar).
""")

code(r"""
# Configuración general
DRIVE_DIR = "/content/drive/MyDrive/challenge_boneage"
ZIP_NAME = "dataset_colab.zip"
DATA_DIR = "/content/data"          # aquí se descomprime (disco local de Colab, rápido)
PERFIL = "A"                        # "A" o "C" en la cuenta 1, "B" en la cuenta 2
OUT_DIR = f"{DRIVE_DIR}/experimentos_{PERFIL}"
SMOKE_TEST = False                  # True: prueba rápida con pocas imágenes y 1 epoch
""")

code(r"""
import os, subprocess, sys
from google.colab import drive
drive.mount("/content/drive")
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm>=1.0"], check=True)
if not os.path.exists(f"{DATA_DIR}/dataset/test/test.csv"):
    os.makedirs(DATA_DIR, exist_ok=True)
    subprocess.run(["unzip", "-q", "-o", f"{DRIVE_DIR}/{ZIP_NAME}", "-d", DATA_DIR], check=True)
print(os.listdir(f"{DATA_DIR}/dataset"))
""")

md("## Preprocesamiento (idéntico al del notebook final)")

code(r"""
# @LIB preprocesamiento
import os, json, time, math, copy, random
import cv2
import numpy as np
import pandas as pd

CATEGORIES = ["Infancia", "Prepubertad", "Pubertad temprana", "Pubertad tardia", "Pospubertad"]
TH = {"F": np.array([2, 7, 13, 15]) * 12.0, "M": np.array([3, 9, 14, 17]) * 12.0}   # umbrales oficiales (meses)


def age_to_stage(age_months, sex, offsets=None):
    age_months, sex = np.asarray(age_months, float), np.asarray(sex)
    out = np.zeros(len(age_months), int)
    for s in ("F", "M"):
        m = sex == s
        th = TH[s] + (0 if offsets is None else np.asarray(offsets[s]))
        out[m] = np.searchsorted(th, age_months[m], side="right")
    return out


def is_inverted(g, kps):
    # Fondo (borde) más claro que el hueso (intensidad en los keypoints) => radiografía invertida
    h, w = g.shape
    b = max(4, int(0.04 * min(h, w)))
    border = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()])
    vals = []
    for x, y in np.asarray(kps, np.float32).reshape(17, 3)[:, :2]:
        xi, yi = int(round(x)), int(round(y))
        if 3 <= xi < w - 3 and 3 <= yi < h - 3:
            vals.append(np.median(g[yi - 3:yi + 4, xi - 3:xi + 4]))
    ref = np.median(vals) if vals else np.median(g[h // 4:3 * h // 4, w // 4:3 * w // 4])
    return np.median(border) > ref


def preprocess(g, kps, bbox=None, clahe=True, clip=2.0, tiles=8):
    if is_inverted(g, kps):
        g = 255 - g
    h, w = g.shape
    roi = g
    if bbox is not None:
        x, y, bw, bh = [int(round(v)) for v in bbox]
        r = g[max(0, y):min(h, y + bh), max(0, x):min(w, x + bw)]
        roi = r if r.size >= 0.1 * g.size else g
    lo, hi = np.percentile(roi, [1, 99])
    g = np.clip((g.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)
    if clahe:
        g = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(g)
    return g


def load_meta(root):
    rows = []
    for split in ["train", "valid", "test"]:
        df = pd.read_csv(os.path.join(root, split, f"{split}.csv"))
        with open(os.path.join(root, split, f"{split}_rois.json")) as f:
            coco = json.load(f)
        id2 = {im["id"]: im["file_name"] for im in coco["images"]}
        rois = {id2[a["image_id"]]: a for a in coco["annotations"]}
        for _, r in df.iterrows():
            a = rois[r.Images]
            rows.append(dict(split=split, Images=r.Images, Sex=r.Sex, BoneAge=r.get("BoneAge", np.nan),
                             Labels=r.get("Labels", None), kps=a["keypoints"], bbox=a["bbox"]))
    m = pd.DataFrame(rows)
    m["y"] = [CATEGORIES.index(l) if isinstance(l, str) else -1 for l in m.Labels]
    return m
""")

code(r"""
# @LIB caché en RAM: imágenes preprocesadas a escala CACHE_SCALE (lado mayor ~768 px) y keypoints escalados
CACHE_SCALE = 0.75
USE_CLAHE = True


def _prep_one(args):
    root, split, name, kps, bbox = args
    g = cv2.imread(os.path.join(root, split, name), cv2.IMREAD_GRAYSCALE)
    g = preprocess(g, kps, bbox, clahe=USE_CLAHE)
    return cv2.resize(g, None, fx=CACHE_SCALE, fy=CACHE_SCALE, interpolation=cv2.INTER_AREA)


def build_cache(meta, root, workers=None):
    # hilos (no procesos): funciona igual en Colab y en Jupyter/Windows; OpenCV libera el GIL
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)
    args = list(zip([root] * len(meta), meta.split, meta.Images, meta.kps, meta.bbox))
    with ThreadPoolExecutor(workers or os.cpu_count()) as ex:
        imgs = list(ex.map(_prep_one, args))
    kps = [np.asarray(k, np.float32).reshape(17, 3)[:, :2] * CACHE_SCALE for k in meta.kps]
    return imgs, kps
""")

code(r"""
META = load_meta(f"{DATA_DIR}/dataset")
if SMOKE_TEST:
    META = pd.concat([META[META.split == s].groupby("y", group_keys=False).apply(lambda d: d.head(6)) for s in ["train", "valid", "test"]])
META = META.reset_index(drop=True)
t0 = time.time()
IMGS, KPS = build_cache(META, f"{DATA_DIR}/dataset")
print(f"caché: {len(IMGS)} imágenes en {time.time() - t0:.0f}s, {sum(i.nbytes for i in IMGS) / 1e9:.2f} GB")
""")

md("## Dataset, aumentación y modelo")

code(r"""
# @LIB dataset + modelo
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torch.utils.data import Dataset, DataLoader

AGE_MU, AGE_SD = 130.0, 40.0
IMG_MEAN, IMG_STD = 0.449, 0.226


def view_matrix(k, h, w, view, H, W):
    # Matriz 3x3 que lleva la imagen (en caché) al lienzo HxW de la vista: mano completa, región carpo/radio o falanges
    if view == "full":
        s = min(H / h, W / w)
        cx, cy = w / 2, h / 2
    elif view == "wrist":
        c = 0.5 * (k[15] + k[16])
        side = 0.75 * np.linalg.norm(k[6] - k[16])
        s = min(H, W) / max(side, 10.0)
        cx, cy = c
    elif view == "fingers":
        # articulaciones DIP/PIP/MCP de los 4 dedos (kp 0-11), con margen arriba para las falanges distales
        L = max(np.linalg.norm(k[6] - k[16]), 10.0)
        x0, y0 = k[:12].min(0)
        x1, y1 = k[:12].max(0)
        x0, x1, y0, y1 = x0 - 0.08 * L, x1 + 0.08 * L, y0 - 0.15 * L, y1 + 0.06 * L
        s = min(H / (y1 - y0), W / (x1 - x0))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    else:
        raise ValueError(view)
    return np.array([[s, 0, W / 2 - s * cx], [0, s, H / 2 - s * cy], [0, 0, 1]], np.float64)


def aug_matrix(H, W, rot, scale, tx, ty):
    R = cv2.getRotationMatrix2D((W / 2, H / 2), rot, scale)
    R[:, 2] += (tx * W, ty * H)
    return np.vstack([R, [0, 0, 1]])


class BoneDS(Dataset):
    def __init__(self, idx, imgs, kps, meta, view="full", size=(384, 320), train=False, tta=(0, 1.0)):
        self.idx, self.imgs, self.kps = np.asarray(idx), imgs, kps
        self.sex = (meta.Sex.values == "M").astype(np.float32)
        self.y = meta.y.values.astype(np.int64)
        self.age = np.nan_to_num(meta.BoneAge.values.astype(np.float32))
        self.view, (self.H, self.W), self.train, self.tta = view, size, train, tta

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        i = self.idx[j]
        g, k = self.imgs[i], self.kps[i]
        M = view_matrix(k, g.shape[0], g.shape[1], self.view, self.H, self.W)
        if self.train:
            A = aug_matrix(self.H, self.W, np.random.uniform(-15, 15), np.random.uniform(0.9, 1.1),
                           np.random.uniform(-0.05, 0.05), np.random.uniform(-0.05, 0.05))
        else:
            A = aug_matrix(self.H, self.W, self.tta[0], self.tta[1], 0, 0)
        x = cv2.warpAffine(g, (A @ M)[:2], (self.W, self.H), flags=cv2.INTER_LINEAR, borderValue=0)
        x = x.astype(np.float32) / 255.0
        if self.train:
            x = np.clip((x - 0.5) * np.random.uniform(0.8, 1.2) + 0.5 + np.random.uniform(-0.1, 0.1), 0, 1)
            x = x ** np.random.uniform(0.8, 1.25)
        x = (x - IMG_MEAN) / IMG_STD
        return torch.from_numpy(x[None]), self.sex[i], self.y[i], (self.age[i] - AGE_MU) / AGE_SD


class BoneNet(nn.Module):
    # Backbone ImageNet (1 canal) -> [features, embedding del sexo] -> MLP -> cabeza de clase (5) y de edad (1)
    def __init__(self, backbone, pretrained=True, drop=0.3, drop_path=0.1):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, in_chans=1,
                                          drop_path_rate=drop_path)
        d = self.backbone.num_features
        self.sex_emb = nn.Sequential(nn.Linear(1, 32), nn.GELU())
        self.neck = nn.Sequential(nn.Dropout(drop), nn.Linear(d + 32, 256), nn.GELU(), nn.Dropout(drop / 2))
        self.cls = nn.Linear(257, 5)
        self.reg = nn.Linear(257, 1)

    def forward(self, x, sex):
        sex = sex.float()[:, None]
        h = self.neck(torch.cat([self.backbone(x), self.sex_emb(sex)], 1))
        h = torch.cat([h, sex], 1)
        return self.cls(h), self.reg(h).squeeze(1)


class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        self.decay, self.n = decay, 0
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                e.copy_(p)


@torch.no_grad()
def predict(model, idx, imgs, kps, meta, view, size, device, tta_list=((0, 1.0),), bs=64, workers=2):
    # Devuelve (proba Nx5, edad en meses N) promediando las vistas TTA
    model.eval()
    P, A = 0, 0
    for tta in tta_list:
        dl = DataLoader(BoneDS(idx, imgs, kps, meta, view, size, train=False, tta=tta), batch_size=bs,
                        num_workers=workers)
        ps, ag = [], []
        for x, s, _, _ in dl:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                lo, r = model(x.to(device).to(memory_format=torch.channels_last), s.to(device))
            ps.append(lo.float().softmax(1).cpu().numpy())
            ag.append(r.float().cpu().numpy() * AGE_SD + AGE_MU)
        P, A = P + np.concatenate(ps), A + np.concatenate(ag)
    return P / len(tta_list), A / len(tta_list)
""")

code(r"""
# @LIB entrenamiento
from sklearn.metrics import f1_score, mean_absolute_error

TTA = ((0, 1.0), (-6, 1.0), (6, 1.0), (0, 1.06), (0, 0.94))


def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def cv_split(meta, k, n=5, seed=2026):
    # Folds fijos (estratificados por etapa y sexo) sobre train+valid; idénticos en cualquier cuenta/máquina
    from sklearn.model_selection import StratifiedKFold
    lab = np.where(meta.split.values != "test")[0]
    strata = meta.y.values[lab] * 2 + (meta.Sex.values[lab] == "M")
    tr, va = list(StratifiedKFold(n, shuffle=True, random_state=seed).split(lab, strata))[k]
    return lab[tr], lab[va]


def train_run(cfg, imgs, kps, meta, out_dir, device, workers=2, log=print):
    # Entrena una configuración; guarda checkpoint, log y predicciones (valid y test, con TTA)
    name = cfg["name"]
    for sub in ["preds", "checkpoints", "logs"]:
        os.makedirs(f"{out_dir}/{sub}", exist_ok=True)
    if os.path.exists(f"{out_dir}/preds/{name}_test.npz"):
        log(f"[{name}] ya existe, se salta")
        return None
    seed_everything(cfg["seed"])
    size, view = tuple(cfg["size"]), cfg["view"]
    tr = np.where(meta.split.values == "train")[0]
    va = np.where(meta.split.values == "valid")[0]
    te = np.where(meta.split.values == "test")[0]
    if "cv_fold" in cfg:   # validación cruzada de 5 folds sobre train+valid: entrena en 4/5 y predice el 1/5 restante (OOF)
        tr, va = cv_split(meta, cfg["cv_fold"])
    ytr, yva = meta.y.values[tr], meta.y.values[va]
    cnt = np.bincount(ytr, minlength=5).astype(float)
    cw = torch.tensor((cnt.sum() / (5 * np.maximum(cnt, 1))) ** cfg["cw_pow"], dtype=torch.float32, device=device)
    cw = cw / cw.mean()

    g = torch.Generator().manual_seed(cfg["seed"])
    dl = DataLoader(BoneDS(tr, imgs, kps, meta, view, size, train=True), batch_size=cfg["bs"], shuffle=True,
                    num_workers=workers, drop_last=True, generator=g, persistent_workers=workers > 0,
                    worker_init_fn=lambda w: np.random.seed(cfg["seed"] * 100 + w + int(time.time()) % 1000))
    model = BoneNet(cfg["backbone"], pretrained=cfg.get("pretrained", True), drop=cfg["drop"],
                    drop_path=cfg["drop_path"]).to(device).to(memory_format=torch.channels_last)
    ema = EMA(model, cfg["ema"])
    bb = list(model.backbone.parameters())
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": cfg["lr"]}, {"params": head, "lr": cfg["lr"] * cfg["head_lr_mult"]}],
                            weight_decay=cfg["wd"])
    steps = cfg["epochs"] * len(dl)
    warm = max(1, int(cfg["warmup_epochs"] * len(dl)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, best_ep, hist, wait, start = -1, -1, [], 0, 0
    ck_last, ck_best = f"{out_dir}/checkpoints/{name}_last.pt", f"{out_dir}/checkpoints/{name}_best_tmp.pt"
    if os.path.exists(ck_last):  # reanudar tras una desconexión
        ck = torch.load(ck_last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); ema.m.load_state_dict(ck["ema"]); ema.n = ck["ema_n"]
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best, best_ep, hist, wait = ck["epoch"], ck["best"], ck["best_ep"], ck["hist"], ck["wait"]
        log(f"[{name}] reanudando desde el epoch {start}")
    for ep in range(start, cfg["epochs"]):
        if wait >= cfg["patience"]:
            break
        model.train()
        t0, tl, nb = time.time(), 0.0, 0
        for x, s, y, a in dl:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            s, y, a = s.to(device), y.to(device), a.to(device).float()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                lo, r = model(x, s)
                loss = F.cross_entropy(lo.float(), y, weight=cw, label_smoothing=cfg["ls"]) \
                    + cfg["lam"] * F.smooth_l1_loss(r.float(), a, beta=cfg["beta"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            tl, nb = tl + loss.item(), nb + 1
        pv, av = predict(ema.m, va, imgs, kps, meta, view, size, device, workers=workers)
        f1c = f1_score(yva, pv.argmax(1), average="macro", labels=range(5))
        f1a = f1_score(yva, age_to_stage(av, meta.Sex.values[va]), average="macro", labels=range(5))
        mae = mean_absolute_error(meta.BoneAge.values[va], av)
        score = max(f1c, f1a)
        f1c, f1a, mae, score = float(f1c), float(f1a), float(mae), float(score)
        hist.append(dict(epoch=ep + 1, loss=tl / max(nb, 1), f1_cls=f1c, f1_age=f1a, mae=mae, score=score,
                         secs=time.time() - t0))
        flag = ""
        if score > best:
            best, best_ep, wait, flag = score, ep + 1, 0, " *"
            torch.save(ema.m.state_dict(), ck_best)
        else:
            wait += 1
        if (ep + 1) % cfg.get("ckpt_every", 1) == 0:   # estado completo para reanudar
            torch.save(dict(model=model.state_dict(), ema=ema.m.state_dict(), ema_n=ema.n, opt=opt.state_dict(),
                            sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep + 1, best=best,
                            best_ep=best_ep, hist=hist, wait=wait), ck_last + ".tmp")
            os.replace(ck_last + ".tmp", ck_last)
        if cfg.get("_stop_after") == ep + 1:   # solo para probar la reanudación
            raise RuntimeError("parada simulada")
        log(f"[{name}] ep {ep + 1:2d} loss {tl / max(nb, 1):.3f} | valid F1 cls {f1c:.4f} edad {f1a:.4f} MAE {mae:5.1f} m"
            f" | {time.time() - t0:.0f}s{flag}")
        pd.DataFrame(hist).to_csv(f"{out_dir}/logs/{name}.csv", index=False)

    # Modelo final: EMA del mejor epoch por F1 (final="best", perfiles A/B) o EMA de la última época (final="last",
    # perfil C; en ese caso también se guardan las predicciones del mejor por F1 con el sufijo _bestf1).
    variants = [(name, "best")] if cfg.get("final", "best") == "best" else [(name, "last"), (f"{name}_bestf1", "best")]
    if "cv_fold" in cfg:
        variants = variants[:1]
    last_state = copy.deepcopy(ema.m.state_dict())
    final = dict(cfg=cfg, best_epoch=best_ep, best_score_noTTA=best, epochs_run=len(hist))
    for vname, which in variants:
        ema.m.load_state_dict(last_state if which == "last" else torch.load(ck_best, map_location=device))
        torch.save(ema.m.state_dict(), f"{out_dir}/checkpoints/{vname}.pt")
        res = {}
        for split, idx in [("valid", va), ("test", te)]:
            p, a = predict(ema.m, idx, imgs, kps, meta, view, size, device, tta_list=TTA, workers=workers)
            if "cv_fold" in cfg and split == "valid":   # predicciones fuera de fold, con los índices globales de META
                np.savez(f"{out_dir}/preds/{vname}_oof.npz", proba=p, age=a, idx=idx, images=meta.Images.values[idx].astype(str))
            else:
                np.savez(f"{out_dir}/preds/{vname}_{split}.npz", proba=p, age=a)
            res[split] = (p, a)
        p, a = res["valid"]
        suf = "" if vname == name else "_bestf1"
        final.update({f"f1_cls_tta{suf}": f1_score(yva, p.argmax(1), average="macro", labels=range(5)),
                      f"f1_age_tta{suf}": f1_score(yva, age_to_stage(a, meta.Sex.values[va]), average="macro", labels=range(5)),
                      f"mae_tta{suf}": mean_absolute_error(meta.BoneAge.values[va], a)})
    with open(f"{out_dir}/logs/{name}.json", "w") as f:
        json.dump(final, f, indent=1)
    for f in [ck_last, ck_best]:
        if os.path.exists(f):
            os.remove(f)
    log(f"[{name}] FIN ({'última época' if cfg.get('final', 'best') == 'last' else f'mejor epoch {best_ep}'}) | con TTA: "
        f"F1 cls {final['f1_cls_tta']:.4f}, F1 edad {final['f1_age_tta']:.4f}, MAE {final['mae_tta']:.1f}")
    if "f1_cls_tta_bestf1" in final:
        log(f"[{name}] (mejor por F1, epoch {best_ep}) | con TTA: F1 cls {final['f1_cls_tta_bestf1']:.4f}, "
            f"F1 edad {final['f1_age_tta_bestf1']:.4f}, MAE {final['mae_tta_bestf1']:.1f}")
    return final
""")

md(r"""
## Configuraciones a entrenar
Van en orden de prioridad; cada una tarda aproximadamente lo que se indica en una T4. Si te quedas sin GPU, lo que haya terminado ya sirve.
""")

code(r"""
BASE = dict(view="full", size=(384, 320), epochs=30, bs=32, lr=3e-4, head_lr_mult=10, wd=1e-2, warmup_epochs=1,
            drop=0.3, drop_path=0.1, ema=0.998, cw_pow=0.5, ls=0.05, lam=2.0, beta=0.1, patience=8, seed=0)
EFFB0, CNXT = "efficientnet_b0.ra_in1k", "convnext_tiny.fb_in22k_ft_in1k"
PERFILES = {
    # Cuenta 1: ~55-70 min en total en una T4
    "A": [dict(BASE, name="effb0_full_s0", backbone=EFFB0),                                     # ~15-20 min
          dict(BASE, name="effb0_wrist_s0", backbone=EFFB0, view="wrist", size=(320, 320)),     # ~12-15 min
          dict(BASE, name="effb0_full_s1", backbone=EFFB0, seed=1)],                            # ~15-20 min
    # Cuenta 2: ~65-85 min en total en una T4
    "B": [dict(BASE, name="cnxt_full_s0", backbone=CNXT, lr=1e-4, wd=5e-2, ckpt_every=2),        # ~30-40 min
          dict(BASE, name="effb0_full512_s0", backbone=EFFB0, size=(512, 416), bs=24)],          # ~25-30 min
    # Cuenta 1, segunda tanda: programa fijo de 14 épocas (cosine completo, sin early stopping); modelo final = EMA de la
    # última época (también se guardan las predicciones del mejor epoch por F1, sufijo _bestf1). ~40-55 min en total.
    "C": [dict(BASE, name="effb0_wrist_s1_e14", backbone=EFFB0, view="wrist", size=(320, 320), seed=1,
               epochs=14, patience=99, final="last"),                                                  # ~9-11 min
          dict(BASE, name="effb0_wrist384_s0_e14", backbone=EFFB0, view="wrist", size=(384, 384),
               epochs=14, patience=99, final="last"),                                                  # ~11-13 min
          dict(BASE, name="effb0_fingers_s0_e14", backbone=EFFB0, view="fingers", size=(384, 384),
               epochs=14, patience=99, final="last"),                                                  # ~11-13 min
          dict(BASE, name="effb0_full_s2_e14", backbone=EFFB0, seed=2, epochs=14, patience=99, final="last")],  # ~10-12 min
    # Validación cruzada de 5 folds sobre train+valid (programa fijo de 14 épocas, EMA de la última época).
    # Cada fold guarda sus predicciones fuera de fold (<run>_oof.npz) y las de test.
    # D: EfficientNet-B0 muñeca 320 (~8-9 min por fold, ~50 min en total); E: ConvNeXt-Tiny mano completa (~16 min por fold, ~85 min).
    "D": [dict(BASE, name=f"cv_wrist_f{k}", backbone=EFFB0, view="wrist", size=(320, 320), seed=10 + k,
               epochs=14, patience=99, final="last", cv_fold=k) for k in range(5)],
    "E": [dict(BASE, name=f"cv_cnxt_f{k}", backbone=CNXT, view="full", size=(384, 320), seed=20 + k, lr=1e-4, wd=5e-2,
               epochs=16, patience=99, final="last", cv_fold=k, ckpt_every=2) for k in range(5)],
}
RUNS = PERFILES[PERFIL]
if SMOKE_TEST:
    RUNS = [dict(r, name="smoke_" + r["name"], epochs=1, patience=1) for r in RUNS[:1]]
""")

code(r"""
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type != "cuda" and not SMOKE_TEST:
    raise RuntimeError("No hay GPU: Entorno de ejecución -> Cambiar tipo de entorno de ejecución -> GPU T4, y vuelve a ejecutar todo")
print("GPU:", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "-", "| perfil", PERFIL, "| salidas en", OUT_DIR)
print("Configuraciones:", [r["name"] for r in RUNS])
torch.backends.cudnn.benchmark = True
for cfg in RUNS:
    train_run(cfg, IMGS, KPS, META, OUT_DIR, DEVICE, workers=2)
""")

md("## Resumen de lo entrenado")

code(r"""
from sklearn.metrics import f1_score
va = META.split.values == "valid"
yva, sva = META.y.values[va], META.Sex.values[va]
rows = []
for f in sorted(os.listdir(f"{OUT_DIR}/logs")):
    if f.endswith(".json"):
        j = json.load(open(f"{OUT_DIR}/logs/{f}"))
        rows.append(dict(run=j["cfg"]["name"], backbone=j["cfg"]["backbone"], view=j["cfg"]["view"],
                         modelo_final=j["cfg"].get("final", "best"), best_epoch=j["best_epoch"],
                         f1_cls_tta=j["f1_cls_tta"], f1_age_tta=j["f1_age_tta"], mae_tta=j["mae_tta"],
                         f1_cls_tta_bestf1=j.get("f1_cls_tta_bestf1"), f1_age_tta_bestf1=j.get("f1_age_tta_bestf1")))
print(pd.DataFrame(rows).sort_values("f1_cls_tta", ascending=False).to_string(index=False))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                  "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, "train_colab.ipynb")
print("train_colab.ipynb escrito con", len(cells), "celdas")
