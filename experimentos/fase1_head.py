"""Cabeza entrenable (edad + clase, con sexo) sobre embeddings CNN congelados: mano completa + 17 recortes por keypoint.
python experimentos/fase1_head.py <tag_cnn> [seed]
Produce OOF en train (5 folds) + predicciones en valid/test (modelo entrenado en todo train) -> experimentos/preds/head_<tag>_s<seed>_*.npz
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "experimentos")
from fase1_lib import targets, sex_col, oof_folds, PRED, AGE_MU, AGE_SD  # noqa: E402
from registro import log_result, age_to_stage  # noqa: E402
import decision as D  # noqa: E402
import os  # noqa: E402

torch.set_num_threads(8)
tag = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
CN = os.path.join("features_cache", "cnn")


def load(split):
    full = np.load(os.path.join(CN, f"{split}_{tag}_full.npy")).astype(np.float32)
    kp = np.load(os.path.join(CN, f"{split}_{tag}_kp.npy")).astype(np.float32)
    return full, kp


class Head(nn.Module):
    def __init__(self, d, proj=64, hid=256, drop=0.3):
        super().__init__()
        self.kp_norm = nn.LayerNorm(d)
        self.kp_proj = nn.Linear(d, proj)
        self.kp_pos = nn.Parameter(torch.zeros(17, proj))
        self.full = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128))
        self.sex = nn.Linear(1, 16)
        self.mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(17 * proj + 128 + 16, hid), nn.GELU(), nn.Dropout(drop))
        self.cls = nn.Linear(hid + 1, 5)
        self.reg = nn.Linear(hid + 1, 1)

    def forward(self, full, kp, s):
        k = F.gelu(self.kp_proj(self.kp_norm(kp)) + self.kp_pos)          # N,17,proj
        h = torch.cat([k.flatten(1), F.gelu(self.full(full)), F.gelu(self.sex(s[:, None]))], 1)
        h = torch.cat([self.mlp(h), s[:, None]], 1)
        return self.cls(h), self.reg(h).squeeze(1)


def train(full, kp, s, y, a, epochs=60, bs=128, lr=2e-3, wd=5e-2, lam=2.0, cw_pow=0.5, noise=0.1, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = Head(full.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    n = len(y)
    steps = epochs * int(np.ceil(n / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    cnt = np.bincount(y, minlength=5).astype(float)
    cw = torch.tensor((n / (5 * cnt)) ** cw_pow, dtype=torch.float32)
    cw = cw / cw.mean()
    T = [torch.from_numpy(x) for x in (full, kp, s.astype(np.float32), y.astype(np.int64), ((a - AGE_MU) / AGE_SD).astype(np.float32))]
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            f_, k_, s_, y_, a_ = (t[b] for t in T)
            if noise:
                f_ = f_ + noise * torch.randn_like(f_) * f_.std()
                k_ = k_ + noise * torch.randn_like(k_) * k_.std()
            lo, r = m(f_, k_, s_)
            loss = F.cross_entropy(lo, y_, weight=cw, label_smoothing=0.05) + lam * F.smooth_l1_loss(r, a_, beta=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return m


@torch.no_grad()
def predict(m, full, kp, s):
    m.eval()
    lo, r = m(torch.from_numpy(full), torch.from_numpy(kp), torch.from_numpy(s.astype(np.float32)))
    return lo.softmax(1).numpy(), r.numpy() * AGE_SD + AGE_MU


if __name__ == "__main__":
    t0 = time.time()
    (ftr, ktr), (fva, kva), (fte, kte) = load("train"), load("valid"), load("test")
    ytr, atr, sxtr = targets("train")
    yva, ava, sxva = targets("valid")
    s_tr, s_va, s_te = sex_col("train"), sex_col("valid"), sex_col("test")
    P_oof, a_oof = np.zeros((len(ytr), 5)), np.zeros(len(ytr))
    for k, (tr, te) in enumerate(oof_folds(ytr, seed=seed)):
        m = train(ftr[tr], ktr[tr], s_tr[tr], ytr[tr], atr[tr], seed=seed)
        P_oof[te], a_oof[te] = predict(m, ftr[te], ktr[te], s_tr[te])
        print(f"fold {k}: F1 cls {D.f1m(ytr[te], P_oof[te].argmax(1)):.4f} | F1 edad {D.f1m(ytr[te], age_to_stage(a_oof[te], sxtr[te])):.4f}"
              f" | {time.time() - t0:.0f}s", flush=True)
    m = train(ftr, ktr, s_tr, ytr, atr, seed=seed)
    P_va, a_va = predict(m, fva, kva, s_va)
    P_te, a_te = predict(m, fte, kte, s_te)
    name = f"head_{tag}_s{seed}"
    np.savez(f"{PRED}/{name}_train_oof.npz", proba=P_oof, age=a_oof)
    np.savez(f"{PRED}/{name}_valid.npz", proba=P_va, age=a_va)
    np.savez(f"{PRED}/{name}_test.npz", proba=P_te, age=a_te)
    os.makedirs(os.path.join("experimentos", "modelos"), exist_ok=True)
    torch.save(m.state_dict(), os.path.join("experimentos", "modelos", f"{name}.pt"))
    print(f"MAE OOF {np.abs(a_oof - atr).mean():.1f} | MAE valid {np.abs(a_va - ava).mean():.1f}")
    rules_oof = D.cv_within(P_oof, a_oof, sxtr, ytr)
    rules_va = D.all_rules(P_oof, a_oof, sxtr, ytr, P_va, a_va, sxva)
    for rn, p in rules_va.items():
        print(f"  regla {rn:22s}: F1 OOF(train, CV) {rules_oof.get(rn, float('nan')):.4f} | F1 valid {D.f1m(yva, p):.4f}")
        log_result(f"head:{tag}:s{seed}:{rn}", f"MLP 2 cabezas sobre embeddings {tag} (full + 17 kp) + sexo -> {rn}",
                   {"epochs": 60, "lr": 2e-3, "wd": 5e-2, "proj": 64, "hid": 256, "lam": 2.0}, yva, p, time.time() - t0,
                   notas=f"MAE valid {np.abs(a_va - ava).mean():.1f}; regla ajustada en OOF de train")
