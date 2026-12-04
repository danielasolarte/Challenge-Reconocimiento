"""Mide el throughput de inferencia y de entrenamiento en CPU para estimar tiempos por época.
Ejecutar desde la raíz:  python experimentos/bench_cpu.py
"""
import time
import torch
import timm

torch.set_num_threads(8)
torch.manual_seed(0)
N_TRAIN = 4342
N_ALL = 4342 + 931 + 931

configs = [
    ("efficientnet_b0", (512, 384)),
    ("efficientnet_b0", (384, 288)),
    ("efficientnet_b2", (448, 336)),
    ("resnet50", (384, 288)),
    ("convnext_tiny", (384, 288)),
    ("resnet18", (512, 384)),
]
bs = 8
print(f"torch {torch.__version__}, hilos={torch.get_num_threads()}")
for name, (h, w) in configs:
    m = timm.create_model(name, pretrained=False, num_classes=6).to(memory_format=torch.channels_last)
    x = torch.randn(bs, 3, h, w).to(memory_format=torch.channels_last)
    # inferencia
    m.eval()
    with torch.inference_mode():
        m(x)
        t = time.time()
        for _ in range(3):
            m(x)
        inf = 3 * bs / (time.time() - t)
    # entrenamiento
    m.train()
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    for i in range(4):
        if i == 1:
            t = time.time()
        loss = m(x).float().pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    tr = 3 * bs / (time.time() - t)
    print(f"{name:16s} {h}x{w}: inferencia {inf:6.1f} img/s (todas las imágenes: {N_ALL / inf / 60:5.1f} min) | "
          f"entrenamiento {tr:5.1f} img/s -> época train {N_TRAIN / tr / 60:5.1f} min", flush=True)
