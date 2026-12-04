"""Combinaciones de descriptores (clásicos + CNN) con SVM (clase) y SVR (edad -> umbrales).
python experimentos/fase1_combos.py <tag_cnn>
"""
import sys

import pandas as pd

sys.path.insert(0, "experimentos")
from fase1_eval import evaluate  # noqa: E402

tag = sys.argv[1]
HOGK, LBPK, HOGG = "cl:hogK_72_48_12_c", "cl:lbpK_16_2_g2", "cl:hogG_224_32_3_c"
sets = [
    [HOGK, LBPK],
    [HOGK, LBPK, HOGG],
    [f"cnn:{tag}:kp", HOGK],
    [f"cnn:{tag}:full", f"cnn:{tag}:kp", HOGK, LBPK],
]
rows = []
for d in sets:
    o = evaluate(d, clf=("svm", {"C": 1.0, "pca": 256}), reg=("svr", {"C": 3.0, "pca": 256}),
                 exp=f"combo:{'+'.join(x.split(':', 1)[1] for x in d)}")
    rows.append({k: v for k, v in o.items() if not k.endswith("model")})
    print(f"{o['descs']:80s} F1 cls={o['f1_cls']:.4f}  F1 edad(SVR)={o['f1_age']:.4f}  MAE={o['mae']:.1f}", flush=True)
pd.DataFrame(rows).to_csv("experimentos/tabla_combos.csv", index=False)
