"""Comparación de descriptores clásicos con un clasificador fijo (SVM RBF, PCA 256) y un regresor fijo (Ridge -> umbrales).
python experimentos/fase1_descriptores.py [cnn]
Guarda experimentos/tabla_descriptores[_cnn].csv
"""
import sys

import pandas as pd

sys.path.insert(0, "experimentos")
from fase1_eval import evaluate  # noqa: E402

CLASICOS = [
    # efecto del preprocesamiento sobre los descriptores del baseline
    ["cl:hogG_224_32_3_p"], ["cl:hogG_224_32_3_c"],
    ["cl:hogK_48_32_8_p"], ["cl:hogK_48_32_8_c"],
    # variantes de HOG global
    ["cl:hogG_256x192_16_2_c"], ["cl:hogG_256x192_32_2_c"], ["cl:hogG_256x192_16_2_o12_c"],
    # variantes de HOG local por keypoint
    ["cl:hogK_72_48_12_c"], ["cl:hogK_96_48_12_c"],
    # textura
    ["cl:lbpK_8_1_g2"], ["cl:lbpK_16_2_g2"], ["cl:lbpG_8_1_g4"], ["cl:lbpG_16_2_g4"],
    # geometría de keypoints
    ["cl:geomK"],
    # combinaciones
    ["cl:hogG_224_32_3_c", "cl:hogK_48_32_8_c"],
]

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "clasicos"
    if mode == "clasicos":
        sets = CLASICOS
    else:
        tags = sys.argv[2].split(",")
        sets = []
        for t in tags:
            sets += [[f"cnn:{t}:full"], [f"cnn:{t}:kpgroups"], [f"cnn:{t}:kp"], [f"cnn:{t}:full", f"cnn:{t}:kpgroups"],
                     [f"cnn:{t}:full", f"cnn:{t}:kp"]]
    rows = []
    for d in sets:
        o = evaluate(d, clf=("svm", {"C": 1.0, "pca": 256}), reg=("ridge", {"alpha": 10.0, "pca": 256}),
                     exp=f"desc:{'+'.join(x.split(':', 1)[1] for x in d)}")
        rows.append({k: v for k, v in o.items() if not k.endswith("model")})
        print(f"{o['descs']:60s} dim={o['dim']:6d}  F1 cls(SVM)={o['f1_cls']:.4f}  F1 edad(Ridge)={o['f1_age']:.4f}  "
              f"MAE={o['mae']:.1f}  t={o['t_cls'] + o['t_reg']:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"experimentos/tabla_descriptores{'' if mode == 'clasicos' else '_cnn'}.csv", index=False)
