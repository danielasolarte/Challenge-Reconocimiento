#!/bin/bash
# Cadena 4: modelo final fase 1 -> tabla de la grilla del baseline -> notebook final -> embeddings ConvNeXt
T=efficientnet_b0_448x336_c112
read CLF REG < <(PYTHONIOENCODING=utf-8 python -c "
import pandas as pd, json
g=pd.read_csv('experimentos/grilla_cnnB0.csv')
s=g[g.modelo.str.startswith('SVM')].sort_values('f1',ascending=False).iloc[0]
r=g[g.modelo.str.startswith('SVR')].sort_values('f1',ascending=False).iloc[0]
print(json.dumps({'svm':{'pca':int(s.pca),'C':float(s.C),'gamma_mult':float(s.gamma_mult)}}).replace(' ',''), json.dumps({'svr':{'pca':int(r.pca),'C':float(r.C),'eps':float(r.eps)}}).replace(' ',''))
")
echo "== fase1_final $CLF $REG $(date +%T)"
PYTHONIOENCODING=utf-8 python -u experimentos/fase1_final.py "cnn:$T:full,cnn:$T:kp" cnnB0 "$CLF" "$REG" 2>&1 | grep --line-buffered -v "Warning\|warn"
echo "== tablas_nb $(date +%T)"
PYTHONIOENCODING=utf-8 python experimentos/tablas_nb.py
if [ ! -f features_cache/tabla_grilla_baseline.csv ]; then
  echo "== grilla baseline $(date +%T)"
  SOLO_TABLA=1 PYTHONIOENCODING=utf-8 TQDM_DISABLE=1 python -u experimentos/baseline.py 2>&1 | grep --line-buffered -v "Warning\|warn\|it/s"
fi
echo "== notebook $(date +%T)"
PYTHONIOENCODING=utf-8 python experimentos/build_final_nb.py && PYTHONIOENCODING=utf-8 python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 MetodoFinalGrupo5.ipynb 2>&1 | tail -15
echo "== notebook fin $(date +%T)"
echo "== cnn convnext $(date +%T)"
PYTHONIOENCODING=utf-8 python -u experimentos/cnn_feats.py convnext_tiny.fb_in22k_ft_in1k 448 336 112 2>&1 | grep --line-buffered -v "Warning\|warn"
echo "fin cadena4 $(date +%T)"
