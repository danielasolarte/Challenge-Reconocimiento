#!/bin/bash
# Cadena 5: notebook final v2 (con CNN de Colab) + zip
echo "== notebook v2 $(date +%T)"
PYTHONIOENCODING=utf-8 python experimentos/build_final_nb.py && PYTHONIOENCODING=utf-8 python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 MetodoFinalGrupo5.ipynb 2>&1 | grep -v "zmq\|get_loop\|Proactor" | tail -15
python - <<'PY'
import zipfile
with zipfile.ZipFile("EntregaGrupo5.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write("MetodoFinalGrupo5.ipynb"); z.write("TestPredictions.csv")
print("zip actualizado")
PY
echo "fin cadena5 $(date +%T)"
