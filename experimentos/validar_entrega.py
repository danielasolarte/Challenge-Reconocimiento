"""Valida el entregable: EntregaGrupo5.zip con MetodoFinalGrupo5.ipynb (ejecutado, sin errores) y TestPredictions.csv.
python experimentos/validar_entrega.py
"""
import io
import json
import os
import sys
import zipfile

import pandas as pd

CATS = ["Infancia", "Prepubertad", "Pubertad temprana", "Pubertad tardia", "Pospubertad"]
ok = True


def check(cond, msg):
    global ok
    print(("OK   " if cond else "FALLA") + " " + msg)
    ok &= bool(cond)


z = zipfile.ZipFile("EntregaGrupo5.zip")
names = z.namelist()
check(sorted(names) == ["MetodoFinalGrupo5.ipynb", "TestPredictions.csv"], f"contenido del zip: {names}")

df = pd.read_csv(io.BytesIO(z.read("TestPredictions.csv")))
empty = pd.read_csv("TestPredictionsEmpty.csv")
test = pd.read_csv("dataset/test/test.csv")
check(list(df.columns) == ["Images", "Labels"], f"columnas {list(df.columns)}")
check(len(df) == 931, f"filas: {len(df)}")
check(df.Images.is_unique and set(df.Images) == set(test.Images), "imágenes únicas y exactamente las de test.csv")
check((df.Images.values == empty.Images.values).all(), "mismo orden que TestPredictionsEmpty.csv")
check(df.Labels.notna().all(), "sin NaN")
check(set(df.Labels) <= set(CATS), f"etiquetas válidas (strings exactos): {sorted(set(df.Labels))}")

nb = json.loads(z.read("MetodoFinalGrupo5.ipynb"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
check(all(c.get("execution_count") for c in code), f"{len(code)} celdas de código ejecutadas")
check(not any(o.get("output_type") == "error" for c in code for o in c.get("outputs", [])), "sin errores en las salidas")
src = "\n".join("".join(c["source"]) for c in code)
check("ENTRENAR = False" in src, "bandera ENTRENAR = False")
check("from experimentos" not in src and "import experimentos" not in src, "no importa scripts propios de experimentos/")
vacias = [i for i, c in enumerate(nb["cells"]) if not "".join(c["source"]).strip()]
check(not vacias, f"sin celdas vacías {vacias if vacias else ''}")


def texto_celda(c):
    t = "".join(c["source"])
    for o in c.get("outputs", []):
        t += "".join(o.get("text", "")) + json.dumps(o.get("data", {}), ensure_ascii=False)
    return t


pend = [i for i, c in enumerate(nb["cells"]) if "pendiente" in texto_celda(c).lower()]
check(not pend, f"sin textos 'pendiente' (fuente y salidas) {pend if pend else ''}")
check(not any("Nombre 1" in "".join(c["source"]) for c in nb["cells"]), "integrantes completados en 'Realizado por'")
salidas = "\n".join(texto_celda(c) for c in code)
check(all(k in salidas for k in ["accuracy", "macro avg", "weighted avg", "precision", "recall", "f1-score"]),
      "classification report completo en las salidas (precisión, recall, F1, exactitud, macro)")
check("Baseline (HOG + SVM)" in salidas and "image/png" in salidas, "reporte lado a lado con el baseline y figuras (matrices de confusión)")
check("criterio" in salidas and "5.c Protocolo" in "".join("".join(c["source"]) for c in nb["cells"]), "secciones 5.b (criterio D/E) y 5.c (protocolo)")

valid = pd.read_csv("dataset/valid/valid.csv")
dist = pd.DataFrame({"valid (real)": valid.Labels.value_counts(normalize=True),
                     "test (predicho)": df.Labels.value_counts(normalize=True),
                     "test (n)": df.Labels.value_counts()}).reindex(CATS)
print("\nDistribución de clases:\n" + dist.to_string(float_format=lambda x: f"{x:.3f}"))
if os.path.exists("experimentos/TestPredictions_v3.csv"):
    v3 = pd.read_csv("experimentos/TestPredictions_v3.csv")
    print(f"\nFilas con etiqueta distinta frente a la entrega anterior (v3): {int((v3.Labels.values != df.Labels.values).sum())}")
print(f"Tamaño de EntregaGrupo5.zip: {os.path.getsize('EntregaGrupo5.zip') / 1e6:.2f} MB")
print("\nENTREGABLE VÁLIDO" if ok else "\nHAY PROBLEMAS")
sys.exit(0 if ok else 1)
