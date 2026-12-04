"""Regenera la tabla de experimentos del README a partir de experimentos/resultados.csv.
python experimentos/actualizar_readme.py
"""
import pandas as pd

INI, FIN = "<!-- TABLA_EXPERIMENTOS_INICIO -->", "<!-- TABLA_EXPERIMENTOS_FIN -->"
df = pd.read_csv("experimentos/resultados.csv")
cols = ["f1_Infancia", "f1_Prepubertad", "f1_Pubertad temprana", "f1_Pubertad tardia", "f1_Pospubertad"]
lines = ["| # | Experimento | Modelo / descriptor | Hiperparámetros | F1 macro (valid) | F1 por clase (Inf / Pre / PTe / PTa / Pos) | Tiempo (s) | Notas |",
         "|---|---|---|---|---|---|---|---|"]
best = df.f1_macro_valid.max()
for i, r in df.iterrows():
    f1 = f"**{r.f1_macro_valid:.4f}**" if r.f1_macro_valid == best else f"{r.f1_macro_valid:.4f}"
    pc = " / ".join(f"{r[c]:.3f}" for c in cols)
    hp = str(r.hiperparametros).replace("|", "/")
    notas = "" if pd.isna(r.notas) else str(r.notas).replace("|", "/")
    lines.append(f"| {i + 1} | {r.experimento} | {str(r.modelo_descriptor).replace('|', '/')} | {hp} | {f1} | {pc} | {r.tiempo_s:.0f} | {notas} |")
table = "\n".join(lines)

with open("README.md", encoding="utf-8") as f:
    s = f.read()
block = f"{INI}\n{table}\n{FIN}"
if INI in s:
    s = s[:s.index(INI)] + block + s[s.index(FIN) + len(FIN):]
else:
    s = s.rstrip() + "\n\n### Registro de experimentos (generado desde `experimentos/resultados.csv`)\n\n" + block + "\n"
with open("README.md", "w", encoding="utf-8") as f:
    f.write(s)
print(f"README actualizado: {len(df)} filas, mejor F1 macro valid = {best:.4f}")
