# Challenge Reconocimiento: Etapa de Maduración Ósea

Challenge de Fundamentos de Reconocimiento Visual (IBIO-3670, 2026-20). El objetivo es clasificar radiografías de mano en cinco etapas de maduración ósea (Infancia, Prepubertad, Pubertad temprana, Pubertad tardia, Pospubertad) y superar el F1-score macro de prueba del baseline SVM: **0.771**.

**Fecha de entrega:** 4 de diciembre, 23:59 (Bloque Neón).

## Estructura

```
MetodoFinalGrupoX.ipynb   # Plantilla oficial con el baseline (HOG global + HOG local por keypoint + SVM)
TestPredictionsEmpty.csv  # Plantilla de predicciones (columnas Images, Labels)
requirements.txt
utils/                    # dataset.py, shape.py, keypoints.py (proporcionados por el curso)
dataset/
  train/  train.csv, train_rois.json  (+ imágenes .png, no versionadas)
  valid/  valid.csv, valid_rois.json  (+ imágenes .png, no versionadas)
  test/   test.csv,  test_rois.json   (+ imágenes .png, no versionadas)
ejemplos/tutorial_pytorch.ipynb       # Tutorial de fine-tuning con ResNet18
```

Los CSV traen `Images, Sex, BoneAge, Labels` (test no trae etiquetas). Los `*_rois.json` están en formato COCO, con bounding box y 17 keypoints anatómicos por imagen.

## Configuración

1. Clonar el repositorio.
2. Descargar `challenge_202620.zip` desde Bloque Neón (Contenido > Challenge > Challenge > enlace **Challenge.zip**).
3. Copiar las imágenes `.png` de `challengue_202620/dataset/{train,valid,test}/` a las carpetas `dataset/{train,valid,test}/` de este repositorio. Las imágenes están en `.gitignore` y no se suben.
4. Instalar dependencias: `pip install -r requirements.txt` (y `torch torchvision` si se usa el enfoque de deep learning).
5. Ejecutar los notebooks desde la raíz del repositorio para que las rutas relativas `dataset/...` funcionen.

## Entregable

Un `.zip` con:
1. `TestPredictions.csv`: etapa predicha para cada imagen de test.
2. `MetodoFinalGrupoX.ipynb`: con X = número del grupo, conteniendo el método final.

## Forma de trabajo sugerida

- Cada experimento en su propio notebook dentro de `experimentos/` (por ejemplo `experimentos/cnn_resnet_daniela.ipynb`) o en una rama propia, para evitar conflictos en el notebook final.
- Reportar el F1 macro de **validación** de cada experimento en la tabla de abajo.
- Solo el método ganador se integra en `MetodoFinalGrupoX.ipynb`.

| Experimento | Autor | Descriptor / Modelo | F1 macro (valid) |
|---|---|---|---|
| Baseline | Curso | HOG global + HOG keypoints + sexo, SVM RBF | 0.771 |
| Método final (ensemble CNN) | Grupo 5 | Ver "Estado actual" y `experimentos/resultados.csv` | 0.856 |

<!-- RESUMEN_INICIO -->
## Estado actual (Grupo 5)

| Método | F1 macro valid |
|---|---|
| Baseline (HOG global + HOG kp + SVM) | 0.771 |
| Mejor descriptor clásico (HOG local por keypoint, SVM, grilla) | 0.772 |
| Fase 1: embeddings EfficientNet-B0 congelada (mano + 17 recortes por keypoint) + SVM/SVR, regla combinada ajustada en OOF | 0.807 |
| CNN ajustada individual (Colab T4; EfficientNet-B0 / ConvNeXt-T, 2 cabezas edad + etapa, sexo como entrada) | 0.82 – 0.85 |
| **Ensemble de 9 CNN ajustadas + fase 1 (media de probabilidades y edad), argmax** | **0.856** |
| Perfil D: EfficientNet-B0 muñeca, CV de 5 folds sobre train+valid (OOF en valid; OOF train+valid 0.833) — no adoptado: +0.002 < +0.005 | 0.858 |
| Ensemble actual + D (11 miembros), argmax — no adoptado | 0.853 |
| Perfil E: ConvNeXt-T mano completa, CV — incompleto (folds 0–1 de 5), no elegible | 0.833 (372 imágenes) |

- Criterio de adopción para D/E (fijado de antemano): reemplazar al método actual solo si mejora el F1 macro en ≥ 0.005 sobre las mismas imágenes de valid. Ninguno lo cumple, así que el método final sigue siendo el ensemble de 9 CNN + fase 1 con argmax (`experimentos/ensemble_cv.py`, `experimentos/tabla_ensemble_cv.csv`).
- `MetodoFinalGrupo5.ipynb`: notebook entregable (autocontenido; `ENTRENAR = False` carga cachés y predicciones).
- `train_colab.ipynb`: entrenamiento de las CNN en Colab (perfiles A–E).
- `experimentos/`: scripts de cada etapa, `resultados.csv` (registro completo), figuras de la EDA y predicciones (`preds/*.npz`).
- Hallazgos clave: la etapa es función determinista de (edad ósea, sexo); ~73 % de las radiografías están invertidas; el F1 de valid tiene ruido de ±0.03 (16 Infancias), por eso las reglas de decisión se eligen con validación cruzada.
<!-- RESUMEN_FIN -->

### Registro de experimentos (generado desde `experimentos/resultados.csv`)

<!-- TABLA_EXPERIMENTOS_INICIO -->
| # | Experimento | Modelo / descriptor | Hiperparámetros | F1 macro (valid) | F1 por clase (Inf / Pre / PTe / PTa / Pos) | Tiempo (s) | Notas |
|---|---|---|---|---|---|---|---|
| 1 | baseline_reproducido | HOG global(224,ppc32,cpb3) + HOG kp(64->32,ppc8) [+sexo]; SVM RBF balanced | {"C": 1.0, "sex_weight": 0, "standardize": false} | 0.7707 | 0.640 / 0.864 / 0.887 / 0.644 / 0.820 | 1915 | grilla de la plantilla, 16 configs |
| 2 | desc:hogG_224_32_3_p | cl:hogG_224_32_3_p / svm | {"C": 1.0, "pca": 256} | 0.6645 | 0.583 / 0.836 / 0.840 / 0.446 / 0.617 | 12 |  |
| 3 | desc:hogG_224_32_3_p-ridge->umbral | cl:hogG_224_32_3_p / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.5608 | 0.467 / 0.790 / 0.864 / 0.480 / 0.203 | 2 | MAE=13.9 meses |
| 4 | desc:hogG_224_32_3_c | cl:hogG_224_32_3_c / svm | {"C": 1.0, "pca": 256} | 0.6821 | 0.593 / 0.822 / 0.847 / 0.505 / 0.643 | 12 |  |
| 5 | desc:hogG_224_32_3_c-ridge->umbral | cl:hogG_224_32_3_c / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.5723 | 0.483 / 0.800 / 0.863 / 0.462 / 0.254 | 4 | MAE=13.6 meses |
| 6 | desc:hogK_48_32_8_p | cl:hogK_48_32_8_p / svm | {"C": 1.0, "pca": 256} | 0.7648 | 0.615 / 0.850 / 0.885 / 0.656 / 0.817 | 13 |  |
| 7 | desc:hogK_48_32_8_p-ridge->umbral | cl:hogK_48_32_8_p / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6181 | 0.345 / 0.828 / 0.903 / 0.537 / 0.477 | 8 | MAE=10.4 meses |
| 8 | desc:hogK_48_32_8_c | cl:hogK_48_32_8_c / svm | {"C": 1.0, "pca": 256} | 0.7580 | 0.615 / 0.851 / 0.885 / 0.638 / 0.800 | 12 |  |
| 9 | desc:hogK_48_32_8_c-ridge->umbral | cl:hogK_48_32_8_c / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6206 | 0.414 / 0.832 / 0.895 / 0.513 / 0.449 | 6 | MAE=10.6 meses |
| 10 | desc:hogG_256x192_16_2_c | cl:hogG_256x192_16_2_c / svm | {"C": 1.0, "pca": 256} | 0.6185 | 0.435 / 0.794 / 0.841 / 0.473 / 0.550 | 15 |  |
| 11 | desc:hogG_256x192_16_2_c-ridge->umbral | cl:hogG_256x192_16_2_c / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6144 | 0.581 / 0.809 / 0.882 / 0.557 / 0.242 | 6 | MAE=12.5 meses |
| 12 | desc:hogG_256x192_32_2_c | cl:hogG_256x192_32_2_c / svm | {"C": 1.0, "pca": 256} | 0.6735 | 0.560 / 0.816 / 0.847 / 0.514 / 0.631 | 11 |  |
| 13 | desc:hogG_256x192_32_2_c-ridge->umbral | cl:hogG_256x192_32_2_c / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.5298 | 0.414 / 0.774 / 0.855 / 0.437 / 0.169 | 2 | MAE=13.7 meses |
| 14 | desc:hogG_256x192_16_2_o12_c | cl:hogG_256x192_16_2_o12_c / svm | {"C": 1.0, "pca": 256} | 0.6144 | 0.435 / 0.786 / 0.838 / 0.464 / 0.549 | 18 |  |
| 15 | desc:hogG_256x192_16_2_o12_c-ridge->umbral | cl:hogG_256x192_16_2_o12_c / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6038 | 0.552 / 0.812 / 0.886 / 0.537 / 0.232 | 9 | MAE=12.3 meses |
| 16 | desc:hogK_72_48_12_c | cl:hogK_72_48_12_c / svm | {"C": 1.0, "pca": 256} | 0.7674 | 0.667 / 0.842 / 0.881 / 0.644 / 0.803 | 10 |  |
| 17 | desc:hogK_72_48_12_c-ridge->umbral | cl:hogK_72_48_12_c / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6140 | 0.320 / 0.807 / 0.892 / 0.518 / 0.533 | 4 | MAE=9.9 meses |
| 18 | desc:hogK_96_48_12_c | cl:hogK_96_48_12_c / svm | {"C": 1.0, "pca": 256} | 0.7491 | 0.560 / 0.859 / 0.887 / 0.636 / 0.803 | 13 |  |
| 19 | desc:hogK_96_48_12_c-ridge->umbral | cl:hogK_96_48_12_c / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6262 | 0.385 / 0.842 / 0.901 / 0.548 / 0.456 | 7 | MAE=10.3 meses |
| 20 | desc:lbpK_8_1_g2 | cl:lbpK_8_1_g2 / svm | {"C": 1.0, "pca": 256} | 0.6765 | 0.615 / 0.793 / 0.832 / 0.514 / 0.628 | 10 |  |
| 21 | desc:lbpK_8_1_g2-ridge->umbral | cl:lbpK_8_1_g2 / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.5631 | 0.357 / 0.737 / 0.848 / 0.518 / 0.356 | 2 | MAE=14.6 meses |
| 22 | desc:lbpK_16_2_g2 | cl:lbpK_16_2_g2 / svm | {"C": 1.0, "pca": 256} | 0.7073 | 0.560 / 0.776 / 0.837 / 0.610 / 0.754 | 9 |  |
| 23 | desc:lbpK_16_2_g2-ridge->umbral | cl:lbpK_16_2_g2 / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.5348 | 0.250 / 0.778 / 0.850 / 0.480 / 0.316 | 2 | MAE=14.0 meses |
| 24 | desc:lbpG_8_1_g4 | cl:lbpG_8_1_g4 / svm | {"C": 1.0, "pca": 256} | 0.5197 | 0.483 / 0.639 / 0.732 / 0.327 / 0.417 | 9 |  |
| 25 | desc:lbpG_8_1_g4-ridge->umbral | cl:lbpG_8_1_g4 / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.4866 | 0.348 / 0.637 / 0.787 / 0.418 / 0.243 | 0 | MAE=20.3 meses |
| 26 | desc:lbpG_16_2_g4 | cl:lbpG_16_2_g4 / svm | {"C": 1.0, "pca": 256} | 0.5361 | 0.381 / 0.727 / 0.753 / 0.389 / 0.430 | 11 |  |
| 27 | desc:lbpG_16_2_g4-ridge->umbral | cl:lbpG_16_2_g4 / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.4777 | 0.273 / 0.749 / 0.816 / 0.395 / 0.156 | 0 | MAE=16.4 meses |
| 28 | desc:geomK | cl:geomK / svm | {"C": 1.0, "pca": 256} | 0.4429 | 0.432 / 0.573 / 0.601 / 0.314 / 0.293 | 9 |  |
| 29 | desc:geomK-ridge->umbral | cl:geomK / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.3991 | 0.174 / 0.618 / 0.780 / 0.299 / 0.125 | 0 | MAE=21.4 meses |
| 30 | desc:hogG_224_32_3_c+hogK_48_32_8_c | cl:hogG_224_32_3_c+cl:hogK_48_32_8_c / svm | {"C": 1.0, "pca": 256} | 0.7691 | 0.640 / 0.865 / 0.889 / 0.638 / 0.813 | 13 |  |
| 31 | desc:hogG_224_32_3_c+hogK_48_32_8_c-ridge->umbral | cl:hogG_224_32_3_c+cl:hogK_48_32_8_c / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6333 | 0.417 / 0.846 / 0.904 / 0.529 / 0.472 | 6 | MAE=10.3 meses |
| 32 | desc:efficientnet_b0_448x336_c112:full | cnn:efficientnet_b0_448x336_c112:full / svm | {"C": 1.0, "pca": 256} | 0.7571 | 0.688 / 0.857 / 0.893 / 0.612 / 0.735 | 6 |  |
| 33 | desc:efficientnet_b0_448x336_c112:full-ridge->umbral | cnn:efficientnet_b0_448x336_c112:full / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.7329 | 0.774 / 0.860 / 0.910 / 0.575 / 0.545 | 2 | MAE=9.7 meses |
| 34 | desc:efficientnet_b0_448x336_c112:kpgroups | cnn:efficientnet_b0_448x336_c112:kpgroups / svm | {"C": 1.0, "pca": 256} | 0.7685 | 0.643 / 0.871 / 0.887 / 0.635 / 0.807 | 9 |  |
| 35 | desc:efficientnet_b0_448x336_c112:kpgroups-ridge->umbral | cnn:efficientnet_b0_448x336_c112:kpgroups / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6908 | 0.500 / 0.850 / 0.911 / 0.587 / 0.607 | 4 | MAE=8.5 meses |
| 36 | desc:efficientnet_b0_448x336_c112:kp | cnn:efficientnet_b0_448x336_c112:kp / svm | {"C": 1.0, "pca": 256} | 0.7723 | 0.621 / 0.868 / 0.892 / 0.654 / 0.826 | 17 |  |
| 37 | desc:efficientnet_b0_448x336_c112:kp-ridge->umbral | cnn:efficientnet_b0_448x336_c112:kp / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6846 | 0.500 / 0.853 / 0.912 / 0.583 / 0.575 | 11 | MAE=8.7 meses |
| 38 | desc:efficientnet_b0_448x336_c112:full+efficientnet_b0_448x336_c112:kpgroups | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kpgroups / svm | {"C": 1.0, "pca": 256} | 0.7742 | 0.643 / 0.875 / 0.895 / 0.652 / 0.807 | 9 |  |
| 39 | desc:efficientnet_b0_448x336_c112:full+efficientnet_b0_448x336_c112:kpgroups-ridge->umbral | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kpgroups / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6821 | 0.500 / 0.846 / 0.910 / 0.561 / 0.593 | 4 | MAE=8.3 meses |
| 40 | desc:efficientnet_b0_448x336_c112:full+efficientnet_b0_448x336_c112:kp | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / svm | {"C": 1.0, "pca": 256} | 0.7898 | 0.667 / 0.865 / 0.895 / 0.669 / 0.853 | 16 |  |
| 41 | desc:efficientnet_b0_448x336_c112:full+efficientnet_b0_448x336_c112:kp-ridge->umbral | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6992 | 0.518 / 0.862 / 0.915 / 0.595 / 0.607 | 12 | MAE=8.5 meses |
| 42 | head:efficientnet_b0_448x336_c112:s0:argmax | MLP 2 cabezas sobre embeddings efficientnet_b0_448x336_c112 (full + 17 kp) + sexo -> argmax | {"epochs": 60, "lr": 0.002, "wd": 0.05, "proj": 64, "hid": 256, "lam": 2.0} | 0.7583 | 0.571 / 0.849 / 0.911 / 0.639 / 0.821 | 1041 | MAE valid 8.5; regla ajustada en OOF de train |
| 43 | head:efficientnet_b0_448x336_c112:s0:edad | MLP 2 cabezas sobre embeddings efficientnet_b0_448x336_c112 (full + 17 kp) + sexo -> edad | {"epochs": 60, "lr": 0.002, "wd": 0.05, "proj": 64, "hid": 256, "lam": 2.0} | 0.6764 | 0.518 / 0.837 / 0.904 / 0.531 / 0.591 | 1041 | MAE valid 8.5; regla ajustada en OOF de train |
| 44 | head:efficientnet_b0_448x336_c112:s0:edad+offsets | MLP 2 cabezas sobre embeddings efficientnet_b0_448x336_c112 (full + 17 kp) + sexo -> edad+offsets | {"epochs": 60, "lr": 0.002, "wd": 0.05, "proj": 64, "hid": 256, "lam": 2.0} | 0.7699 | 0.686 / 0.853 / 0.897 / 0.632 / 0.782 | 1041 | MAE valid 8.5; regla ajustada en OOF de train |
| 45 | head:efficientnet_b0_448x336_c112:s0:combinada | MLP 2 cabezas sobre embeddings efficientnet_b0_448x336_c112 (full + 17 kp) + sexo -> combinada | {"epochs": 60, "lr": 0.002, "wd": 0.05, "proj": 64, "hid": 256, "lam": 2.0} | 0.7550 | 0.571 / 0.850 / 0.910 / 0.630 / 0.814 | 1042 | MAE valid 8.5; regla ajustada en OOF de train |
| 46 | head:efficientnet_b0_448x336_c112:s0:combinada_sin_sesgo | MLP 2 cabezas sobre embeddings efficientnet_b0_448x336_c112 (full + 17 kp) + sexo -> combinada_sin_sesgo | {"epochs": 60, "lr": 0.002, "wd": 0.05, "proj": 64, "hid": 256, "lam": 2.0} | 0.7583 | 0.571 / 0.849 / 0.911 / 0.639 / 0.821 | 1042 | MAE valid 8.5; regla ajustada en OOF de train |
| 47 | combo:hogK_72_48_12_c+lbpK_16_2_g2 | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2 / svm | {"C": 1.0, "pca": 256} | 0.7609 | 0.640 / 0.835 / 0.880 / 0.646 / 0.803 | 8 |  |
| 48 | combo:hogK_72_48_12_c+lbpK_16_2_g2-svr->umbral | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2 / svr edad + umbrales | {"C": 3.0, "pca": 256} | 0.6562 | 0.417 / 0.840 / 0.892 / 0.532 / 0.600 | 16 | MAE=11.3 meses |
| 49 | combo:hogK_72_48_12_c+lbpK_16_2_g2+hogG_224_32_3_c | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2+cl:hogG_224_32_3_c / svm | {"C": 1.0, "pca": 256} | 0.7547 | 0.615 / 0.833 / 0.880 / 0.638 / 0.806 | 14 |  |
| 50 | combo:hogK_72_48_12_c+lbpK_16_2_g2+hogG_224_32_3_c-svr->umbral | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2+cl:hogG_224_32_3_c / svr edad + umbrales | {"C": 3.0, "pca": 256} | 0.6635 | 0.435 / 0.822 / 0.892 / 0.553 / 0.617 | 19 | MAE=11.3 meses |
| 51 | combo:efficientnet_b0_448x336_c112:kp+hogK_72_48_12_c | cnn:efficientnet_b0_448x336_c112:kp+cl:hogK_72_48_12_c / svm | {"C": 1.0, "pca": 256} | 0.7752 | 0.643 / 0.859 / 0.890 / 0.664 / 0.820 | 16 |  |
| 52 | combo:efficientnet_b0_448x336_c112:kp+hogK_72_48_12_c-svr->umbral | cnn:efficientnet_b0_448x336_c112:kp+cl:hogK_72_48_12_c / svr edad + umbrales | {"C": 3.0, "pca": 256} | 0.7250 | 0.571 / 0.839 / 0.906 / 0.617 / 0.692 | 24 | MAE=10.5 meses |
| 53 | combo:efficientnet_b0_448x336_c112:full+efficientnet_b0_448x336_c112:kp+hogK_72_48_12_c+lbpK_16_2_g2 | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp+cl:hogK_72_48_12_c+cl:lbpK_16_2_g2 / svm | {"C": 1.0, "pca": 256} | 0.7783 | 0.643 / 0.854 / 0.889 / 0.669 / 0.836 | 20 |  |
| 54 | combo:efficientnet_b0_448x336_c112:full+efficientnet_b0_448x336_c112:kp+hogK_72_48_12_c+lbpK_16_2_g2-svr->umbral | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp+cl:hogK_72_48_12_c+cl:lbpK_16_2_g2 / svr edad + umbrales | {"C": 3.0, "pca": 256} | 0.7355 | 0.571 / 0.838 / 0.901 / 0.629 / 0.739 | 25 | MAE=10.6 meses |
| 55 | clf:cnnB0:svm | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / svm | {"C": 1.0, "pca": 256} | 0.7898 | 0.667 / 0.865 / 0.895 / 0.669 / 0.853 | 16 |  |
| 56 | clf:cnnB0:logreg | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / logreg | {"C": 0.05, "pca": 256} | 0.7796 | 0.759 / 0.859 / 0.890 / 0.628 / 0.763 | 18 |  |
| 57 | clf:cnnB0:rf | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / rf | {"n": 500, "pca": 64} | 0.7103 | 0.643 / 0.854 / 0.898 / 0.380 / 0.777 | 15 |  |
| 58 | clf:cnnB0:lgbm | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / lgbm | {"n": 400, "pca": 64} | 0.7701 | 0.714 / 0.885 / 0.907 / 0.571 / 0.773 | 13 |  |
| 59 | clf:cnnB0:mlp | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / mlp | {"hidden": [256], "alpha": 0.1, "pca": 256} | 0.7454 | 0.667 / 0.840 / 0.906 / 0.590 / 0.724 | 15 |  |
| 60 | reg:cnnB0:ridge-ridge->umbral | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6992 | 0.518 / 0.862 / 0.915 / 0.595 / 0.607 | 12 | MAE=8.5 meses |
| 61 | reg:cnnB0:svr-svr->umbral | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / svr edad + umbrales | {"C": 3.0, "pca": 256} | 0.7229 | 0.593 / 0.855 / 0.915 / 0.612 / 0.640 | 22 | MAE=10.5 meses |
| 62 | reg:cnnB0:lgbm-lgbm->umbral | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / lgbm edad + umbrales | {"n": 600, "pca": 64} | 0.6570 | 0.533 / 0.832 / 0.905 / 0.502 / 0.512 | 8 | MAE=9.0 meses |
| 63 | clf:clasico:svm | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2+cl:hogG_224_32_3_c / svm | {"C": 1.0, "pca": 256} | 0.7547 | 0.615 / 0.833 / 0.880 / 0.638 / 0.806 | 11 |  |
| 64 | clf:clasico:logreg | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2+cl:hogG_224_32_3_c / logreg | {"C": 0.05, "pca": 256} | 0.7101 | 0.593 / 0.838 / 0.886 / 0.602 / 0.632 | 12 |  |
| 65 | clf:clasico:rf | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2+cl:hogG_224_32_3_c / rf | {"n": 500, "pca": 64} | 0.5605 | 0.118 / 0.740 / 0.866 / 0.346 / 0.732 | 10 |  |
| 66 | clf:clasico:lgbm | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2+cl:hogG_224_32_3_c / lgbm | {"n": 400, "pca": 64} | 0.7110 | 0.476 / 0.836 / 0.902 / 0.604 / 0.737 | 7 |  |
| 67 | clf:clasico:mlp | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2+cl:hogG_224_32_3_c / mlp | {"hidden": [256], "alpha": 0.1, "pca": 256} | 0.7121 | 0.480 / 0.801 / 0.890 / 0.609 / 0.780 | 9 |  |
| 68 | reg:clasico:ridge-ridge->umbral | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2+cl:hogG_224_32_3_c / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6766 | 0.462 / 0.831 / 0.904 / 0.563 / 0.624 | 11 | MAE=9.6 meses |
| 69 | reg:clasico:svr-svr->umbral | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2+cl:hogG_224_32_3_c / svr edad + umbrales | {"C": 3.0, "pca": 256} | 0.6635 | 0.435 / 0.822 / 0.892 / 0.553 / 0.617 | 20 | MAE=11.3 meses |
| 70 | reg:clasico:lgbm-lgbm->umbral | cl:hogK_72_48_12_c+cl:lbpK_16_2_g2+cl:hogG_224_32_3_c / lgbm edad + umbrales | {"n": 600, "pca": 64} | 0.5726 | 0.348 / 0.806 / 0.889 / 0.491 / 0.329 | 4 | MAE=10.4 meses |
| 71 | fase1:cnnB0:argmax | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / svm + svr -> argmax | {"clf": ["svm", {"pca": 512, "C": 3.0, "gamma_mult": 1.0}], "reg": ["svr", {"pca": 256, "C": 30.0, "eps": 0.02}]} | 0.7971 | 0.643 / 0.877 / 0.919 / 0.690 / 0.857 | 341 | regla ajustada en OOF de train |
| 72 | fase1:cnnB0:edad | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / svm + svr -> edad | {"clf": ["svm", {"pca": 512, "C": 3.0, "gamma_mult": 1.0}], "reg": ["svr", {"pca": 256, "C": 30.0, "eps": 0.02}]} | 0.7265 | 0.571 / 0.855 / 0.916 / 0.623 / 0.667 | 341 | regla ajustada en OOF de train |
| 73 | fase1:cnnB0:edad+offsets | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / svm + svr -> edad+offsets | {"clf": ["svm", {"pca": 512, "C": 3.0, "gamma_mult": 1.0}], "reg": ["svr", {"pca": 256, "C": 30.0, "eps": 0.02}]} | 0.7188 | 0.571 / 0.844 / 0.905 / 0.621 / 0.653 | 341 | regla ajustada en OOF de train |
| 74 | fase1:cnnB0:combinada | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / svm + svr -> combinada | {"clf": ["svm", {"pca": 512, "C": 3.0, "gamma_mult": 1.0}], "reg": ["svr", {"pca": 256, "C": 30.0, "eps": 0.02}]} | 0.8065 | 0.710 / 0.877 / 0.915 / 0.696 / 0.835 | 341 | regla ajustada en OOF de train |
| 75 | fase1:cnnB0:combinada_sin_sesgo | cnn:efficientnet_b0_448x336_c112:full+cnn:efficientnet_b0_448x336_c112:kp / svm + svr -> combinada_sin_sesgo | {"clf": ["svm", {"pca": 512, "C": 3.0, "gamma_mult": 1.0}], "reg": ["svr", {"pca": 256, "C": 30.0, "eps": 0.02}]} | 0.7844 | 0.640 / 0.876 / 0.919 / 0.664 / 0.824 | 341 | regla ajustada en OOF de train |
| 76 | cnn_colab:cnxt_full_s0:argmax | CNN ajustada convnext_tiny.fb_in22k_ft_in1k vista full | {"view": "full", "size": [384, 320], "epochs": 30, "lr": 0.0001, "bs": 32, "seed": 0, "modelo_final": "best"} | 0.8392 | 0.812 / 0.899 / 0.927 / 0.717 / 0.840 | 0 | Colab T4; MAE 6.7 m; mejor epoch 15 |
| 77 | cnn_colab:effb0_fingers_s0_e14:argmax | CNN ajustada efficientnet_b0.ra_in1k vista fingers | {"view": "fingers", "size": [384, 384], "epochs": 14, "lr": 0.0003, "bs": 32, "seed": 0, "modelo_final": "last"} | 0.8333 | 0.812 / 0.878 / 0.918 / 0.722 / 0.836 | 0 | Colab T4; MAE 7.3 m; mejor epoch 3 |
| 78 | cnn_colab:effb0_fingers_s0_e14_bestf1:argmax | CNN ajustada efficientnet_b0.ra_in1k vista fingers (mejor epoch por F1) | {"view": "fingers", "size": [384, 384], "epochs": 14, "lr": 0.0003, "bs": 32, "seed": 0, "modelo_final": "best"} | 0.8414 | 0.833 / 0.884 / 0.920 / 0.714 / 0.855 | 0 | Colab T4; MAE 7.5 m; mejor epoch 3 |
| 79 | cnn_colab:effb0_full512_s0:argmax | CNN ajustada efficientnet_b0.ra_in1k vista full | {"view": "full", "size": [512, 416], "epochs": 30, "lr": 0.0003, "bs": 24, "seed": 0, "modelo_final": "best"} | 0.8542 | 0.857 / 0.896 / 0.927 / 0.729 / 0.862 | 0 | Colab T4; MAE 7.1 m; mejor epoch 4 |
| 80 | cnn_colab:effb0_full_s0:argmax | CNN ajustada efficientnet_b0.ra_in1k vista full | {"view": "full", "size": [384, 320], "epochs": 30, "lr": 0.0003, "bs": 32, "seed": 0, "modelo_final": "best"} | 0.8335 | 0.833 / 0.886 / 0.920 / 0.695 / 0.832 | 0 | Colab T4; MAE 7.2 m; mejor epoch 4 |
| 81 | cnn_colab:effb0_full_s1:argmax | CNN ajustada efficientnet_b0.ra_in1k vista full | {"view": "full", "size": [384, 320], "epochs": 30, "lr": 0.0003, "bs": 32, "seed": 1, "modelo_final": "best"} | 0.8382 | 0.833 / 0.883 / 0.918 / 0.719 / 0.838 | 0 | Colab T4; MAE 7.5 m; mejor epoch 3 |
| 82 | cnn_colab:effb0_full_s2_e14:argmax | CNN ajustada efficientnet_b0.ra_in1k vista full | {"view": "full", "size": [384, 320], "epochs": 14, "lr": 0.0003, "bs": 32, "seed": 2, "modelo_final": "last"} | 0.8191 | 0.788 / 0.875 / 0.914 / 0.698 / 0.821 | 0 | Colab T4; MAE 6.9 m; mejor epoch 3 |
| 83 | cnn_colab:effb0_full_s2_e14_bestf1:argmax | CNN ajustada efficientnet_b0.ra_in1k vista full (mejor epoch por F1) | {"view": "full", "size": [384, 320], "epochs": 14, "lr": 0.0003, "bs": 32, "seed": 2, "modelo_final": "best"} | 0.8373 | 0.857 / 0.889 / 0.919 / 0.702 / 0.821 | 0 | Colab T4; MAE 7.2 m; mejor epoch 3 |
| 84 | cnn_colab:effb0_wrist384_s0_e14:argmax | CNN ajustada efficientnet_b0.ra_in1k vista wrist | {"view": "wrist", "size": [384, 384], "epochs": 14, "lr": 0.0003, "bs": 32, "seed": 0, "modelo_final": "last"} | 0.8350 | 0.839 / 0.891 / 0.923 / 0.695 / 0.826 | 0 | Colab T4; MAE 7.1 m; mejor epoch 7 |
| 85 | cnn_colab:effb0_wrist384_s0_e14_bestf1:argmax | CNN ajustada efficientnet_b0.ra_in1k vista wrist (mejor epoch por F1) | {"view": "wrist", "size": [384, 384], "epochs": 14, "lr": 0.0003, "bs": 32, "seed": 0, "modelo_final": "best"} | 0.8519 | 0.909 / 0.897 / 0.919 / 0.702 / 0.833 | 0 | Colab T4; MAE 7.1 m; mejor epoch 7 |
| 86 | cnn_colab:effb0_wrist_s0:argmax | CNN ajustada efficientnet_b0.ra_in1k vista wrist | {"view": "wrist", "size": [320, 320], "epochs": 30, "lr": 0.0003, "bs": 32, "seed": 0, "modelo_final": "best"} | 0.8410 | 0.882 / 0.894 / 0.911 / 0.675 / 0.843 | 0 | Colab T4; MAE 7.4 m; mejor epoch 3 |
| 87 | cnn_colab:effb0_wrist_s1_e14:argmax | CNN ajustada efficientnet_b0.ra_in1k vista wrist | {"view": "wrist", "size": [320, 320], "epochs": 14, "lr": 0.0003, "bs": 32, "seed": 1, "modelo_final": "last"} | 0.8374 | 0.875 / 0.888 / 0.917 / 0.694 / 0.814 | 0 | Colab T4; MAE 7.0 m; mejor epoch 5 |
| 88 | cnn_colab:effb0_wrist_s1_e14_bestf1:argmax | CNN ajustada efficientnet_b0.ra_in1k vista wrist (mejor epoch por F1) | {"view": "wrist", "size": [320, 320], "epochs": 14, "lr": 0.0003, "bs": 32, "seed": 1, "modelo_final": "best"} | 0.8257 | 0.788 / 0.881 / 0.911 / 0.693 / 0.855 | 0 | Colab T4; MAE 7.2 m; mejor epoch 5 |
| 89 | ens:todas_cnn:argmax | Ensemble (media de proba y edad) de 9 modelos -> argmax | {"miembros": ["cnxt_full_s0", "effb0_fingers_s0_e14", "effb0_full512_s0", "effb0_full_s0", "effb0_full_s1", "effb0_full_s2_e14", "effb0_wrist384_s0_e14", "effb0_wrist_s0", "effb0_wrist_s1_e14"]} | 0.8530 | 0.882 / 0.904 / 0.928 / 0.714 / 0.836 | 0 | MAE 6.6 m; sin parámetros ajustados |
| 90 | ens:todas_cnn+fase1:argmax | Ensemble (media de proba y edad) de 10 modelos -> argmax | {"miembros": ["cnxt_full_s0", "effb0_fingers_s0_e14", "effb0_full512_s0", "effb0_full_s0", "effb0_full_s1", "effb0_full_s2_e14", "effb0_wrist384_s0_e14", "effb0_wrist_s0", "effb0_wrist_s1_e14", "fase1_cnnB0"]} | 0.8560 | 0.882 / 0.904 / 0.928 / 0.720 / 0.846 | 0 | MAE 6.6 m; sin parámetros ajustados |
| 91 | desc:convnext_tiny_448x336_c112:full | cnn:convnext_tiny_448x336_c112:full / svm | {"C": 1.0, "pca": 256} | 0.7680 | 0.733 / 0.848 / 0.866 / 0.577 / 0.816 | 5 |  |
| 92 | desc:convnext_tiny_448x336_c112:full-ridge->umbral | cnn:convnext_tiny_448x336_c112:full / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6422 | 0.467 / 0.844 / 0.904 / 0.491 / 0.506 | 1 | MAE=9.4 meses |
| 93 | desc:convnext_tiny_448x336_c112:kpgroups | cnn:convnext_tiny_448x336_c112:kpgroups / svm | {"C": 1.0, "pca": 256} | 0.7880 | 0.692 / 0.870 / 0.887 / 0.654 / 0.836 | 10 |  |
| 94 | desc:convnext_tiny_448x336_c112:kpgroups-ridge->umbral | cnn:convnext_tiny_448x336_c112:kpgroups / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6657 | 0.500 / 0.828 / 0.903 / 0.549 / 0.548 | 6 | MAE=8.2 meses |
| 95 | desc:convnext_tiny_448x336_c112:kp | cnn:convnext_tiny_448x336_c112:kp / svm | {"C": 1.0, "pca": 256} | 0.7690 | 0.600 / 0.859 / 0.891 / 0.656 / 0.839 | 19 |  |
| 96 | desc:convnext_tiny_448x336_c112:kp-ridge->umbral | cnn:convnext_tiny_448x336_c112:kp / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6680 | 0.485 / 0.853 / 0.916 / 0.586 / 0.500 | 14 | MAE=8.6 meses |
| 97 | desc:convnext_tiny_448x336_c112:full+convnext_tiny_448x336_c112:kpgroups | cnn:convnext_tiny_448x336_c112:full+cnn:convnext_tiny_448x336_c112:kpgroups / svm | {"C": 1.0, "pca": 256} | 0.7852 | 0.692 / 0.872 / 0.889 / 0.644 / 0.829 | 10 |  |
| 98 | desc:convnext_tiny_448x336_c112:full+convnext_tiny_448x336_c112:kpgroups-ridge->umbral | cnn:convnext_tiny_448x336_c112:full+cnn:convnext_tiny_448x336_c112:kpgroups / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6890 | 0.556 / 0.829 / 0.905 / 0.556 / 0.600 | 6 | MAE=8.2 meses |
| 99 | desc:convnext_tiny_448x336_c112:full+convnext_tiny_448x336_c112:kp | cnn:convnext_tiny_448x336_c112:full+cnn:convnext_tiny_448x336_c112:kp / svm | {"C": 1.0, "pca": 256} | 0.7783 | 0.643 / 0.864 / 0.892 / 0.656 / 0.836 | 18 |  |
| 100 | desc:convnext_tiny_448x336_c112:full+convnext_tiny_448x336_c112:kp-ridge->umbral | cnn:convnext_tiny_448x336_c112:full+cnn:convnext_tiny_448x336_c112:kp / ridge edad + umbrales | {"alpha": 10.0, "pca": 256} | 0.6905 | 0.562 / 0.854 / 0.911 / 0.582 / 0.543 | 14 | MAE=8.5 meses |
| 101 | colab_D_cv_wrist | EffNet-B0 muñeca 320, CV 5 folds train+valid (OOF en valid) | 14 épocas, EMA última, semillas 10-14 | **0.8580** | 0.909 / 0.904 / 0.920 / 0.702 / 0.855 | 0 | argmax; OOF train+valid F1=0.8327; no adoptado (criterio +0.005) |
| 102 | ens_actual_mas_D | Ensemble actual (10) + D (11 miembros) | media de probabilidades | 0.8527 | 0.882 / 0.901 / 0.926 / 0.709 / 0.846 | 0 | argmax; no adoptado (criterio +0.005) |
<!-- TABLA_EXPERIMENTOS_FIN -->
