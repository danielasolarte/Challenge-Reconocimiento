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
| Baseline | Curso | HOG global + HOG keypoints + sexo, SVM RBF | ver notebook |
