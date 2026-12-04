"""Construye MetodoFinalGrupo5.ipynb a partir de la plantilla oficial (experimentos/plantilla_original.ipynb).
python experimentos/build_final_nb.py
Luego se ejecuta con: jupyter nbconvert --to notebook --execute --inplace MetodoFinalGrupo5.ipynb
Los textos de análisis están en experimentos/analisis_nb.json (se rellenan con los resultados).
"""
import json
import os
import re

import nbformat as nbf

TPL = "experimentos/plantilla_original.ipynb"
OUT = "MetodoFinalGrupo5.ipynb"
AN = json.load(open("experimentos/analisis_nb.json", encoding="utf-8")) if os.path.exists("experimentos/analisis_nb.json") else {}
colab_src = open("experimentos/build_colab_nb.py", encoding="utf-8").read()


def colab_cell(tag):
    """Extrae del builder de Colab la celda marcada con '# @LIB <tag>' para reutilizar exactamente el mismo código."""
    blocks = re.findall(r'code\(r"""\n(# @LIB .*?)"""\)', colab_src, flags=re.S)
    for b in blocks:
        if b.startswith(f"# @LIB {tag}"):
            return b.strip()
    raise KeyError(tag)


def an(key, default="*(análisis pendiente)*"):
    return AN.get(key, default)


tpl = nbf.read(TPL, as_version=4)
T = tpl.cells
new = []


def md(s):
    new.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    new.append(nbf.v4.new_code_cell(s.strip()))


def keep(i):
    c = T[i]
    c = nbf.v4.new_markdown_cell(c.source) if c.cell_type == "markdown" else nbf.v4.new_code_cell(c.source)
    new.append(c)


# ----------------------------------------------------------------------------------------- plantilla (contexto)
md(T[0].source)
# celda "Realizado por", copiada tal cual de la versión completada a mano en MetodoFinalGrupo5.ipynb
INTEGRANTES = '### Realizado por:\n1. Daniela Solarte\n2. Angelica Ortiz\n3. Alejandro Pardo'
md(INTEGRANTES)
for i in [2, 3]:
    keep(i)
code(T[4].source + "\nimport warnings\nwarnings.filterwarnings(\"ignore\")")
keep(5)
keep(6)
keep(7)

# celda 8 de la plantilla (extracción): misma lógica, pero por bloques para no cargar ~10 GB de imágenes en RAM
code(r'''
dataset = Dataset()

shape = Shape(
    image_size=(224, 224),
    orientations=9,
    pixels_per_cell=(32, 32),
    cells_per_block=(3, 3),
)

keypoints_local = KeypointsLocal(
    patch_size=64,
    resize_to=(32, 32),
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
)


def load_images(items):
    return [cv2.imread(path) for path, _,   _ in items]  # 3 canales, lo que espera Shape


# Nota del grupo 5: la versión original carga todas las imágenes de un split a la vez (~10 GB para train), lo que
# agota la RAM de nuestros equipos. Esta versión hace exactamente la misma extracción por bloques y escribe el caché
# con los mismos nombres de archivo que usan Shape y KeypointsLocal; si el caché existe, no lee ninguna imagen.
from utils.shape import read_pickle, write_pickle


def extract_baseline(split, chunk=250):
    p_s = os.path.join("features_cache", f"{split}_shape_224_224_9_32_32_3_3.pkl")
    p_k = os.path.join("features_cache", f"{split}_kp_64_32_9.pkl")
    if os.path.exists(p_s) and os.path.exists(p_k):
        return read_pickle(p_s), read_pickle(p_k)
    items = getattr(dataset, split)
    kps = dataset.get_keypoints(items, getattr(dataset, f"{split}_rois"))
    S, K = [], []
    for i in range(0, len(items), chunk):
        ims = load_images(items[i:i + chunk])
        S.append(shape(ims))
        K.append(keypoints_local(ims, kps[i:i + chunk]))
    S, K = np.vstack(S), np.vstack(K)
    os.makedirs("features_cache", exist_ok=True)
    write_pickle(S, p_s)
    write_pickle(K, p_k)
    return S, K


print("Extrayendo HOG global y HOG local por keypoint (o cargando el caché)")
X_train_shape, X_train_kp = extract_baseline("train")
X_valid_shape, X_valid_kp = extract_baseline("valid")
X_test_shape, X_test_kp = extract_baseline("test")
print(X_train_shape.shape, X_train_kp.shape)
''')
keep(9)
# celda 10 (grilla): idéntica, con caché de la tabla (la grilla completa tarda ~30 min en CPU)
src10 = T[10].source
src10 = src10.replace("resultados = []\nfor C, sex_weight, standardize",
                      "GRID_CACHE = os.path.join(\"features_cache\", \"tabla_grilla_baseline.csv\")\n"
                      "resultados = []\n"
                      "for C, sex_weight, standardize")
src10 = src10.replace("resultados = pd.DataFrame(resultados).sort_values(\"f1_valid\", ascending=False).reset_index(drop=True)",
                      "resultados = pd.DataFrame(resultados).sort_values(\"f1_valid\", ascending=False).reset_index(drop=True)\n"
                      "resultados.to_csv(GRID_CACHE, index=False)")
# envolver el bucle: solo se ejecuta si no existe el caché
src10 = src10.replace("resultados = []\nfor C, sex_weight, standardize in itertools.product([0.1, 1, 10, 100], [0, 1], [False, True]):",
                      "resultados = []\nfor C, sex_weight, standardize in ([] if os.path.exists(GRID_CACHE) else itertools.product([0.1, 1, 10, 100], [0, 1], [False, True])):")
src10 = src10.replace("resultados = pd.DataFrame(resultados).sort_values(\"f1_valid\", ascending=False).reset_index(drop=True)\n"
                      "resultados.to_csv(GRID_CACHE, index=False)",
                      "if resultados:\n"
                      "    resultados = pd.DataFrame(resultados).sort_values(\"f1_valid\", ascending=False).reset_index(drop=True)\n"
                      "    resultados.to_csv(GRID_CACHE, index=False)\n"
                      "else:  # caché de la grilla (misma grilla, calculada previamente con este mismo código)\n"
                      "    resultados = pd.read_csv(GRID_CACHE)")
code(src10)
for i in [11, 12, 13, 14]:
    keep(i)

# ----------------------------------------------------------------------------------------- MÉTODO FINAL
keep(15)
md(an("intro_metodo", "*(resumen del método pendiente)*"))

md("## 0. Configuración")
code(r'''
# ENTRENAR = False: carga cachés de descriptores, tablas de resultados, modelos y predicciones si existen
#                   (y los calcula/entrena si no existen).
# ENTRENAR = True:  recalcula todo desde cero (varias horas en CPU; la CNN requiere GPU).
ENTRENAR = False
SEED = 42

import time, math, copy, random, itertools, joblib
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import norm
from skimage.feature import hog, local_binary_pattern
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mean_absolute_error, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler, LabelEncoder
from lightgbm import LGBMClassifier, LGBMRegressor
import torch
import timm

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() // 2))
CACHE = "features_cache"
EXP = "experimentos"
TAB = os.path.join(CACHE, "tablas")
for d in [TAB, os.path.join(EXP, "preds"), os.path.join(EXP, "modelos")]:
    os.makedirs(d, exist_ok=True)


def cached_table(name, fn):
    """Devuelve la tabla de resultados guardada si existe (y ENTRENAR=False); si no, la calcula con fn() y la guarda."""
    path = os.path.join(TAB, f"{name}.csv")
    if os.path.exists(path) and not ENTRENAR:
        return pd.read_csv(path)
    t = fn()
    t.to_csv(path, index=False)
    return t
''')

md("## 1. Exploración de los datos y preprocesamiento")
md(an("eda", "*(hallazgos EDA pendientes)*"))
code(colab_cell("preprocesamiento"))
code(r'''
META = load_meta("dataset")
IDX = {s: np.where(META.split.values == s)[0] for s in ["train", "valid", "test"]}
SEX = META.Sex.values
Y = META.y.values
AGE = META.BoneAge.values.astype(float)


def eda_stats_one(i):
    r = META.iloc[i]
    g = cv2.imread(os.path.join("dataset", r.split, r.Images), cv2.IMREAD_GRAYSCALE)
    k = np.asarray(r.kps, float).reshape(17, 3)
    h, w = g.shape
    return dict(h=h, w=w, invertida=is_inverted(g, r.kps), contraste=np.percentile(g, 99) - np.percentile(g, 1),
                kp_fuera=int(((k[:, 0] < 0) | (k[:, 1] < 0) | (k[:, 0] >= w) | (k[:, 1] >= h)).any()),
                espejada=k[0:3, 0].mean() > k[12:14, 0].mean())


p = os.path.join(CACHE, "eda_stats_nb.csv")
if os.path.exists(p) and not ENTRENAR:
    EDA = pd.read_csv(p)
else:
    with ThreadPoolExecutor(8) as ex:
        EDA = pd.DataFrame(list(ex.map(eda_stats_one, range(len(META)))))
    EDA.to_csv(p, index=False)
EDA["split"] = META.split.values
resumen = EDA.groupby("split").agg(n=("h", "size"), invertidas=("invertida", "mean"), espejadas=("espejada", "mean"),
                                   kp_fuera_imagen=("kp_fuera", "sum"), contraste_p5=("contraste", lambda c: np.percentile(c, 5)),
                                   contraste_mediana=("contraste", "median"))
print("Aspecto ancho/alto (mediana, min, max):", np.round([np.median(EDA.w / EDA.h), (EDA.w / EDA.h).min(), (EDA.w / EDA.h).max()], 2))
resumen.round(3)
''')
code(r'''
# Edad ósea por sexo y umbrales oficiales: la etiqueta es una función determinista de (edad ósea, sexo)
lab = META[META.split != "test"]
regla = age_to_stage(lab.BoneAge.values, lab.Sex.values)
print(f"La regla de umbrales reproduce la etiqueta en el {100 * np.mean(regla == lab.y.values):.1f} % de train+valid")
fig, ax = plt.subplots(1, 2, figsize=(14, 3.5))
for a, sx in zip(ax, "FM"):
    a.hist(lab[lab.Sex == sx].BoneAge / 12, bins=np.arange(0, 20, 0.25))
    for t in TH[sx] / 12:
        a.axvline(t, color="r", ls="--")
    a.set_title(f"Edad ósea, sexo {sx} (umbrales en rojo)"); a.set_xlabel("años")
plt.tight_layout(); plt.show()
''')
code(r'''
# Antes y después del preprocesamiento (des-inversión + estiramiento p1-p99 en el bbox + CLAHE)
ejemplos = ["img_00007.png", "img_02039.png", "img_04067.png", "img_01192.png", "img_05603.png", "img_00525.png"]
fig, ax = plt.subplots(2, len(ejemplos), figsize=(18, 7))
for j, n in enumerate(ejemplos):
    r = META[META.Images == n].iloc[0]
    g = cv2.imread(os.path.join("dataset", r.split, n), cv2.IMREAD_GRAYSCALE)
    ax[0, j].imshow(g, cmap="gray", vmin=0, vmax=255); ax[0, j].set_title(f"{n}\noriginal", fontsize=9)
    ax[1, j].imshow(preprocess(g, r.kps, r.bbox), cmap="gray", vmin=0, vmax=255); ax[1, j].set_title("preprocesada", fontsize=9)
    ax[0, j].axis("off"); ax[1, j].axis("off")
plt.tight_layout(); plt.show()
''')

md("## 2. Comparación de descriptores")
md(an("descriptores_intro", "*(pendiente)*"))
code(r'''
# Caché de imágenes preprocesadas (sin CLAHE) a escala 0.75 (lado mayor 768 px); los descriptores se calculan sobre ella
PREP = os.path.join(CACHE, "prep768")
SCALE = 0.75


def _prep_cache_one(i):
    r = META.iloc[i]
    out = os.path.join(PREP, r.split, r.Images)
    if os.path.exists(out):
        return
    g = cv2.imread(os.path.join("dataset", r.split, r.Images), cv2.IMREAD_GRAYSCALE)
    p = preprocess(g, r.kps, r.bbox, clahe=False)
    cv2.imwrite(out, cv2.resize(p, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA))


for s in ["train", "valid", "test"]:
    os.makedirs(os.path.join(PREP, s), exist_ok=True)
with ThreadPoolExecutor(8) as ex:
    list(ex.map(_prep_cache_one, range(len(META))))
print("imágenes preprocesadas en caché:", sum(len(os.listdir(os.path.join(PREP, s))) for s in ["train", "valid", "test"]))
''')
code(r'''
# ---- Descriptores clásicos: HOG global (variantes), HOG local por keypoint (variantes), LBP y geometría de keypoints
CL = os.path.join(CACHE, "clasicos")
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def windows(base):
    # lado de la ventana por keypoint: articulaciones de dedos/pulgar pequeñas, carpo y radio más grandes
    w = np.full(17, base, float)
    w[14], w[15], w[16] = base * 1.5, base * 2.5, base * 2.0
    return w


def patch(g, x, y, win, out):
    M = np.float32([[out / win, 0, -(x - win / 2) * out / win], [0, out / win, -(y - win / 2) * out / win]])
    return cv2.warpAffine(g, M, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def lbp_hist(p, P, R, grid=1):
    code_ = local_binary_pattern(p, P, R, method="uniform")
    nb, hs = P + 2, []
    gh, gw = p.shape[0] // grid, p.shape[1] // grid
    for i in range(grid):
        for j in range(grid):
            c = code_[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw]
            hs.append(np.histogram(c, bins=nb, range=(0, nb))[0] / max(1, c.size))
    return np.concatenate(hs)


def classic_feats_one(i):
    r = META.iloc[i]
    g0 = cv2.imread(os.path.join(PREP, r.split, r.Images), cv2.IMREAD_GRAYSCALE)
    gc = _CLAHE.apply(g0)
    k = np.asarray(r.kps, float).reshape(17, 3)[:, :2] * SCALE
    f = {}
    for tag, g in [("p", g0), ("c", gc)]:
        f[f"hogG_224_32_3_{tag}"] = hog(cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA), 9, (32, 32), (3, 3))
    g256 = cv2.resize(gc, (192, 256), interpolation=cv2.INTER_AREA)
    f["hogG_256x192_16_2_c"] = hog(g256, 9, (16, 16), (2, 2))
    f["hogG_256x192_32_2_c"] = hog(g256, 9, (32, 32), (2, 2))
    f["hogG_256x192_16_2_o12_c"] = hog(g256, 12, (16, 16), (2, 2))
    for tag, g in [("p", g0), ("c", gc)]:
        for base, out, ppc in [(48, 32, 8), (72, 48, 12), (96, 48, 12)]:
            if tag == "p" and base != 48:
                continue
            ws = windows(base) if base != 48 else np.full(17, 48.0)
            f[f"hogK_{base}_{out}_{ppc}_{tag}"] = np.concatenate(
                [hog(patch(g, x, y, w, out), 9, (ppc, ppc), (2, 2)) for (x, y), w in zip(k, ws)])
    pats = [patch(gc, x, y, w, 64) for (x, y), w in zip(k, windows(72))]
    f["lbpK_8_1_g2"] = np.concatenate([lbp_hist(p, 8, 1, 2) for p in pats])
    f["lbpK_16_2_g2"] = np.concatenate([lbp_hist(p, 16, 2, 2) for p in pats])
    f["lbpG_8_1_g4"] = lbp_hist(g256, 8, 1, 4)
    f["lbpG_16_2_g4"] = lbp_hist(g256, 16, 2, 4)
    c = k - k.mean(0)
    c = c / np.sqrt((c ** 2).sum(1).mean())
    d = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))[np.triu_indices(17, 1)]
    f["geomK"] = np.concatenate([c.ravel(), d])
    return {kk: v.astype(np.float32) for kk, v in f.items()}


os.makedirs(CL, exist_ok=True)
for s in ["train", "valid", "test"]:
    if os.path.exists(os.path.join(CL, f"{s}_geomK.npy")) and not ENTRENAR:
        continue
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(classic_feats_one, IDX[s]))
    for key in res[0]:
        np.save(os.path.join(CL, f"{s}_{key}.npy"), np.stack([r[key] for r in res]))
    del res
print("descriptores clásicos:", sorted(f[6:-4] for f in os.listdir(CL) if f.startswith("train_")))
''')
code(r'''
# ---- Embeddings de CNN preentrenadas en ImageNet (sin reentrenar): mano completa + 17 recortes centrados en keypoints
CN = os.path.join(CACHE, "cnn")
_MEAN, _STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def letterbox(g, H, W):
    h, w = g.shape
    s = min(H / h, W / w)
    r = cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((H, W), np.uint8)
    y0, x0 = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def _to_tensor(g):
    x = (np.repeat(g[..., None], 3, -1).astype(np.float32) / 255.0 - _MEAN) / _STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def _emb_inputs(i, H, W, crop, base=72):
    r = META.iloc[i]
    g = _CLAHE.apply(cv2.imread(os.path.join(PREP, r.split, r.Images), cv2.IMREAD_GRAYSCALE))
    k = np.asarray(r.kps, float).reshape(17, 3)[:, :2] * SCALE
    return _to_tensor(letterbox(g, H, W)), torch.stack([_to_tensor(patch(g, x, y, w, crop)) for (x, y), w in zip(k, windows(base))])


def cnn_embeddings(name, H=448, W=336, crop=112, bs=8):
    tag = f"{name.split('.')[0]}_{H}x{W}_c{crop}"
    todo = [s for s in ["train", "valid", "test"] if ENTRENAR or not os.path.exists(os.path.join(CN, f"{s}_{tag}_kp.npy"))]
    if not todo:
        return tag
    os.makedirs(CN, exist_ok=True)
    model = timm.create_model(name, pretrained=True, num_classes=0).eval().to(memory_format=torch.channels_last)
    for s in todo:
        F_, K_ = [], []
        with torch.inference_mode(), ThreadPoolExecutor(4) as ex:
            for b in range(0, len(IDX[s]), bs):
                items = list(ex.map(lambda i: _emb_inputs(i, H, W, crop), IDX[s][b:b + bs]))
                full = torch.stack([t[0] for t in items]).to(memory_format=torch.channels_last)
                crops = torch.cat([t[1] for t in items]).to(memory_format=torch.channels_last)
                F_.append(model(full).numpy().astype(np.float16))
                K_.append(model(crops).numpy().reshape(len(items), 17, -1).astype(np.float16))
        np.save(os.path.join(CN, f"{s}_{tag}_full.npy"), np.concatenate(F_))
        np.save(os.path.join(CN, f"{s}_{tag}_kp.npy"), np.concatenate(K_))
    return tag


CNN_TAGS = [cnn_embeddings(n) for n in CNN_BACKBONES] if "CNN_BACKBONES" in globals() else []
''')
new[-1].source = new[-1].source.replace('CNN_TAGS = [cnn_embeddings(n) for n in CNN_BACKBONES] if "CNN_BACKBONES" in globals() else []',
                                        AN.get("cnn_backbones_code", 'CNN_BACKBONES = ["efficientnet_b0.ra_in1k"]\nCNN_TAGS = [cnn_embeddings(n) for n in CNN_BACKBONES]\nprint(CNN_TAGS)'))
code(r'''
# ---- Utilidades de evaluación: descriptores -> (clasificador | regresor de edad + umbrales oficiales)
AGE_MU, AGE_SD = 130.0, 40.0


def load_desc(name, split):
    kind, rest = name.split(":", 1)
    if kind == "cl":
        return np.load(os.path.join(CL, f"{split}_{rest}.npy")).astype(np.float32)
    tag, part = rest.rsplit(":", 1)
    if part == "full":
        return np.load(os.path.join(CN, f"{split}_{tag}_full.npy")).astype(np.float32)
    K = np.load(os.path.join(CN, f"{split}_{tag}_kp.npy")).astype(np.float32)
    if part == "kp":
        return K.reshape(len(K), -1)
    groups = [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11], [12, 13, 14], [15], [16]]  # DIP, PIP, MCP, pulgar, carpo, radio
    return np.concatenate([K[:, g].mean(1) for g in groups], 1)


def build_X(descs, split):
    X = np.hstack([load_desc(d, split) for d in descs])
    return np.hstack([X, (SEX[IDX[split]] == "M").astype(np.float32)[:, None]])   # última columna = sexo


class SexAware(BaseEstimator, TransformerMixin):
    """[X, sexo] -> estandariza y reduce X con PCA y vuelve a añadir el sexo (y, para regresión, las interacciones
    componente x sexo: el mismo aspecto óseo corresponde a edades distintas en niñas y niños)."""

    def __init__(self, pca=256, scale=True, interact=False, sex_w=1.0):
        self.pca, self.scale, self.interact, self.sex_w = pca, scale, interact, sex_w

    def fit(self, X, y=None):
        Z = X[:, :-1]
        self.sc_ = StandardScaler().fit(Z) if self.scale else None
        Z = self.sc_.transform(Z) if self.scale else Z
        self.p_ = PCA(self.pca, random_state=0).fit(Z) if self.pca and Z.shape[1] > self.pca else None
        Z = self.p_.transform(Z) if self.p_ is not None else Z
        self.zsd_ = Z.std(0).mean() + 1e-8
        return self

    def transform(self, X):
        Z, s = X[:, :-1], X[:, -1:]
        Z = self.sc_.transform(Z) if self.scale else Z
        Z = self.p_.transform(Z) if self.p_ is not None else Z
        out = [Z, s * self.sex_w * self.zsd_]
        if self.interact:
            out.append(Z * (s - 0.5) * 2)
        return np.hstack(out)


class ScaledSVC(SVC):
    """SVC RBF con gamma = gamma_mult * 'scale'."""

    def __init__(self, C=1.0, gamma_mult=1.0, class_weight="balanced", probability=False, random_state=0):
        super().__init__(C=C, gamma="scale", class_weight=class_weight, probability=probability, random_state=random_state)
        self.gamma_mult = gamma_mult

    def fit(self, X, y, sample_weight=None):
        self.gamma = self.gamma_mult / (X.shape[1] * X.var())
        return super().fit(X, y, sample_weight)


def make_clf(kind, **hp):
    pre = SexAware(hp.get("pca", 256), scale=kind not in ("rf", "lgbm") or hp.get("pca", 256) > 0, sex_w=hp.get("sex_w", 1.0))
    est = {"svm": lambda: ScaledSVC(C=hp.get("C", 1.0), gamma_mult=hp.get("gamma_mult", 1.0), probability=hp.get("proba", False)),
           "logreg": lambda: LogisticRegression(C=hp.get("C", 0.1), class_weight="balanced", max_iter=3000),
           "rf": lambda: RandomForestClassifier(hp.get("n", 500), max_features=hp.get("mf", "sqrt"), min_samples_leaf=hp.get("leaf", 2),
                                                class_weight="balanced_subsample", n_jobs=8, random_state=0),
           "lgbm": lambda: LGBMClassifier(n_estimators=hp.get("n", 400), learning_rate=hp.get("lr", 0.05), num_leaves=hp.get("leaves", 15),
                                          subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight="balanced",
                                          n_jobs=8, random_state=0, verbose=-1),
           "mlp": lambda: MLPClassifier(hp.get("hidden", (256,)), alpha=hp.get("alpha", 1e-2), max_iter=400,
                                        early_stopping=True, random_state=0)}[kind]()
    return make_pipeline(pre, est)


def make_reg(kind, **hp):
    if kind == "lgbm":
        return make_pipeline(SexAware(hp.get("pca", 256)), LGBMRegressor(
            n_estimators=hp.get("n", 600), learning_rate=hp.get("lr", 0.03), num_leaves=hp.get("leaves", 15), subsample=0.8,
            subsample_freq=1, colsample_bytree=0.5, n_jobs=8, random_state=0, verbose=-1))
    pre = SexAware(hp.get("pca", 256), interact=hp.get("interact", True), sex_w=hp.get("sex_w", 1.0))
    est = Ridge(alpha=hp.get("alpha", 10.0)) if kind == "ridge" else \
        SVR(C=hp.get("C", 3.0), epsilon=hp.get("eps", 0.05), gamma=hp.get("gamma", "scale"))
    return make_pipeline(pre, StandardScaler(), est)


def f1m(y, p):
    """F1 macro sobre las 5 etapas: idéntico a f1_score(average="macro"), pero vectorizado (se evalúa miles de veces)."""
    cm = np.bincount(np.asarray(y) * 5 + np.asarray(p), minlength=25).reshape(5, 5)
    tp = np.diag(cm)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def f1pc(y, p):
    return f1_score(y, p, average=None, labels=range(5))


_XC = {}


def getX(descs, split):
    key = (tuple(descs), split)
    if key not in _XC:
        if len(_XC) > 6:
            _XC.clear()
        _XC[key] = build_X(descs, split)
    return _XC[key]


def eval_clf(descs, kind, **hp):
    t = time.time()
    m = make_clf(kind, **hp).fit(getX(descs, "train"), Y[IDX["train"]])
    p = m.predict(getX(descs, "valid"))
    yv = Y[IDX["valid"]]
    return dict(f1=f1m(yv, p), **{f"F1 {c}": v for c, v in zip(CATEGORIES, f1pc(yv, p))}, seg=time.time() - t)


def eval_reg(descs, kind, **hp):
    t = time.time()
    r = make_reg(kind, **hp).fit(getX(descs, "train"), (AGE[IDX["train"]] - AGE_MU) / AGE_SD)
    a = r.predict(getX(descs, "valid")) * AGE_SD + AGE_MU
    p = age_to_stage(a, SEX[IDX["valid"]])
    yv = Y[IDX["valid"]]
    return dict(f1=f1m(yv, p), mae=mean_absolute_error(AGE[IDX["valid"]], a),
                **{f"F1 {c}": v for c, v in zip(CATEGORIES, f1pc(yv, p))}, seg=time.time() - t)
''')
code(AN.get("descriptores_code", "# (tabla de descriptores pendiente)"))
if "descriptores_fig_code" in AN:
    code(AN["descriptores_fig_code"])
md(an("descriptores_analisis"))

md("## 3. Comparación de clasificadores")
code(AN.get("clasificadores_code", "# (tabla de clasificadores pendiente)"))
md(an("clasificadores_analisis"))

md("## 4. Búsqueda de hiperparámetros")
code(AN.get("grilla_code", "# (grilla pendiente)"))
if "grilla_fig_code" in AN:
    code(AN["grilla_fig_code"])
md(an("grilla_analisis"))

md("## 5. Modelo final: CNN ajustada (fine-tuning), reglas de decisión y ensemble")
md(an("cnn_intro"))
code("# Código de la CNN: idéntico al de train_colab.ipynb (entrenada en Colab con GPU T4)\n" + colab_cell("caché en RAM"))
code(colab_cell("dataset + modelo"))
code(colab_cell("entrenamiento"))
code(AN.get("cnn_code", "# (configuraciones CNN pendientes)"))
code(r'''
# ---- Reglas de decisión: argmax de la clase, edad -> umbrales oficiales, edad -> umbrales con offsets, combinación
def age_proba(a, s, sigma, off=None):
    P = np.zeros((len(a), 5))
    for sx in ("F", "M"):
        m = s == sx
        th = TH[sx] + (0 if off is None else np.asarray(off[sx]))
        edges = np.concatenate([[-np.inf], th, [np.inf]])
        P[m] = np.diff(norm.cdf((edges[None, :] - a[m, None]) / sigma), axis=1)
    return np.clip(P, 1e-6, 1)


def tune_offsets(a, s, y, grid=np.arange(-12, 12.1, 1.0), rounds=2):
    off = {"F": np.zeros(4), "M": np.zeros(4)}
    best = f1m(y, age_to_stage(a, s, off))
    for _ in range(rounds):
        for sx in ("F", "M"):
            for j in range(4):
                for g in grid:
                    t = {k: v.copy() for k, v in off.items()}
                    t[sx][j] = g
                    if np.any(np.diff(TH[sx] + t[sx]) <= 0):
                        continue
                    f = f1m(y, age_to_stage(a, s, t))
                    if f > best + 1e-9:
                        best, off = f, t
    return off


def combined_scores(P, a, s, w, sigma, b=None):
    S = w * np.log(np.clip(P, 1e-6, 1)) + (1 - w) * np.log(age_proba(a, s, sigma))
    return S + (0 if b is None else b)


def tune_bias(S, y, grid=np.arange(-1.5, 1.51, 0.1), rounds=2):
    b = np.zeros(5)
    best = f1m(y, (S + b).argmax(1))
    for _ in range(rounds):
        for j in range(5):
            for g in grid:
                t = b.copy(); t[j] = g
                f = f1m(y, (S + t).argmax(1))
                if f > best + 1e-9:
                    best, b = f, t
    return b


def tune_combined(P, a, s, y, ws=(0, 0.25, 0.5, 0.75, 1.0), sigmas=(6, 9, 12, 16, 20), bias=True):
    best = (-1, None)
    for w in ws:
        for sg in sigmas:
            f = f1m(y, combined_scores(P, a, s, w, sg).argmax(1))
            if f > best[0]:
                best = (f, (w, sg))
    w, sg = best[1]
    return dict(w=w, sigma=sg, b=tune_bias(combined_scores(P, a, s, w, sg), y) if bias else np.zeros(5))


def apply_rules(P, a, s, prm=None, off=None, prm0=None):
    out = {"argmax": P.argmax(1), "edad (umbrales oficiales)": age_to_stage(a, s)}
    if off is not None:
        out["edad + offsets"] = age_to_stage(a, s, off)
    if prm0 is not None:   # combinación con 2 parámetros (w, sigma), sin sesgo por clase: menos riesgo de sobreajuste
        out["combinada sin sesgo"] = combined_scores(P, a, s, prm0["w"], prm0["sigma"]).argmax(1)
    if prm is not None:
        out["combinada"] = combined_scores(P, a, s, prm["w"], prm["sigma"], prm["b"]).argmax(1)
    return out


''')
code(AN.get("fase1_final_code", "# (modelo final fase 1 pendiente)"))
code(AN.get("ensemble_code", "# (ensemble pendiente)"))
code(AN.get("final_select_code", "# (selección pendiente)"))
md(an("ensemble_analisis"))

md("### 5.b CNN reentrenadas con validación cruzada de 5 folds sobre train+valid (perfiles D y E) y criterio de adopción")
md(AN["cv_intro"])
code(AN["cv_code"])
code(AN["cv_compare_code"])
md(AN["cv_analisis"])
md(AN["protocolo_md"])

md("## 6. Evaluación final en validación y comparación con el baseline")
code(AN.get("eval_code", "# (evaluación pendiente)"))
md(an("eval_analisis"))

# ----------------------------------------------------------------------------------------- entregables
keep(17)
code(AN.get("entregable_code", T[18].source))
keep(19)
keep(20)
src21 = T[21].source
code("if os.path.exists(\"TestAnnotations.csv\"):\n" + "\n".join("    " + l if l.strip() else l for l in src21.splitlines())
     + "\nelse:\n    print(\"TestAnnotations.csv no está disponible durante el challenge (se usará en la evaluación final).\")")

nb = nbf.v4.new_notebook()
nb.cells = new
nb.metadata = tpl.metadata
nbf.write(nb, OUT)
print(f"{OUT} escrito: {len(new)} celdas")
