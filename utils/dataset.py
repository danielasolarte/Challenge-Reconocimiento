import os
import json
import pandas as pd

CATEGORIES = ["Infancia", "Prepubertad", "Pubertad temprana", "Pubertad tardia", "Pospubertad"]
N_KEYPOINTS = 17


class Dataset:
    """Lee los CSVs y las anotaciones de ROIs del challenge.

    Atributos:
        train / valid: listas de (ruta_imagen, sexo, etiqueta)
        test:          lista de (ruta_imagen, sexo, None)
        train_df / valid_df / test_df: DataFrames originales
        train_rois / valid_rois / test_rois: dict {nombre_imagen: {"bbox": [...], "keypoints": [...]}}
    """

    def __init__(self, root="dataset"):
        self.root = root
        self.categories = CATEGORIES
        self.train_df = pd.read_csv(os.path.join(root, "train", "train.csv"))
        self.valid_df = pd.read_csv(os.path.join(root, "valid", "valid.csv"))
        self.test_df = pd.read_csv(os.path.join(root, "test", "test.csv"))
        self.train = self._items(self.train_df, "train")
        self.valid = self._items(self.valid_df, "valid")
        self.test = self._items(self.test_df, "test")
        self.train_rois = self._rois("train")
        self.valid_rois = self._rois("valid")
        self.test_rois = self._rois("test")

    def _items(self, df, split):
        labels = df["Labels"] if "Labels" in df else [None] * len(df)
        return [(os.path.join(self.root, split, im), sx, lb) for im, sx, lb in zip(df["Images"], df["Sex"], labels)]

    def _rois(self, split):
        path = os.path.join(self.root, split, f"{split}_rois.json")
        if not os.path.exists(path):
            return {}
        with open(path) as f:
            coco = json.load(f)
        id2name = {im["id"]: im["file_name"] for im in coco["images"]}
        out = {}
        for ann in coco["annotations"]:
            out[id2name[ann["image_id"]]] = {"bbox": ann.get("bbox"), "keypoints": ann.get("keypoints")}
        return out

    def get_keypoints(self, items, rois):
        """Devuelve la lista de keypoints (51 floats: x,y,v por cada uno de los
        17 puntos) alineada con `items`. Si una imagen no tiene anotación,
        devuelve ceros."""
        out = []
        for path, _, _ in items:
            name = os.path.basename(path)
            kp = rois.get(name, {}).get("keypoints")
            out.append(kp if kp else [0.0] * (3 * N_KEYPOINTS))
        return out
