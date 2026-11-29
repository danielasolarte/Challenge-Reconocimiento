from skimage.feature import hog
import numpy as np
import pickle
import cv2
import os

from tqdm import tqdm

N_KEYPOINTS = 17


def read_pickle(filename):
    with open(filename, "rb") as f:
        data = pickle.load(f)
    return data


def write_pickle(data, filename):
    with open(filename, "wb") as f:
        pickle.dump(data, f)


class KeypointsLocal:
    """Extrae un descriptor de forma (HOG) local alrededor de cada uno de los
    17 keypoints anatómicos de la mano, y los concatena en un solo vector por
    imagen. Así el baseline usa, además del HOG global, la información de
    las articulaciones anotadas en los `*_rois.json`.
    """

    def __init__(
        self,
        patch_size: int = 64,
        resize_to: tuple = (32, 32),
        orientations: int = 9,
        pixels_per_cell: tuple = (8, 8),
        cells_per_block: tuple = (2, 2),
        n_keypoints: int = N_KEYPOINTS,
    ) -> None:
        self.patch_size = patch_size
        self.resize_to = resize_to
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.n_keypoints = n_keypoints

    def _patch(self, gray, x, y):
        h, w = gray.shape
        half = self.patch_size // 2
        x0 = int(np.clip(x - half, 0, max(0, w - self.patch_size)))
        y0 = int(np.clip(y - half, 0, max(0, h - self.patch_size)))
        patch = gray[y0:y0 + self.patch_size, x0:x0 + self.patch_size]
        pad_y = self.patch_size - patch.shape[0]
        pad_x = self.patch_size - patch.shape[1]
        if pad_y > 0 or pad_x > 0:
            patch = cv2.copyMakeBorder(patch, 0, max(pad_y, 0), 0, max(pad_x, 0), cv2.BORDER_REPLICATE)
        return cv2.resize(patch, self.resize_to)

    def __call__(
        self,
        Im_list,
        keypoints_list,
        save=None,
        split=None,
    ) -> np.ndarray:
        """
        Args:
            Im_list (list): imágenes (3 canales, como las devuelve cv2.imread).
            keypoints_list (list): por imagen, lista de 51 floats (x, y, v
                por cada uno de los 17 keypoints), en las coordenadas de esa
                misma imagen (ya ajustadas por `prepare_dataset.py`).
        """
        if save:
            path = os.path.join(
                save,
                f"{split}_kp_{self.patch_size}_{self.resize_to[0]}_{self.orientations}.pkl",
            )
            if os.path.exists(path):
                return read_pickle(path)

        kp_features = []
        for Im, kps in tqdm(list(zip(Im_list, keypoints_list)), desc="Extracting local keypoint HOG"):
            gray = cv2.cvtColor(Im, cv2.COLOR_RGB2GRAY)
            per_kp = []
            for i in range(self.n_keypoints):
                x, y = kps[3 * i], kps[3 * i + 1]
                patch = self._patch(gray, x, y)
                per_kp.append(
                    hog(
                        patch,
                        orientations=self.orientations,
                        pixels_per_cell=self.pixels_per_cell,
                        cells_per_block=self.cells_per_block,
                    )
                )
            kp_features.append(np.concatenate(per_kp))

        kp_features = np.array(kp_features)

        if save:
            if os.path.exists(save) == False:
                os.makedirs(save, exist_ok=True)
            write_pickle(kp_features, path)

        return kp_features
