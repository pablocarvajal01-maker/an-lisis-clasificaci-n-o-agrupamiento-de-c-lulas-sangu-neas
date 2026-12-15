from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.feature import local_binary_pattern
from skimage.filters import sobel


class FeatureExtractor:
    """Extrae descriptores de color, bordes y textura de imagenes celulares"""

    def __init__(self, lbp_points: int = 8, lbp_radius: float = 1.0) -> None:
        self.lbp_points = lbp_points
        self.lbp_radius = lbp_radius

    def extract_single_vector(
        self,
        rgb_img: np.ndarray,
        gray_img: np.ndarray,
        green_img: np.ndarray,
    ) -> np.ndarray:
        """Devuelve un vector 1D de caracteristicas para una imagen"""
        feats: list[float] = []

        # 1. Media y desviacion estandar por canal RGB 
        for c in range(3):
            ch = rgb_img[..., c]
            feats.append(float(np.mean(ch)))
            feats.append(float(np.std(ch)))

        # 2. Cuantiles del canal verde (5 valores)
        feats.extend(
            [float(v) for v in np.percentile(green_img, [10, 25, 50, 75, 90])]
        )

        # 3. Magnitud de bordes con operador Sobel 3 valores
        edges = sobel(gray_img)
        feats.extend(
            [
                float(np.mean(edges)),
                float(np.std(edges)),
                float(np.percentile(edges, 90)),
            ]
        )

        # 4. Histograma normalizado de textura sobre escala de grises
        gray_uint8 = np.clip(gray_img * 255.0, 0, 255).astype(np.uint8)
        lbp = local_binary_pattern(
            gray_uint8,
            P=self.lbp_points,
            R=self.lbp_radius,
            method="uniform",
        )
        n_bins = self.lbp_points + 2
        hist, _ = np.histogram(
            lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True
        )
        feats.extend([float(x) for x in hist])

        return np.array(feats, dtype=np.float32)

    def build_feature_dataframe(
        self,
        preprocessed: dict[str, np.ndarray],
        labels: np.ndarray,
    ) -> pd.DataFrame:
        """Construye un DataFrame con todas las caracteristicas y la etiqueta"""
        rgb_batch = preprocessed["rgb_norm"]
        gray_batch = preprocessed["gray"]
        green_batch = preprocessed["green"]

        vectors = [
            self.extract_single_vector(rgb_batch[i], gray_batch[i], green_batch[i])
            for i in range(len(labels))
        ]
        X = np.vstack(vectors)

        n_rgb = 6
        n_green = 5
        n_edges = 3
        n_lbp = X.shape[1] - (n_rgb + n_green + n_edges)

        col_names = (
            [f"rgb_mean_c{i}" for i in range(3)]
            + [f"rgb_std_c{i}" for i in range(3)]
            + [f"green_p{p}" for p in [10, 25, 50, 75, 90]]
            + ["sobel_mean", "sobel_std", "sobel_p90"]
            + [f"lbp_bin_{i}" for i in range(n_lbp)]
        )

        df = pd.DataFrame(X, columns=col_names)
        df["label"] = labels
        return df