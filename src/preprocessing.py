from __future__ import annotations

import numpy as np
from medmnist import BloodMNIST
from skimage.filters import gaussian


class ImagePreprocessor:
    """Carga y preprocesa imágenes celulares en arreglos NumPy"""

    def __init__(
        self,
        max_samples_per_split: dict[str, int] | None = None,
        smooth_sigma: float = 0.0,
        data_root: str = "./data",
    ) -> None:
        self.max_samples_per_split = max_samples_per_split or {
            "train": 1600,
            "val": 400,
            "test": 400,
        }
        self.smooth_sigma = smooth_sigma
        self.data_root = data_root

    def load_bloodmnist_subset(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Descarga o carga BloodMNIST y toma un subconjunto balanceado por split"""
        splits_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for split, limit in self.max_samples_per_split.items():
            dataset = BloodMNIST(split=split, download=True, root=self.data_root)
            images = dataset.imgs  # (N, 28, 28, 3)
            labels = dataset.labels.squeeze().astype(int)

            if limit is not None and limit < len(images):
                rng = np.random.default_rng(42)
                unique_classes = np.unique(labels)
                per_class = max(1, limit // len(unique_classes))
                selected_idx: list[int] = []

                for cls in unique_classes:
                    cls_idx = np.where(labels == cls)[0]
                    take = min(per_class, len(cls_idx))
                    chosen = rng.choice(cls_idx, size=take, replace=False)
                    selected_idx.extend(chosen.tolist())

                idx_arr = np.array(selected_idx)
                rng.shuffle(idx_arr)
                images = images[idx_arr]
                labels = labels[idx_arr]

            splits_data[split] = (images, labels)

        return splits_data

    def preprocess_batch(self, images: np.ndarray) -> dict[str, np.ndarray]:
        """Normaliza imágenes [0, 1] y genera versiones en escala de grises y canal verde"""
        imgs_float = images.astype(np.float32) / 255.0

        if self.smooth_sigma > 0:
            imgs_float = np.array(
                [
                    gaussian(img, sigma=self.smooth_sigma, channel_axis=-1)
                    for img in imgs_float
                ],
                dtype=np.float32,
            )

        # Luminancia / escala de grises estándar 
        gray = (
            0.299 * imgs_float[..., 0]
            + 0.587 * imgs_float[..., 1]
            + 0.114 * imgs_float[..., 2]
        ).astype(np.float32)

        green_channel = imgs_float[..., 1].astype(np.float32)

        return {
            "rgb_norm": imgs_float,
            "gray": gray,
            "green": green_channel,
        }