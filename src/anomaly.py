import numpy as np
import pandas as pd
from skimage import filters
from sklearn.metrics import roc_auc_score

from .config import SEED


class AnomalyEvaluator:
    """Evalúa la alerta de 'imagen atípica' (error de reconstrucción del PCA sobre píxeles).
    Como no hay un conjunto real de imágenes anómalas, se generan versiones alteradas del
    conjunto de prueba que representan fallas típicas de captura. Una buena alerta debe dar
    error alto en esas imágenes y bajo en las imágenes normales."""

    CORRUPTIONS = ("Ruido fuerte", "Desenfoque", "Colores invertidos", "Sobreexposición", "Oclusión")

    def __init__(self, seed=SEED):
        self.seed = seed

    def corrupt(self, images, kind):
        rng = np.random.default_rng(self.seed)
        x = images.astype(np.float32) / 255.0
        if kind == "Ruido fuerte":
            x = x + rng.normal(0, 0.15, x.shape)
        elif kind == "Desenfoque":
            x = np.stack([filters.gaussian(im, sigma=3, channel_axis=-1) for im in x])
        elif kind == "Colores invertidos":
            x = 1.0 - x
        elif kind == "Sobreexposición":
            x = np.power(np.clip(x, 0, 1), 0.35)
        elif kind == "Oclusión":
            x = x.copy()
            s = x.shape[1]
            w = int(s * 0.45)
            for im in x:
                r, c = rng.integers(0, s - w, 2)
                im[r:r + w, c:c + w] = 0.0
        return (np.clip(x, 0, 1) * 255).astype(np.uint8)

    def evaluate(self, err_normal, err_by_kind, threshold):
        """err_normal: errores de imágenes de prueba sin alterar.
        err_by_kind: {tipo: errores de las imágenes alteradas}.
        threshold: umbral de alerta (percentil del error en entrenamiento)."""
        rows = []
        for kind, err in err_by_kind.items():
            y = np.r_[np.zeros(len(err_normal)), np.ones(len(err))]
            s = np.r_[err_normal, err]
            rows.append({"alteración": kind, "AUC": roc_auc_score(y, s),
                         "detección": float((err > threshold).mean()),
                         "error_medio": float(err.mean())})
        df = pd.DataFrame(rows)
        false_alarm = float((err_normal > threshold).mean())
        return df, false_alarm
