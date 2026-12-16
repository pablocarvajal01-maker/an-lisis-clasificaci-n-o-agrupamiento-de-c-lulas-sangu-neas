import numpy as np
from PIL import Image

from .features import FeatureExtractor
from .preprocessing import ImagePreprocessor


class InferenceService:
    # toda la logica que usa la app; la interfaz no toca sklearn directamente
    def __init__(self, bundle):
        self.bundle = bundle
        self.preprocessor = ImagePreprocessor(**bundle["prep_params"])
        self.extractor = FeatureExtractor(groups=bundle["groups"])
        self.feature_cols = bundle["feature_cols"]
        self.class_names = bundle["label_names"]
        self.img_size = bundle["img_size"]
        self.ks = sorted(bundle["by_k"])

    def prepare_upload(self, pil_img):
        img = pil_img.convert("RGB").resize((self.img_size, self.img_size), Image.LANCZOS)
        return np.asarray(img, dtype=np.uint8)

    def features(self, images):
        prep = self.preprocessor.transform(images)
        return self.extractor.transform(prep)[self.feature_cols], prep

    def pipeline(self, k):
        return self.bundle["by_k"][k]["pipeline"]

    def reducer(self, k):
        return self.pipeline(k).named_steps["reducer"]

    def predict(self, feats, k):
        proba = self.pipeline(k).predict_proba(feats.to_numpy())[0]
        return int(np.argmax(proba)), proba

    def project(self, feats, k):
        return self.reducer(k).transform(feats.to_numpy())

    def neighbors(self, feats, k, n=5):
        red = self.reducer(k)
        z = red.transform(feats.to_numpy())
        pool = red.transform(self.bundle["pool_features"].to_numpy())
        dist = np.linalg.norm(pool - z, axis=1)
        idx = np.argsort(dist)[:n]
        return idx, dist[idx]

    def _gray_vector(self, prep):
        return prep["gray"].reshape(len(prep["gray"]), -1)

    def reconstruct(self, prep, k):
        v = self._gray_vector(prep)
        pca = self.bundle["img_pca"]
        rec = pca.reconstruct(v, k)[0].reshape(prep["gray"].shape[1:])
        return np.clip(rec, 0, 1), float(pca.reconstruction_error(v, k)[0])

    def anomaly(self, prep):
        """Error de reconstrucción de la imagen, su percentil frente a entrenamiento y si
        supera el umbral de alerta fijado en la experimentación."""
        err = self.bundle["img_pca"].reconstruction_error(self._gray_vector(prep), self.bundle["anomaly_k"])[0]
        pct = float((self.bundle["err_train"] < err).mean())
        thr = self.bundle.get("anomaly_threshold", float(np.percentile(self.bundle["err_train"], 99)))
        return float(err), pct, bool(err > thr)
