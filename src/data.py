import shutil
import urllib.request
from pathlib import Path

import numpy as np

from .config import CLASS_NAMES, DATA_DIR, IMG_SIZE, SAMPLES, SEED

ZENODO = "https://zenodo.org/records/10519652/files/{name}?download=1"


class DatasetLoader:
    # carga BloodMNIST desde el npz oficial, sin depender de torch ni de medmnist
    def __init__(self, size=IMG_SIZE, root=DATA_DIR, seed=SEED):
        self.size = size
        self.root = Path(root)
        self.seed = seed

    @property
    def filename(self):
        return "bloodmnist.npz" if self.size == 28 else f"bloodmnist_{self.size}.npz"

    @property
    def path(self):
        return self.root / self.filename

    def download(self):
        self.root.mkdir(parents=True, exist_ok=True)
        url = ZENODO.format(name=self.filename)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(self.path, "wb") as f:
                shutil.copyfileobj(r, f)
        except Exception as exc:
            self.path.unlink(missing_ok=True)
            raise RuntimeError(
                f"No se pudo descargar {url}. Bajalo a mano desde https://medmnist.com/ "
                f"y dejalo como {self.path}"
            ) from exc

    def load_full(self):
        if not self.path.exists():
            self.download()
        z = np.load(self.path)
        return {
            s: (z[f"{s}_images"], z[f"{s}_labels"].reshape(-1).astype(int))
            for s in ("train", "val", "test")
        }

    def balanced_subset(self, images, labels, n):
        rng = np.random.default_rng(self.seed)
        classes = np.unique(labels)
        per_class = n // len(classes)
        idx = []
        for c in classes:
            ci = np.flatnonzero(labels == c)
            idx.extend(rng.choice(ci, size=min(per_class, len(ci)), replace=False))
        idx = np.array(idx)
        rng.shuffle(idx)
        return images[idx], labels[idx]

    def load_subset(self, samples=SAMPLES, synthetic=False):
        if synthetic:
            return self.synthetic(samples)
        full = self.load_full()
        return {s: self.balanced_subset(*full[s], samples[s]) for s in samples}

    def synthetic(self, samples=SAMPLES):
        # células falsas para probar el pipeline sin descargar nada
        rng = np.random.default_rng(self.seed)
        s = self.size
        yy, xx = np.mgrid[0:s, 0:s]
        nuc_colors = np.array([
            [.35, .2, .6], [.5, .2, .55], [.3, .15, .5], [.45, .3, .6],
            [.25, .2, .55], [.55, .4, .7], [.5, .3, .6], [.7, .5, .7],
        ])
        out = {}
        for split, n in samples.items():
            per_class = n // len(CLASS_NAMES)
            imgs, labels = [], []
            for c in range(len(CLASS_NAMES)):
                for _ in range(per_class):
                    img = np.ones((s, s, 3)) * np.array([.93, .8, .85])
                    cx, cy = s / 2 + rng.normal(0, s * .04, 2)
                    r = s * (.18 + .035 * (c % 4)) * rng.uniform(.9, 1.1)
                    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                    img[d2 < r ** 2] = [.85, .65, .8]
                    img[d2 < (r * (.35 + .07 * (c // 2))) ** 2] = nuc_colors[c]
                    img += rng.normal(0, .03, img.shape)
                    imgs.append((np.clip(img, 0, 1) * 255).astype(np.uint8))
                    labels.append(c)
            idx = rng.permutation(len(labels))
            out[split] = (np.stack(imgs)[idx], np.array(labels)[idx])
        return out
