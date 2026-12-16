from pathlib import Path

import joblib
import pandas as pd

from .config import OUT_DIR


class ArtifactStore:
    # guarda y carga todo lo que produce la experimentación para que la app no reentrene
    def __init__(self, out_dir=OUT_DIR):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @property
    def bundle_path(self):
        return self.out_dir / "bundle_app.joblib"

    def exists(self):
        return self.bundle_path.exists()

    def save_bundle(self, bundle):
        joblib.dump(bundle, self.bundle_path, compress=3)

    def load_bundle(self):
        return joblib.load(self.bundle_path)

    def save_table(self, name, df):
        df.to_csv(self.out_dir / f"{name}.csv", index=False)

    def load_table(self, name):
        return pd.read_csv(self.out_dir / f"{name}.csv")

    def save_text(self, name, text):
        (self.out_dir / name).write_text(text, encoding="utf-8")
