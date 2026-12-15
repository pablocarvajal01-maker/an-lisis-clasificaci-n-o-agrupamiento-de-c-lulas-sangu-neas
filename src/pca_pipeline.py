from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class PCAReducer:
    """Estandariza características y aplica PCA"""

    def __init__(self, n_components: int | float = 10) -> None:
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=42)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.fit_transform(X)
        return self.pca.fit_transform(X_scaled)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled)

    def explained_variance_summary(self) -> dict[str, np.ndarray]:
        evr = self.pca.explained_variance_ratio_
        return {
            "explained_variance_ratio": evr,
            "cumulative_variance": np.cumsum(evr),
            "n_components_actual": np.array([self.pca.n_components_]),
        }