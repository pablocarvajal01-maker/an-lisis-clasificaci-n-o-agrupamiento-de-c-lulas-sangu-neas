import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import SEED


class PCAReducer(BaseEstimator, TransformerMixin):
    # estandariza y aplica pca; sirve para vectores de características y para píxeles
    def __init__(self, n_components=10, standardize=True, seed=SEED):
        self.n_components = n_components
        self.standardize = standardize
        self.seed = seed

    def _scale(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self.scaler_.transform(X) if self.scaler_ is not None else X

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.scaler_ = StandardScaler().fit(X) if self.standardize else None
        self.pca_ = PCA(n_components=self.n_components, random_state=self.seed).fit(self._scale(X))
        return self

    def transform(self, X):
        return self.pca_.transform(self._scale(X))

    def inverse_transform(self, Z):
        Xs = self.pca_.inverse_transform(Z)
        return self.scaler_.inverse_transform(Xs) if self.scaler_ is not None else Xs

    def _truncate(self, X, k):
        Z = self.transform(X)
        if k is not None:
            Z[:, k:] = 0.0
        return Z

    def reconstruct(self, X, k=None):
        return self.inverse_transform(self._truncate(X, k))

    def reconstruction_error(self, X, k=None):
        Xs = self._scale(X)
        rec = self.pca_.inverse_transform(self._truncate(X, k))
        return ((Xs - rec) ** 2).mean(axis=1)

    @property
    def explained_variance_ratio(self):
        return self.pca_.explained_variance_ratio_

    @property
    def cumulative_variance(self):
        return np.cumsum(self.pca_.explained_variance_ratio_)

    def components_for_variance(self, threshold):
        return int(np.searchsorted(self.cumulative_variance, threshold) + 1)

    def top_loadings(self, feature_names, pc=0, top=10):
        import pandas as pd
        w = self.pca_.components_[pc]
        order = np.argsort(-np.abs(w))[:top]
        return pd.DataFrame({
            "característica": [feature_names[i] for i in order],
            "carga": w[order],
        })
