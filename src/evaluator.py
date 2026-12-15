from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler


class ExperimentEvaluator:
    """Evalua configuraciones con y sin PCA y distintos numeros de componentes"""

    def __init__(self, max_iter: int = 500) -> None:
        self.max_iter = max_iter

    def evaluate_configurations(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        component_list: list[int],
    ) -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]]]:
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test)

        rows: list[dict[str, float | int | str]] = []
        artifacts_by_k: dict[int, dict[str, np.ndarray]] = {}

        # Baseline sin PCA
        clf_base = LogisticRegression(max_iter=self.max_iter)
        clf_base.fit(X_train_s, y_train)
        val_pred_base = clf_base.predict(X_val_s)
        test_pred_base = clf_base.predict(X_test_s)

        rows.append(
            {
                "configuracion": "Sin PCA (todas las caracteristicas)",
                "n_componentes": X_train.shape[1],
                "varianza_explicada_acum": 1.0,
                "val_accuracy": float(accuracy_score(y_val, val_pred_base)),
                "test_accuracy": float(accuracy_score(y_test, test_pred_base)),
                "test_f1_macro": float(
                    f1_score(y_test, test_pred_base, average="macro", zero_division=0)
                ),
            }
        )

        max_k = min(X_train_s.shape[1], X_train_s.shape[0] - 1)
        valid_ks = sorted({k for k in component_list if 1 <= k <= max_k})

        for k in valid_ks:
            pca = PCA(n_components=k, random_state=42)
            Z_train = pca.fit_transform(X_train_s)
            Z_val = pca.transform(X_val_s)
            Z_test = pca.transform(X_test_s)

            clf = LogisticRegression(max_iter=self.max_iter)
            clf.fit(Z_train, y_train)

            val_pred = clf.predict(Z_val)
            test_pred = clf.predict(Z_test)
            test_proba = clf.predict_proba(Z_test)
            cm = confusion_matrix(y_test, test_pred)

            rows.append(
                {
                    "configuracion": f"Con PCA (k={k})",
                    "n_componentes": int(k),
                    "varianza_explicada_acum": float(
                        np.sum(pca.explained_variance_ratio_)
                    ),
                    "val_accuracy": float(accuracy_score(y_val, val_pred)),
                    "test_accuracy": float(accuracy_score(y_test, test_pred)),
                    "test_f1_macro": float(
                        f1_score(y_test, test_pred, average="macro", zero_division=0)
                    ),
                }
            )

            artifacts_by_k[k] = {
                "Z_train": Z_train,
                "Z_test": Z_test,
                "test_pred": test_pred,
                "test_proba": test_proba,
                "confusion_matrix": cm,
                "explained_variance_ratio": pca.explained_variance_ratio_,
                "cumulative_variance": np.cumsum(pca.explained_variance_ratio_),
            }

        return pd.DataFrame(rows), artifacts_by_k