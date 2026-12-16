import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import N_BOOTSTRAP, SEED
from .pca_pipeline import PCAReducer

NO_PCA = "Sin PCA"


def bootstrap_f1(y_true, y_pred, n_boot=N_BOOTSTRAP, seed=SEED):
    """Intervalo de confianza del 95 % para el F1 macro, remuestreando las predicciones
    (no reentrena). Muestra cuánto puede variar la métrica solo por el azar de la muestra.
    Vectorizado con NumPy: cuenta aciertos por clase y remuestreo con np.bincount."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    n_cls = int(max(y_true.max(), y_pred.max())) + 1
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    t, p = y_true[idx], y_pred[idx]
    off = (np.arange(n_boot) * n_cls)[:, None]
    size = n_boot * n_cls
    tp = np.bincount((off + t)[t == p], minlength=size).reshape(n_boot, n_cls)
    n_true = np.bincount((off + t).ravel(), minlength=size).reshape(n_boot, n_cls)
    n_pred = np.bincount((off + p).ravel(), minlength=size).reshape(n_boot, n_cls)
    denom = n_true + n_pred
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
    present = denom > 0
    scores = (f1 * present).sum(1) / present.sum(1)
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def pick_best(df, metric, size_col, tolerance):
    """Regla explícita de selección: entre las filas que quedan a menos de `tolerance`
    del mejor valor de `metric`, se elige la de menor `size_col` (la más simple).
    Así los empates no se resuelven al azar."""
    best = df[metric].max()
    cand = df[df[metric] >= best - tolerance]
    return cand.sort_values([size_col, metric], ascending=[True, False], kind="mergesort").iloc[0]


class ExperimentEvaluator:
    # arma pipelines con o sin PCA, los entrena y devuelve métricas comparables
    def __init__(self, seed=SEED, tolerance=0.01):
        self.seed = seed
        self.tolerance = tolerance
        self.factories = {
            "Regresión logística": lambda: LogisticRegression(max_iter=2000),
            "KNN (k=7)": lambda: KNeighborsClassifier(n_neighbors=7),
            "SVM (RBF)": lambda: CalibratedClassifierCV(SVC(kernel="rbf"), cv=3, ensemble=False),
            "Random Forest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed),
        }

    def build_pipeline(self, clf_name, k=None, standardize=True):
        if k:
            head = ("reducer", PCAReducer(k, standardize, self.seed))
        else:
            head = ("scaler", StandardScaler(with_std=standardize))
        return Pipeline([head, ("clf", self.factories[clf_name]())])

    def evaluate(self, data, clf_name, k=None, standardize=True):
        if k:
            k = int(min(k, data["X_train"].shape[1], data["X_train"].shape[0] - 1))
        pipe = self.build_pipeline(clf_name, k, standardize)
        t0 = time.perf_counter()
        pipe.fit(data["X_train"], data["y_train"])
        row = {
            "clasificador": clf_name,
            "k": float(k) if k else np.nan,
            "configuracion": f"PCA k={k}" if k else NO_PCA,
            "dimensiones": int(k) if k else int(data["X_train"].shape[1]),
            "varianza_acum": float(pipe.named_steps["reducer"].cumulative_variance[-1]) if k else 1.0,
            "tiempo_fit_s": time.perf_counter() - t0,
        }
        for split in ("val", "test"):
            pred = pipe.predict(data[f"X_{split}"])
            row[f"{split}_acc"] = accuracy_score(data[f"y_{split}"], pred)
            row[f"{split}_f1"] = f1_score(data[f"y_{split}"], pred, average="macro")
            lo, hi = bootstrap_f1(data[f"y_{split}"], pred)
            row[f"{split}_f1_ic_inf"], row[f"{split}_f1_ic_sup"] = lo, hi
        return row, pipe

    def sweep(self, data, clf_names, k_list, log=print):
        rows = []
        n, d = data["X_train"].shape
        # k debe ser menor que la dimensión original: con k = d, PCA solo rota los datos y no reduce nada
        ks = sorted({int(k) for k in k_list if k < min(d, n - 1)})
        for name in clf_names:
            for k in [None] + ks:
                row, _ = self.evaluate(data, name, k)
                rows.append(row)
                log(f"  {name:22s} {row['configuracion']:10s} val_f1={row['val_f1']:.3f} "
                    f"[{row['val_f1_ic_inf']:.3f}, {row['val_f1_ic_sup']:.3f}]")
        return pd.DataFrame(rows)

    def quick_score(self, X_tr, y_tr, X_va, y_va):
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_va)
        lo, hi = bootstrap_f1(y_va, pred)
        return {"val_acc": accuracy_score(y_va, pred), "val_f1": f1_score(y_va, pred, average="macro"),
                "val_f1_ic_inf": lo, "val_f1_ic_sup": hi}

    def select_final(self, sweep_df):
        """Elige la configuración final usando solo validación.
        Referencia: el mejor F1 de validación de TODO el barrido (con y sin PCA).
        Se elige, entre las configuraciones con PCA que quedan a menos de `tolerance`
        de esa referencia, la de menor k. Si ninguna con PCA llega, se toma la mejor con PCA
        y se informa la pérdida (decisión que debe justificarse en la app)."""
        best_all = sweep_df["val_f1"].max()
        pca = sweep_df[sweep_df["k"].notna()]
        cand = pca[pca["val_f1"] >= best_all - self.tolerance]
        if len(cand):
            row = cand.sort_values(["k", "val_f1"], ascending=[True, False], kind="mergesort").iloc[0]
            within = True
        else:
            row = pca.sort_values("val_f1", ascending=False, kind="mergesort").iloc[0]
            within = False
        best_row = sweep_df.sort_values("val_f1", ascending=False, kind="mergesort").iloc[0]
        info = {"mejor_global": best_row["clasificador"] + " · " + best_row["configuracion"],
                "mejor_global_val_f1": float(best_all), "dentro_tolerancia": within,
                "tolerancia": self.tolerance}
        return row["clasificador"], int(row["k"]), info

    def cross_validate(self, X, y, clf_name, k=None, folds=5):
        """Validación cruzada estratificada (F1 macro) sobre entrenamiento + validación,
        para confirmar que la diferencia con y sin PCA no depende de una sola partición."""
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=self.seed)
        scores = cross_val_score(self.build_pipeline(clf_name, k), X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
        return scores

    def class_report(self, y_true, y_pred, names):
        rep = classification_report(y_true, y_pred, target_names=names, output_dict=True, zero_division=0)
        df = pd.DataFrame(rep).T.loc[names].reset_index()
        df.columns = ["clase", "precision", "recall", "f1", "soporte"]
        return df

    @staticmethod
    def top_confusions(cm, names, top=5):
        """Pares (real -> predicha) más confundidos, como % de la clase real."""
        cm = np.asarray(cm, dtype=float)
        rate = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        np.fill_diagonal(rate, 0)
        order = np.dstack(np.unravel_index(np.argsort(-rate, axis=None), rate.shape))[0][:top]
        return pd.DataFrame([{"real": names[i], "predicha": names[j], "porcentaje": rate[i, j],
                              "casos": int(cm[i, j])} for i, j in order if rate[i, j] > 0])
