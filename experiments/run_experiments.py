from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
from medmnist import BloodMNIST
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.evaluator import ExperimentEvaluator
from src.features import FeatureExtractor
from src.preprocessing import ImagePreprocessor


def main() -> None:
    out_dir = ROOT / "models_outputs"
    assets_dir = ROOT / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    info_train = BloodMNIST(split="train", download=True, root=str(ROOT / "data"))
    label_names = {int(k): v for k, v in info_train.info["label"].items()}

    preprocessor = ImagePreprocessor(
        max_samples_per_split={"train": 1600, "val": 400, "test": 400},
        smooth_sigma=0.0,
        data_root=str(ROOT / "data"),
    )
    splits = preprocessor.load_bloodmnist_subset()

    prep_train = preprocessor.preprocess_batch(splits["train"][0])
    prep_val = preprocessor.preprocess_batch(splits["val"][0])
    prep_test = preprocessor.preprocess_batch(splits["test"][0])

    extractor = FeatureExtractor(lbp_points=8, lbp_radius=1.0)
    df_train = extractor.build_feature_dataframe(prep_train, splits["train"][1])
    df_val = extractor.build_feature_dataframe(prep_val, splits["val"][1])
    df_test = extractor.build_feature_dataframe(prep_test, splits["test"][1])

    feature_cols = [c for c in df_train.columns if c != "label"]
    X_train, y_train = df_train[feature_cols].to_numpy(), df_train["label"].to_numpy()
    X_val, y_val = df_val[feature_cols].to_numpy(), df_val["label"].to_numpy()
    X_test, y_test = df_test[feature_cols].to_numpy(), df_test["label"].to_numpy()

    component_candidates = [3, 5, 10, 15, 20]
    evaluator = ExperimentEvaluator(max_iter=500)
    df_results, artifacts_by_k = evaluator.evaluate_configurations(
        X_train, y_train, X_val, y_val, X_test, y_test, component_candidates
    )

    # Elegir mejor k según val_accuracy (con desempate por menor numero de componentes)
    pca_rows = df_results[df_results["configuracion"] != "Sin PCA (todas las caracteristicas)"].copy()
    best_row = pca_rows.sort_values(
        by=["val_accuracy", "n_componentes"], ascending=[False, True]
    ).iloc[0]
    best_k = int(best_row["n_componentes"])

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    pca_best = PCA(n_components=best_k, random_state=42)
    Z_train_best = pca_best.fit_transform(X_train_s)
    Z_test_best = pca_best.transform(X_test_s)

    clf_best = LogisticRegression(max_iter=500)
    clf_best.fit(Z_train_best, y_train)

    # Grafico de varianza explicada acumulada
    fig, ax = plt.subplots(figsize=(6, 4))
    cum_var = np.cumsum(pca_best.explained_variance_ratio_)
    ax.plot(range(1, best_k + 1), cum_var, marker="o")
    ax.set_xlabel("Numero de componentes principales (k)")
    ax.set_ylabel("Varianza explicada acumulada")
    ax.set_title(f"Varianza explicada por PCA (k={best_k})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(assets_dir / "varianza_pca.png", dpi=150)
    plt.close(fig)

    df_results.to_csv(out_dir / "resultados_experimentos.csv", index=False)
    df_test.to_csv(out_dir / "caracteristicas_test.csv", index=False)

    bundle = {
        "label_names": label_names,
        "feature_cols": feature_cols,
        "best_k": best_k,
        "scaler": scaler,
        "pca": pca_best,
        "clf": clf_best,
        "test_rgb": splits["test"][0],
        "test_gray": prep_test["gray"],
        "test_green": prep_test["green"],
        "test_labels": y_test,
        "test_features": X_test,
        "Z_test": Z_test_best,
        "Z_train": Z_train_best,
        "train_labels": y_train,
        "artifacts_by_k": artifacts_by_k,
    }
    joblib.dump(bundle, out_dir / "bundle_app.joblib")

    print("Experimentacion completada. Mejor k:", best_k)
    print(df_results.to_string(index=False))


if __name__ == "__main__":
    main()