import argparse
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import skimage
import sklearn
from sklearn.metrics import confusion_matrix

from src import config as C
from src.anomaly import AnomalyEvaluator
from src.artifacts import ArtifactStore
from src.data import DatasetLoader
from src.evaluator import ExperimentEvaluator, pick_best
from src.features import GROUPS, FeatureExtractor, class_feature_stats
from src.pca_pipeline import PCAReducer
from src.preprocessing import ImagePreprocessor

LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


def to_data(feats, labels, cols):
    d = {}
    for s in ("train", "val", "test"):
        d[f"X_{s}"] = feats[s][cols].to_numpy()
        d[f"y_{s}"] = labels[s]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="datos sintéticos para probar sin descargar")
    ap.add_argument("--quick", action="store_true", help="corrida reducida para depurar")
    ap.add_argument("--size", type=int, default=C.IMG_SIZE)
    ap.add_argument("--full", action="store_true", help="usa todas las imágenes de BloodMNIST (más lento)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    samples = {"train": 800, "val": 240, "test": 240} if args.quick else C.SAMPLES
    if args.full and not args.synthetic:
        samples = {"train": 10**9, "val": 10**9, "test": 10**9}   # balanced_subset toma lo disponible
    k_list = [2, 5, 10, 20] if args.quick else C.K_LIST
    store = ArtifactStore()
    ev = ExperimentEvaluator(tolerance=C.TOLERANCE)

    log("=== Entorno de ejecucion ===")
    log(f"fecha: {datetime.now():%Y-%m-%d %H:%M:%S}")
    log(f"host: {platform.node()}")
    log(f"sistema: {platform.platform()}")
    log(f"cpus: {os.cpu_count()}")
    log(f"python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} "
        f"| sklearn {sklearn.__version__} | skimage {skimage.__version__}")
    log(f"datos sinteticos: {args.synthetic} | tamaño imagen: {args.size} | muestras: {'todas' if args.full and not args.synthetic else samples}")
    log(f"entorno declarado: {C.ENTORNO_EXPERIMENTOS}")

    # 1 datos
    loader = DatasetLoader(size=args.size)
    splits = loader.load_subset(samples, synthetic=args.synthetic)
    labels = {s: splits[s][1] for s in splits}
    summary = pd.DataFrame(
        [{"split": s, "n": len(labels[s]), **{n: int((labels[s] == i).sum()) for i, n in enumerate(C.CLASS_NAMES)}}
         for s in splits]
    )
    log("\n=== Datos ===")
    log(summary.to_string(index=False))

    # 2 comparacion de preprocesamiento
    log("\n=== Experimento 1: preprocesamiento ===")
    # complejidad: número de operaciones extra; se usa para desempatar (gana la más simple)
    complexity = {"Base": 0, "Suavizado gaussiano (σ=1)": 1, "CLAHE": 1, "Suavizado + CLAHE": 2}
    variants = {
        "Base": dict(smooth_sigma=0.0, equalize=False),
        "Suavizado gaussiano (σ=1)": dict(smooth_sigma=1.0, equalize=False),
        "CLAHE": dict(smooth_sigma=0.0, equalize=True),
        "Suavizado + CLAHE": dict(smooth_sigma=1.0, equalize=True),
    }
    feats_by_variant, rows = {}, []
    for name, params in variants.items():
        t0 = time.perf_counter()
        pre, ext = ImagePreprocessor(**params), FeatureExtractor(GROUPS)
        feats = {s: ext.transform(pre.transform(splits[s][0])) for s in splits}
        t_ext = time.perf_counter() - t0
        score = ev.quick_score(feats["train"].to_numpy(), labels["train"], feats["val"].to_numpy(), labels["val"])
        feats_by_variant[name] = feats
        rows.append({"preprocesamiento": name, **params, "complejidad": complexity[name],
                     "n_características": feats["train"].shape[1],
                     **score, "tiempo_extraccion_s": t_ext})
        log(f"  {name:28s} val_f1={score['val_f1']:.3f} ({t_ext:.1f}s)")
    df_prep = pd.DataFrame(rows)
    best_prep = pick_best(df_prep, "val_f1", "complejidad", C.TOLERANCE)["preprocesamiento"]
    prep_params = variants[best_prep]
    feats = feats_by_variant[best_prep]
    log(f"  -> preprocesamiento elegido: {best_prep} (el más simple a menos de {C.TOLERANCE} del mejor F1)")

    # 3 ablacion de grupos de caracteristicas
    log("\n=== Experimento 2: grupos de características ===")
    cols_all = list(feats["train"].columns)
    sets = {"Todas": GROUPS}
    sets.update({f"Solo {g}": (g,) for g in GROUPS})
    sets.update({f"Sin {g}": tuple(x for x in GROUPS if x != g) for g in GROUPS})
    rows = []
    for name, gs in sets.items():
        cols = FeatureExtractor.columns_for(cols_all, gs)
        score = ev.quick_score(feats["train"][cols].to_numpy(), labels["train"],
                               feats["val"][cols].to_numpy(), labels["val"])
        rows.append({"conjunto": name, "grupos": ", ".join(gs), "n_características": len(cols), **score})
        log(f"  {name:14s} d={len(cols):4d} val_f1={score['val_f1']:.3f}")
    df_abl = pd.DataFrame(rows)
    # tolerancia menor que en el resto: solo se prefiere un conjunto más chico si es prácticamente igual
    best_row = pick_best(df_abl, "val_f1", "n_características", C.TOLERANCE / 2)
    best_groups = tuple(best_row["grupos"].split(", "))
    feature_cols = FeatureExtractor.columns_for(cols_all, best_groups)
    log(f"  -> conjunto elegido: {best_row['conjunto']} ({len(feature_cols)} características)")

    # 4 barrido clasificador x k
    log("\n=== Experimento 3: clasificador x componentes PCA ===")
    data = to_data(feats, labels, feature_cols)
    df_sweep = ev.sweep(data, list(ev.factories), k_list, log=log)
    final_clf, final_k, sel_info = ev.select_final(df_sweep)
    log(f"  -> configuración final: {final_clf} con PCA k={final_k} | mejor global: {sel_info['mejor_global']} "
        f"(F1 {sel_info['mejor_global_val_f1']:.3f}) | dentro de tolerancia: {sel_info['dentro_tolerancia']}")

    # validación cruzada del clasificador final, con y sin PCA (entrenamiento + validación)
    log("\n=== Validación cruzada del modelo final (5 particiones) ===")
    X_tv = np.vstack([data["X_train"], data["X_val"]])
    y_tv = np.concatenate([data["y_train"], data["y_val"]])
    cv_rows = []
    for k_cv in (None, final_k):
        sc = ev.cross_validate(X_tv, y_tv, final_clf, k_cv, folds=C.CV_FOLDS)
        cv_rows.append({"configuracion": "Sin PCA" if k_cv is None else f"PCA k={k_cv}",
                        "f1_medio": sc.mean(), "f1_desv": sc.std(ddof=1),
                        **{f"particion_{i + 1}": v for i, v in enumerate(sc)}})
        log(f"  {cv_rows[-1]['configuracion']:10s} F1 = {sc.mean():.3f} ± {sc.std(ddof=1):.3f}")
    df_cv = pd.DataFrame(cv_rows)

    # 5 baseline con pixeles
    log("\n=== Experimento 4: PCA directo sobre pixeles (baseline) ===")
    pre = ImagePreprocessor(**prep_params)
    prep_all = {s: pre.transform(splits[s][0]) for s in splits}
    pix = {s: prep_all[s]["gray"].reshape(len(labels[s]), -1) for s in splits}
    pix_data = {**{f"X_{s}": pix[s] for s in splits}, **{f"y_{s}": labels[s] for s in splits}}
    rows = []
    for k in [10, 30, 50]:
        row, _ = ev.evaluate(pix_data, "Regresión logística", k, standardize=False)
        row["representación"] = "Píxeles en gris"
        rows.append(row)
        log(f"  pixeles + PCA k={int(row['k'])} val_f1={row['val_f1']:.3f}")
    df_pix = pd.DataFrame(rows)

    # 6 modelos finales por k
    log("\n=== Modelos finales por k ===")
    by_k = {}
    for k in sorted(df_sweep['k'].dropna().astype(int).unique()):
        row, pipe = ev.evaluate(data, final_clf, k)
        pred = pipe.predict(data["X_test"])
        by_k[int(row["k"])] = {
            "pipeline": pipe, "test_pred": pred,
            "cm": confusion_matrix(data["y_test"], pred, labels=range(len(C.CLASS_NAMES))),
            "val_f1": row["val_f1"], "test_f1": row["test_f1"], "test_acc": row["test_acc"],
            "varianza_acum": row["varianza_acum"],
            "test_f1_ic": (row["test_f1_ic_inf"], row["test_f1_ic_sup"]),
        }
    final_row = by_k[final_k]
    report = ev.class_report(data["y_test"], final_row["test_pred"], C.CLASS_NAMES)
    log(report.to_string(index=False))
    confusions = ev.top_confusions(final_row["cm"], C.CLASS_NAMES)
    log("Confusiones más frecuentes:\n" + confusions.to_string(index=False))

    # análisis por clase con Pandas (características interpretables, entrenamiento)
    stats_cls, separ = class_feature_stats(feats["train"], labels["train"], C.CLASS_NAMES)
    log("Características que más separan las clases:\n" + separ.head(8).to_string(index=False))

    # 7 pca sobre imagenes: eigencells, reconstruccion y anomalias
    log("\n=== PCA sobre imágenes ===")
    n_img = min(C.N_IMG_COMPONENTS, len(labels["train"]) - 1)
    img_pca = PCAReducer(n_img, standardize=False).fit(pix["train"])
    err_train = img_pca.reconstruction_error(pix["train"], C.ANOMALY_K)
    ks_rec = [k for k in (1, 2, 5, 10, 20, 30, 50, n_img) if k <= n_img]
    df_rec = pd.DataFrame({"k": ks_rec, "mse_test": [float(img_pca.reconstruction_error(pix["test"], k).mean()) for k in ks_rec],
                           "varianza_acum": [float(img_pca.cumulative_variance[k - 1]) for k in ks_rec]})
    log(df_rec.to_string(index=False))

    # evaluación de la alerta de imagen atípica con imágenes alteradas
    log("\n=== Evaluación de la detección de imágenes atípicas ===")
    threshold = float(np.percentile(err_train, C.ANOMALY_PERCENTILE))
    an = AnomalyEvaluator()
    err_test = img_pca.reconstruction_error(pix["test"], C.ANOMALY_K)
    err_alt = {}
    for kind in an.CORRUPTIONS:
        alt = an.corrupt(splits["test"][0], kind)
        g = pre.transform(alt)["gray"].reshape(len(alt), -1)
        err_alt[kind] = img_pca.reconstruction_error(g, C.ANOMALY_K)
    df_anom, false_alarm = an.evaluate(err_test, err_alt, threshold)
    log(df_anom.to_string(index=False))
    log(f"falsas alarmas en imágenes normales de prueba: {false_alarm:.1%} (umbral = percentil {C.ANOMALY_PERCENTILE})")

    # 8 guardar todo
    pool_idx = np.concatenate([np.flatnonzero(labels["train"] == c)[: C.POOL_SIZE // len(C.CLASS_NAMES)]
                               for c in range(len(C.CLASS_NAMES))])
    bundle = {
        "label_names": C.CLASS_NAMES, "img_size": args.size, "synthetic": args.synthetic,
        "prep_params": prep_params, "groups": best_groups, "feature_cols": feature_cols,
        "final": {"clf": final_clf, "k": final_k, "val_f1": final_row["val_f1"],
                  "test_f1": final_row["test_f1"], "test_acc": final_row["test_acc"],
                  "varianza_acum": final_row["varianza_acum"], "test_f1_ic": final_row["test_f1_ic"]},
        "by_k": by_k,
        "test_images": splits["test"][0], "test_labels": labels["test"], "test_features": feats["test"][feature_cols],
        "pool_images": splits["train"][0][pool_idx], "pool_labels": labels["train"][pool_idx],
        "pool_features": feats["train"][feature_cols].iloc[pool_idx].reset_index(drop=True),
        "img_pca": img_pca, "anomaly_k": C.ANOMALY_K, "err_train": err_train,
        "anomaly_threshold": threshold, "anomaly_percentile": C.ANOMALY_PERCENTILE, "false_alarm": false_alarm,
        "selection": sel_info,
        "run_info": {"host": platform.node(), "fecha": f"{datetime.now():%Y-%m-%d %H:%M}", "cpus": os.cpu_count(),
                     "sistema": platform.platform(), "python": platform.python_version(),
                     "entorno": C.ENTORNO_EXPERIMENTOS, "muestras": "todas" if args.full and not args.synthetic else samples,
                     "tiempo_total_s": None},
    }
    bundle["run_info"]["tiempo_total_s"] = round(time.perf_counter() - t_start, 1)
    store.save_bundle(bundle)
    for name, df in [("prep_comparison", df_prep), ("feature_ablation", df_abl), ("classifier_pca_sweep", df_sweep),
                     ("pixel_baseline", df_pix), ("reconstruction_curve", df_rec), ("data_summary", summary),
                     ("class_report", report), ("cv_final", df_cv), ("top_confusions", confusions),
                     ("class_feature_stats", stats_cls), ("feature_separability", separ), ("anomaly_eval", df_anom)]:
        store.save_table(name, df)
    log(f"\nTiempo total: {time.perf_counter() - t_start:.1f}s")
    store.save_text("run_log.txt", "\n".join(LOG))
    log(f"Listo. Artefactos en {store.out_dir}")


if __name__ == "__main__":
    main()
