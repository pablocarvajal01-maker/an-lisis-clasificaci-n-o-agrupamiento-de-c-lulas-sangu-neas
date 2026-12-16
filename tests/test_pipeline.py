import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.anomaly import AnomalyEvaluator
from src.data import DatasetLoader
from src.evaluator import ExperimentEvaluator, bootstrap_f1, pick_best
from src.features import GROUPS, FeatureExtractor, class_feature_stats
from src.pca_pipeline import PCAReducer
from src.preprocessing import ImagePreprocessor

SAMPLES = {"train": 160, "val": 80, "test": 80}


@pytest.fixture(scope="module")
def feats():
    sp = DatasetLoader().load_subset(SAMPLES, synthetic=True)
    prep = ImagePreprocessor().transform(sp["train"][0])
    return sp, prep, FeatureExtractor(GROUPS).transform(prep)


def test_subset_is_balanced():
    _, y = DatasetLoader().load_subset(SAMPLES, synthetic=True)["train"]
    assert np.bincount(y).tolist() == [20] * 8


def test_preprocessing_ranges(feats):
    _, prep, _ = feats
    assert prep["gray"].shape == (160, 64, 64)
    assert 0 <= prep["rgb"].min() and prep["rgb"].max() <= 1


def test_features_finite_and_named(feats):
    _, _, df = feats
    assert len(df) == 160 and np.isfinite(df.to_numpy()).all()
    assert {FeatureExtractor.group_of(c) for c in df.columns} == set(GROUPS)


def test_pca_variance_and_reconstruction(feats):
    X = feats[2].to_numpy()
    red = PCAReducer(10).fit(X)
    assert red.transform(X).shape == (160, 10)
    assert np.all(np.diff(red.cumulative_variance) >= 0)
    e5, e10 = (red.reconstruction_error(X, k).mean() for k in (5, 10))
    assert e10 <= e5


def test_evaluator_with_and_without_pca(feats):
    sp, _, df = feats
    pre = ImagePreprocessor()
    fv = FeatureExtractor(GROUPS).transform(pre.transform(sp["val"][0])).to_numpy()
    ft = FeatureExtractor(GROUPS).transform(pre.transform(sp["test"][0])).to_numpy()
    data = {"X_train": df.to_numpy(), "y_train": sp["train"][1], "X_val": fv, "y_val": sp["val"][1],
            "X_test": ft, "y_test": sp["test"][1]}
    ev = ExperimentEvaluator()
    res = ev.sweep(data, ["Regresión logística"], [3, 10], log=lambda *_: None)
    assert res["k"].isna().sum() == 1 and len(res) == 3
    clf, k, info = ev.select_final(res)
    assert k in (3, 10)
    assert {"mejor_global", "dentro_tolerancia", "tolerancia"} <= set(info)
    assert {"val_f1_ic_inf", "val_f1_ic_sup", "dimensiones"} <= set(res.columns)
    assert (res["val_f1_ic_inf"] <= res["val_f1"] + 1e-9).all() and (res["val_f1"] <= res["val_f1_ic_sup"] + 1e-9).all()


def test_bootstrap_matches_sklearn_and_brackets_point():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 8, 400)
    p = np.where(rng.random(400) < .7, y, rng.integers(0, 8, 400))
    lo, hi = bootstrap_f1(y, p, n_boot=300)
    point = f1_score(y, p, average="macro")
    assert lo <= point <= hi and 0 < hi - lo < .2


def test_pick_best_prefers_simpler_on_tie():
    df = pd.DataFrame({"op": ["a", "b", "c"], "val_f1": [0.900, 0.905, 0.850], "tam": [5, 40, 1]})
    assert pick_best(df, "val_f1", "tam", 0.01)["op"] == "a"     # empate con b, más pequeña
    assert pick_best(df, "val_f1", "tam", 0.001)["op"] == "b"    # sin empate, gana la mejor


def test_hsv_hue_is_circular(feats):
    hsv = [c for c in feats[2].columns if c.startswith("hsv__")]
    assert len(hsv) == 7 and {"hsv__h_cos_mean", "hsv__h_sin_mean", "hsv__h_circ_std"} <= set(hsv)


def test_class_feature_stats(feats):
    sp, _, df = feats
    stats, sep = class_feature_stats(df, sp["train"][1], [f"c{i}" for i in range(8)])
    assert set(stats["clase"]) == {f"c{i}" for i in range(8)}
    assert sep["separabilidad"].is_monotonic_decreasing and (sep["separabilidad"] >= 0).all()


def test_anomaly_evaluator_detects_inverted_colors(feats):
    sp, prep, _ = feats
    pre = ImagePreprocessor()
    G = prep["gray"].reshape(len(prep["gray"]), -1)
    red = PCAReducer(20, standardize=False).fit(G)
    err_tr = red.reconstruction_error(G, 10)
    an = AnomalyEvaluator()
    test = sp["test"][0]
    err_n = red.reconstruction_error(pre.transform(test)["gray"].reshape(len(test), -1), 10)
    alt = {kind: red.reconstruction_error(pre.transform(an.corrupt(test, kind))["gray"].reshape(len(test), -1), 10)
           for kind in an.CORRUPTIONS}
    df, fa = an.evaluate(err_n, alt, float(np.percentile(err_tr, 99)))
    assert df["AUC"].between(0, 1).all() and 0 <= fa <= 1
    assert df.set_index("alteración").loc["Colores invertidos", "AUC"] > .9
