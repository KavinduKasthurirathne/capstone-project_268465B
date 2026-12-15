"""Tests for src/models/iforest.py on small synthetic tables. Run with: pytest -q"""
import numpy as np
import pandas as pd

from src.models.iforest import anomaly_score, fit_iforest
from src.utils.config import load_config

FEATURES = ["x", "y", "n"]
PARAMS = load_config()["iforest"]  # the real settings; also checks config has every key the forest reads


def table(n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Synthetic rows from one normal cloud, with gaps in x. The labels are random noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    x[rng.random(n) < 0.2] = np.nan
    return pd.DataFrame({
        "TransactionID": np.arange(n),
        "isFraud": (rng.random(n) < 0.1).astype("int8"),
        "x": x.astype("float32"),
        "y": rng.normal(size=n).astype("float32"),
        "n": rng.integers(0, 50, size=n),  # no gaps
    })


def scores(train: pd.DataFrame, evaluation: pd.DataFrame, params: dict = PARAMS, seed: int = 42) -> np.ndarray:
    return anomaly_score(fit_iforest(train, FEATURES, params, seed), evaluation, FEATURES)


def test_labels_are_never_read():
    train, evaluation = table(seed=0), table(seed=1)
    expected = scores(train, evaluation)
    flipped = train.assign(isFraud=1 - train["isFraud"])
    np.testing.assert_array_equal(scores(flipped, evaluation), expected)
    # Without a label column at all, it still fits and gives the same scores.
    np.testing.assert_array_equal(scores(train.drop(columns="isFraud"), evaluation), expected)
    # Only the feature columns are inputs: no ID or label.
    assert list(fit_iforest(train, FEATURES, PARAMS, seed=42).feature_names_in_) == FEATURES


def test_medians_come_from_training_rows_only():
    train, evaluation = table(seed=0), table(seed=1)
    model = fit_iforest(train, FEATURES, PARAMS, seed=42)
    imputer = model.named_steps["simpleimputer"]
    np.testing.assert_allclose(imputer.statistics_, train[FEATURES].median(), rtol=1e-6)
    # A gap in a later row is filled with the TRAINING median...
    with_train_median = evaluation.assign(x=evaluation["x"].fillna(train["x"].median()))
    got = anomaly_score(model, evaluation, FEATURES)
    np.testing.assert_array_equal(got, anomaly_score(model, with_train_median, FEATURES))
    # ...not with the later rows' own median, so the check above can fail.
    with_own_median = evaluation.assign(x=evaluation["x"].fillna(evaluation["x"].median()))
    assert not np.array_equal(got, anomaly_score(model, with_own_median, FEATURES))


def test_planted_outlier_scores_above_every_normal_row():
    train, evaluation = table(seed=0), table(seed=1)
    outlier = evaluation.iloc[[0]].assign(x=np.float32(6), y=np.float32(-6), n=200)
    got = scores(train, pd.concat([evaluation, outlier], ignore_index=True))
    # Higher = more unusual, so the outlier comes first in the ranking.
    assert got[-1] > got[:-1].max()


def test_same_seed_gives_same_scores():
    train, evaluation = table(seed=0), table(seed=1)
    expected = scores(train, evaluation, seed=42)
    np.testing.assert_array_equal(scores(train, evaluation, seed=42), expected)
    # The number of threads does not change them: each tree's seed is drawn before the work is shared out.
    np.testing.assert_array_equal(scores(train, evaluation, params={**PARAMS, "n_jobs": 1}), expected)
    # A different seed grows different trees, so the checks above can fail.
    assert not np.array_equal(scores(train, evaluation, seed=7), expected)
