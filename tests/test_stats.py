"""Tests for src/evaluation/stats.py on small synthetic scores. Run with: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import daily_metrics, ranking_metrics
from src.evaluation.policy import top_k_per_day
from src.evaluation.stats import (day_counts, interval, resample_mean, resample_ranking, resample_sum,
                                  wilcoxon_p)
from src.utils.config import load_config

LEVEL = load_config()["stats"]["level"]
N_RESAMPLES = 500  # fewer than in config, so the suite stays fast


def rows(n_days: int = 20, per_day: int = 50, seed: int = 0) -> pd.DataFrame:
    """Unscored transactions: n_days days, about 20% fraud."""
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    return pd.DataFrame({
        "TransactionID": np.arange(n),
        "day": np.repeat(np.arange(n_days), per_day),
        "isFraud": (rng.random(n) < 0.2).astype("int8"),
        "TransactionAmt": rng.uniform(5, 500, size=n).astype("float32"),
    })


def scored(df: pd.DataFrame, noise: float, seed: int) -> pd.DataFrame:
    """The label plus noise: the smaller the noise, the better the ranking."""
    rng = np.random.default_rng(seed)
    return df.assign(score=df["isFraud"] + noise * rng.normal(size=len(df)))


def precision(df: pd.DataFrame, k: int = 5) -> pd.Series:
    return daily_metrics(df, top_k_per_day(df, k), review_cost=5)["precision"]


def test_same_seed_gives_the_same_draws_and_intervals():
    days = pd.Series(np.repeat(np.arange(10, 40), 3))  # days 10-39, 3 rows each
    first, again = day_counts(days, N_RESAMPLES, seed=42), day_counts(days, N_RESAMPLES, seed=42)
    pd.testing.assert_frame_equal(first, again)
    assert not first.equals(day_counts(days, N_RESAMPLES, seed=43))
    assert first.shape == (N_RESAMPLES, 30) and first.columns.tolist() == list(range(10, 40))
    assert (first.sum(axis=1) == 30).all()  # each resample draws as many days as the window has
    daily = pd.Series(np.random.default_rng(0).random(30), index=range(10, 40))
    assert interval(resample_mean(daily, first), LEVEL) == interval(resample_mean(daily, again), LEVEL)


def test_a_drawn_day_brings_all_its_rows():
    df = scored(rows(n_days=3), noise=1.0, seed=1)
    counts = pd.DataFrame([[2, 0, 1]], columns=[0, 1, 2])  # day 0 drawn twice, day 1 never, day 2 once
    copied = pd.concat([df[df["day"] == 0], df[df["day"] == 0], df[df["day"] == 2]])
    out = resample_ranking(df, counts)
    expected = ranking_metrics(copied)
    assert out["pr_auc"][0] == pytest.approx(expected["pr_auc"])
    assert out["roc_auc"][0] == pytest.approx(expected["roc_auc"])
    daily = pd.Series([0.2, 0.5, 0.8], index=[0, 1, 2])
    assert resample_mean(daily, counts)[0] == pytest.approx((0.2 + 0.2 + 0.8) / 3)
    assert resample_sum(daily, counts)[0] == pytest.approx(0.2 + 0.2 + 0.8)


def test_resampled_mean_skips_days_without_a_value():
    # Day 1 has no value (NaN). Resample 1 draws each day once: (0.2 + 0.8) / 2 = 0.5.
    # Resample 2 draws day 0 twice and day 1 once: (0.2 + 0.2) / 2 = 0.2.
    daily = pd.Series([0.2, np.nan, 0.8], index=[0, 1, 2])
    counts = pd.DataFrame([[1, 1, 1], [2, 1, 0]], columns=[0, 1, 2])
    assert resample_mean(daily, counts).tolist() == pytest.approx([0.5, 0.2])
    assert resample_sum(pd.Series([10.0, -5.0, 20.0], index=[0, 1, 2]), counts).tolist() == [25.0, 15.0]


def test_interval_worked_by_hand():
    # 101 values 0, 1, ..., 100: the 2.5th and 97.5th percentiles are 2.5 and 97.5.
    # approx: 1 - 0.95 is 0.05000000000000004 in floating point, so the tail is not exactly 2.5.
    assert interval(np.arange(101), 0.95) == pytest.approx((2.5, 97.5))


def test_identical_scorings_differ_by_exactly_zero():
    df = scored(rows(), noise=1.0, seed=1)
    copy = df.copy()
    counts = day_counts(df["day"], N_RESAMPLES, seed=42)
    difference = resample_mean(precision(df), counts) - resample_mean(precision(copy), counts)
    assert (difference == 0).all()
    assert interval(difference, LEVEL) == (0.0, 0.0)
    savings = daily_metrics(df, top_k_per_day(df, 5), review_cost=5)["savings"]
    assert (resample_sum(savings, counts) - resample_sum(savings.copy(), counts) == 0).all()
    ranking, ranking_copy = resample_ranking(df, counts.head(20)), resample_ranking(copy, counts.head(20))
    assert all((ranking[m] - ranking_copy[m] == 0).all() for m in ranking)
    assert wilcoxon_p(precision(df), precision(copy)) == 1.0


def test_planted_improvement_is_detected_and_an_equal_one_is_not():
    df = rows()
    weak, strong = scored(df, noise=1.5, seed=1), scored(df, noise=0.3, seed=2)
    counts = day_counts(df["day"], N_RESAMPLES, seed=42)
    gain = resample_mean(precision(strong), counts) - resample_mean(precision(weak), counts)
    assert interval(gain, LEVEL)[0] > 0                      # the whole interval is above 0
    assert wilcoxon_p(precision(strong), precision(weak)) < 0.05
    ranking_gain = resample_ranking(strong, counts)["pr_auc"] - resample_ranking(weak, counts)["pr_auc"]
    assert interval(ranking_gain, LEVEL)[0] > 0
    # Two scorings of equal quality (same noise, different draws): the interval includes 0.
    other = scored(df, noise=1.5, seed=3)
    low, high = interval(resample_mean(precision(other), counts) - resample_mean(precision(weak), counts), LEVEL)
    assert low < 0 < high


def test_days_that_do_not_match_are_rejected():
    counts = pd.DataFrame([[1, 1, 1]], columns=[0, 1, 2])
    with pytest.raises(ValueError, match="do not match"):
        resample_mean(pd.Series([0.5, 0.5], index=[0, 1]), counts)  # day 2 missing
    df = scored(rows(n_days=4), noise=1.0, seed=1)  # day 3 is not in counts
    with pytest.raises(ValueError, match="not in the resampled days"):
        resample_ranking(df, counts)
    with pytest.raises(ValueError, match="same days"):
        wilcoxon_p(pd.Series([0.1, 0.2], index=[0, 1]), pd.Series([0.1, 0.2], index=[1, 2]))
