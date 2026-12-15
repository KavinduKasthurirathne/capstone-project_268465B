"""Day-level bootstrap intervals and a paired test (D18).

An evaluation window is only 30 days, so every metric depends on which days
happened to fall in it. The bootstrap asks how much a metric would move on
another 30 days like these: draw 30 days WITH replacement from the 30,
recompute the metric on the drawn days, and repeat (2,000 times, from config).
The middle 95% of the recomputed values is the 95% interval.

The day is the unit, not the transaction: the metrics are daily (D9), and the
transactions of one day share cards and attacks, so they are not independent.
A drawn day brings all its rows with it, and a day drawn twice counts twice.

Paired: every scoring of the same rows is resampled with the SAME drawn days,
so a difference between two models is always computed on identical rows. A
hard day lowers both models at once, so it moves the difference much less than
either model's own value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluation.policy import DAY, SCORE
from src.features.preprocess import LABEL


def day_counts(days: pd.Series, n_resamples: int, seed: int) -> pd.DataFrame:
    """How many times each day is drawn in each resample.

    One row per resample and one column per day of the window. Each row adds up
    to the number of days, because every resample draws as many days as the
    window has. The same seed always gives the same draws, so every scoring
    resampled with this table is paired with every other.
    """
    window = np.sort(pd.unique(days))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(window), size=(n_resamples, len(window)))  # positions of the drawn days
    counts = np.array([np.bincount(row, minlength=len(window)) for row in picks])
    return pd.DataFrame(counts, columns=window)


def _check_days(days: pd.Index, counts: pd.DataFrame) -> None:
    """A daily table must cover exactly the resampled days, or a drawn day would go missing."""
    if not days.equals(counts.columns):
        raise ValueError("The daily table and the resampled days do not match")


def resample_mean(daily: pd.Series, counts: pd.DataFrame) -> np.ndarray:
    """The mean of a daily metric (such as precision@k) in each resample.

    A day drawn twice counts twice. A day with no value (NaN, such as recall on
    a day without fraud) is skipped, as in the plain mean of D9.
    """
    _check_days(daily.index, counts)
    has_value = daily.notna().to_numpy()
    drawn = counts.to_numpy()[:, has_value]
    return drawn @ daily.to_numpy(dtype="float64")[has_value] / drawn.sum(axis=1)


def resample_sum(daily: pd.Series, counts: pd.DataFrame) -> np.ndarray:
    """The total of a daily amount (such as savings) in each resample."""
    _check_days(daily.index, counts)
    return counts.to_numpy() @ daily.to_numpy(dtype="float64")


def resample_ranking(df: pd.DataFrame, counts: pd.DataFrame) -> dict[str, np.ndarray]:
    """PR-AUC and ROC-AUC of the scores in each resample.

    These two are computed over rows, not days, so each row is weighted by how
    many times its day was drawn: weight 2 counts the row twice, weight 0
    leaves it out. That equals copying every row of each drawn day (tested),
    without building a copy of the table 2,000 times.
    """
    position = counts.columns.get_indexer(df[DAY])  # each row's day as a column of counts
    if (position < 0).any():
        raise ValueError("The scores hold a day that is not in the resampled days")
    label, score = df[LABEL].to_numpy(), df[SCORE].to_numpy()
    pr_auc, roc_auc = [], []
    for drawn in counts.to_numpy():
        weight = drawn[position]
        pr_auc.append(average_precision_score(label, score, sample_weight=weight))
        roc_auc.append(roc_auc_score(label, score, sample_weight=weight))
    return {"pr_auc": np.array(pr_auc), "roc_auc": np.array(roc_auc)}


def interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval: the middle `level` share of the resampled values.

    For level 0.95 this cuts 2.5% off each end. Used for each scoring's own
    value and for the difference between two scorings (D18).
    """
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(low), float(high)


def wilcoxon_p(daily_a: pd.Series, daily_b: pd.Series) -> float:
    """Two-sided Wilcoxon signed-rank test on the day-by-day differences (D18).

    It asks whether one scoring is higher on most days by more than chance
    would give, using the size ranks of the daily differences, not their mean,
    so one extreme day cannot decide it. Days are paired by date. Days where
    the two are equal carry no direction and are dropped (scipy's default). If
    every day is equal there is nothing left to test, and scipy would return
    NaN; this returns 1.0 instead: no evidence of any difference.
    """
    if not daily_a.index.equals(daily_b.index):
        raise ValueError("The two daily tables must hold the same days")
    differences = daily_a.to_numpy(dtype="float64") - daily_b.to_numpy(dtype="float64")
    if not differences.any():
        return 1.0
    return float(wilcoxon(differences).pvalue)
