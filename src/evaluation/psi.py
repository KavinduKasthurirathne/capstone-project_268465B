"""Population Stability Index (PSI): a label-free drift monitor (D21).

PSI asks how far a column's distribution has moved between a reference sample
(the training rows) and a later one (a later month). The reference is cut into
bins at its own deciles, both samples are counted into those SAME bins, and
each bin adds (current share - reference share) x ln(current / reference).
Identical shares give 0; the further the shares move apart, the larger it gets.

It needs no labels, which is the point: a later month's frauds are only known
after the label delay, but its feature values and scores are known at once.
So the label is refused as a column.

Choices (D21):
- Cut points come from the reference only and are actual reference values, so
  a later sample can never move the bins it is measured with.
- The outer bins have no limit: a later value below or above anything seen in
  training still lands in the first or last bin and counts as a shift.
- Missing values get their own bin, so a change in how often a value is
  missing is drift too.
- Tied deciles merge. A column that is zero on 95% of the reference rows has
  all nine deciles at 0, so it gets two bins (zero, above zero) plus missing.
- An empty bin counts as a small share (the floor), so ln(...) stays finite.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.preprocess import LABEL


def bin_edges(reference: pd.Series, n_bins: int) -> np.ndarray:
    """Cut points between the bins: the reference's deciles, ties merged.

    "inverted_cdf" picks real reference values: the cut for 10% is the smallest
    value with at least 10% of the reference at or below it. Missing values are
    left out here; they have their own bin.
    """
    shares = np.arange(1, n_bins) / n_bins  # 0.1, 0.2, ..., 0.9 for 10 bins
    cuts = np.quantile(reference.dropna().to_numpy(), shares, method="inverted_cdf")
    return np.unique(cuts)


def bin_shares(values: pd.Series, edges: np.ndarray, floor: float) -> np.ndarray:
    """Share of the values in each bin; the last bin holds the missing values.

    A value goes in the first bin whose cut point is at or above it (bins
    include their upper cut), or in the last value bin if it is above every
    cut. So there are len(edges) + 1 value bins plus the missing bin, whatever
    the values are. Shares below the floor are raised to it.
    """
    missing = values.isna().to_numpy()
    position = np.searchsorted(edges, values.to_numpy()[~missing], side="left")
    counts = np.bincount(position, minlength=len(edges) + 1)
    counts = np.append(counts, missing.sum())
    return np.maximum(counts / len(values), floor)


def psi(reference: pd.Series, current: pd.Series, n_bins: int, floor: float) -> float:
    """PSI of one column: sum over bins of (current - reference) x ln(current / reference)."""
    edges = bin_edges(reference, n_bins)
    ref = bin_shares(reference, edges, floor)
    cur = bin_shares(current, edges, floor)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str],
              n_bins: int, floor: float) -> pd.Series:
    """PSI of each column, reference rows vs current rows, in the order given.

    Only the listed columns are read. The label is refused: the monitor must
    work before a month's labels exist.
    """
    if LABEL in columns:
        raise ValueError(f"PSI is a label-free monitor: {LABEL} cannot be one of its columns")
    return pd.Series({col: psi(reference[col], current[col], n_bins, floor) for col in columns},
                     name="psi", dtype="float64")


def stability_screen(early: pd.DataFrame, late: pd.DataFrame, columns: list[str], n_bins: int, floor: float,
                     threshold: float) -> pd.DataFrame:
    """PSI of each column between an early and a late period of the training rows, and whether it is dropped (D21).

    A column whose distribution already moved by more than threshold inside
    the training window is likely to keep moving after it, so a model may age
    better without it. The early period is the reference. Both periods are
    training rows, so nothing after the window decides what is dropped, and
    psi_table refuses the label. One row per column: its PSI and `dropped`
    (PSI strictly above threshold).
    """
    table = psi_table(early, late, columns, n_bins, floor)
    return pd.DataFrame({"psi": table, "dropped": table > threshold})
