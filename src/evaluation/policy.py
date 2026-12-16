"""Alert policies: turn model scores into each day's queue of alerts.

The analyst team can review only k cases a day, so what matters is which k
transactions reach the top of each day's queue. Each day is ranked on its own:
the queue is built from that day's transactions for the analysts to work
through, so a day's alerts depend only on that day's scores. Labels are never
read here; they are only used later, to score the alerts.

Three policies (D15):
- A: the k highest scores per day (Milestone 2). Only the order of the scores matters.
- B: the k highest expected losses per day, expected loss = p x amount, so a
  likely fraud of $5 can lose its slot to a less likely fraud of $2,000.
- C: no daily cap; flag a transaction whenever its expected loss is worth more
  than what the alert costs. Its number of alerts changes from day to day.
B and C need p, a calibrated probability of fraud (src/models/calibrate.py),
because they weigh it against dollars; a raw class-weighted score is too high.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.load import KEY
from src.features.engineer import AMOUNT

# Column names in a scored table, not settings.
DAY = "day"
SCORE = "score"


def top_k_per_day(df: pd.DataFrame, k: int) -> pd.Series:
    """Policy A: mark the k highest-scoring transactions of each day.

    A day with fewer than k transactions has all of them marked. When scores
    tie at the cut-off, the lower TransactionID wins, so the same scores always
    give the same alerts, whatever the order of the rows. Returns a True/False
    column (mask) lined up with df, so the caller can count the alerts or pick
    out those rows without copying the table.
    """
    if df[SCORE].isna().any():
        raise ValueError("Missing scores: every transaction needs a score to be ranked")
    ranked = df.sort_values([DAY, SCORE, KEY], ascending=[True, False, True])
    position = ranked.groupby(DAY).cumcount()  # 0 = the day's highest score
    return (position < k).reindex(df.index).rename("alert")


def expected_loss(df: pd.DataFrame, p) -> pd.Series:
    """Expected loss of each transaction if nobody reviews it: p x TransactionAmt.

    A caught fraud is assumed to save its whole amount (as in the savings of
    metrics.daily_metrics), so a missed one loses it. p must be a calibrated probability of fraud
    for each row of df, in the same order. Computed in float64, because the
    table stores amounts as float32.
    """
    p = np.asarray(p, dtype="float64")
    if len(p) != len(df) or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("p needs one probability between 0 and 1 for each transaction")
    return pd.Series(p * df[AMOUNT].to_numpy(dtype="float64"), index=df.index, name="expected_loss")


def top_k_expected_loss(df: pd.DataFrame, p, k: int) -> pd.Series:
    """Policy B: mark the k transactions of each day with the highest expected loss.

    The same daily top-k as Policy A, ranking by expected loss instead of the
    score, so a day with fewer than k transactions has all of them marked and
    ties go to the lower TransactionID. df itself is not changed.
    """
    return top_k_per_day(df.assign(**{SCORE: expected_loss(df, p)}), k)


def flag_expected_loss(df: pd.DataFrame, p, review_cost: float, friction_cost: float = 0.0) -> pd.Series:
    """Policy C: flag every transaction whose expected loss is more than its alert costs. No daily cap.

    An alert always costs one review. With chance 1 - p the transaction is
    genuine, and the alert also costs friction_cost (contacting or blocking a
    genuine customer, D16). With chance p it is fraud, and the alert saves the
    amount. So an alert pays off on average when
        p x amount > review_cost + (1 - p) x friction_cost.
    With friction 0 this is the PDD's rule: expected loss > review cost. A row
    exactly on the threshold is not flagged, since the alert would gain nothing.
    """
    loss = expected_loss(df, p)
    threshold = review_cost + (1 - np.asarray(p, dtype="float64")) * friction_cost
    return (loss > threshold).rename("alert")
