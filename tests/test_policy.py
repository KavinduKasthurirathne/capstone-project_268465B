"""Tests for src/evaluation/policy.py on small synthetic tables. Run with: pytest -q

The tables have no isFraud column, which shows the policy never uses labels.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.policy import expected_loss, flag_expected_loss, top_k_expected_loss, top_k_per_day
from src.utils.config import load_config


def scored_table(rows_per_day: list[int], seed: int = 0) -> pd.DataFrame:
    """rows_per_day[d] transactions on day d with random scores, IDs in time order."""
    rng = np.random.default_rng(seed)
    day = np.repeat(np.arange(len(rows_per_day)), rows_per_day)
    return pd.DataFrame({
        "TransactionID": np.arange(len(day)),
        "day": day,
        "score": rng.random(len(day)).astype("float32"),
    })


@pytest.mark.parametrize("k", load_config()["evaluation"]["budgets"])
def test_alerts_per_day_are_k_or_the_whole_day(k):
    rows_per_day = [200, 100, 50]
    df = scored_table(rows_per_day)
    alerts_per_day = top_k_per_day(df, k).groupby(df["day"]).sum()
    assert alerts_per_day.tolist() == [min(k, n) for n in rows_per_day]


def test_highest_scores_are_picked():
    df = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4, 5, 6],
        "day": [0, 0, 0, 1, 1, 1],
        "score": [0.2, 0.9, 0.5, 0.1, 0.3, 0.8],
    })
    # Day 0: 0.9 (ID 2) and 0.5 (ID 3). Day 1: 0.8 (ID 6) and 0.3 (ID 5).
    alerts = top_k_per_day(df, k=2)
    assert df.loc[alerts, "TransactionID"].tolist() == [2, 3, 5, 6]


def test_tie_at_cut_off_goes_to_lower_transaction_id():
    # Three rows tie at 0.4 for the second place. ID 5 comes first in the table,
    # but ID 3 is lower, so ID 3 gets the alert.
    df = pd.DataFrame({
        "TransactionID": [7, 5, 9, 3],
        "day": [0, 0, 0, 0],
        "score": [0.9, 0.4, 0.4, 0.4],
    })
    alerts = top_k_per_day(df, k=2)
    assert df.loc[alerts, "TransactionID"].tolist() == [7, 3]


def test_row_order_does_not_change_alerts():
    df = scored_table([30, 20, 25])
    df["score"] = df["score"].round(1)  # many ties, so the tie-break is used
    in_order = df.loc[top_k_per_day(df, k=8), "TransactionID"]
    shuffled = df.sample(frac=1, random_state=0)
    from_shuffled = shuffled.loc[top_k_per_day(shuffled, k=8), "TransactionID"]
    assert sorted(from_shuffled) == sorted(in_order)


def test_other_days_do_not_change_a_days_alerts():
    """Adding a later day with much higher scores leaves day 0's alerts unchanged,
    so a day's queue never depends on another day's transactions."""
    day0 = scored_table([30])
    later = scored_table([30], seed=1).assign(
        day=1, TransactionID=lambda t: t["TransactionID"] + 100, score=lambda t: t["score"] + 10)
    together = pd.concat([day0, later], ignore_index=True)
    assert top_k_per_day(together, k=5).iloc[:30].tolist() == top_k_per_day(day0, k=5).tolist()


def test_missing_score_raises():
    df = scored_table([5])
    df.loc[2, "score"] = np.nan
    with pytest.raises(ValueError, match="Missing scores"):
        top_k_per_day(df, k=2)


# --- Policies B and C (D15): p is a calibrated probability, one per row, in the table's order ---

def with_amounts(df: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Add random amounts (float32, as stored) and return random probabilities for the rows."""
    rng = np.random.default_rng(seed)
    df = df.assign(TransactionAmt=rng.uniform(1, 1000, size=len(df)).astype("float32"))
    return df, rng.random(len(df))


def hand_table() -> tuple[pd.DataFrame, np.ndarray]:
    """Five transactions on one day, worked by hand. Expected loss = p x amount:
    ID 1: 0.5 x 10 = 5.0, ID 2: 0.5 x 10.5 = 5.25, ID 3: 0.02 x 1000 = 20,
    ID 4: 0.9 x 4 = 3.6, ID 5: 0.8 x 100 = 80."""
    df = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4, 5],
        "day": [0, 0, 0, 0, 0],
        "TransactionAmt": np.array([10, 10.5, 1000, 4, 100], dtype="float32"),
    })
    return df, np.array([0.5, 0.5, 0.02, 0.9, 0.8])


def test_expected_loss_worked_by_hand():
    df, p = hand_table()
    assert expected_loss(df, p).tolist() == pytest.approx([5.0, 5.25, 20.0, 3.6, 80.0])


@pytest.mark.parametrize("k", load_config()["evaluation"]["budgets"])
def test_policy_b_alerts_per_day_are_k_or_the_whole_day(k):
    rows_per_day = [200, 100, 50]
    df, p = with_amounts(scored_table(rows_per_day))
    alerts_per_day = top_k_expected_loss(df, p, k).groupby(df["day"]).sum()
    assert alerts_per_day.tolist() == [min(k, n) for n in rows_per_day]


def test_policy_b_ranks_by_expected_loss_not_by_probability():
    df, p = hand_table()
    # Highest expected losses: ID 5 (80) and ID 3 (20), although ID 3 is the least likely fraud.
    alerts = top_k_expected_loss(df, p, k=2)
    assert df.loc[alerts, "TransactionID"].tolist() == [3, 5]
    # Policy A on the same probabilities picks the two most likely frauds instead: ID 4 (0.9) and ID 5 (0.8).
    by_p = top_k_per_day(df.assign(score=p), k=2)
    assert df.loc[by_p, "TransactionID"].tolist() == [4, 5]


def test_policy_b_tie_at_cut_off_goes_to_lower_transaction_id():
    # IDs 6 and 4 tie at an expected loss of 50 (0.25 x 200 and 0.5 x 100) for the second place.
    df = pd.DataFrame({
        "TransactionID": [8, 6, 4],
        "day": [0, 0, 0],
        "TransactionAmt": np.array([100, 200, 100], dtype="float32"),
    })
    alerts = top_k_expected_loss(df, [0.9, 0.25, 0.5], k=2)
    assert df.loc[alerts, "TransactionID"].tolist() == [8, 4]


def test_policy_b_with_equal_amounts_is_policy_a_and_leaves_the_table_unchanged():
    df, p = with_amounts(scored_table([60, 40, 25]))
    df = df.assign(TransactionAmt=np.float32(100), score=p)
    before = df.copy()
    # p x the same amount keeps p's order, so B sends exactly Policy A's alerts.
    assert top_k_expected_loss(df, p, k=10).equals(top_k_per_day(df, k=10))
    pd.testing.assert_frame_equal(df, before)  # the score column is not overwritten


def test_policy_c_flags_exactly_the_rows_above_the_threshold():
    df, p = hand_table()
    # Review cost 5, no friction: flag when the expected loss is above 5.
    # ID 1 sits exactly on 5.0, so it is not flagged.
    assert flag_expected_loss(df, p, review_cost=5).tolist() == [False, True, True, False, True]
    # Friction 20: the thresholds are 5 + (1 - p) x 20 = 15, 15, 24.6, 7 and 9, so only ID 5 (80) is left.
    assert flag_expected_loss(df, p, review_cost=5, friction_cost=20).tolist() == [False, False, False, False, True]


def test_policy_c_has_no_daily_cap():
    df = scored_table([500, 20]).assign(TransactionAmt=np.float32(100))
    alerts = flag_expected_loss(df, np.full(len(df), 0.9), review_cost=5)
    # Every row is worth 90 > 5, so all 520 are flagged, more than the largest budget k.
    assert alerts.groupby(df["day"]).sum().tolist() == [500, 20]
    assert alerts.sum() > max(load_config()["evaluation"]["budgets"])


def test_very_high_review_cost_gives_no_policy_c_alerts():
    df, p = with_amounts(scored_table([200, 100]))
    # p is at most 1, so no expected loss can be above the largest amount.
    assert not flag_expected_loss(df, p, review_cost=float(df["TransactionAmt"].max())).any()
    assert flag_expected_loss(df, p, review_cost=5).any()  # with the usual cost, some rows are flagged


@pytest.mark.parametrize("bad_p", [[0.5, 0.5], [0.5, 0.5, 1.2, 0.5, 0.5], [0.5, np.nan, 0.5, 0.5, 0.5]])
def test_p_must_be_one_probability_per_row(bad_p):
    df, _ = hand_table()
    with pytest.raises(ValueError, match="one probability between 0 and 1"):
        top_k_expected_loss(df, bad_p, k=2)
    with pytest.raises(ValueError, match="one probability between 0 and 1"):
        flag_expected_loss(df, bad_p, review_cost=5)
