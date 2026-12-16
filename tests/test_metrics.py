"""Tests for src/evaluation/metrics.py on small hand-made tables. Run with: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (budget_results, daily_card_metrics, daily_metrics, ranking_metrics,
                                    summarise_card_days, summarise_days)
from src.evaluation.policy import top_k_expected_loss, top_k_per_day
from src.utils.config import load_config


def toy() -> tuple[pd.DataFrame, pd.Series]:
    """Two days, two alerts a day (k = 2), worked by hand in the test below."""
    df = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4, 5, 6, 7],
        "day": [0, 0, 0, 0, 1, 1, 1],
        "isFraud": [1, 0, 1, 0, 1, 1, 0],
        "TransactionAmt": np.array([100, 50, 70, 20, 30, 40, 60], dtype="float32"),
    })
    alerts = pd.Series([True, True, False, False, True, True, False])
    return df, alerts


def test_toy_example_worked_by_hand():
    # Day 0: alerts on IDs 1 and 2; ID 1 is fraud. 2 frauds that day (IDs 1, 3).
    #   precision 1/2, recall 1/2, amount caught 100, savings 100 - 5 x 2 = 90
    # Day 1: alerts on IDs 5 and 6; both fraud. 2 frauds that day.
    #   precision 2/2, recall 2/2, amount caught 30 + 40 = 70, savings 70 - 5 x 2 = 60
    df, alerts = toy()
    daily = daily_metrics(df, alerts, review_cost=5)
    assert daily["alerts"].tolist() == [2, 2]
    assert daily["frauds"].tolist() == [2, 2]
    assert daily["caught"].tolist() == [1, 2]
    assert daily["precision"].tolist() == [0.5, 1.0]
    assert daily["recall"].tolist() == [0.5, 1.0]
    assert daily["amount_caught"].tolist() == [100.0, 70.0]
    assert daily["savings"].tolist() == [90.0, 60.0]
    # Means over the two days: (0.5 + 1) / 2 = 0.75; totals 4 alerts, 3 caught of 4, 90 + 60.
    assert summarise_days(daily) == {"precision_at_k": 0.75, "recall_at_k": 0.75, "alerts": 4,
                                     "frauds": 4, "caught": 3, "savings": 150.0}


def test_perfect_scores():
    # Day 0 has 5 frauds and day 1 has 2. Every fraud scores above every genuine row.
    fraud = [1] * 5 + [0] * 15 + [1] * 2 + [0] * 18
    df = pd.DataFrame({
        "TransactionID": range(40),
        "day": [0] * 20 + [1] * 20,
        "isFraud": fraud,
        "TransactionAmt": np.float32(10),
        "score": fraud,
    })
    daily = daily_metrics(df, top_k_per_day(df, k=3), review_cost=5)
    assert daily["precision"].tolist() == pytest.approx([1.0, 2 / 3])  # k <= frauds: every alert is fraud
    assert daily["recall"].tolist() == pytest.approx([3 / 5, 1.0])     # k >= frauds: every fraud is caught


def test_day_without_fraud_is_left_out_of_mean_recall():
    df = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4],
        "day": [0, 0, 1, 1],
        "isFraud": [1, 0, 0, 0],  # day 1 has no fraud
        "TransactionAmt": np.array([80, 10, 10, 10], dtype="float32"),
    })
    daily = daily_metrics(df, pd.Series([True, False, True, False]), review_cost=5)
    assert np.isnan(daily.loc[1, "recall"])      # nothing to catch, so recall is undefined
    assert daily.loc[1, "precision"] == 0.0     # the alert was still sent, and it was wrong
    assert daily.loc[1, "savings"] == -5.0      # one wasted review
    summary = summarise_days(daily)
    assert summary["recall_at_k"] == 1.0         # day 0 alone, not (1 + 0) / 2
    assert summary["precision_at_k"] == 0.5


def test_savings_fall_by_review_cost_per_alert():
    df, alerts = toy()
    cost = load_config()["evaluation"]["review_cost"]
    free = daily_metrics(df, alerts, review_cost=0)["savings"]
    paid = daily_metrics(df, alerts, review_cost=cost)["savings"]
    assert (free - paid).tolist() == [cost * 2, cost * 2]  # 2 alerts a day


def test_amounts_are_added_up_in_float64():
    # float32 has 24 bits for the digits, so 16,777,216 + 1 rounds back to
    # 16,777,216 (2 to the power 24). Added up in float64, the extra dollar is kept.
    df = pd.DataFrame({
        "TransactionID": [1, 2],
        "day": [0, 0],
        "isFraud": [1, 1],
        "TransactionAmt": np.array([16_777_216, 1], dtype="float32"),
    })
    daily = daily_metrics(df, pd.Series([True, True]), review_cost=0)
    assert daily["amount_caught"].dtype == "float64"
    # float() first: NumPy compares a plain number with a float32 in float32,
    # where 16,777,217 also rounds to 16,777,216, so the check would always pass.
    assert float(daily.loc[0, "amount_caught"]) == 16_777_217



# --- Friction cost and the cost grid (D16) ---

def test_friction_toy_worked_by_hand():
    # The toy above with review 5 and friction 20. Day 0: 2 alerts, 1 caught, so 1 false alert:
    #   100 - 5 x 2 - 20 x 1 = 70. Day 1: 2 alerts, both fraud, no false alert: 70 - 5 x 2 - 0 = 60.
    df, alerts = toy()
    daily = daily_metrics(df, alerts, review_cost=5, friction_cost=20)
    assert daily["savings"].tolist() == [70.0, 60.0]
    assert summarise_days(daily)["savings"] == 130.0


def random_day_table(rows_per_day: list[int], seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Scored rows with labels and amounts; score = p, a probability. The smallest day has fewer rows than most k."""
    rng = np.random.default_rng(seed)
    day = np.repeat(np.arange(len(rows_per_day)), rows_per_day)
    p = rng.random(len(day))
    df = pd.DataFrame({
        "TransactionID": np.arange(len(day)),
        "day": day,
        "isFraud": (rng.random(len(day)) < p / 4).astype("int64"),
        "TransactionAmt": rng.lognormal(4, 1, len(day)).astype("float32"),
        "score": p,
    })
    return df, p


@pytest.mark.parametrize("k", load_config()["evaluation"]["budgets"])
def test_friction_zero_gives_the_m2_savings_exactly(k):
    df, _ = random_day_table([200, 100, 50])
    alerts = top_k_per_day(df, k)
    m2 = daily_metrics(df, alerts, review_cost=5)  # called the M2 way, without friction
    pd.testing.assert_frame_equal(daily_metrics(df, alerts, review_cost=5, friction_cost=0), m2, check_exact=True)
    # ...and that is still the M2 formula, to the last bit.
    np.testing.assert_array_equal(m2["savings"], m2["amount_caught"] - 5 * m2["alerts"])


@pytest.mark.parametrize("friction", load_config()["evaluation"]["friction_costs"])
def test_friction_costs_each_false_alert(friction):
    df, _ = random_day_table([200, 100, 50])
    alerts = top_k_per_day(df, 100)
    without = daily_metrics(df, alerts, review_cost=5)
    with_friction = daily_metrics(df, alerts, review_cost=5, friction_cost=friction)
    false_alerts = without["alerts"] - without["caught"]
    assert (with_friction["savings"] - without["savings"]).tolist() == pytest.approx((-friction * false_alerts).tolist())
    # Only savings change: friction does not touch which alerts are sent or what they catch.
    pd.testing.assert_frame_equal(with_friction.drop(columns="savings"), without.drop(columns="savings"))


@pytest.mark.parametrize("k", load_config()["evaluation"]["budgets"])
def test_review_cost_moves_policies_a_and_b_by_the_same_amount(k):
    # At a fixed k both policies send min(k, day size) alerts a day, so each extra dollar of review
    # cost takes the same amount off both: review cost alone cannot change which of them saves more.
    df, p = random_day_table([200, 100, 50])
    policies = {"A": top_k_per_day(df, k), "B": top_k_expected_loss(df, p, k)}
    assert not policies["A"].equals(policies["B"])  # different alerts, so the check below is not trivial
    costs = load_config()["evaluation"]["review_costs"]
    for name, alerts in policies.items():
        savings = [summarise_days(daily_metrics(df, alerts, review_cost=c))["savings"] for c in costs]
        moves = [s - savings[0] for s in savings]
        expected = [-(c - costs[0]) * int(alerts.sum()) for c in costs]
        assert moves == pytest.approx(expected), name
    assert policies["A"].sum() == policies["B"].sum() == sum(min(k, n) for n in [200, 100, 50])


def test_cost_grid_in_config():
    ev = load_config()["evaluation"]
    # The headline setting (review 5, friction 0, as in M2) is one of the 12 grid settings.
    assert ev["review_cost"] in ev["review_costs"] and ev["friction_cost"] in ev["friction_costs"]
    assert len(ev["review_costs"]) * len(ev["friction_costs"]) == 12
    assert min(ev["review_costs"]) > 0 and min(ev["friction_costs"]) == 0


def labelled(is_fraud: list[int], score: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"isFraud": is_fraud, "score": score})


def test_ranking_metrics_worked_by_hand():
    # Going down the list: fraud (precision 1/1), genuine, fraud (precision 2/3), genuine.
    # Average precision = mean of the precision at each fraud = (1 + 2/3) / 2 = 0.833.
    # Fraud vs genuine pairs: 0.9 > 0.8, 0.9 > 0.6, 0.7 < 0.8, 0.7 > 0.6, so ROC-AUC = 3/4.
    out = ranking_metrics(labelled([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6]))
    assert out["pr_auc"] == pytest.approx(5 / 6)
    assert out["roc_auc"] == pytest.approx(0.75)


def test_perfect_and_reversed_ranking():
    perfect = ranking_metrics(labelled([1, 1, 0, 0, 0], [0.9, 0.8, 0.3, 0.2, 0.1]))
    assert perfect == {"pr_auc": 1.0, "roc_auc": 1.0}
    reversed_ = ranking_metrics(labelled([0, 0, 1, 1, 1], [0.9, 0.8, 0.3, 0.2, 0.1]))
    assert reversed_["roc_auc"] == 0.0


def test_uninformative_score_gives_half_roc_but_only_fraud_rate_pr():
    # Every row has the same score, so the ranking carries no information.
    out = ranking_metrics(labelled([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0.5] * 10))
    assert out["roc_auc"] == pytest.approx(0.5)
    assert out["pr_auc"] == pytest.approx(0.1)  # the fraud rate, 1 in 10


@pytest.mark.parametrize("one_class", [[0, 0, 0], [1, 1, 1]])
def test_ranking_metrics_need_both_classes(one_class):
    with pytest.raises(ValueError, match="both fraud and genuine"):
        ranking_metrics(labelled(one_class, [0.9, 0.5, 0.1]))


def test_budget_results_has_one_row_per_k_matching_direct_calls():
    rng = np.random.default_rng(0)
    n = 600  # 3 days of 200 rows
    df = pd.DataFrame({
        "TransactionID": np.arange(n),
        "day": np.repeat([0, 1, 2], 200),
        "isFraud": (rng.random(n) < 0.1).astype("int64"),
        "TransactionAmt": rng.lognormal(4, 1, n).astype("float32"),
        "score": rng.random(n).astype("float32"),
    })
    ev = load_config()["evaluation"]
    table = budget_results(df, ev["budgets"], ev["review_cost"])
    assert table["k"].tolist() == ev["budgets"]
    for k in ev["budgets"]:
        direct = summarise_days(daily_metrics(df, top_k_per_day(df, k), ev["review_cost"]))
        assert table.set_index("k").loc[k].to_dict() == pytest.approx(direct)


def card_toy() -> tuple[pd.DataFrame, pd.Series]:
    """Two days, six cards (A-F), worked by hand in the test below."""
    df = pd.DataFrame({
        "TransactionID": range(1, 12),
        "day": [0] * 7 + [1] * 4,
        "uid": pd.Series(list("AAABBCD") + list("AEFF"), dtype="category"),  # as in the score files
        "isFraud": [1, 1, 1, 0, 1, 0, 1] + [0, 1, 1, 0],
        "TransactionAmt": np.float32(10),
    })
    alerts = pd.Series([True, True, True, True, False, False, False] + [True, True, True, False])
    return df, alerts


def test_card_metrics_worked_by_hand():
    # Day 0: card A has three frauds, all alerted. Card B: its genuine row is
    #   alerted but its fraud is missed. Card C: genuine, no alert. Card D: fraud, no alert.
    #   Alerted cards {A, B} = 2, fraud cards {A, B, D} = 3, caught {A} = 1.
    #   card precision 1/2, card recall 1/3 (transaction level: 3/4 and 3/5).
    # Day 1: card A again, a genuine alert. Cards E and F: a fraud each, alerted
    #   (F's genuine row is not). Alerted {A, E, F} = 3, fraud cards {E, F} = 2, caught {E, F} = 2.
    #   card precision 2/3, card recall 2/2.
    df, alerts = card_toy()
    daily = daily_card_metrics(df, alerts)
    assert daily["alerts"].tolist() == [4, 3]
    assert daily["alerted_cards"].tolist() == [2, 3]
    assert daily["fraud_cards"].tolist() == [3, 2]
    assert daily["cards_caught"].tolist() == [1, 2]
    assert daily["card_precision"].tolist() == pytest.approx([1 / 2, 2 / 3])
    assert daily["card_recall"].tolist() == pytest.approx([1 / 3, 1.0])
    # Means over days: (1/2 + 2/3) / 2 = 7/12 and (1/3 + 1) / 2 = 2/3. 7 alerts on 5 alerted cards.
    assert summarise_card_days(daily) == pytest.approx({
        "card_precision_at_k": 7 / 12, "card_recall_at_k": 2 / 3, "alerted_cards": 5,
        "fraud_cards": 5, "cards_caught": 3, "alerts_per_card": 7 / 5})
    # The same alerts at transaction level count card A's three frauds three times.
    assert daily_metrics(df, alerts, review_cost=5)["precision"].tolist() == [3 / 4, 2 / 3]


def test_one_transaction_per_card_gives_transaction_level_numbers():
    rng = np.random.default_rng(0)
    n = 300  # 3 days of 100 rows, every row its own card
    df = pd.DataFrame({
        "TransactionID": np.arange(n),
        "day": np.repeat([0, 1, 2], 100),
        "uid": pd.Series(np.arange(n).astype(str), dtype="category"),
        "isFraud": (rng.random(n) < 0.1).astype("int64"),
        "TransactionAmt": np.float32(10),
        "score": rng.random(n),
    })
    alerts = top_k_per_day(df, k=10)
    cards = daily_card_metrics(df, alerts)
    rows = daily_metrics(df, alerts, review_cost=5)
    assert cards["card_precision"].tolist() == rows["precision"].tolist()
    assert cards["card_recall"].tolist() == rows["recall"].tolist()
    assert summarise_card_days(cards)["alerts_per_card"] == 1.0


def test_day_without_fraud_card_is_left_out_of_mean_card_recall():
    df = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4],
        "day": [0, 0, 1, 1],
        "uid": ["A", "B", "A", "B"],
        "isFraud": [1, 0, 0, 0],  # day 1 has no fraud
        "TransactionAmt": np.float32(10),
    })
    daily = daily_card_metrics(df, pd.Series([True, False, True, False]))
    assert np.isnan(daily.loc[1, "card_recall"])
    assert daily.loc[1, "card_precision"] == 0.0
    assert summarise_card_days(daily)["card_recall_at_k"] == 1.0  # day 0 alone


def test_missing_uid_is_rejected():
    df, alerts = card_toy()
    df["uid"] = df["uid"].astype(object)
    df.loc[0, "uid"] = None
    with pytest.raises(ValueError, match="Missing uid"):
        daily_card_metrics(df, alerts)
