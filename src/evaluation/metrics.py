"""Metrics that score each day's alerts the way the fraud team would see them.

The team cares about two things each day: how many of the alerts it reviewed
were fraud (precision@k), and how much of that day's fraud it caught
(recall@k), plus what that was worth in money (savings). These are counted at
transaction level, and again at card level (D19), where several alerts on one
compromised card count as one card.

The daily functions take the alerts as a True/False column instead of a budget
k, so they score any policy's alerts: Policies A, B and C (src/evaluation/policy.py).
PR-AUC and ROC-AUC score the whole ranking instead, ignoring days and budgets;
RQ1 asks whether the two kinds of metric agree.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluation.policy import DAY, SCORE, top_k_per_day
from src.features.engineer import AMOUNT
from src.features.preprocess import LABEL

UID = "uid"  # the proxy card ID column from stage 2 (D3); a column name, not a setting


def daily_metrics(df: pd.DataFrame, alerts: pd.Series, review_cost: float,
                  friction_cost: float = 0.0) -> pd.DataFrame:
    """One row per day: alerts sent, frauds, frauds caught, amount caught,
    precision, recall and savings.

    precision = caught / alerts sent, not / k, so a day with fewer than k
    transactions is not marked down for alerts it could not send (D9).
    recall = caught / that day's frauds.
    savings = fraud amount caught - review_cost x alerts sent
              - friction_cost x false alerts (D16):
    every alert costs one review, a caught fraud is assumed to save its whole
    amount, and an alert on a genuine transaction (alerts - caught) also costs
    friction: contacting or blocking a real customer. friction_cost defaults
    to 0, the Milestone 2 setting, and subtracting 0 leaves the Milestone 2
    savings exactly as they were.

    Amounts are added up in float64: the table stores them as float32, which
    keeps only about 7 significant digits, too few for a month's total to the cent.
    """
    fraud = df[LABEL] == 1
    caught = alerts & fraud
    per_row = pd.DataFrame({
        DAY: df[DAY],
        "alerts": alerts,
        "frauds": fraud,
        "caught": caught,
        "amount_caught": df[AMOUNT].astype("float64").where(caught, 0.0),
    })
    daily = per_row.groupby(DAY).sum()
    daily["precision"] = daily["caught"] / daily["alerts"]
    daily["recall"] = daily["caught"] / daily["frauds"]  # 0 / 0 gives NaN on a day with no fraud
    daily["savings"] = (daily["amount_caught"] - review_cost * daily["alerts"]
                        - friction_cost * (daily["alerts"] - daily["caught"]))
    return daily


def summarise_days(daily: pd.DataFrame) -> dict:
    """Mean daily precision@k and recall@k (D9), and totals over the window.

    Each day counts equally, as one analyst shift. pandas' mean skips NaN, so a
    day with no fraud is left out of the recall mean instead of counting as 0.
    """
    return {
        "precision_at_k": float(daily["precision"].mean()),
        "recall_at_k": float(daily["recall"].mean()),
        "alerts": int(daily["alerts"].sum()),
        "frauds": int(daily["frauds"].sum()),
        "caught": int(daily["caught"].sum()),
        "savings": float(daily["savings"].sum()),
    }


def daily_card_metrics(df: pd.DataFrame, alerts: pd.Series) -> pd.DataFrame:
    """One row per day, counting distinct cards (uid) instead of transactions (D19).

    Alerts are still sent per transaction; this only changes how they are
    counted. Each card is looked at once per day: it is alerted if any of its
    transactions that day got an alert, a fraud card if any was fraud, and
    caught if any ALERTED transaction was fraud. So three alerted frauds on one
    card count as one caught card, and a card alerted only on a genuine
    transaction while its fraud was missed is a wrong card alert.

    card precision = caught cards / alerted cards
    card recall    = caught cards / fraud cards (0 / 0 gives NaN on a day with no fraud)

    A card alerted on two days counts on both days, as it takes a slot in two
    analyst shifts. A missing uid raises an error, because a card cannot be
    counted without one.
    """
    if df[UID].isna().any():
        raise ValueError("Missing uid: every transaction needs a card ID to be counted by card")
    fraud = df[LABEL] == 1
    per_row = pd.DataFrame({
        DAY: df[DAY],
        UID: df[UID],
        "alerted_cards": alerts,
        "fraud_cards": fraud,
        "cards_caught": alerts & fraud,
    })
    # One row per (day, card): True if any of the card's transactions that day is True.
    per_card = per_row.groupby([DAY, UID], observed=True).any()
    daily = per_card.groupby(level=DAY).sum()
    daily.insert(0, "alerts", per_row.groupby(DAY)["alerted_cards"].sum())
    daily["card_precision"] = daily["cards_caught"] / daily["alerted_cards"]
    daily["card_recall"] = daily["cards_caught"] / daily["fraud_cards"]
    return daily


def summarise_card_days(daily: pd.DataFrame) -> dict:
    """Mean daily card precision@k and recall@k (as D9), totals in card-days, and
    alerts per alerted card.

    alerts_per_card = all alerts / all alerted cards. Above 1, some cards got
    several alerts on one day; that is how much transaction-level precision
    can come from one compromised card filling several slots.
    """
    return {
        "card_precision_at_k": float(daily["card_precision"].mean()),
        "card_recall_at_k": float(daily["card_recall"].mean()),
        "alerted_cards": int(daily["alerted_cards"].sum()),
        "fraud_cards": int(daily["fraud_cards"].sum()),
        "cards_caught": int(daily["cards_caught"].sum()),
        "alerts_per_card": float(daily["alerts"].sum() / daily["alerted_cards"].sum()),
    }


def ranking_metrics(df: pd.DataFrame) -> dict:
    """PR-AUC and ROC-AUC of the scores over all rows in the window.

    ROC-AUC is the chance that a random fraud scores above a random genuine
    transaction. With about 4% fraud, most of those comparisons are with genuine
    rows far down the list that no analyst will ever see, so it can stay high
    while the top of the queue is poor. PR-AUC (average precision, D10) follows
    precision as the frauds are found from the top down, so it is closer to
    what the analysts experience. A random score gives ROC-AUC 0.5 but PR-AUC
    only about the fraud rate.

    Both are undefined unless the labels hold both classes, so that raises an error.
    """
    if df[LABEL].nunique() < 2:
        raise ValueError("Ranking metrics need both fraud and genuine transactions")
    return {
        "pr_auc": float(average_precision_score(df[LABEL], df[SCORE])),
        "roc_auc": float(roc_auc_score(df[LABEL], df[SCORE])),
    }


def budget_results(df: pd.DataFrame, budgets: list[int], review_cost: float) -> pd.DataFrame:
    """Policy A at each daily budget k: one row per k, with the summary above.

    This is the table steps 6.2 and 7.1 write to their results CSVs.
    """
    rows = []
    for k in budgets:
        daily = daily_metrics(df, top_k_per_day(df, k), review_cost)
        rows.append({"k": k, **summarise_days(daily)})
    return pd.DataFrame(rows)
