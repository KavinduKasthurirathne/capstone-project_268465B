"""Milestone 3 results, each with a day-level 95% interval (D18).

Run with: python -m src.evaluation.results --split validation
after:    python -m src.models.train --model baseline
          python -m src.models.train --model lgbm
          python -m src.models.train --model lgbm_if
          python -m src.models.train --model iforest
     or:  python -m src.evaluation.results --split test
after:    python -m src.models.final_test   (step 15.2, once blocks 5-6 are unlocked)

It reads only what stage 3 saved (the results CSVs and the block-4 score
files) and refits nothing. The values on the window are the stage 3 ones
(for the baseline and LightGBM, the Milestone 2 ones); what is new is a 95%
interval around each value and around each difference between two scorings,
the RQ1 and RQ2 decision rules from the M3 plan, and the card-level metrics
(D19). Every number is a *validation* result on block 4.

--split test (step 15.1b) runs the same sections on the final test instead:
the frozen models' scores on blocks 5-6 together, read from the final test's
score file (step 15.1a), whose rows must reproduce its results tables, and
the drift run on blocks 4-6. A table by block (D13) adds block 5, block 6
and the validation block 4 on their own, as values without intervals.

RQ3 (step 13.4) also reads the saved Platt calibrator (step 13.1) and runs
Policies A, B and C on the LightGBM scores over the cost grid (D15, D16).

RQ4 (step 14.3) reads the drift rehearsal (python -m src.models.drift
--rehearsal): the frozen and retrained scores on blocks 3-4 and the PSI of
every feature (D20, D21). Block 4's retrained model is the M2 LightGBM, so its
scores must equal stage 3's before anything is computed. Step 14.4 adds the
stable arm: the frozen model refitted without the features its stability
screen dropped, compared with the frozen model on each block.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import brier_score_loss

from src.data.load import KEY
from src.evaluation import compare
from src.evaluation.compare import BASELINE, IMPROVED
from src.evaluation.metrics import (UID, budget_results, daily_card_metrics, daily_metrics, ranking_metrics,
                                    summarise_card_days, summarise_days)
from src.evaluation.policy import DAY, SCORE, flag_expected_loss, top_k_expected_loss, top_k_per_day
from src.evaluation.psi import psi
from src.evaluation.stats import (day_counts, interval, resample_mean, resample_ranking, resample_sum,
                                  wilcoxon_p)
from src.features.engineer import AMOUNT
from src.features.preprocess import LABEL
from src.models.calibrate import calibrate, daily_frauds, fit_end_day, reliability_table
from src.models.drift import BLOCK
from src.models.final_test import results_tables
from src.models.train import EVAL_COLUMNS
from src.utils.config import load_config, set_seed

logger = logging.getLogger(__name__)

# The config key of each split's report file: block 4, or the final test (blocks 5-6, step 15.1b).
REPORT_FILES = {"validation": "validation_report", "test": "test_report"}
WITH_ANOMALY, ANOMALY = "lgbm_if", "iforest"  # the RQ2 --model names in src/models/train.py (step 12.2)
RANDOM = "random"  # not a --model: a seeded random ranking of the same rows, made here (see random_scores)
SCORED_MODELS = [BASELINE, IMPROVED, WITH_ANOMALY, ANOMALY]  # the models whose stage 3 files are read
# Each comparison is (reference, candidate), and its difference is candidate - reference.
PAIRS = {"rq1": (BASELINE, IMPROVED), "rq2": (IMPROVED, WITH_ANOMALY), "anomaly": (RANDOM, ANOMALY)}
NAMES = {**compare.NAMES, WITH_ANOMALY: "LightGBM + anomaly score", ANOMALY: "Isolation Forest",
         RANDOM: "Random ranking"}
TRANSACTION_METRICS = ["roc_auc", "pr_auc", "precision_at_k", "recall_at_k", "savings"]
CARD_METRICS = ["card_precision_at_k", "card_recall_at_k", "alerts_per_card"]
LABELS = {**compare.LABELS, "card_precision_at_k": "Card precision@k", "card_recall_at_k": "Card recall@k",
          "alerts_per_card": "Alerts per alerted card"}
DECIMALS = {**compare.DECIMALS, "card_precision_at_k": ".3f", "card_recall_at_k": ".3f",
            "alerts_per_card": ".3f"}
# RQ3 (D15): the three policies, all run on the scores of the calibration model (the M2 LightGBM).
POLICY_A, POLICY_B, POLICY_C = "policy_a", "policy_b", "policy_c"
NAMES |= {POLICY_A: "Policy A (score)", POLICY_B: "Policy B (expected loss)", POLICY_C: "Policy C (no cap)"}
RQ3_METRICS = ["precision_at_k", "recall_at_k", "savings"]
# Blue and orange as in the M2 figures, plus aqua: every pair passed a colour-blindness check.
# Aqua is light on white, so Policy C's point also gets a text label.
POLICY_COLORS = {POLICY_A: "#2a78d6", POLICY_B: "#eb6834", POLICY_C: "#00b894"}
# RQ4 (D20): the two arms, which are also the score columns of the drift scores file, in the same blue and orange.
FROZEN, RETRAINED = "frozen", "retrained"
NAMES |= {FROZEN: "Frozen LightGBM", RETRAINED: "Retrained LightGBM"}
ARM_COLORS = {FROZEN: "#2a78d6", RETRAINED: "#eb6834"}
# The third arm (D21, step 14.4): the frozen model without the features its stability screen dropped.
# It is reported in its own section, against the frozen model, so the by-month table and figure keep two arms.
STABLE = "stable"
NAMES |= {STABLE: "Stable LightGBM"}
STABLE_METRICS = ["pr_auc", "roc_auc", "precision_at_k"]
DRIFT_RUNS = {"validation": "rehearsal", "test": "test"}  # the drift run behind each split: blocks 3-4, or 4-6


def check_cards(scores: dict[str, pd.DataFrame]) -> None:
    """Card-level metrics need the same uid column in every score file (saved since step 11.1)."""
    if any(UID not in scored.columns for scored in scores.values()):
        raise ValueError("A score file has no uid column; rerun stage 3 (python -m src.models.train) for every model")
    if any(not scored[UID].equals(scores[BASELINE][UID]) for scored in scores.values()):
        raise ValueError("The score files hold different card IDs; rerun stage 3 for every model")


def load_test_inputs(cfg: dict) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """The final test's results tables and scores (step 15.1a), read, not refitted.

    One file holds every model's scores on the same rows (blocks 4-6). Each
    model's results table is recomputed from it by the final test's own
    results_tables and must equal the saved one on every window; otherwise one
    of the files is left over from another run. Returns the results tables and,
    per model, its scores on the test blocks and on the tune block, each as a
    stage 3 score table (the evaluation columns and `score`).
    """
    processed, reports, files = cfg["paths"]["processed_dir"], cfg["paths"]["reports_dir"], cfg["files"]
    saved = pd.read_parquet(processed / files["test_scores"])
    results = {m: pd.read_csv(reports / files["test_results"].format(model=m)) for m in SCORED_MODELS}
    recomputed = results_tables(saved, cfg)
    labels = ["model", "window"]
    for m in SCORED_MODELS:
        if not (results[m].shape == recomputed[m].shape and results[m].columns.equals(recomputed[m].columns)
                and results[m][labels].equals(recomputed[m][labels])
                and np.allclose(results[m].drop(columns=labels), recomputed[m].drop(columns=labels))):
            raise ValueError(f"{m}: the saved test scores do not reproduce {files['test_results'].format(model=m)}; "
                             "rerun python -m src.models.final_test")

    def by_model(blocks: list[int]) -> dict[str, pd.DataFrame]:
        rows = saved[saved[BLOCK].isin(blocks)].reset_index(drop=True)
        return {m: rows[EVAL_COLUMNS].assign(**{SCORE: rows[m]}) for m in SCORED_MODELS}

    return results, by_model(cfg["split"]["test_blocks"]), by_model(cfg["split"]["tune_blocks"])


def random_scores(scored: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The same rows in a random order: the alert queue with no model at all.

    One seeded draw, so a rerun gives the same file. On average its
    precision@k is the day's fraud rate and its ROC-AUC is 0.5, so it is the
    floor any useful score has to beat. RQ2 compares the anomaly score alone
    with it, to see whether the score carries any fraud signal by itself.
    """
    return scored.assign(**{SCORE: np.random.default_rng(seed).random(len(scored))})


def metric_values(scored: pd.DataFrame, budgets: list[int], review_cost: float,
                  counts: pd.DataFrame) -> tuple[dict, dict]:
    """One scoring's metrics: the value on the window, and the value in each resample.

    Keys are (metric, k), with k = None for ROC-AUC and PR-AUC, which score the
    whole ranking. The values on the window come from the Milestone 2 summary
    functions, so they equal the results CSVs. Give every scoring the same
    counts, so that the differences between scorings are paired.
    """
    values = {(m, None): v for m, v in ranking_metrics(scored).items()}
    resampled = {(m, None): v for m, v in resample_ranking(scored, counts).items()}
    for k in budgets:
        alerts = top_k_per_day(scored, k)
        daily = daily_metrics(scored, alerts, review_cost)
        cards = daily_card_metrics(scored, alerts)
        summary = summarise_days(daily) | summarise_card_days(cards)
        drawn = {
            "precision_at_k": resample_mean(daily["precision"], counts),
            "recall_at_k": resample_mean(daily["recall"], counts),
            "savings": resample_sum(daily["savings"], counts),
            "card_precision_at_k": resample_mean(cards["card_precision"], counts),
            "card_recall_at_k": resample_mean(cards["card_recall"], counts),
            # A ratio of two totals, so both totals are resampled: drawn alerts / drawn alerted cards.
            "alerts_per_card": resample_sum(cards["alerts"], counts) / resample_sum(cards["alerted_cards"], counts),
        }
        for metric, samples in drawn.items():
            values[(metric, k)] = summary[metric]
            resampled[(metric, k)] = samples
    return values, resampled


def paired_table(values: dict, resampled: dict, level: float, budgets: list[int],
                 reference: str, candidate: str,
                 metrics: list[str] = TRANSACTION_METRICS + CARD_METRICS) -> pd.DataFrame:
    """One row per metric (and k): each scoring's value with its interval, and the
    candidate - reference difference with its interval.

    The difference's interval comes from the differences resample by resample,
    not from the two scorings' intervals, because both were resampled on the
    same days (D18). measurable = the difference's interval excludes 0.
    metrics defaults to every metric of RQ1 and RQ2; RQ3 passes its own three.
    """
    rows = []
    for metric in metrics:
        for k in [None] if metric in compare.RANKING_METRICS else budgets:
            key = (metric, k)
            row = {"metric": metric, "k": k}
            for m in [reference, candidate]:
                row[m] = values[m][key]
                row[f"{m}_low"], row[f"{m}_high"] = interval(resampled[m][key], level)
            row["difference"] = values[candidate][key] - values[reference][key]
            row["difference_low"], row["difference_high"] = interval(
                resampled[candidate][key] - resampled[reference][key], level)
            rows.append(row)
    table = pd.DataFrame(rows).astype({"k": "Int64"})
    table["measurable"] = (table["difference_low"] > 0) | (table["difference_high"] < 0)
    return table


def wilcoxon_column(table: pd.DataFrame, reference: pd.DataFrame, candidate: pd.DataFrame,
                    review_cost: float) -> list[float]:
    """Wilcoxon p for a paired table: on the precision@k rows, the test on the
    daily precision@k differences (D18); NaN on every other row."""
    def precision(scored: pd.DataFrame, k: int) -> pd.Series:
        return daily_metrics(scored, top_k_per_day(scored, k), review_cost)["precision"]

    return [wilcoxon_p(precision(candidate, k), precision(reference, k)) if metric == "precision_at_k" else np.nan
            for metric, k in zip(table["metric"], table["k"])]


def room_table(table: pd.DataFrame, perfect: pd.DataFrame) -> pd.DataFrame:
    """LightGBM's gain on ROC-AUC, PR-AUC and precision@k as a relative change and
    as a share of the room to a perfect ranking (as in step 8.2).

    share of room = difference / (perfect - baseline): how much of the gap
    between the baseline and a perfect ranking LightGBM closes. A perfect
    ranking has ROC-AUC and PR-AUC 1; its precision@k is the step 8.1 ceiling,
    below 1 when a day has fewer than k frauds. Values on the window only.
    """
    rows = table[table["metric"].isin(compare.RANKING_METRICS + ["precision_at_k"])]
    ceiling = dict(zip(perfect["k"], perfect["precision_at_k"]))
    out = rows[["metric", "k", BASELINE, IMPROVED, "difference"]].reset_index(drop=True)
    out["perfect"] = [1.0 if pd.isna(k) else ceiling[k] for k in out["k"]]
    out["relative_change"] = out["difference"] / out[BASELINE]
    out["share_of_room"] = out["difference"] / (out["perfect"] - out[BASELINE])
    return out


def with_interval(value: float, low: float, high: float, decimals: str) -> str:
    """A value and its interval as text, e.g. '0.585 [0.556 to 0.613]'.
    'to', not a comma, because the savings use commas for thousands."""
    return f"{format(value, decimals)} [{format(low, decimals)} to {format(high, decimals)}]"


def rq1_answer(table: pd.DataFrame, room: pd.DataFrame, k: int) -> str:
    """The RQ1 decision rule from the M3 plan, in words.

    LightGBM is better if its precision@k gain's interval is above 0. The
    ROC-AUC gap "matches" the budget gains if its share of the room falls
    inside the range of the precision@k shares.
    """
    precision = table[table["metric"] == "precision_at_k"]
    row = precision[precision["k"] == k].iloc[0]
    gain = with_interval(row["difference"], row["difference_low"], row["difference_high"], "+.3f")
    if row["difference_low"] > 0:
        verdict = "the interval is above 0, so LightGBM is better"
    elif row["difference_high"] < 0:
        verdict = "the interval is below 0, so the baseline is better"
    else:
        verdict = "the interval includes 0, so neither is better"
    shares = room.loc[room["metric"] == "precision_at_k", "share_of_room"]
    roc = room.loc[room["metric"] == "roc_auc", "share_of_room"].iloc[0]
    inside = shares.min() <= roc <= shares.max()
    return (f"LightGBM - baseline precision@{k} = {gain}: {verdict}. ROC-AUC closes {roc:.1%} of the room "
            f"to a perfect ranking, against {shares.min():.1%} to {shares.max():.1%} for precision@k: "
            + ("inside that range, so by the rule the ROC-AUC gap matches the budget gains."
               if inside else "outside that range, so by the rule the ROC-AUC gap does not match the budget gains."))


def difference_row(table: pd.DataFrame, metric: str, k: int | None = None) -> pd.Series:
    """One row of a paired table: the metric's only row, or its row for budget k."""
    rows = table[table["metric"] == metric]
    return rows.iloc[0] if k is None else rows[rows["k"] == k].iloc[0]


def side_of_zero(row: pd.Series) -> str:
    """Where the difference's interval lies: 'above' or 'below' 0, or 'includes' 0."""
    if row["difference_low"] > 0:
        return "above"
    if row["difference_high"] < 0:
        return "below"
    return "includes"


def rq2_answer(table: pd.DataFrame, k: int) -> str:
    """The RQ2 decision rule from the M3 plan, in words.

    The anomaly score adds measurable lift if the LightGBM + anomaly score -
    LightGBM precision@k interval is above 0. PR-AUC is the second measure.
    """
    row, pr_auc = difference_row(table, "precision_at_k", k), difference_row(table, "pr_auc")
    verdict = {"above": "the interval is above 0, so the anomaly score adds a measurable lift",
               "below": "the interval is below 0, so the anomaly score makes LightGBM measurably worse",
               "includes": "the interval includes 0, so the anomaly score adds no measurable lift"}
    pr_auc_side = {"above": "is above 0", "below": "is below 0", "includes": "includes 0"}
    return (f"LightGBM + anomaly score - LightGBM precision@{k} = "
            f"{with_interval(row['difference'], row['difference_low'], row['difference_high'], '+.3f')}: "
            f"{verdict[side_of_zero(row)]}. PR-AUC, the second measure: "
            f"{with_interval(pr_auc['difference'], pr_auc['difference_low'], pr_auc['difference_high'], '+.4f')}, "
            f"which {pr_auc_side[side_of_zero(pr_auc)]}.")


def anomaly_answer(table: pd.DataFrame, k: int) -> str:
    """Whether the anomaly score alone ranks fraud better than a random ranking, in words (RQ2 context)."""
    row = difference_row(table, "precision_at_k", k)
    verdict = {"above": "better than", "below": "worse than", "includes": "no better than"}
    return (f"Isolation Forest - random ranking precision@{k} = "
            f"{with_interval(row['difference'], row['difference_low'], row['difference_high'], '+.3f')}: "
            f"the anomaly score alone ranks fraud {verdict[side_of_zero(row)]} chance.")


def format_paired(table: pd.DataFrame, metrics: list[str], reference: str, candidate: str) -> pd.DataFrame:
    """The chosen rows of a paired table as text, each metric with its own decimals."""
    rows = []
    for row in table[table["metric"].isin(metrics)].to_dict("records"):
        decimals = DECIMALS[row["metric"]]
        text = {"Metric": LABELS[row["metric"]], "k": "all" if pd.isna(row["k"]) else str(row["k"])}
        for m in [reference, candidate]:
            text[NAMES[m]] = with_interval(row[m], row[f"{m}_low"], row[f"{m}_high"], decimals)
        text["Difference"] = with_interval(row["difference"], row["difference_low"], row["difference_high"],
                                           "+" + decimals)
        text["Measurable"] = "yes" if row["measurable"] else "no"
        text["Wilcoxon p"] = "" if pd.isna(row["wilcoxon_p"]) else format(row["wilcoxon_p"], ".2g")
        rows.append(text)
    return pd.DataFrame(rows)


def format_room(room: pd.DataFrame) -> pd.DataFrame:
    """The share-of-room table as text."""
    rows = []
    for row in room.to_dict("records"):
        decimals = DECIMALS[row["metric"]]
        rows.append({
            "Metric": LABELS[row["metric"]],
            "k": "all" if pd.isna(row["k"]) else str(row["k"]),
            compare.NAMES[BASELINE]: format(row[BASELINE], decimals),
            compare.NAMES[IMPROVED]: format(row[IMPROVED], decimals),
            "Perfect ranking": format(row["perfect"], decimals),
            "Relative change": format(row["relative_change"], "+.1%"),
            "Share of room closed": format(row["share_of_room"], ".1%"),
        })
    return pd.DataFrame(rows)


def format_by_block(results: dict[str, pd.DataFrame], k: int) -> pd.DataFrame:
    """Every model on every window of the final test at budget k, as text (D13): block 4, each test
    block and the test blocks together, read from the saved results tables. Values only, no intervals."""
    rows = []
    for m in SCORED_MODELS:
        for row in results[m][results[m]["k"] == k].to_dict("records"):
            rows.append({"Model": NAMES[m], "Window": row["window"],
                         **{LABELS[metric]: format(row[metric], DECIMALS[metric])
                            for metric in compare.RANKING_METRICS + compare.BUDGET_METRICS}})
    return pd.DataFrame(rows)


def load_calibrated(cfg: dict, scored: pd.DataFrame, fit_scored: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Calibrated p for each row of the calibration model's scores, from the saved calibrator (step 13.1).

    Read, not refitted. The calibrator records what it was fitted on, and that
    must match the tune block's rows before fit_end_day: the same model, days,
    row count and fraud count. Otherwise it is left over from another run, or
    was fitted on days inside the label gap, and the script stops. fit_scored
    holds the tune block's scores: in the validation split the same table as
    scored, in the final test block 4, while scored is blocks 5-6, which the
    calibrator never saw.
    """
    calibrator = json.loads((cfg["paths"]["processed_dir"] / cfg["files"]["calibrator"]).read_text(encoding="utf-8"))
    fit = fit_scored[fit_scored[DAY] < fit_end_day(cfg)]
    expected = {"model": cfg["calibration"]["model"], "fit_days": [int(fit[DAY].min()), int(fit[DAY].max())],
                "fit_rows": len(fit), "fit_frauds": int(fit[LABEL].sum())}
    if any(calibrator[key] != value for key, value in expected.items()):
        raise ValueError(f"The saved calibrator does not match the {expected['model']} score file "
                         f"({expected}); rerun python -m src.models.calibrate")
    return calibrate(scored[SCORE], calibrator), calibrator


def policy_days(scored: pd.DataFrame, p: np.ndarray, budgets: list[int], review_costs: list[float],
                friction_costs: list[float]) -> dict[tuple, pd.DataFrame]:
    """Daily metrics of every policy at every budget and cost setting.

    Keyed (policy, k, review cost, friction cost), with k = None for Policy C,
    which has no cap. A's and B's alerts do not depend on the costs, so they
    are made once per k and only their savings change with the costs. C's
    alerts depend on both costs, so they are made per setting.
    """
    days = {}
    for k in budgets:
        for policy, alerts in [(POLICY_A, top_k_per_day(scored, k)), (POLICY_B, top_k_expected_loss(scored, p, k))]:
            for review in review_costs:
                for friction in friction_costs:
                    days[(policy, k, review, friction)] = daily_metrics(scored, alerts, review, friction)
    for review in review_costs:
        for friction in friction_costs:
            alerts = flag_expected_loss(scored, p, review, friction)
            days[(POLICY_C, None, review, friction)] = daily_metrics(scored, alerts, review, friction)
    return days


def headline_table(days: dict, counts: pd.DataFrame, level: float, budgets: list[int],
                   review: float, friction: float) -> pd.DataFrame:
    """Policy B vs Policy A at the headline costs: a paired table of precision@k, recall@k and savings.

    Both policies are resampled with the same drawn days as RQ1 and RQ2, so the
    B - A interval is paired (D18). Wilcoxon p on the daily precision@k
    differences, as for RQ1 and RQ2.
    """
    values, resampled = {POLICY_A: {}, POLICY_B: {}}, {POLICY_A: {}, POLICY_B: {}}
    for policy in [POLICY_A, POLICY_B]:
        for k in budgets:
            daily = days[(policy, k, review, friction)]
            summary = summarise_days(daily)
            drawn = {"precision_at_k": resample_mean(daily["precision"], counts),
                     "recall_at_k": resample_mean(daily["recall"], counts),
                     "savings": resample_sum(daily["savings"], counts)}
            for metric, samples in drawn.items():
                values[policy][(metric, k)] = summary[metric]
                resampled[policy][(metric, k)] = samples
    table = paired_table(values, resampled, level, budgets, POLICY_A, POLICY_B, RQ3_METRICS)
    table["wilcoxon_p"] = [
        wilcoxon_p(days[(POLICY_B, k, review, friction)]["precision"], days[(POLICY_A, k, review, friction)]["precision"])
        if metric == "precision_at_k" else np.nan for metric, k in zip(table["metric"], table["k"])]
    return table


def friction_table(days: dict, counts: pd.DataFrame, level: float, budgets: list[int],
                   friction_costs: list[float], review: float) -> pd.DataFrame:
    """Policy B - Policy A savings at every k and friction cost, with its paired interval.

    Only the headline review cost is needed: at a fixed k both policies send
    the same alerts per day, so any other review cost takes the same amount
    off both and leaves the difference unchanged (step 13.3).
    """
    rows = []
    for k in budgets:
        for friction in friction_costs:
            a = days[(POLICY_A, k, review, friction)]["savings"]
            b = days[(POLICY_B, k, review, friction)]["savings"]
            low, high = interval(resample_sum(b, counts) - resample_sum(a, counts), level)
            rows.append({"k": k, "friction_cost": friction, "difference": float(b.sum() - a.sum()),
                         "difference_low": low, "difference_high": high})
    return pd.DataFrame(rows)


def policy_c_table(days: dict, counts: pd.DataFrame, level: float, review_costs: list[float],
                   friction_costs: list[float], k: int) -> pd.DataFrame:
    """Policy C at every cost setting: alerts per day, precision, recall and savings
    with its interval, next to Policies A's and B's savings at budget k for scale."""
    rows = []
    for review in review_costs:
        for friction in friction_costs:
            daily = days[(POLICY_C, None, review, friction)]
            summary = summarise_days(daily)
            low, high = interval(resample_sum(daily["savings"], counts), level)
            rows.append({"review_cost": review, "friction_cost": friction,
                         "alerts_mean": float(daily["alerts"].mean()), "alerts_min": int(daily["alerts"].min()),
                         "alerts_max": int(daily["alerts"].max()),
                         "precision": summary["precision_at_k"], "recall": summary["recall_at_k"],
                         "savings": summary["savings"], "savings_low": low, "savings_high": high,
                         POLICY_A: float(days[(POLICY_A, k, review, friction)]["savings"].sum()),
                         POLICY_B: float(days[(POLICY_B, k, review, friction)]["savings"].sum())})
    return pd.DataFrame(rows)


def policy_points(days: dict, counts: pd.DataFrame, level: float, budgets: list[int],
                  review: float, friction: float) -> pd.DataFrame:
    """For the figure: each policy's mean alerts per day and savings with its interval, at the headline costs."""
    keys = [(policy, k) for policy in [POLICY_A, POLICY_B] for k in budgets] + [(POLICY_C, None)]
    rows = []
    for policy, k in keys:
        daily = days[(policy, k, review, friction)]
        low, high = interval(resample_sum(daily["savings"], counts), level)
        rows.append({"policy": policy, "k": k, "alerts_per_day": float(daily["alerts"].mean()),
                     "savings": float(daily["savings"].sum()), "savings_low": low, "savings_high": high})
    return pd.DataFrame(rows)


def calibration_check(scored: pd.DataFrame, p: np.ndarray, cfg: dict) -> dict:
    """The D14 check on the days the calibrator did not see (fit_end_day onwards):
    Brier score of the raw score and of p, the reliability table, and expected vs actual frauds per day."""
    held = (scored[DAY] >= fit_end_day(cfg)).to_numpy()
    check, p_check = scored[held], p[held]
    return {"days": (int(check[DAY].min()), int(check[DAY].max())), "rows": len(check),
            "frauds": int(check[LABEL].sum()),
            "brier_raw": float(brier_score_loss(check[LABEL], check[SCORE])),
            "brier_calibrated": float(brier_score_loss(check[LABEL], p_check)),
            "reliability": reliability_table(check[LABEL], p_check, cfg["calibration"]["bins"]),
            "daily": daily_frauds(check, p_check)}


def rq3_answer(table: pd.DataFrame, k: int) -> str:
    """The RQ3 decision rule from the M3 plan, in words: the sign of the Policy B -
    Policy A savings interval at budget k says which policy saves more."""
    row, precision = difference_row(table, "savings", k), difference_row(table, "precision_at_k", k)
    verdict = {"above": "the interval is above 0, so Policy B (expected loss) saves more",
               "below": "the interval is below 0, so Policy A (score) saves more",
               "includes": "the interval includes 0, so neither policy saves more"}
    return (f"Policy B - Policy A savings at k = {k} = "
            f"{with_interval(row['difference'], row['difference_low'], row['difference_high'], '+,.0f')} dollars: "
            f"{verdict[side_of_zero(row)]}. Precision@{k} changes by "
            f"{with_interval(precision['difference'], precision['difference_low'], precision['difference_high'], '+.3f')}.")


def format_friction(table: pd.DataFrame) -> pd.DataFrame:
    """The B - A savings by k and friction cost as text: one row per k, one column per friction cost."""
    cells = table.assign(cell=[with_interval(d, low, high, "+,.0f") for d, low, high
                               in zip(table["difference"], table["difference_low"], table["difference_high"])])
    wide = cells.pivot(index="k", columns="friction_cost", values="cell")
    wide.columns = [f"Friction ${f:g}" for f in wide.columns]
    return wide.reset_index()


def format_policy_c(table: pd.DataFrame, k: int) -> pd.DataFrame:
    """The Policy C table as text."""
    rows = []
    for row in table.to_dict("records"):
        rows.append({
            "Review ($)": f"{row['review_cost']:g}",
            "Friction ($)": f"{row['friction_cost']:g}",
            "Alerts per day, mean (min-max)": f"{row['alerts_mean']:.1f} ({row['alerts_min']}-{row['alerts_max']})",
            "Precision": format(row["precision"], ".3f"),
            "Recall": format(row["recall"], ".3f"),
            "Savings ($)": with_interval(row["savings"], row["savings_low"], row["savings_high"], ",.0f"),
            f"Policy A savings, k = {k}": format(row[POLICY_A], ",.0f"),
            f"Policy B savings, k = {k}": format(row[POLICY_B], ",.0f"),
        })
    return pd.DataFrame(rows)


def format_reliability(table: pd.DataFrame) -> pd.DataFrame:
    """The reliability table as text; an empty bin has no mean p or fraud rate."""
    def maybe(value: float) -> str:
        return "" if pd.isna(value) else format(value, ".3f")

    return pd.DataFrame({
        "Calibrated p": [f"{max(b.left, 0):.1f}-{b.right:.1f}" for b in table.index],
        "Transactions": [format(n, ",") for n in table["rows"]],
        "Mean p": [maybe(v) for v in table["mean_p"]],
        "Fraud rate": [maybe(v) for v in table["fraud_rate"]],
        "Expected frauds": [format(v, ",.1f") for v in table["expected"]],
        "Actual frauds": [format(int(v), ",") for v in table["actual"]],
    })


def format_daily_frauds(daily: pd.DataFrame) -> pd.DataFrame:
    """Expected vs actual frauds per day as text, with the total."""
    rows = [{"Day": str(day), "Expected frauds (sum of p)": format(row["expected"], ",.1f"),
             "Actual frauds": format(int(row["actual"]), ",")} for day, row in daily.iterrows()]
    rows.append({"Day": "All", "Expected frauds (sum of p)": format(daily["expected"].sum(), ",.1f"),
                 "Actual frauds": format(int(daily["actual"].sum()), ",")})
    return pd.DataFrame(rows)


def plot_policies(points: pd.DataFrame, review: float, friction: float, path: Path, where: str) -> None:
    """RQ3 figure: each policy's savings against the alerts it sends a day, at the headline costs.

    Policies A and B are lines over the budgets k (they send k alerts a day);
    Policy C has no cap, so it is one point wherever its threshold puts it. The
    bars are 95% intervals. Alerts on the x axis show what each policy's
    savings cost in analyst time. where names the window in the title.
    """
    fig = Figure(figsize=(7.5, 4.2))
    ax = fig.subplots()
    for policy, marker in [(POLICY_A, "o"), (POLICY_B, "s"), (POLICY_C, "D")]:
        rows = points[points["policy"] == policy]
        savings, low, high = (rows[c].to_numpy() for c in ["savings", "savings_low", "savings_high"])
        ax.errorbar(rows["alerts_per_day"].to_numpy(), savings, yerr=np.vstack([savings - low, high - savings]),
                    color=POLICY_COLORS[policy], linewidth=2, marker=marker, markersize=6, capsize=3,
                    label=NAMES[policy])
    c = points[points["policy"] == POLICY_C].iloc[0]
    ax.annotate(f"{c['alerts_per_day']:.0f} alerts a day", (c["alerts_per_day"], c["savings"]),
                xytext=(-10, 0), textcoords="offset points", ha="right", va="center")
    # "\\$" is a plain dollar sign: matplotlib reads text between two "$" as a maths formula.
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "\\$0" if value == 0 else f"\\${value / 1000:,.0f}k"))
    ax.set_xlim(0, points["alerts_per_day"].max() * 1.08)
    ax.set_ylim(bottom=min(0, points["savings_low"].min()))
    ax.set(xlabel="Mean alerts per day (Policies A and B: the budget k)", ylabel="Savings over the window",
           title=f"Savings by policy {where}, review \\${review:g}, friction \\${friction:g}")
    ax.legend(frameon=False, loc="upper left")
    compare._tidy(ax)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def rq3_results(scored: pd.DataFrame, counts: pd.DataFrame, cfg: dict, fit_scored: pd.DataFrame) -> dict:
    """Everything the RQ3 section needs: the tables (numbers), the figure points and the calibration check.
    fit_scored: the tune block's scores, which the saved calibrator must match."""
    p, calibrator = load_calibrated(cfg, scored, fit_scored)
    ev, level, k = cfg["evaluation"], cfg["stats"]["level"], cfg["results"]["decision_k"]
    review, friction = ev["review_cost"], ev["friction_cost"]
    days = policy_days(scored, p, ev["budgets"], ev["review_costs"], ev["friction_costs"])
    return {
        "rq3": headline_table(days, counts, level, ev["budgets"], review, friction),
        "rq3_friction": friction_table(days, counts, level, ev["budgets"], ev["friction_costs"], review),
        "rq3_c": policy_c_table(days, counts, level, ev["review_costs"], ev["friction_costs"], k),
        "rq3_points": policy_points(days, counts, level, ev["budgets"], review, friction),
        "calibrator": calibrator,
        "check": calibration_check(scored, p, cfg),
    }


def rq3_markdown(rq3: dict, scored: pd.DataFrame, cfg: dict, figure_link: str, split: str) -> str:
    """The text of the RQ3 section, appended to the results file after RQ2."""
    ev, k = cfg["evaluation"], cfg["results"]["decision_k"]
    review, friction = ev["review_cost"], ev["friction_cost"]
    calibrator, check = rq3["calibrator"], rq3["check"]
    first, last = calibrator["fit_days"]
    days = scored[DAY].nunique()
    model = cfg["calibration"]["model"]
    if split == "test":
        lead = (f"**Final test.** Policies B and C use p, the {NAMES[model]} score calibrated by the Platt "
                f"calibrator of step 13.1, fitted on days {first}-{last} of block {cfg['split']['tune_blocks'][0]}, "
                f"before the {cfg['split']['gap_days']}-day gap: it never saw these rows. Policy A ranks by the raw "
                f"score, so its rows equal the final test's results (test_results_{model}.csv).")
        rule = "on the final test"
    else:
        lead = (f"**Development check, not the answer to RQ3.** Policies B and C use p, the {NAMES[model]} score "
                f"calibrated by the Platt calibrator of step 13.1, which was fitted on days {first}-{last} of this "
                f"same block ({last - first + 1} of its {days} days). On those days B and C are judged partly on "
                "labels the calibrator saw. RQ3 is answered on the final test (blocks 5-6), whose rows the "
                f"calibrator never sees. Policy A ranks by the raw score, so its rows equal the stage 3 results "
                f"(results_{model}.csv).")
        rule = "rehearsed on block 4"
    lines = [
        "## RQ3: rank by probability or by expected loss? (D15, D16)",
        "",
        lead,
        "",
        "All three policies run on the same LightGBM scores. Policy A: each day's top k by score. Policy B: each "
        "day's top k by expected loss = p x amount, ties to the lower TransactionID. Policy C: no daily cap; "
        "flag a transaction when p x amount > review cost + (1 - p) x friction cost. Savings = fraud amount caught "
        "- review cost x alerts - friction cost x false alerts (D16). The cost settings are assumed values, not "
        "industry facts.",
        "",
        f"### Policies A and B at the headline costs (review ${review:g}, friction ${friction:g})",
        "",
        compare.markdown_table(format_paired(rq3["rq3"], RQ3_METRICS, POLICY_A, POLICY_B)),
        "",
        "Difference = Policy B - Policy A, on the same days. Precision@k and recall@k count transactions, so they "
        "treat a $5 fraud and a $2,000 fraud alike; savings weigh each by its amount.",
        "",
        f"**Decision rule (M3 plan), {rule}.** {rq3_answer(rq3['rq3'], k)}",
        "",
        "### Sensitivity: Policy B - Policy A savings by friction cost",
        "",
        compare.markdown_table(format_friction(rq3["rq3_friction"])),
        "",
        "Dollars over the window, with 95% intervals. The same at every review cost in the grid ("
        + " / ".join(f"${c:g}" for c in ev["review_costs"]) + "): at a fixed k both policies send the same "
        "number of alerts a day, so the review cost takes the same amount off both. Only friction, charged on "
        "false alerts, can change which policy saves more.",
        "",
        "### Policy C over the cost grid",
        "",
        compare.markdown_table(format_policy_c(rq3["rq3_c"], k)),
        "",
        "Policy C has no daily cap, so its alerts per day follow the costs, not the team's capacity. Precision "
        "and recall are means over days, as for A and B. Policy A's and Policy B's savings at the same costs are "
        f"given for scale, at k = {k}.",
        "",
        f"![Savings by policy against alerts per day]({figure_link})",
        "",
        "### Calibration check (D14)",
        "",
        f"Calibrator (step 13.1, read from {cfg['files']['calibrator']}): slope {calibrator['slope']:.4f}, "
        f"intercept {calibrator['intercept']:.4f}, fitted on days {first}-{last} ({calibrator['fit_rows']:,} "
        f"transactions, {calibrator['fit_frauds']:,} frauds). Checked on days {check['days'][0]}-{check['days'][1]}, "
        f"which it did not see: {check['rows']:,} transactions, {check['frauds']:,} frauds. Brier score (mean "
        f"squared error of the probability, lower is better): raw score {check['brier_raw']:.4f}, calibrated p "
        f"{check['brier_calibrated']:.4f}.",
        "",
        compare.markdown_table(format_reliability(check["reliability"])),
        "",
        f"{cfg['calibration']['bins']} equal-width bins of calibrated p. Well calibrated: in each bin the mean p is "
        "close to the fraud rate, and the expected frauds (the sum of p) close to the actual ones. Bins with few "
        "transactions are noisy.",
        "",
        compare.markdown_table(format_daily_frauds(check["daily"])),
        "",
    ]
    return "\n".join(lines)


def load_drift(cfg: dict, split: str, stage3: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The drift run's scores, feature PSI and stability screen (steps 14.3a, 14.4), read, not refitted.

    On the tune block (block 4) the retrained arm was fitted on exactly the M2
    training rows, so its scores must equal stage 3's LightGBM scores, value
    for value, on the same rows (in the final test, the final test's block-4
    LightGBM scores, which equal stage 3's). Otherwise one of the files is left
    over from another run, and the script stops before computing anything.
    """
    run = DRIFT_RUNS[split]
    processed, files = cfg["paths"]["processed_dir"], cfg["files"]
    drift = pd.read_parquet(processed / files["drift_scores"].format(run=run))
    feature_psi = pd.read_csv(processed / files["drift_psi"].format(run=run), index_col="feature",
                              float_precision="round_trip")
    feature_psi.columns = feature_psi.columns.astype(int)  # block numbers
    screen = pd.read_csv(processed / files["drift_screen"].format(run=run), index_col="feature",
                         float_precision="round_trip")
    tune = drift[drift[BLOCK].isin(cfg["split"]["tune_blocks"])].reset_index(drop=True)
    rows = [KEY, DAY, LABEL, AMOUNT]
    if not (tune[rows].equals(stage3[rows]) and np.array_equal(tune[RETRAINED], stage3[SCORE])):
        rerun = "python -m src.models.final_test" if run == "test" else f"python -m src.models.drift --{run}"
        raise ValueError(f"The {run} drift scores do not reproduce stage 3's {cfg['drift']['model']} scores on "
                         f"the tune block; rerun {rerun}")
    return drift, feature_psi, screen


def arm_values(rows: pd.DataFrame, arms: list[str], cfg: dict) -> tuple[dict, dict]:
    """Each arm's metrics on these rows, all resampled with the same drawn days, so they are paired (D18)."""
    evaluation, stats = cfg["evaluation"], cfg["stats"]
    counts = day_counts(rows[DAY], stats["n_resamples"], cfg["seed"])
    values, resampled = {}, {}
    for arm in arms:
        start = time.perf_counter()
        values[arm], resampled[arm] = metric_values(rows.assign(**{SCORE: rows[arm]}), evaluation["budgets"],
                                                    evaluation["review_cost"], counts)
        logger.info("%s on days %d-%d: %d resamples in %.0f s", arm, rows[DAY].min(), rows[DAY].max(),
                    len(counts), time.perf_counter() - start)
    return values, resampled


def month_table(drift: pd.DataFrame, by_block: dict, cfg: dict, arms: list[str]) -> pd.DataFrame:
    """One row per block and arm: the block's fraud rate, and PR-AUC, ROC-AUC and precision at the
    decision k, each with its interval from that block's own days.

    Precision@k is also given as a share of the block's perfect-ranking
    ceiling (D20): a month with fewer frauds caps precision@k lower for any
    model, so the share separates decay from a month simply having fewer frauds.
    arms are listed in this order, on the blocks that have them.
    """
    level, k = cfg["stats"]["level"], cfg["results"]["decision_k"]
    rows = []
    for block, (values, resampled) in by_block.items():
        block_rows = drift[drift[BLOCK] == block]
        ceiling = budget_results(compare.perfect_scores(block_rows), [k],
                                 cfg["evaluation"]["review_cost"])["precision_at_k"].item()
        for arm in [arm for arm in arms if arm in values]:
            row = {"block": block, "arm": arm, "first_day": block_rows[DAY].min(), "last_day": block_rows[DAY].max(),
                   "fraud_rate": block_rows[LABEL].mean(), "ceiling": ceiling}
            for metric, key in [("pr_auc", ("pr_auc", None)), ("roc_auc", ("roc_auc", None)),
                                ("precision_at_k", ("precision_at_k", k))]:
                row[metric] = values[arm][key]
                row[f"{metric}_low"], row[f"{metric}_high"] = interval(resampled[arm][key], level)
            row["share_of_ceiling"] = row["precision_at_k"] / ceiling
            rows.append(row)
    return pd.DataFrame(rows)


def psi_bands(feature_psi: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per block, how many features show a small, moderate or large shift (D21), and the median and largest PSI.

    Bands: below small_shift; from small_shift to large_shift, both included; above large_shift.
    """
    small, large = cfg["psi"]["small_shift"], cfg["psi"]["large_shift"]
    return pd.DataFrame([{"block": block, "small": int((col < small).sum()),
                          "moderate": int(col.between(small, large).sum()), "large": int((col > large).sum()),
                          "median": col.median(), "max": col.max()}
                         for block, col in feature_psi.items()])


def stable_table(drift: pd.DataFrame, by_block: dict, cfg: dict) -> pd.DataFrame:
    """Stable - frozen on each block's rows, paired on that block's drawn days (D18).

    Block by block, not pooled: both models are fitted once on the same
    window, so the question is whether the gap between them changes as the
    months pass. Wilcoxon p on the precision@k row, as in the other tables.
    """
    level, k, review = cfg["stats"]["level"], cfg["results"]["decision_k"], cfg["evaluation"]["review_cost"]
    tables = []
    for block, (values, resampled) in by_block.items():
        rows = drift[drift[BLOCK] == block]
        table = paired_table(values, resampled, level, [k], FROZEN, STABLE, STABLE_METRICS)
        table["wilcoxon_p"] = wilcoxon_column(table, rows.assign(**{SCORE: rows[FROZEN]}),
                                              rows.assign(**{SCORE: rows[STABLE]}), review)
        tables.append(table.assign(block=block))
    return pd.concat(tables, ignore_index=True)


def rq4_results(drift: pd.DataFrame, feature_psi: pd.DataFrame, cfg: dict) -> dict:
    """Everything the RQ4, PSI and stability screen sections need, from the drift scores and the feature PSI.

    The first block has no retrained arm: there the retrained model IS the
    frozen one (D20). Recovery is retrained - frozen on the rows of every later
    block together (block 4 in the rehearsal, blocks 5-6 in the final test, as
    the decision rule asks), paired on the same drawn days. The stable arm is
    resampled with the same drawn days as the other two, which leaves their
    values as they were.
    """
    blocks = sorted(drift[BLOCK].unique())
    later = blocks[1:]
    by_block = {block: arm_values(drift[drift[BLOCK] == block],
                                  [FROZEN, STABLE] if block == blocks[0] else [FROZEN, RETRAINED, STABLE], cfg)
                for block in blocks}
    later_rows = drift[drift[BLOCK].isin(later)]
    # With one later block its rows and drawn days are those of by_block, so its values are reused.
    values, resampled = by_block[later[0]] if len(later) == 1 else arm_values(later_rows, [FROZEN, RETRAINED], cfg)
    evaluation, level = cfg["evaluation"], cfg["stats"]["level"]
    recovery = paired_table(values, resampled, level, evaluation["budgets"], FROZEN, RETRAINED, TRANSACTION_METRICS)
    recovery["wilcoxon_p"] = wilcoxon_column(recovery, later_rows.assign(**{SCORE: later_rows[FROZEN]}),
                                             later_rows.assign(**{SCORE: later_rows[RETRAINED]}),
                                             evaluation["review_cost"])
    # The score's PSI: the frozen model's scores on its first block are the reference (D21 deviation, step 14.3a).
    first_scores = drift.loc[drift[BLOCK] == blocks[0], FROZEN]
    score_psi = pd.Series({block: psi(first_scores, drift.loc[drift[BLOCK] == block, FROZEN],
                                      cfg["psi"]["bins"], cfg["psi"]["floor"]) for block in later}, name="psi")
    return {"rq4": recovery, "rq4_months": month_table(drift, by_block, cfg, [FROZEN, RETRAINED]),
            "psi_bands": psi_bands(feature_psi, cfg), "score_psi": score_psi,
            "rq4_stable": stable_table(drift, by_block, cfg)}


def blocks_text(blocks: list[int]) -> str:
    """'block 4' or 'blocks 5-6'."""
    return f"block {blocks[0]}" if len(blocks) == 1 else f"blocks {blocks[0]}-{blocks[-1]}"


def rq4_answer(table: pd.DataFrame, k: int, window: str) -> str:
    """The RQ4 decision rule from the M3 plan, in words: retraining recovers performance if the
    retrained - frozen precision@k interval is above 0. PR-AUC is the second measure."""
    row, pr_auc = difference_row(table, "precision_at_k", k), difference_row(table, "pr_auc")
    verdict = {"above": "the interval is above 0, so retraining recovers performance",
               "below": "the interval is below 0, so retraining makes the model measurably worse",
               "includes": "the interval includes 0, so retraining recovers no measurable performance"}
    pr_auc_side = {"above": "is above 0", "below": "is below 0", "includes": "includes 0"}
    return (f"Retrained - frozen precision@{k} on {window} = "
            f"{with_interval(row['difference'], row['difference_low'], row['difference_high'], '+.3f')}: "
            f"{verdict[side_of_zero(row)]}. PR-AUC, the second measure: "
            f"{with_interval(pr_auc['difference'], pr_auc['difference_low'], pr_auc['difference_high'], '+.4f')}, "
            f"which {pr_auc_side[side_of_zero(pr_auc)]}.")


def format_months(months: pd.DataFrame, k: int) -> pd.DataFrame:
    """The by-month table as text."""
    rows = []
    for row in months.to_dict("records"):
        text = {"Block": str(row["block"]), "Days": f"{row['first_day']}-{row['last_day']}", "Model": NAMES[row["arm"]],
                "Fraud rate": format(row["fraud_rate"], ".2%")}
        for metric in ["pr_auc", "roc_auc", "precision_at_k"]:
            label = f"Precision@{k}" if metric == "precision_at_k" else LABELS[metric]
            text[label] = with_interval(row[metric], row[f"{metric}_low"], row[f"{metric}_high"], DECIMALS[metric])
        text[f"Ceiling@{k}"] = format(row["ceiling"], ".3f")
        text["Share of ceiling"] = format(row["share_of_ceiling"], ".1%")
        rows.append(text)
    return pd.DataFrame(rows)


def format_psi_bands(bands: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    small, large = cfg["psi"]["small_shift"], cfg["psi"]["large_shift"]
    return pd.DataFrame([{"Block": str(row["block"]), f"Below {small:g}": row["small"],
                          f"{small:g} to {large:g}": row["moderate"], f"Above {large:g}": row["large"],
                          "Median": format(row["median"], ".4f"), "Largest": format(row["max"], ".4f")}
                         for row in bands.to_dict("records")])


def format_top_features(feature_psi: pd.DataFrame, n: int) -> pd.DataFrame:
    """The n features with the largest PSI in the last block, with their PSI in every block."""
    top = feature_psi.sort_values(feature_psi.columns[-1], ascending=False, kind="stable").head(n)
    return pd.DataFrame([{"Feature": feature, **{f"Block {block}": format(value, ".4f") for block, value in row.items()}}
                         for feature, row in top.iterrows()])


def plot_drift(months: pd.DataFrame, k: int, title: str, path: Path) -> None:
    """RQ4 figure: precision@k and PR-AUC by block, frozen and retrained, with 95% intervals.

    Two panels, not two y-axes: the measures have different scales. The
    retrained line starts on the first block's frozen point, because there the
    two are the same model; its markers are on the later blocks only. On the
    later blocks the two arms are moved a little apart so their interval bars
    do not hide each other. The legend sits below the panels, clear of the data.
    """
    fig = Figure(figsize=(8, 3.9), layout="constrained")
    axes = fig.subplots(1, 2)
    blocks = months["block"].unique()
    frozen = months[months["arm"] == FROZEN].set_index("block")
    retrained = pd.concat([frozen.iloc[[0]], months[months["arm"] == RETRAINED].set_index("block")])
    apart = 0.04  # in blocks
    for ax, metric, label in [(axes[0], "precision_at_k", f"Precision@{k} (mean over days)"),
                              (axes[1], "pr_auc", "PR-AUC")]:
        for arm, rows, marker in [(FROZEN, frozen, "o"), (RETRAINED, retrained, "s")]:
            x = rows.index.to_numpy(dtype=float) + (apart if arm == RETRAINED else -apart)
            x[0] = blocks[0] - apart  # both arms start on the same point
            value, low, high = (rows[c].to_numpy() for c in [metric, f"{metric}_low", f"{metric}_high"])
            shown = slice(None) if arm == FROZEN else slice(1, None)  # retrained: no marker on the first block
            ax.plot(x, value, color=ARM_COLORS[arm], linewidth=2, label=NAMES[arm])
            ax.errorbar(x[shown], value[shown], yerr=np.vstack([value - low, high - value])[:, shown], fmt=marker,
                        color=ARM_COLORS[arm], markersize=7, capsize=3)
        ax.set_xticks(blocks, [f"Block {b}" for b in blocks])
        ax.set_xlim(blocks[0] - 0.4, blocks[-1] + 0.4)
        ax.set_title(label, fontsize=10)
        compare._tidy(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=150)


def rq4_markdown(rq4: dict, drift: pd.DataFrame, feature_psi: pd.DataFrame, cfg: dict, figure_link: str,
                 split: str) -> str:
    """The text of the RQ4 and PSI sections, appended to the results file after RQ3."""
    k, split_cfg = cfg["results"]["decision_k"], cfg["split"]
    gap, tune = split_cfg["gap_days"], split_cfg["tune_blocks"][0]
    blocks = sorted(drift[BLOCK].unique())
    first, later = blocks[0], blocks[1:]
    first_day = {block: drift.loc[drift[BLOCK] == block, DAY].min() for block in blocks}
    frozen_last = first_day[first] - gap - 1
    retrained_windows = ", ".join(f"days 0-{first_day[block] - gap - 1} for block {block}" for block in later)
    final_blocks = cfg["drift"]["eval_blocks"]
    final_frozen_last = (final_blocks[0] - 1) * split_cfg["block_days"] - gap - 1
    m2_last = (tune - 1) * split_cfg["block_days"] - gap - 1  # the last day of the M2 training rows
    months, review = rq4["rq4_months"], cfg["evaluation"]["review_cost"]
    frozen = months[months["arm"] == FROZEN].set_index("block")

    def by_block(metric: str, decimals: str) -> str:
        return " -> ".join(format(frozen.loc[block, metric], decimals) for block in blocks)

    decay = (f"precision@{k} {by_block('precision_at_k', '.3f')} (share of ceiling "
             f"{by_block('share_of_ceiling', '.1%')}), PR-AUC {by_block('pr_auc', '.4f')}, "
             f"ROC-AUC {by_block('roc_auc', '.4f')}")
    psi_cfg = cfg["psi"]
    score_psi = ", ".join(f"block {block}: {value:.4f}" for block, value in rq4["score_psi"].items())
    arms = (f"Frozen: LightGBM fitted once on days 0-{frozen_last} and used unchanged on {blocks_text(blocks)}. "
            "Retrained: before each later block, the preprocessing state and the model are refitted from scratch "
            f"on every day up to the {gap}-day gap ({retrained_windows}). On block {first} the retrained model is "
            "the frozen one.")
    if split == "test":
        lead = (f"**Final test.** {arms} It is the Milestone 2 LightGBM: the script stops unless its block-{first} "
                "scores equal the final test's LightGBM scores, which equal stage 3's.")
        rule = f"on the final test ({blocks_text(later)})"
    else:
        lead = (f"**Rehearsal on validation data, not the answer to RQ4.** {arms} Days {first_day[first]}-{m2_last} "
                f"of block {first} are Milestone 2 training rows, but this frozen model never saw them. Block "
                f"{tune}'s retrained model is the Milestone 2 LightGBM: the script stops unless its scores equal "
                f"stage 3's exactly. RQ4 is answered on the final test ({blocks_text(final_blocks)}, frozen on days "
                f"0-{final_frozen_last}).")
        rule = f"rehearsed on {blocks_text(later)}"
    lines = [
        "",
        "## RQ4: how fast does a frozen model decay, and how much does retraining recover? (D20)",
        "",
        f"{lead} Both arms use the D11 settings, with D2 early stopping inside their own window. Policy A (each "
        f"day's top k by score), review cost ${review} per alert.",
        "",
        "### By month",
        "",
        compare.markdown_table(format_months(months, k)),
        "",
        f"Each value with its {cfg['stats']['level']:.0%} interval from a bootstrap of that block's own days. "
        f"Ceiling@{k}: a perfect ranking's precision@{k} on that block, below 1 on days with fewer than {k} frauds. "
        f"Share of ceiling = precision@{k} / ceiling, so a month with fewer frauds does not look like decay. "
        "Different months hold different transactions, so a change from one month to the next is not a paired "
        "difference and gets no interval.",
        "",
        f"Frozen model, {blocks_text(blocks)}: {decay}.",
        "",
        f"### Recovery: retrained - frozen on the same rows ({blocks_text(later)})",
        "",
        compare.markdown_table(format_paired(rq4["rq4"], TRANSACTION_METRICS, FROZEN, RETRAINED)),
        "",
        "Difference = retrained - frozen, both scoring the same transactions on the same drawn days (D18), so "
        "the month's own difficulty and fraud rate cancel out.",
        "",
        f"**Decision rule (M3 plan), {rule}.** {rq4_answer(rq4['rq4'], k, blocks_text(later))}",
        "",
        f"![Frozen and retrained LightGBM by month]({figure_link})",
        "",
        "## Drift monitor: PSI (D21)",
        "",
        f"Population Stability Index of each of the frozen model's {len(feature_psi)} features, encoded as the "
        f"frozen model sees them, between its training window (days 0-{frozen_last}) and each block. Labels are not "
        f"used. Up to {psi_cfg['bins']} bins at the training window's deciles, missing values in a bin of their own; "
        "tied deciles merge, so a mostly-zero column (most V and C columns) gets two or three bins and its PSI "
        f"sees only shifts between zero, non-zero and missing. Below {psi_cfg['small_shift']:g}: small shift; above "
        f"{psi_cfg['large_shift']:g}: large (rules of thumb; Siddiqi, 2006).",
        "",
        compare.markdown_table(format_psi_bands(rq4["psi_bands"], cfg)),
        "",
        f"The {cfg['results']['psi_top']} features with the largest PSI in block {blocks[-1]}:",
        "",
        compare.markdown_table(format_top_features(feature_psi, cfg["results"]["psi_top"])),
        "",
        f"The frozen model's score, against its own scores on block {first} (the first block it scored, as the "
        f"reference): {score_psi}. The reference is not the training rows, whose scores are in-sample (a deviation "
        "from D21, logged in the M3 plan).",
        "",
    ]
    return "\n".join(lines)


def format_stable(table: pd.DataFrame) -> pd.DataFrame:
    """The stable - frozen table as text, each row's block first."""
    text = format_paired(table, STABLE_METRICS, FROZEN, STABLE)
    text.insert(0, "Block", table["block"].astype(str).to_numpy())
    return text


def stable_markdown(table: pd.DataFrame, screen: pd.DataFrame, drift: pd.DataFrame, cfg: dict, split: str) -> str:
    """The text of the stability screen section (D21, step 14.4), appended after the PSI section."""
    split_cfg, psi_cfg = cfg["split"], cfg["psi"]
    blocks = sorted(drift[BLOCK].unique())
    frozen_last = drift.loc[drift[BLOCK] == blocks[0], DAY].min() - split_cfg["gap_days"] - 1
    late_first = (blocks[0] - 2) * split_cfg["block_days"]  # the frozen window ends in the block before the first
    dropped = screen[screen["dropped"]]
    moderate = screen["psi"].between(psi_cfg["small_shift"], psi_cfg["large_shift"]).sum()
    lines = [
        "",
        "## Stability screen: the frozen model without its unstable features (D21)",
        "",
        f"**{'Final test' if split == 'test' else 'Rehearsal on validation data'}.** Each of the frozen model's "
        f"{len(screen)} features is screened inside "
        f"its own training window: PSI between the window's first block (days 0-{split_cfg['block_days'] - 1}) "
        f"and its last (days {late_first}-{frozen_last}), both encoded as the frozen model sees them. Features "
        f"above {psi_cfg['large_shift']:g} are dropped, and LightGBM is refitted on the same rows with the same "
        "settings (D11, D2) without them. Like the frozen model, it is fitted once and used unchanged on "
        f"{blocks_text(blocks)}. Only the window's own rows decide what is dropped, and no label is read.",
        "",
        f"The screen dropped {len(dropped)} of {len(screen)} features ({len(dropped) / len(screen):.0%}); "
        f"{moderate} more are between {psi_cfg['small_shift']:g} and {psi_cfg['large_shift']:g}.",
        "",
        compare.markdown_table(format_stable(table)),
        "",
        "Difference = stable - frozen on the same block's transactions and drawn days (D18). The M3 plan sets no "
        "decision rule for this arm: if dropping the features that already moved inside the window helps a model "
        f"age, the difference grows from block {blocks[0]} to block {blocks[-1]}.",
        "",
        f"<details><summary>The {len(dropped)} dropped features, with their PSI</summary>",
        "",
        ", ".join(f"{feature} ({value:.3f})" for feature, value in dropped["psi"].items()),
        "",
        "</details>",
        "",
    ]
    return "\n".join(lines)


def by_block_lines(results: dict[str, pd.DataFrame], cfg: dict) -> list[str]:
    """The final test's section by block (D13): every model on every window at the decision k."""
    k, test = cfg["results"]["decision_k"], cfg["split"]["test_blocks"]
    return [
        "## By block (D13)",
        "",
        compare.markdown_table(format_by_block(results, k)),
        "",
        f"Policy A at k = {k}; precision@k and recall@k are means over the window's days, savings its total. "
        f"Read from {cfg['files']['test_results']}. Block "
        f"{cfg['split']['tune_blocks'][0]} is the validation month, scored by the same frozen models, so its rows "
        "equal the Milestone 2 and stage 3 results. Intervals, paired differences and the decision rules below "
        f"use {blocks_text(test)} together.",
        "",
    ]


def report_markdown(tables: dict[str, pd.DataFrame], room: pd.DataFrame, answers: dict[str, str],
                    scored: pd.DataFrame, window: str, split: str, cfg: dict,
                    results: dict[str, pd.DataFrame]) -> str:
    """The text of the results file. tables and answers are keyed as PAIRS. results (the saved
    results tables) is used by the final test's section by block only."""
    stats, review_cost = cfg["stats"], cfg["evaluation"]["review_cost"]
    days = scored[DAY].nunique()
    fraud_card_days = scored[scored[LABEL] == 1].groupby([DAY, UID], observed=True).ngroups
    counts = (f"on days {scored[DAY].min()}-{scored[DAY].max()}: {len(scored):,} transactions, "
              f"{int(scored[LABEL].sum()):,} frauds on {fraud_card_days:,} fraud card-days.")
    if split == "test":
        intro = (f"Final test results {counts} Scored once, at step 15.2, by the models of "
                 "`python -m src.models.final_test`: fitted on the Milestone 2 training rows exactly as in "
                 "Milestone 2, and stopped unless their block-4 scores equal stage 3's. Nothing was tuned on these "
                 "blocks, and nothing is refitted here.")
        rule = "on the final test"
    else:
        intro = (f"Validation results {counts} Not the final test, which is blocks 5-6, scored once at step 15.2. "
                 "Read from the score files saved by stage 3; nothing is refitted, so the logistic regression and "
                 "LightGBM values equal the Milestone 2 results (m2_comparison.md).")
        rule = "rehearsed on block 4"

    def paired(name: str, metrics: list[str]) -> str:
        return compare.markdown_table(format_paired(tables[name], metrics, *PAIRS[name]))

    lines = [
        f"# Milestone 3 results: {window}",
        "",
        f"Generated by `python -m src.evaluation.results --split {split}`. Do not edit by hand: a rerun "
        "overwrites this file.",
        "",
        f"{intro} Policy A (each day's top k transactions by score), review cost ${review_cost} per alert.",
        "",
        f"Intervals: {stats['level']:.0%} day-level paired bootstrap (D18): {stats['n_resamples']:,} resamples "
        f"of the {days} days, seed {cfg['seed']}, with the same drawn days for every scoring. A difference is "
        "measurable when its interval excludes 0. Wilcoxon p: two-sided signed-rank test on the "
        f"{days} daily precision@k differences.",
        "",
        *(by_block_lines(results, cfg) if split == "test" else []),
        "## RQ1: LightGBM vs the logistic baseline",
        "",
        paired("rq1", TRANSACTION_METRICS),
        "",
        "Difference = LightGBM - logistic regression. Precision@k and recall@k are means over days (D9); "
        "savings are totals over the window.",
        "",
        compare.markdown_table(format_room(room)),
        "",
        "Share of room closed = difference / (perfect ranking - logistic regression), as in step 8.2. A "
        "perfect ranking puts every fraud above every genuine transaction.",
        "",
        f"**Decision rule (M3 plan), {rule}.** {answers['rq1']}",
        "",
        "## Card level (D19)",
        "",
        compare.markdown_table(format_paired(tables["rq1"], CARD_METRICS, *PAIRS["rq1"]).drop(columns="Wilcoxon p")),
        "",
        "Alerts are still sent per transaction; here each card (uid, D3) counts once per day. Card precision@k "
        "= alerted cards with at least one alerted fraud / alerted cards. Card recall@k = those cards / cards "
        "with at least one fraud that day. Both are means over days. Alerts per alerted card = all alerts / "
        "all alerted cards: above 1, some cards took several of a day's k alerts.",
        "",
        "## RQ2: does an anomaly score add lift? (D17)",
        "",
        "LightGBM + anomaly score is LightGBM with the same settings (D11) and one more feature: the Isolation "
        "Forest anomaly score, from a forest fitted on the training rows without labels. Both models are fitted "
        f"on the same training rows and scored on the same {'test' if split == 'test' else 'block-4'} rows.",
        "",
        paired("rq2", TRANSACTION_METRICS),
        "",
        "Difference = LightGBM + anomaly score - LightGBM.",
        "",
        f"**Decision rule (M3 plan), {rule}.** {answers['rq2']}",
        "",
        "### The anomaly score alone",
        "",
        "The Isolation Forest score used as the ranking by itself, against a random ranking of the same rows "
        f"(one draw, seed {cfg['seed']}). On average a random ranking has ROC-AUC 0.5 and a precision@k equal "
        f"to the day's fraud rate ({scored[LABEL].mean():.2%} over the window).",
        "",
        paired("anomaly", TRANSACTION_METRICS),
        "",
        f"Difference = Isolation Forest - random ranking. {answers['anomaly']}",
        "",
    ]
    return "\n".join(lines)


def write_results(cfg: dict, split: str) -> dict[str, pd.DataFrame]:
    """Compute every metric with its interval, write the results file, and
    return the paired tables (numbers, not text), keyed as PAIRS.

    validation: stage 3's block-4 files. test: the final test's files, scored
    on the test blocks together; their block-4 rows are the tune block that the
    drift file and the calibrator are checked against."""
    if split == "test":
        results, scores, tune_scores = load_test_inputs(cfg)  # one score file; it reproduces every results table
    else:
        results, scores = compare.load_inputs(cfg, SCORED_MODELS)  # same rows in every file; each reproduces its CSV
        tune_scores = scores  # the validation window is the tune block itself
    check_cards(scores)
    # Checked now, so a stale drift file stops the script before the long bootstrap.
    drift, feature_psi, screen = load_drift(cfg, split, tune_scores[cfg["drift"]["model"]])
    evaluation, stats = cfg["evaluation"], cfg["stats"]
    budgets, review_cost = evaluation["budgets"], evaluation["review_cost"]
    scores[RANDOM] = random_scores(scores[BASELINE], cfg["seed"])
    # One set of drawn days for every scoring, so that differences are paired (D18).
    counts = day_counts(scores[BASELINE][DAY], stats["n_resamples"], cfg["seed"])

    values, resampled = {}, {}
    for m, scored in scores.items():
        start = time.perf_counter()
        values[m], resampled[m] = metric_values(scored, budgets, review_cost, counts)
        logger.info("%s: %d resamples in %.0f s", m, len(counts), time.perf_counter() - start)
    tables = {}
    for name, (reference, candidate) in PAIRS.items():
        tables[name] = paired_table(values, resampled, stats["level"], budgets, reference, candidate)
        tables[name]["wilcoxon_p"] = wilcoxon_column(tables[name], scores[reference], scores[candidate], review_cost)

    perfect = budget_results(compare.perfect_scores(scores[BASELINE]), budgets, review_cost)
    room = room_table(tables["rq1"], perfect)
    k = cfg["results"]["decision_k"]
    answers = {"rq1": rq1_answer(tables["rq1"], room, k), "rq2": rq2_answer(tables["rq2"], k),
               "anomaly": anomaly_answer(tables["anomaly"], k)}
    window = results[BASELINE]["window"].iloc[-1]  # the last window: block 4, or the test blocks together (D13)
    text = report_markdown(tables, room, answers, scores[BASELINE], window, split, cfg, results)
    final = split == "test"

    # RQ3 (D15, D16): Policies A-C on the calibration model's scores, with the same drawn days.
    start = time.perf_counter()
    model = cfg["calibration"]["model"]
    rq3 = rq3_results(scores[model], counts, cfg, tune_scores[model])
    reports_dir, figures_dir = cfg["paths"]["reports_dir"], cfg["paths"]["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure = figures_dir / cfg["results"]["figures"][split]["policies"]
    where = (f"on the final test ({blocks_text(cfg['split']['test_blocks'])})" if final
             else "on block 4 (development check)")
    plot_policies(rq3["rq3_points"], evaluation["review_cost"], evaluation["friction_cost"], figure, where)
    logger.info("RQ3 in %.0f s; saved %s", time.perf_counter() - start, figure)
    link = Path(os.path.relpath(figure, reports_dir)).as_posix()  # relative, so it works on GitHub and in a clone
    text += rq3_markdown(rq3, scores[model], cfg, link, split)

    # RQ4 (D20), the PSI monitor and the stability screen (D21): the drift run's three arms, feature PSI and screen.
    start = time.perf_counter()
    rq4 = rq4_results(drift, feature_psi, cfg)
    figure = figures_dir / cfg["results"]["figures"][split]["drift"]
    run = "final test" if final else f"{DRIFT_RUNS[split]} on {split} data"
    plot_drift(rq4["rq4_months"], cfg["results"]["decision_k"], f"Frozen vs retrained LightGBM by block ({run})",
               figure)
    logger.info("RQ4 in %.0f s; saved %s", time.perf_counter() - start, figure)
    text += rq4_markdown(rq4, drift, feature_psi, cfg, Path(os.path.relpath(figure, reports_dir)).as_posix(), split)
    text += stable_markdown(rq4["rq4_stable"], screen, drift, cfg, split)

    out = reports_dir / cfg["files"][REPORT_FILES[split]]
    out.write_text(text, encoding="utf-8")
    logger.info("saved %s", out)
    return tables | {name: rq3[name] for name in ["rq3", "rq3_friction", "rq3_c", "rq3_points"]} | rq4


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the Milestone 3 results with day-level intervals.")
    parser.add_argument("--split", choices=list(REPORT_FILES), required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    set_seed(cfg["seed"])  # the bootstrap is seeded from cfg["seed"] directly; kept so every entry point starts the same way
    start = time.perf_counter()
    write_results(cfg, args.split)
    logger.info("done in %.0f s", time.perf_counter() - start)


if __name__ == "__main__":
    main()
