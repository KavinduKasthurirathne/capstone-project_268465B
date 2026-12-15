"""Milestone 3 results, each with a day-level 95% interval (D18).

Run with: python -m src.evaluation.results --split validation
after:    python -m src.models.train --model baseline
          python -m src.models.train --model lgbm
          python -m src.models.train --model lgbm_if
          python -m src.models.train --model iforest

It reads only what stage 3 saved (the results CSVs and the block-4 score
files) and refits nothing. The values on the window are the stage 3 ones
(for the baseline and LightGBM, the Milestone 2 ones); what is new is a 95%
interval around each value and around each difference between two scorings,
the RQ1 and RQ2 decision rules from the M3 plan, and the card-level metrics
(D19). Every number is a *validation* result on block 4. The final test
(blocks 5-6) is added as --split test at step 15.1, and later steps add the
RQ3 and RQ4 sections.
"""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd

from src.evaluation import compare
from src.evaluation.compare import BASELINE, IMPROVED
from src.evaluation.metrics import (UID, budget_results, daily_card_metrics, daily_metrics, ranking_metrics,
                                    summarise_card_days, summarise_days)
from src.evaluation.policy import DAY, SCORE, top_k_per_day
from src.evaluation.stats import (day_counts, interval, resample_mean, resample_ranking, resample_sum,
                                  wilcoxon_p)
from src.features.preprocess import LABEL
from src.utils.config import load_config, set_seed

logger = logging.getLogger(__name__)

# The config key of each split's report file. "test" (blocks 5-6) is added at step 15.1.
REPORT_FILES = {"validation": "validation_report"}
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


def check_cards(scores: dict[str, pd.DataFrame]) -> None:
    """Card-level metrics need the same uid column in every score file (saved since step 11.1)."""
    if any(UID not in scored.columns for scored in scores.values()):
        raise ValueError("A score file has no uid column; rerun stage 3 (python -m src.models.train) for every model")
    if any(not scored[UID].equals(scores[BASELINE][UID]) for scored in scores.values()):
        raise ValueError("The score files hold different card IDs; rerun stage 3 for every model")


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
                 reference: str, candidate: str) -> pd.DataFrame:
    """One row per metric (and k): each scoring's value with its interval, and the
    candidate - reference difference with its interval.

    The difference's interval comes from the differences resample by resample,
    not from the two scorings' intervals, because both were resampled on the
    same days (D18). measurable = the difference's interval excludes 0.
    """
    rows = []
    for metric in TRANSACTION_METRICS + CARD_METRICS:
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


def report_markdown(tables: dict[str, pd.DataFrame], room: pd.DataFrame, answers: dict[str, str],
                    scored: pd.DataFrame, window: str, split: str, cfg: dict) -> str:
    """The text of the results file. tables and answers are keyed as PAIRS."""
    stats, review_cost = cfg["stats"], cfg["evaluation"]["review_cost"]
    days = scored[DAY].nunique()
    fraud_card_days = scored[scored[LABEL] == 1].groupby([DAY, UID], observed=True).ngroups

    def paired(name: str, metrics: list[str]) -> str:
        return compare.markdown_table(format_paired(tables[name], metrics, *PAIRS[name]))

    lines = [
        f"# Milestone 3 results: {window}",
        "",
        f"Generated by `python -m src.evaluation.results --split {split}`. Do not edit by hand: a rerun "
        "overwrites this file.",
        "",
        f"Validation results on days {scored[DAY].min()}-{scored[DAY].max()}: {len(scored):,} transactions, "
        f"{int(scored[LABEL].sum()):,} frauds on {fraud_card_days:,} fraud card-days. Not the final test, which "
        "is blocks 5-6, scored once at step 15.2. Read from the score files saved by stage 3; nothing is "
        "refitted, so the logistic regression and LightGBM values equal the Milestone 2 results "
        "(m2_comparison.md). Policy A (each day's top k transactions by score), review cost "
        f"${review_cost} per alert.",
        "",
        f"Intervals: {stats['level']:.0%} day-level paired bootstrap (D18): {stats['n_resamples']:,} resamples "
        f"of the {days} days, seed {cfg['seed']}, with the same drawn days for every scoring. A difference is "
        "measurable when its interval excludes 0. Wilcoxon p: two-sided signed-rank test on the "
        f"{days} daily precision@k differences.",
        "",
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
        f"**Decision rule (M3 plan), rehearsed on block 4.** {answers['rq1']}",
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
        "on the same training rows and scored on the same block-4 rows.",
        "",
        paired("rq2", TRANSACTION_METRICS),
        "",
        "Difference = LightGBM + anomaly score - LightGBM.",
        "",
        f"**Decision rule (M3 plan), rehearsed on block 4.** {answers['rq2']}",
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
    return the paired tables (numbers, not text), keyed as PAIRS."""
    results, scores = compare.load_inputs(cfg, SCORED_MODELS)  # same rows in every file; each reproduces its CSV
    check_cards(scores)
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
    window = results[BASELINE]["window"].iloc[0]
    text = report_markdown(tables, room, answers, scores[BASELINE], window, split, cfg)
    out = cfg["paths"]["reports_dir"] / cfg["files"][REPORT_FILES[split]]
    out.write_text(text, encoding="utf-8")
    logger.info("saved %s", out)
    return tables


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
