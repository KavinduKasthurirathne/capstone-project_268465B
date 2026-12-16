"""Platt calibration of the LightGBM scores (D14), needed by Policies B and C.

Run with: python -m src.models.calibrate
after:    python -m src.models.train --model lgbm

LightGBM is trained with class_weight="balanced" (P2): frauds are weighted up
until the two classes count equally, so its scores rank well but are far too
high to read as the chance of fraud. Policy A only needs the ranking. Policies B
and C multiply the score by the amount and compare it with a cost in dollars,
so they need a real probability.

Platt scaling fits two numbers on rows with known labels:
    p = 1 / (1 + exp(-(slope x logit(score) + intercept)))
where logit(score) = log(score / (1 - score)) is the score's log-odds. This is
a logistic regression with one input and no penalty. With a positive slope, a
higher score always gives a higher p, so the ranking, Policy A's alerts,
PR-AUC and ROC-AUC do not change; a slope of 0 or below raises an error.

It is fitted on the saved block-4 scores of days 90-112 only: block 5 starts
on day 120, and as everywhere else (D2) the newest 7 days of labels are not
yet known when the calibrator is fitted. Days 113-119 are kept back to check
it on rows it has not seen. The slope and intercept are saved, so later steps
and the dashboard reuse them without refitting.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.evaluation.policy import DAY, SCORE
from src.features.preprocess import LABEL
from src.utils.config import load_config, set_seed

logger = logging.getLogger(__name__)


def fit_end_day(cfg: dict) -> int:
    """First day the calibrator may NOT use: the next block's first day minus the gap.

    Blocks are numbered from 1 and day 0 is the first day, so block b ends on
    day b x block_days - 1. With block 4 and a 7-day gap: 120 - 7 = 113.
    """
    split = cfg["split"]
    return max(split["tune_blocks"]) * split["block_days"] - split["gap_days"]


def log_odds(scores) -> np.ndarray:
    """logit(score), refusing scores of exactly 0 or 1, whose log-odds are infinite."""
    scores = np.asarray(scores, dtype="float64")
    if not ((scores > 0) & (scores < 1)).all():
        raise ValueError("Platt scaling needs every score strictly between 0 and 1")
    return logit(scores)


def fit_platt(scored: pd.DataFrame, end_day: int) -> dict:
    """Fit the slope and intercept on the scored rows before end_day.

    scored is a stage 3 score table (block 4). Rows on end_day or later are
    dropped before anything is fitted, so their labels cannot reach the
    calibrator. No penalty: a penalty would pull the slope towards 0, and with
    two numbers and tens of thousands of rows there is nothing to regularise.
    Newton's method converges in a few steps on two numbers.
    """
    fit = scored[scored[DAY] < end_day]
    x = log_odds(fit[SCORE]).reshape(-1, 1)
    model = LogisticRegression(penalty=None, solver="newton-cholesky").fit(x, fit[LABEL])
    slope, intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
    if slope <= 0:
        raise ValueError(f"Calibration slope {slope:.4f} is not positive: higher scores would get "
                         "lower probabilities, which would reverse the ranking")
    return {"slope": slope, "intercept": intercept,
            "fit_days": [int(fit[DAY].min()), int(fit[DAY].max())],
            "fit_rows": len(fit), "fit_frauds": int(fit[LABEL].sum())}


def calibrate(scores, calibrator: dict) -> np.ndarray:
    """Calibrated probability of fraud for each score, from a saved slope and intercept."""
    return expit(calibrator["slope"] * log_odds(scores) + calibrator["intercept"])


def reliability_table(labels, p, bins: int) -> pd.DataFrame:
    """One row per equal-width bin of p: rows, mean p, fraud rate, expected and actual frauds.

    If p is well calibrated, the mean p in each bin is close to that bin's
    fraud rate, and the expected frauds (the sum of p) close to the actual
    ones. The counts show which bins hold too few rows to judge.
    """
    table = pd.DataFrame({"p": np.asarray(p), "fraud": np.asarray(labels)})
    table["bin"] = pd.cut(table["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    return table.groupby("bin", observed=False).agg(
        rows=("p", "size"), mean_p=("p", "mean"), fraud_rate=("fraud", "mean"),
        expected=("p", "sum"), actual=("fraud", "sum"))


def daily_frauds(scored: pd.DataFrame, p) -> pd.DataFrame:
    """Expected frauds (sum of p) against actual frauds, one row per day."""
    per_row = pd.DataFrame({DAY: scored[DAY].to_numpy(), "expected": np.asarray(p),
                            "actual": scored[LABEL].to_numpy()})
    return per_row.groupby(DAY).sum()


def run_calibration(cfg: dict) -> dict:
    """Fit the calibrator on the saved block-4 scores, save it, and log the check on the held-back days.

    Reads only the stage 3 score file of cfg's calibration model; nothing is
    refitted except the two numbers. Returns the saved calibrator.
    """
    processed, files = cfg["paths"]["processed_dir"], cfg["files"]
    model = cfg["calibration"]["model"]
    scored = pd.read_parquet(processed / files["scores"].format(model=model), columns=[DAY, LABEL, SCORE])
    end_day = fit_end_day(cfg)

    calibrator = {"model": model, **fit_platt(scored, end_day)}
    path = processed / files["calibrator"]
    path.write_text(json.dumps(calibrator, indent=2) + "\n", encoding="utf-8")
    fit = scored[scored[DAY] < end_day]
    logger.info("fitted on %s days %d-%d: %d rows, %d frauds | slope %.4f, intercept %.4f | saved %s",
                model, *calibrator["fit_days"], calibrator["fit_rows"], calibrator["fit_frauds"],
                calibrator["slope"], calibrator["intercept"], path)
    logger.info("fit rows: fraud rate %.6f, mean raw score %.6f, mean calibrated p %.6f",
                fit[LABEL].mean(), fit[SCORE].mean(), calibrate(fit[SCORE], calibrator).mean())

    check = scored[scored[DAY] >= end_day]
    p = calibrate(check[SCORE], calibrator)
    logger.info("check rows (days %d-%d, not seen by the calibrator): %d rows, %d frauds, fraud rate %.4f",
                check[DAY].min(), check[DAY].max(), len(check), check[LABEL].sum(), check[LABEL].mean())
    logger.info("Brier score: raw score %.4f, calibrated p %.4f",
                brier_score_loss(check[LABEL], check[SCORE]), brier_score_loss(check[LABEL], p))
    with pd.option_context("display.width", 200):
        logger.info("reliability, %d equal-width bins of p:\n%s", cfg["calibration"]["bins"],
                    reliability_table(check[LABEL], p, cfg["calibration"]["bins"]).to_string())
        logger.info("frauds per day, expected vs actual:\n%s", daily_frauds(check, p).to_string())
    return calibrator


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    set_seed(cfg["seed"])
    run_calibration(cfg)


if __name__ == "__main__":
    main()
