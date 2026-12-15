"""Stage 3: fit a model on the training rows, score block 4 and evaluate it.

Run with: python -m src.models.train --model baseline
     or: python -m src.models.train --model lgbm
     or: python -m src.models.train --model iforest   (RQ2: the anomaly score alone)
     or: python -m src.models.train --model lgbm_if   (RQ2: LightGBM + the anomaly score)

It reads the stage 2 tables, which hold blocks 1-4 only, so the final test
blocks 5-6 are never touched. The model is fitted on the training rows
(blocks 1-3 minus the gap) and then scores block 4. Block-4 labels are read
only to evaluate the alerts, never to fit anything, so every number here is a
*validation* result. Every model goes through the same evaluation code, so
the results tables can be compared row by row (RQ1, RQ2).
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from src.data.load import KEY
from src.data.make_dataset import save_parquet
from src.data.split import check_no_leak
from src.evaluation.metrics import UID, budget_results, ranking_metrics
from src.evaluation.policy import DAY, SCORE
from src.features.engineer import AMOUNT
from src.features.preprocess import LABEL
from src.models.baseline import fit_baseline, one_hot_columns
from src.models.iforest import anomaly_score, fit_iforest
from src.models.lgbm import fit_lgbm
from src.utils.config import load_config, set_seed

logger = logging.getLogger(__name__)

MODELS = ["baseline", "lgbm", "iforest", "lgbm_if"]
IF_SCORE = "if_score"  # lgbm_if: the anomaly score, added as LightGBM's last feature (D17)
# Besides the score, the policy and metrics need the ID (tie-break), day, label and raw amount,
# and the card-level metrics (D19) need the proxy card ID. None of these is a model input.
EVAL_COLUMNS = [KEY, DAY, LABEL, AMOUNT, UID]


def fit_model(name: str, train: pd.DataFrame, state: dict, cfg: dict) -> tuple[object, list[str]]:
    """Fit the named model on the training rows.

    Returns the model and the columns it scores from. All models use the same
    numeric features; the baseline also one-hot encodes its low-cardinality
    text columns. LightGBM refuses a table with extra columns, so each model is
    given exactly its own columns, never the ID, label or raw amount.

    iforest is the anomaly score alone and never reads the label. lgbm_if fits
    the same forest, adds its score to every training row as one more feature,
    then fits LightGBM exactly as lgbm does. Its model is the pair (forest,
    LightGBM), because a new row needs the forest's score before LightGBM can
    score it (see score_rows).
    """
    features = state["features"]
    if name == "baseline":
        one_hot = one_hot_columns(train, list(state["freq"]), cfg["baseline"]["max_onehot_levels"])
        model = fit_baseline(train, features, one_hot, cfg["baseline"], cfg["seed"])
        logger.info("baseline: %d one-hot columns, converged in %d iterations",
                    len(one_hot), model.named_steps["classifier"].n_iter_[0])
        return model, features + one_hot
    if name == "lgbm":
        model = fit_lgbm(train, features, cfg["lgbm"], cfg["split"]["gap_days"], cfg["seed"])
        return model, features
    if name == "iforest":
        return fit_iforest(train, features, cfg["iforest"], cfg["seed"]), features
    if name == "lgbm_if":
        forest = fit_iforest(train, features, cfg["iforest"], cfg["seed"])
        with_score = train.assign(**{IF_SCORE: anomaly_score(forest, train, features)})
        model = fit_lgbm(with_score, features + [IF_SCORE], cfg["lgbm"], cfg["split"]["gap_days"], cfg["seed"])
        logger.info("lgbm_if: anomaly score added as feature %d", len(features) + 1)
        return (forest, model), features
    raise ValueError(f"Unknown model {name!r}; choose from {MODELS}")


def score_rows(name: str, model: object, df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Score each row with a model from fit_model: higher = more suspicious.

    baseline, lgbm and lgbm_if give a fraud probability. iforest gives the
    anomaly score, which is not a probability but ranks the rows, and the
    ranking is all Policy A, PR-AUC and ROC-AUC use. lgbm_if first scores the
    rows with its forest, the one fitted on the training rows, then gives that
    score to LightGBM as its last feature.
    """
    if name == "iforest":
        return anomaly_score(model, df, columns)
    if name == "lgbm_if":
        forest, lgbm = model
        with_score = df[columns].assign(**{IF_SCORE: anomaly_score(forest, df, columns)})
        return lgbm.predict_proba(with_score)[:, 1]
    return model.predict_proba(df[columns])[:, 1]


def train_and_evaluate(cfg: dict, name: str) -> pd.DataFrame:
    """Fit, score block 4, evaluate Policy A at every budget, and save the results.

    Writes the results table (one row per budget k, with PR-AUC and ROC-AUC
    repeated on each row) to reports_dir, and the block-4 scores to
    processed_dir for the comparison in step 8.1. Returns the results table.
    """
    processed, files = cfg["paths"]["processed_dir"], cfg["files"]
    state = json.loads((processed / files["preprocess_state"]).read_text(encoding="utf-8"))
    inputs = state["features"] + list(state["freq"])  # model features + the text columns for one-hot

    # Read only the columns needed: the label and day for training, plus what evaluation needs.
    train = pd.read_parquet(processed / files["train_features"], columns=[DAY, LABEL] + inputs)
    tune = pd.read_parquet(processed / files["tune_features"], columns=EVAL_COLUMNS + inputs)
    check_no_leak(train[DAY], tune[DAY], cfg["split"]["gap_days"])
    logger.info("train: %d rows, days %d-%d | block 4: %d rows, days %d-%d | leakage check passed",
                len(train), train[DAY].min(), train[DAY].max(),
                len(tune), tune[DAY].min(), tune[DAY].max())

    start = time.perf_counter()
    model, columns = fit_model(name, train, state, cfg)
    logger.info("fitted %s in %.0f s", name, time.perf_counter() - start)
    del train  # the fitted model holds everything still needed from it

    scored = tune[EVAL_COLUMNS].assign(**{SCORE: score_rows(name, model, tune, columns)})
    del tune
    evaluation = cfg["evaluation"]
    results = budget_results(scored, evaluation["budgets"], evaluation["review_cost"])
    results = results.assign(**ranking_metrics(scored))
    tune_blocks = ", ".join(str(b) for b in cfg["split"]["tune_blocks"])
    results.insert(0, "window", f"validation (block {tune_blocks})")
    results.insert(0, "model", name)

    reports_dir = cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    results_path = reports_dir / files["results"].format(model=name)
    results.to_csv(results_path, index=False)
    logger.info("saved %s", results_path)
    save_parquet(scored, processed / files["scores"].format(model=name))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit a model on the training rows and evaluate it on block 4.")
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    set_seed(cfg["seed"])
    start = time.perf_counter()
    results = train_and_evaluate(cfg, args.model)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        logger.info("validation results:\n%s", results.to_string(index=False))
    logger.info("done in %.0f s", time.perf_counter() - start)


if __name__ == "__main__":
    main()
