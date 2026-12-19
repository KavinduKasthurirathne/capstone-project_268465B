"""Final test (D13): the frozen models score blocks 5-6, once.

Run with: python -m src.models.final_test
after:    python -m src.models.train --model baseline   (and lgbm, lgbm_if, iforest)
          python -m src.models.calibrate
The loader refuses blocks 5-6 (D12) until the author has tagged m3-freeze and
set final_test.unlocked to true (step 15.2).

Each model is fitted again exactly as in Milestone 2: the same training rows
(days 0-82, cut by the drift study's window code), the same settings and seed,
and stage 3's own fit_model. Nothing is tuned on blocks 5-6. Milestone 2 saved
no model file, so the models are refitted rather than reloaded, and two checks
show the refit is the same model before any test number exists:
- block 4 is scored first, and every model's block-4 scores must equal its
  stage 3 score file, value for value, on the same rows. Only then are
  blocks 5-6 scored;
- the Platt calibrator (D14) is refitted on the frozen LightGBM's block-4
  scores of days 90-112 and must equal the saved one exactly. Its p, needed by
  Policies B and C, is saved for every row of blocks 4-6.
The four models' scores and p are saved in one file, one row per transaction,
so every model is judged on exactly the same rows. Policy A results go to one
CSV per model, for block 4 (equal to stage 3's), each test block, and both test
blocks together. Last, the RQ4 drift run (D20) scores blocks 4-6, and its
frozen arm must equal the LightGBM scores here: the same model, fitted twice.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import KEY
from src.data.make_dataset import save_parquet
from src.evaluation.metrics import budget_results, ranking_metrics
from src.evaluation.policy import DAY, SCORE
from src.features.engineer import AMOUNT
from src.features.preprocess import LABEL, fit_preprocessor, transform
from src.models.calibrate import calibrate, fit_end_day, fit_platt
from src.models.drift import BLOCK, load_with_features, run_drift, window_rows
from src.models.train import EVAL_COLUMNS, MODELS, fit_model, score_rows
from src.utils.config import load_config, set_seed

logger = logging.getLogger(__name__)

P = "p"  # the calibrated probability column (D14); a column name, not a setting
FROZEN = "frozen"  # the drift run's frozen arm column (src/models/drift.py)
# Two score tables hold the same rows when these columns are equal. Not uid: stage 2 trims its category list.
ROWS = [KEY, DAY, LABEL, AMOUNT]


def fit_frozen(df: pd.DataFrame, cfg: dict) -> tuple[dict, dict[str, tuple[object, list[str]]]]:
    """Fit the preprocessing state and every model on the Milestone 2 training rows.

    The window before the tune block (days 0-82) is cut by the drift study's
    window_rows, which uses stage 2's time_split and leakage check, and each
    model is fitted by stage 3's fit_model, so the settings, seed and early
    stopping are those of Milestone 2. Returns the state and, per model, the
    fitted model and the columns it scores from.
    """
    split = cfg["split"]
    window, _ = window_rows(df, split["tune_blocks"][0], split["gap_days"])
    state = fit_preprocessor(df[window], cfg["preprocess"]["max_missing"])
    train = transform(df[window], state)
    logger.info("frozen window: days %d-%d, %d rows, %d features", train[DAY].min(), train[DAY].max(),
                len(train), len(state["features"]))
    fitted = {}
    for name in MODELS:
        start = time.perf_counter()
        fitted[name] = fit_model(name, train, state, cfg)
        logger.info("fitted %s in %.0f s", name, time.perf_counter() - start)
    return state, fitted


def check_stage3(tune: pd.DataFrame, cfg: dict) -> None:
    """Stop unless every model's tune-block scores equal its stage 3 score file, value for value (D13).

    Same rows, labels and amounts, and the same score on every row: then the
    refitted model is the Milestone 2 model. Otherwise a stage 3 file is left
    over from another run, or the refit is not the same model.
    """
    processed, files = cfg["paths"]["processed_dir"], cfg["files"]
    rows = tune[ROWS].reset_index(drop=True)
    for name in MODELS:
        stage3 = pd.read_parquet(processed / files["scores"].format(model=name), columns=ROWS + [SCORE])
        if not (rows.equals(stage3[ROWS]) and np.array_equal(tune[name], stage3[SCORE])):
            raise ValueError(f"The refitted {name} does not reproduce stage 3's tune-block scores; "
                             f"rerun python -m src.models.train --model {name}")
    logger.info("tune block: all %d models reproduce stage 3's scores exactly", len(MODELS))


def frozen_scores(df: pd.DataFrame, test_blocks: list[int], cfg: dict) -> pd.DataFrame:
    """Every frozen model's scores on the tune block, then on test_blocks.

    The tune block comes first and is checked against stage 3 before any test
    block is scored. Each block is encoded with the frozen window's state.
    Returns stage 3's evaluation columns, `block` and one score column per
    model, one row per transaction.
    """
    state, fitted = fit_frozen(df, cfg)
    tune = cfg["split"]["tune_blocks"][0]
    parts = []
    for block in [tune] + test_blocks:
        rows = transform(df[df[BLOCK] == block], state)
        part = rows[EVAL_COLUMNS + [BLOCK]].assign(
            **{name: score_rows(name, model, rows, columns) for name, (model, columns) in fitted.items()})
        logger.info("block %d: scored %d rows, days %d-%d", block, len(part), part[DAY].min(), part[DAY].max())
        if block == tune:
            check_stage3(part, cfg)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def calibrated_p(scores: pd.DataFrame, cfg: dict) -> np.ndarray:
    """p for every row, from the calibrator refitted here and checked against the saved one (D14).

    Refitted by step 13.1's fit_platt on the frozen calibration model's
    tune-block scores, keeping only the days before fit_end_day (90-112). Those
    scores equal stage 3's (checked), so the refit must equal calibrator.json
    exactly; otherwise that file is left over from another run.
    """
    model = cfg["calibration"]["model"]
    saved = json.loads((cfg["paths"]["processed_dir"] / cfg["files"]["calibrator"]).read_text(encoding="utf-8"))
    tune = scores[scores[BLOCK].isin(cfg["split"]["tune_blocks"])]
    refit = {"model": model, **fit_platt(tune[[DAY, LABEL]].assign(**{SCORE: tune[model]}), fit_end_day(cfg))}
    if refit != saved:
        raise ValueError(f"The calibrator refitted on the frozen {model} ({refit}) does not equal the saved one "
                         f"({saved}); rerun python -m src.models.calibrate")
    logger.info("calibrator refitted on %s, days %d-%d: equal to the saved one (slope %.4f, intercept %.4f)",
                model, *refit["fit_days"], refit["slope"], refit["intercept"])
    return calibrate(scores[model], saved)


def results_tables(scores: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Policy A at every budget, with PR-AUC and ROC-AUC, per model and window.

    Windows: the tune block (labelled as in stage 3, so these rows equal its
    results CSV), each test block, and the test blocks together (D13). The
    columns are those of stage 3's results CSV.
    """
    split, evaluation = cfg["split"], cfg["evaluation"]
    tune, test = split["tune_blocks"], split["test_blocks"]
    windows = {f"validation (block {tune[0]})": tune, **{f"test (block {b})": [b] for b in test},
               f"test (blocks {test[0]}-{test[-1]})": test}
    tables = {}
    for name in MODELS:
        parts = []
        for window, blocks in windows.items():
            rows = scores[scores[BLOCK].isin(blocks)]
            scored = rows[EVAL_COLUMNS].assign(**{SCORE: rows[name]})
            table = budget_results(scored, evaluation["budgets"], evaluation["review_cost"])
            table = table.assign(**ranking_metrics(scored))
            table.insert(0, "window", window)
            table.insert(0, "model", name)
            parts.append(table)
        tables[name] = pd.concat(parts, ignore_index=True)
    return tables


def score_blocks(cfg: dict) -> pd.DataFrame:
    """Read blocks 1 to the last test block through the locked loader (D12) and score them.

    The loader is the first thing called, so while the test is locked nothing
    is read at all. The large table is freed on return, before the drift run
    reads the blocks again.
    """
    test_blocks = cfg["split"]["test_blocks"]
    blocks = list(range(1, max(test_blocks) + 1))
    df = load_with_features(cfg, blocks)
    logger.info("read blocks %s with engineered features: %d rows x %d columns", blocks, *df.shape)
    return frozen_scores(df, test_blocks, cfg)


def check_drift(scores: pd.DataFrame, drift_path: Path, cfg: dict) -> None:
    """Stop unless the drift run's frozen arm equals the frozen LightGBM here, row for row.

    Both are LightGBM fitted on days 0-82 with the same state, settings and
    seed, so they must be the same model; then RQ1 and RQ4 use the same scores.
    """
    drift = pd.read_parquet(drift_path, columns=ROWS + [BLOCK, FROZEN])
    model = cfg["drift"]["model"]
    if not (drift[ROWS + [BLOCK]].equals(scores[ROWS + [BLOCK]]) and np.array_equal(drift[FROZEN], scores[model])):
        raise ValueError(f"The drift run's frozen arm does not equal the final test's {model} scores")
    logger.info("the drift run's frozen arm equals the final test's %s scores on all %d rows", model, len(drift))


def run_final_test(cfg: dict) -> tuple[Path, list[Path]]:
    """Score blocks 4-6 with the frozen models, save the scores and results, then run the drift arms.

    Nothing is written until both checks (stage 3 and the calibrator) have
    passed. Returns the path of the scores file and those of the results files.
    """
    scores = score_blocks(cfg)
    scores[P] = calibrated_p(scores, cfg)
    tables = results_tables(scores, cfg)

    processed, reports, files = cfg["paths"]["processed_dir"], cfg["paths"]["reports_dir"], cfg["files"]
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    scores_path = processed / files["test_scores"]
    save_parquet(scores, scores_path)
    results_paths = [reports / files["test_results"].format(model=name) for name in MODELS]
    for name, path in zip(MODELS, results_paths):
        tables[name].to_csv(path, index=False)
    logger.info("saved %s", ", ".join(path.name for path in results_paths))
    with pd.option_context("display.width", 200, "display.max_columns", None):
        logger.info("Policy A results:\n%s", pd.concat(tables.values()).to_string(index=False))

    drift_path, _, _ = run_drift(cfg, "test")
    check_drift(scores, drift_path, cfg)
    return scores_path, results_paths


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    set_seed(cfg["seed"])
    start = time.perf_counter()
    run_final_test(cfg)
    logger.info("done in %.0f s", time.perf_counter() - start)


if __name__ == "__main__":
    main()
