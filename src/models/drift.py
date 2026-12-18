"""RQ4 drift study: a frozen model against one refitted before every block (D20).

Run with: python -m src.models.drift --rehearsal   (step 14.3: blocks 3-4, validation data)
     or: python -m src.models.drift               (blocks 4-6: refused until the final test is unlocked, D12)

A fraud model is fitted once and then used for months while fraud patterns
change. Two arms score the same evaluation rows:
- frozen: fitted once, on the window before the first evaluation block, then
  used unchanged on every later block. Its fall month by month is the decay.
- retrained: before each block, the preprocessing state and the model are
  refitted from scratch on every day up to the gap before that block (an
  expanding window). On the first block it IS the frozen model.
Retrained minus frozen on the same block's rows is what retraining recovers.

Each window ends gap_days + 1 days before its block (7-day gap: days 0-82 for
block 4, 0-112 for block 5, 0-142 for block 6), so a block's labels, and those
of the gap before it, are never used to score it. Card history is computed
once on all loaded blocks, which is safe because it is past-only (D7).

The run also saves the PSI of every feature the frozen model uses, its
training window vs each evaluation block (D21): a label-free view of how far
the inputs moved while the frozen model kept scoring.

A third arm, stable (D21's lgbm_stable, step 14.4), is the frozen model
refitted without the features that were already unstable inside its own
training window: PSI above large_shift between the window's first block and
its last. Like frozen, it is fitted once and scores every evaluation block.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.make_dataset import save_parquet
from src.data.split import check_no_leak, load_blocks, time_split
from src.evaluation.policy import DAY
from src.evaluation.psi import psi_table, stability_screen
from src.features.engineer import add_card_history, add_time_amount_features, add_uid
from src.features.preprocess import fit_preprocessor, transform
from src.models.train import EVAL_COLUMNS, fit_model, score_rows
from src.utils.config import load_config, set_seed

logger = logging.getLogger(__name__)

BLOCK = "block"  # column name, not a setting
# Each run's name in the output file names, and the config key of its evaluation blocks.
RUNS = {"rehearsal": "rehearsal_blocks", "test": "eval_blocks"}


def load_with_features(cfg: dict, blocks: list[int]) -> pd.DataFrame:
    """Read the blocks through the locked loader (D12) and add the engineered features.

    The same three calls as stage 2, on all the blocks together, so every row's
    card history sees its card's earlier rows in earlier blocks (D7).
    """
    df = load_blocks(cfg, blocks)
    return add_card_history(add_uid(add_time_amount_features(df)))


def window_rows(df: pd.DataFrame, block: int, gap_days: int) -> tuple[pd.Series, pd.Series]:
    """The training window before one block, and that block's rows.

    The window is every earlier block (expanding, never sliding), cut at
    gap_days before the block's first day by stage 2's time_split, and then
    checked by check_no_leak. Returns two True/False masks over df.
    """
    window, rows = time_split(df, list(range(1, block)), [block], gap_days)
    check_no_leak(df.loc[window, DAY], df.loc[rows, DAY], gap_days)
    return window, rows


def fit_window(train: pd.DataFrame, cfg: dict) -> tuple[dict, object, list[str]]:
    """Fit the preprocessing state and the model on one window, from scratch.

    The state (column pruning, frequency tables) is refitted too, because
    columns and category shares change over time like everything else. The
    model is fitted by stage 3's own fit_model, so settings and early stopping
    (D2, D11) are exactly those of the M2 LightGBM.
    """
    state = fit_preprocessor(train, cfg["preprocess"]["max_missing"])
    model, columns = fit_model(cfg["drift"]["model"], transform(train, state), state, cfg)
    return state, model, columns


def score_window(fitted: tuple[dict, object, list[str]], rows: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Score rows with a fitted window: its own state encodes them, its model scores them."""
    state, model, columns = fitted
    return score_rows(cfg["drift"]["model"], model, transform(rows, state), columns)


def drift_scores(df: pd.DataFrame, eval_blocks: list[int], cfg: dict) -> pd.DataFrame:
    """Frozen and retrained scores for every row of eval_blocks.

    df holds every block up to the last evaluation block, with the engineered
    features. Returns stage 3's evaluation columns plus `block`, `frozen` and
    `retrained`, one row per evaluation row, so both arms are always compared
    on exactly the same rows.
    """
    gap = cfg["split"]["gap_days"]
    first = eval_blocks[0]
    frozen_window, _ = window_rows(df, first, gap)
    logger.info("frozen: fitting on days %d-%d (%d rows)", df.loc[frozen_window, DAY].min(),
                df.loc[frozen_window, DAY].max(), frozen_window.sum())
    frozen = fit_window(df[frozen_window], cfg)

    parts = []
    for block in eval_blocks:
        window, rows = window_rows(df, block, gap)
        if block == first:
            retrained = frozen  # nothing newer to learn from yet
        else:
            logger.info("block %d: refitting on days %d-%d (%d rows)", block, df.loc[window, DAY].min(),
                        df.loc[window, DAY].max(), window.sum())
            retrained = fit_window(df[window], cfg)
        block_rows = df[rows]
        parts.append(block_rows[EVAL_COLUMNS + [BLOCK]].assign(
            frozen=score_window(frozen, block_rows, cfg),
            retrained=score_window(retrained, block_rows, cfg)))
        logger.info("block %d: scored %d rows, days %d-%d", block, len(block_rows),
                    block_rows[DAY].min(), block_rows[DAY].max())
    return pd.concat(parts)


def feature_psi(df: pd.DataFrame, eval_blocks: list[int], cfg: dict) -> pd.DataFrame:
    """PSI of every feature the frozen model uses: its training window vs each evaluation block (D21).

    The state is refitted on the frozen window exactly as fit_window does (it
    is deterministic), and both sides are encoded with it, so the values
    compared are the ones the frozen model sees. One row per feature, one
    column per block. Labels are never compared.
    """
    window, _ = window_rows(df, eval_blocks[0], cfg["split"]["gap_days"])
    state = fit_preprocessor(df[window], cfg["preprocess"]["max_missing"])
    reference = transform(df[window], state)
    bins, floor = cfg["psi"]["bins"], cfg["psi"]["floor"]
    return pd.DataFrame({block: psi_table(reference, transform(df[df[BLOCK] == block], state),
                                          state["features"], bins, floor)
                         for block in eval_blocks})


def fit_stable_window(train: pd.DataFrame, cfg: dict) -> tuple[tuple[dict, object, list[str]], pd.DataFrame]:
    """The stable arm (D21): fit_window without the features that were unstable inside the window itself.

    The screen compares the window's first block with its last block (days
    0-29 vs 30-52 in the rehearsal, 0-29 vs 60-82 for the final test's frozen
    window), both encoded with the window's own state, and drops every feature
    with PSI above large_shift. Only the window's rows decide, and no label.
    The model is then fitted exactly as fit_window does, on the same rows, with
    the features left. Returns the fitted window and the screen table.
    """
    state = fit_preprocessor(train, cfg["preprocess"]["max_missing"])
    encoded = transform(train, state)
    psi_cfg = cfg["psi"]
    screen = stability_screen(encoded[encoded[BLOCK] == encoded[BLOCK].min()],
                              encoded[encoded[BLOCK] == encoded[BLOCK].max()],
                              state["features"], psi_cfg["bins"], psi_cfg["floor"], psi_cfg["large_shift"])
    kept = {**state, "features": screen.index[~screen["dropped"]].tolist()}
    model, columns = fit_model(cfg["drift"]["model"], encoded, kept, cfg)
    return (state, model, columns), screen


def stable_scores(df: pd.DataFrame, eval_blocks: list[int], cfg: dict) -> tuple[np.ndarray, pd.DataFrame]:
    """The stable arm's scores for every evaluation row, block by block in drift_scores' row order,
    and its screen table."""
    window, _ = window_rows(df, eval_blocks[0], cfg["split"]["gap_days"])
    fitted, screen = fit_stable_window(df[window], cfg)
    dropped = screen.index[screen["dropped"]].tolist()
    logger.info("stable: the screen dropped %d of %d features: %s", len(dropped), len(screen), ", ".join(dropped))
    scores = np.concatenate([score_window(fitted, df[df[BLOCK] == block], cfg) for block in eval_blocks])
    return scores, screen


def run_drift(cfg: dict, run: str) -> tuple[Path, Path, Path]:
    """Load the blocks, score the three arms, compute the feature PSI and save everything to processed_dir.

    run is "rehearsal" (blocks 3-4, validation data) or "test" (blocks 4-6,
    refused by the loader until the final test is unlocked). Every block from
    1 to the last evaluation block is read, as the expanding windows need.
    Returns the paths of the scores file, the PSI file and the screen file.
    """
    eval_blocks = cfg["drift"][RUNS[run]]
    blocks = list(range(1, eval_blocks[-1] + 1))
    df = load_with_features(cfg, blocks)
    logger.info("%s: read blocks %s with engineered features: %d rows x %d columns",
                run, blocks, len(df), df.shape[1])
    scores = drift_scores(df, eval_blocks, cfg)
    stable, screen = stable_scores(df, eval_blocks, cfg)
    scores = scores.assign(stable=stable)
    start = time.perf_counter()
    psi = feature_psi(df, eval_blocks, cfg)
    logger.info("feature PSI: %d features x %d blocks in %.1f s", len(psi), psi.shape[1], time.perf_counter() - start)

    processed, files = cfg["paths"]["processed_dir"], cfg["files"]
    processed.mkdir(parents=True, exist_ok=True)
    paths = [processed / files[name].format(run=run) for name in ["drift_scores", "drift_psi", "drift_screen"]]
    save_parquet(scores, paths[0])
    psi.to_csv(paths[1], index_label="feature")
    screen.to_csv(paths[2], index_label="feature")
    logger.info("saved %s and %s", paths[1], paths[2])
    return tuple(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ4: frozen vs retrained LightGBM scores, and the feature PSI.")
    parser.add_argument("--rehearsal", action="store_true",
                        help="blocks 3-4 (validation data) instead of the final test blocks 4-6")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    set_seed(cfg["seed"])
    start = time.perf_counter()
    run_drift(cfg, "rehearsal" if args.rehearsal else "test")
    logger.info("done in %.0f s", time.perf_counter() - start)


if __name__ == "__main__":
    main()
