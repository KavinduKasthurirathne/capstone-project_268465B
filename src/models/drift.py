"""RQ4 drift study: a frozen model against one refitted before every block (D20).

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
of the gap before it, are never used to score it. The table given here already
has the engineered features: card history is computed once on all loaded
blocks, which is safe because it is past-only (D7).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.split import check_no_leak, time_split
from src.evaluation.policy import DAY
from src.features.preprocess import fit_preprocessor, transform
from src.models.train import EVAL_COLUMNS, fit_model, score_rows

logger = logging.getLogger(__name__)

BLOCK = "block"  # column name, not a setting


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
