"""Tests for src/models/drift.py on a tiny synthetic six-block table. Run with: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.models.drift import drift_scores, fit_window, window_rows
from src.utils.config import load_config

REAL = load_config()
EVAL_BLOCKS = REAL["drift"]["eval_blocks"]  # [4, 5, 6]
BLOCK_DAYS, GAP = 10, 2  # small blocks, so the synthetic table stays tiny
CFG = {
    "seed": 42,
    "split": {"gap_days": GAP},
    "preprocess": REAL["preprocess"],
    # A 3-day early-stopping holdout fits the 10-day blocks. One thread: on 1,800 rows, starting all
    # threads costs more than the work (about 10 times slower); the trees are the same either way.
    "lgbm": {**REAL["lgbm"], "holdout_days": 3, "n_jobs": 1},
    "drift": REAL["drift"],
}
LATE_START = 40  # `late` is missing before this day: inside block 6's window, after the frozen one


def make_table() -> pd.DataFrame:
    """Six 10-day blocks, 30 transactions a day, with engineered features already in place.

    Fraud is more likely when x is high or the color is red. `color` is a text
    column, frequency encoded by each window's own state, so the model uses its
    shares. `late` is empty until day 40.
    """
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(6 * BLOCK_DAYS), 30)
    n = len(day)
    x = rng.normal(size=n)
    color = rng.choice(["red", "blue", None], size=n, p=[0.6, 0.3, 0.1])
    fraud = rng.random(n) < 1 / (1 + np.exp(-(2 * x - 2 + 1.5 * (color == "red"))))
    x[rng.random(n) < 0.2] = np.nan
    return pd.DataFrame({
        "TransactionID": np.arange(1, n + 1),
        "day": day,
        "block": day // BLOCK_DAYS + 1,
        "isFraud": fraud.astype("int8"),
        "TransactionAmt": rng.uniform(5, 500, size=n).astype("float32"),
        "uid": pd.Series(rng.choice(["c1", "c2", "c3", "c4"], size=n), dtype="category"),
        "x": x.astype("float32"),
        "color": pd.Series(color, dtype="category"),
        "late": np.where(day >= LATE_START, rng.normal(size=n), np.nan).astype("float32"),
    })


def first_day(block: int) -> int:
    return (block - 1) * BLOCK_DAYS


@pytest.fixture(scope="module")
def base() -> pd.DataFrame:
    return drift_scores(make_table(), EVAL_BLOCKS, CFG)


def test_each_window_ends_eight_days_before_its_block():
    # The real calendar: 30-day blocks, 7-day gap, days 0-179.
    days = pd.DataFrame({"day": np.arange(180)}).assign(block=lambda d: d["day"] // 30 + 1)
    gap = REAL["split"]["gap_days"]
    # Rehearsal (block 3), frozen (block 4), retrained (blocks 5 and 6).
    expected_last_day = {3: 52, 4: 82, 5: 112, 6: 142}
    for block, last_day in expected_last_day.items():
        window, rows = window_rows(days, block, gap)
        assert days.loc[window, "day"].tolist() == list(range(last_day + 1))  # every day from 0: expanding
        assert days.loc[rows, "day"].min() - last_day == gap + 1
        assert not (window & (days["block"] >= block)).any()  # no row of this block or a later one


def test_scores_every_evaluation_row_and_first_block_retrained_is_frozen(base):
    df = make_table()
    eval_ids = df.loc[df["block"].isin(EVAL_BLOCKS), "TransactionID"]
    assert base["TransactionID"].tolist() == eval_ids.tolist()  # each evaluation row once, in order
    assert base[["frozen", "retrained"]].stack().between(0, 1).all()
    first = base["block"] == EVAL_BLOCKS[0]
    assert np.array_equal(base.loc[first, "retrained"], base.loc[first, "frozen"])
    for block in EVAL_BLOCKS[1:]:  # later blocks: a different model, so different scores
        rows = base["block"] == block
        assert not np.array_equal(base.loc[rows, "retrained"], base.loc[rows, "frozen"])


@pytest.mark.parametrize("block", EVAL_BLOCKS)
def test_labels_from_the_gap_on_do_not_change_a_blocks_scores(base, block):
    df = make_table()
    late = df["day"] >= first_day(block) - GAP  # the gap before the block, the block and everything after
    flipped = drift_scores(df.assign(isFraud=df["isFraud"].where(~late, 1 - df["isFraud"])), EVAL_BLOCKS, CFG)
    rows = base["block"] == block
    pd.testing.assert_frame_equal(flipped.loc[rows, ["frozen", "retrained"]], base.loc[rows, ["frozen", "retrained"]])
    # The flip is real: later blocks' retrained models learn from these labels.
    for later in [b for b in EVAL_BLOCKS if b > block]:
        later_rows = base["block"] == later
        assert not np.array_equal(flipped.loc[later_rows, "retrained"], base.loc[later_rows, "retrained"])


def test_a_later_blocks_features_do_not_change_earlier_scores(base):
    df = make_table()
    last = df["block"] == EVAL_BLOCKS[-1]
    rng = np.random.default_rng(1)
    changed = df.assign(
        x=df["x"].where(~last, rng.normal(5, 1, size=len(df)).astype("float32")),
        color=df["color"].where(~last, "red"),
        late=df["late"].where(~last, np.float32(100)),
    )
    out = drift_scores(changed, EVAL_BLOCKS, CFG)
    earlier = base["block"] < EVAL_BLOCKS[-1]
    pd.testing.assert_frame_equal(out[earlier], base[earlier])
    assert not out.loc[~earlier, "frozen"].equals(base.loc[~earlier, "frozen"])  # the change did reach block 6


def test_a_rows_scores_depend_only_on_its_own_values(base):
    # Nothing is fitted on the rows being scored: they are encoded with their window's shares,
    # so changing the other rows of the same block leaves a row's scores as they were.
    df = make_table()
    block = df.index[df["block"] == EVAL_BLOCKS[-1]]
    changed_rows, kept_rows = block[: len(block) // 2], block[len(block) // 2:]
    out = drift_scores(df.assign(color=df["color"].where(~df.index.isin(changed_rows), "blue")), EVAL_BLOCKS, CFG)
    kept = base["TransactionID"].isin(df.loc[kept_rows, "TransactionID"])
    pd.testing.assert_frame_equal(out[kept], base[kept])
    changed = base["TransactionID"].isin(df.loc[changed_rows, "TransactionID"])
    assert not out.loc[changed, "retrained"].equals(base.loc[changed, "retrained"])  # the model does use color


def test_each_window_refits_the_preprocessing_state():
    df = make_table()
    frozen_window, _ = window_rows(df, EVAL_BLOCKS[0], GAP)  # days 0-27: `late` is always missing
    last_window, _ = window_rows(df, EVAL_BLOCKS[-1], GAP)   # days 0-47: `late` filled on days 40-47
    frozen_state, _, frozen_columns = fit_window(df[frozen_window], CFG)
    last_state, _, last_columns = fit_window(df[last_window], CFG)
    assert "late" in frozen_state["drop"] and "late" not in frozen_columns
    assert "late" not in last_state["drop"] and "late" in last_columns
    # The frequency tables are refitted too: each holds the shares of its own window.
    expected = df.loc[last_window, "color"].astype("object").fillna("<missing>").value_counts(normalize=True)
    assert last_state["freq"]["color"] == pytest.approx(expected.to_dict())
