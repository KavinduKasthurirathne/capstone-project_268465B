"""Tests for src/models/drift.py on a tiny synthetic six-block table. Run with: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.data.split import SECONDS_PER_DAY, add_blocks
from src.evaluation.psi import psi
from src.features.build_features import build_features
from src.features.preprocess import transform
from src.models.drift import (drift_scores, feature_psi, fit_stable_window, fit_window, run_drift, stable_scores,
                              window_rows)
from src.models.train import EVAL_COLUMNS, train_and_evaluate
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
    "psi": REAL["psi"],
}
BINS, FLOOR = REAL["psi"]["bins"], REAL["psi"]["floor"]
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


def shifted_table() -> pd.DataFrame:
    """make_table plus `shifty`, whose level jumps by 3 after block 1: a move inside the frozen window."""
    df = make_table()
    rng = np.random.default_rng(2)
    level = np.where(df["block"] == 1, 0.0, 3.0)
    return df.assign(shifty=(rng.normal(size=len(df)) + level).astype("float32"))


def test_the_screen_drops_a_feature_that_moved_inside_the_frozen_window():
    df = shifted_table()
    window, _ = window_rows(df, EVAL_BLOCKS[0], GAP)  # days 0-27: blocks 1 and 2, and days 20-27 of block 3
    (state, _, columns), screen = fit_stable_window(df[window], CFG)
    frozen_state, _, frozen_columns = fit_window(df[window], CFG)
    assert state == frozen_state  # the same state: only the model's feature list is cut
    assert screen.index.tolist() == frozen_state["features"]  # every feature is screened
    assert screen.index[screen["dropped"]].tolist() == ["shifty"]
    assert columns == [c for c in frozen_columns if c != "shifty"]
    # Early = the window's first block, late = its last block, both encoded with the window's state.
    encoded = transform(df[window], state)
    early, late = encoded["block"] == 1, encoded["block"] == 3
    assert screen.loc["x", "psi"] == psi(encoded.loc[early, "x"], encoded.loc[late, "x"], BINS, FLOOR)
    assert screen.loc["color_freq", "psi"] == psi(encoded.loc[early, "color_freq"], encoded.loc[late, "color_freq"],
                                                  BINS, FLOOR)


def test_with_nothing_dropped_the_stable_arm_is_the_frozen_model(base):
    cfg = {**CFG, "psi": {**CFG["psi"], "large_shift": np.inf}}
    scores, screen = stable_scores(make_table(), EVAL_BLOCKS, cfg)
    assert not screen["dropped"].any()
    assert np.array_equal(scores, base["frozen"])  # same window, same model, same rows in the same order


def test_rows_after_the_frozen_window_do_not_change_the_stable_arm():
    df = shifted_table()
    scores, screen = stable_scores(df, EVAL_BLOCKS, CFG)
    after = df["day"] >= first_day(EVAL_BLOCKS[0]) - GAP  # the gap and every evaluation block
    gap = after & (df["day"] < first_day(EVAL_BLOCKS[0]))
    last = df["block"] == EVAL_BLOCKS[-1]
    changed = df.assign(isFraud=df["isFraud"].where(~after, 1 - df["isFraud"]),
                        shifty=df["shifty"].where(~gap, np.float32(99)),
                        x=df["x"].where(~last, df["x"] + 3))
    changed_scores, changed_screen = stable_scores(changed, EVAL_BLOCKS, CFG)
    pd.testing.assert_frame_equal(changed_screen, screen)  # later labels and features decide nothing
    in_last = df.loc[df["block"].isin(EVAL_BLOCKS), "block"].to_numpy() == EVAL_BLOCKS[-1]
    assert np.array_equal(changed_scores[~in_last], scores[~in_last])
    assert not np.array_equal(changed_scores[in_last], scores[in_last])  # the change did reach block 6's scores


def blocked_cfg(tmp_path) -> dict:
    """The synthetic table's first five blocks saved as stage 1's blocked parquet, and a config
    pointing at temporary folders.

    Raw columns only: stage 2 and the drift run add day, block, uid and card history
    themselves. 40 cards (card1, addr1, and D1 = days since the card's first use).
    Block 4 is the tune block, as in M2, and block 5 stands in for the locked test blocks.
    """
    table = make_table()
    table = table[table["block"] <= 5]
    rng = np.random.default_rng(1)
    offset = rng.integers(0, SECONDS_PER_DAY, size=len(table))
    offset[0] = 0  # the first transaction starts day 0, so the days come out as in the table
    card = rng.integers(0, 40, size=len(table))
    raw = table.drop(columns=["day", "block", "uid"]).assign(
        TransactionDT=86_400 + table["day"].to_numpy() * SECONDS_PER_DAY + offset,
        card1=1000 + card,
        addr1=(100 + card % 3).astype("float32"),
        D1=table["day"].to_numpy().astype("float32"),
    )
    interim = tmp_path / "interim"
    interim.mkdir()
    add_blocks(raw, block_days=BLOCK_DAYS).to_parquet(interim / "blocked.parquet", index=False)
    return {
        "seed": 42,
        "paths": {"interim_dir": interim, "processed_dir": tmp_path / "processed",
                  "reports_dir": tmp_path / "reports"},
        "files": {"blocked": "blocked.parquet", "train_features": "train.parquet", "tune_features": "tune.parquet",
                  "preprocess_state": "state.json", "results": "results_{model}.csv",
                  "scores": "scores_{model}.parquet", "drift_scores": REAL["files"]["drift_scores"],
                  "drift_psi": REAL["files"]["drift_psi"], "drift_screen": REAL["files"]["drift_screen"]},
        "split": {"block_days": BLOCK_DAYS, "gap_days": GAP, "train_blocks": [1, 2, 3], "tune_blocks": [4],
                  "test_blocks": [5]},
        "final_test": {"unlocked": False},
        "preprocess": REAL["preprocess"],
        "lgbm": CFG["lgbm"],
        "drift": {"model": "lgbm", "eval_blocks": [4, 5], "rehearsal_blocks": [3, 4]},
        "psi": CFG["psi"],
        "evaluation": {"budgets": [2, 5], "review_cost": 5},
    }


def saved_features(psi_path) -> list[str]:
    """The frozen model's features, as listed in a saved feature PSI file."""
    return pd.read_csv(psi_path, index_col="feature").index.tolist()


def test_rehearsal_reproduces_stage_2_and_stage_3(tmp_path):
    # Block 4's retrained window (days 0-27) is stage 2's training rows, so its scores must be
    # exactly stage 3's: same rows, same features, same LightGBM.
    cfg = blocked_cfg(tmp_path)
    build_features(cfg)
    train_and_evaluate(cfg, "lgbm")
    scores_path, psi_path, screen_path = run_drift(cfg, "rehearsal")
    assert scores_path.name == "drift_scores_rehearsal.parquet" and psi_path.name == "drift_psi_rehearsal.csv"
    assert screen_path.name == "drift_screen_rehearsal.csv"
    drift = pd.read_parquet(scores_path)
    assert drift.columns.tolist() == EVAL_COLUMNS + ["block", "frozen", "retrained", "stable"]
    screen = pd.read_csv(screen_path, index_col="feature")
    assert screen.columns.tolist() == ["psi", "dropped"] and screen.index.tolist() == saved_features(psi_path)
    stage3 = pd.read_parquet(tmp_path / "processed" / "scores_lgbm.parquet")
    assert drift["block"].unique().tolist() == [3, 4]
    block4 = drift[drift["block"] == 4].reset_index(drop=True)
    # Stage 2 trims unused card IDs from the uid categories, so compare the values, not the category lists.
    pd.testing.assert_frame_equal(block4[EVAL_COLUMNS], stage3[EVAL_COLUMNS], check_categorical=False)
    assert np.array_equal(block4["retrained"], stage3["score"])
    assert not np.array_equal(block4["frozen"], stage3["score"])  # the frozen model (days 0-17) is another model
    saved_psi = pd.read_csv(psi_path, index_col="feature")
    assert saved_psi.columns.tolist() == ["3", "4"] and saved_psi.notna().all().all()


def test_feature_psi_compares_the_frozen_window_with_each_block():
    df = make_table()
    table = feature_psi(df, EVAL_BLOCKS, CFG)
    window, _ = window_rows(df, EVAL_BLOCKS[0], GAP)
    frozen_state, _, frozen_columns = fit_window(df[window], CFG)
    assert table.index.tolist() == frozen_columns  # exactly the frozen model's features
    assert table.columns.tolist() == EVAL_BLOCKS
    last = df["block"] == EVAL_BLOCKS[-1]
    assert table.loc["x", EVAL_BLOCKS[-1]] == psi(df.loc[window, "x"], df.loc[last, "x"], BINS, FLOOR)
    # A text column is compared as the frozen model sees it: both sides encoded with the frozen window's shares.
    encoded = transform(df, frozen_state)["color_freq"]
    assert table.loc["color_freq", EVAL_BLOCKS[-1]] == psi(encoded[window], encoded[last], BINS, FLOOR)
    # The gap rows are in neither side, and labels are not read: changing both changes nothing.
    gap = (df["day"] >= first_day(EVAL_BLOCKS[0]) - GAP) & (df["day"] < first_day(EVAL_BLOCKS[0]))
    changed = df.assign(x=df["x"].where(~gap, np.float32(99)), isFraud=1 - df["isFraud"])
    pd.testing.assert_frame_equal(feature_psi(changed, EVAL_BLOCKS, CFG), table)
    # Each block is compared on its own: shifting block 6 moves only block 6's column.
    shifted = feature_psi(df.assign(x=df["x"].where(~last, df["x"] + 3)), EVAL_BLOCKS, CFG)
    pd.testing.assert_frame_equal(shifted[EVAL_BLOCKS[:-1]], table[EVAL_BLOCKS[:-1]])
    assert shifted.loc["x", EVAL_BLOCKS[-1]] > REAL["psi"]["large_shift"] > table.loc["x", EVAL_BLOCKS[-1]]


def test_the_final_run_is_refused_while_locked(tmp_path):
    cfg = blocked_cfg(tmp_path)
    cfg["files"]["blocked"] = "no_such_file.parquet"  # past the lock, reading would fail with another error
    with pytest.raises(ValueError, match="locked"):
        run_drift(cfg, "test")
    assert not (tmp_path / "processed").exists()  # nothing was written
