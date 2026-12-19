"""Tests for src/models/final_test.py on a tiny synthetic six-block project. Run with: pytest -q

The synthetic project goes through every stage on six 10-day blocks: stage 2,
stage 3 for all four models and the calibrator, then the final test. The lock
is open only in these test configs; the real config keeps it shut.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src.data.split import SECONDS_PER_DAY, add_blocks
from src.evaluation.metrics import budget_results, ranking_metrics
from src.evaluation.results import write_results
from src.features.build_features import build_features
from src.models import final_test
from src.models.calibrate import calibrate, run_calibration
from src.models.final_test import P, run_final_test
from src.models.train import EVAL_COLUMNS, MODELS, train_and_evaluate
from src.utils.config import load_config

REAL = load_config()
BLOCK_DAYS, GAP, PER_DAY = 10, 2, 30  # small blocks and gap, so the project stays tiny
BUDGETS, REVIEW_COST = [2, 5], REAL["evaluation"]["review_cost"]
# Block 4 (days 30-39) is the tune block; the frozen window is days 0-27; blocks 5-6 (days 40-59) are the test.
WINDOWS = {"validation (block 4)": [4], "test (block 5)": [5], "test (block 6)": [6], "test (blocks 5-6)": [5, 6]}


def blocked_table() -> pd.DataFrame:
    """Stage 1's blocked table: six 10-day blocks, 30 transactions a day, raw columns plus day and block.

    Fraud is more likely when x is high or the color is red. color has three
    values with missing, so the baseline one-hot encodes it. 40 cards (card1,
    addr1, and D1 = days since the card's first use) for uid and card history.
    """
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(6 * BLOCK_DAYS), PER_DAY)
    n = len(day)
    x = rng.normal(size=n)
    color = rng.choice(["red", "blue", None], size=n, p=[0.6, 0.3, 0.1])
    fraud = rng.random(n) < 1 / (1 + np.exp(-(2 * x - 2 + 1.5 * (color == "red"))))
    x[rng.random(n) < 0.2] = np.nan
    offset = rng.integers(0, SECONDS_PER_DAY, size=n)
    offset[0] = 0  # the first transaction starts day 0, so the days come out as above
    card = rng.integers(0, 40, size=n)
    raw = pd.DataFrame({
        "TransactionID": np.arange(1, n + 1),
        "TransactionDT": SECONDS_PER_DAY + day * SECONDS_PER_DAY + offset,
        "isFraud": fraud.astype("int8"),
        "TransactionAmt": rng.uniform(5, 500, size=n).astype("float32"),
        "card1": 1000 + card,
        "addr1": (100 + card % 3).astype("float32"),
        "D1": day.astype("float32"),
        "x": x.astype("float32"),
        "color": pd.Series(color, dtype="category"),
    })
    return add_blocks(raw, block_days=BLOCK_DAYS)


def make_cfg(root, unlocked: bool = True) -> dict:
    """The real config's settings and file names, with small blocks and folders under root."""
    return {
        "seed": REAL["seed"],
        "paths": {"interim_dir": root / "interim", "processed_dir": root / "processed", "reports_dir": root / "reports",
                  "figures_dir": root / "reports" / "figures"},
        "files": REAL["files"],
        "split": {"block_days": BLOCK_DAYS, "gap_days": GAP, "train_blocks": [1, 2, 3], "tune_blocks": [4],
                  "test_blocks": [5, 6]},
        "final_test": {"unlocked": unlocked},
        "preprocess": REAL["preprocess"],
        "baseline": REAL["baseline"],
        # A 3-day early-stopping holdout fits the 10-day blocks. One thread: faster on a few hundred rows,
        # and the trees and forests are the same either way.
        "lgbm": {**REAL["lgbm"], "holdout_days": 3, "n_jobs": 1},
        "iforest": {**REAL["iforest"], "n_jobs": 1},
        "calibration": REAL["calibration"],
        "drift": REAL["drift"],  # lgbm, blocks 4-6
        "psi": REAL["psi"],
        "evaluation": {"budgets": BUDGETS, "review_cost": REVIEW_COST, "friction_cost": 0,
                       "review_costs": [2, REVIEW_COST], "friction_costs": [0, 20]},
        # For the results script (step 15.1b): few resamples, and the decision k is the larger budget.
        "stats": {"n_resamples": 50, "level": REAL["stats"]["level"]},
        "results": {**REAL["results"], "decision_k": BUDGETS[-1], "psi_top": 5},
    }


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """A project folder after stages 1-3 for all four models and the calibrator, before the final test."""
    root = tmp_path_factory.mktemp("prepared")
    (root / "interim").mkdir()
    blocked_table().to_parquet(root / "interim" / REAL["files"]["blocked"], index=False)
    cfg = make_cfg(root)
    build_features(cfg)
    for name in MODELS:
        train_and_evaluate(cfg, name)
    run_calibration(cfg)
    return root


def copy_of(prepared, root) -> dict:
    """A copy of the prepared folder in root, so a test can change its files; returns its config."""
    shutil.copytree(prepared, root, dirs_exist_ok=True)
    return make_cfg(root)


@pytest.fixture(scope="module")
def final(prepared, tmp_path_factory) -> dict:
    """The config of a copy of the prepared folder after the final test has run."""
    cfg = copy_of(prepared, tmp_path_factory.mktemp("final"))
    run_final_test(cfg)
    return cfg


def path(cfg: dict, folder: str, name: str, **fmt):
    return cfg["paths"][folder] / cfg["files"][name].format(**fmt)


def read_scores(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(path(cfg, "processed_dir", "test_scores"))


def read_csv(cfg: dict, name: str, model: str) -> pd.DataFrame:
    return pd.read_csv(path(cfg, "reports_dir", name, model=model), float_precision="round_trip")


def outputs(cfg: dict) -> list:
    """Every file the final test writes."""
    return ([path(cfg, "processed_dir", "test_scores"), path(cfg, "processed_dir", "drift_scores", run="test")]
            + [path(cfg, "reports_dir", "test_results", model=m) for m in MODELS])


def test_scores_every_row_of_blocks_4_to_6_with_every_model(final):
    scores = read_scores(final)
    assert scores.columns.tolist() == EVAL_COLUMNS + ["block"] + MODELS + [P]
    blocked = blocked_table()
    assert scores["TransactionID"].tolist() == blocked.loc[blocked["block"] >= 4, "TransactionID"].tolist()
    assert scores["block"].unique().tolist() == [4, 5, 6]
    assert scores[MODELS + [P]].notna().all().all()
    assert all(p.exists() for p in outputs(final))


def test_block_4_scores_and_results_equal_stage_3_for_every_model(final):
    scores = read_scores(final)
    block4 = scores[scores["block"] == 4].reset_index(drop=True)
    for name in MODELS:
        stage3 = pd.read_parquet(path(final, "processed_dir", "scores", model=name))
        # Stage 2 trims unused card IDs from the uid categories, so compare the values, not the category lists.
        pd.testing.assert_frame_equal(block4[EVAL_COLUMNS], stage3[EVAL_COLUMNS], check_categorical=False)
        assert np.array_equal(block4[name], stage3["score"])
        results = read_csv(final, "test_results", name)
        pd.testing.assert_frame_equal(results[results["window"] == "validation (block 4)"].reset_index(drop=True),
                                      read_csv(final, "results", name))


def test_results_by_window_equal_the_metrics_computed_directly(final):
    scores = read_scores(final)
    for name in MODELS:
        results = read_csv(final, "test_results", name)
        assert (results["model"] == name).all() and results["window"].unique().tolist() == list(WINDOWS)
        for window, blocks in WINDOWS.items():
            rows = scores[scores["block"].isin(blocks)]
            scored = rows[EVAL_COLUMNS].assign(score=rows[name])
            expected = budget_results(scored, BUDGETS, REVIEW_COST).assign(**ranking_metrics(scored))
            got = results[results["window"] == window].drop(columns=["model", "window"]).reset_index(drop=True)
            pd.testing.assert_frame_equal(got, expected, check_dtype=False, check_exact=True)
    # Blocks 5-6 together are 20 days, each block 10: the pooled precision@k is the mean of the two.
    lgbm = read_csv(final, "test_results", "lgbm").set_index(["window", "k"])["precision_at_k"]
    for k in BUDGETS:
        assert lgbm["test (blocks 5-6)", k] == pytest.approx(
            (lgbm["test (block 5)", k] + lgbm["test (block 6)", k]) / 2)


def test_p_is_the_saved_calibrator_on_the_frozen_lightgbm(final):
    scores = read_scores(final)
    calibrator = json.loads(path(final, "processed_dir", "calibrator").read_text(encoding="utf-8"))
    assert calibrator["fit_days"] == [30, 37]  # block 4, up to the 2-day gap before block 5 (day 40)
    assert np.array_equal(scores[P], calibrate(scores["lgbm"], calibrator))


def test_the_drift_runs_frozen_arm_is_the_frozen_lightgbm(final):
    drift = pd.read_parquet(path(final, "processed_dir", "drift_scores", run="test"))
    scores = read_scores(final)
    assert drift["TransactionID"].tolist() == scores["TransactionID"].tolist()
    assert np.array_equal(drift["frozen"], scores["lgbm"])


@pytest.mark.parametrize("name", MODELS)
def test_a_stage3_score_one_step_off_stops_the_run_before_the_test_blocks(prepared, tmp_path, monkeypatch, name):
    cfg = copy_of(prepared, tmp_path)
    stage3_path = path(cfg, "processed_dir", "scores", model=name)
    stage3 = pd.read_parquet(stage3_path)
    stage3.loc[0, "score"] = np.nextafter(stage3.loc[0, "score"], 2)  # the next float up: the smallest change
    stage3.to_parquet(stage3_path, index=False)
    scored_blocks, real_score_rows = [], final_test.score_rows

    def spy(model_name, model, rows, columns):  # records which blocks get scored
        scored_blocks.extend(rows["block"].unique().tolist())
        return real_score_rows(model_name, model, rows, columns)

    monkeypatch.setattr(final_test, "score_rows", spy)
    with pytest.raises(ValueError, match=f"refitted {name} does not reproduce"):
        run_final_test(cfg)
    assert set(scored_blocks) == {4}  # no test block was scored
    assert not any(p.exists() for p in outputs(cfg))


def test_a_changed_calibrator_stops_the_run(prepared, tmp_path):
    cfg = copy_of(prepared, tmp_path)
    calibrator_path = path(cfg, "processed_dir", "calibrator")
    calibrator = json.loads(calibrator_path.read_text(encoding="utf-8"))
    calibrator["slope"] = float(np.nextafter(calibrator["slope"], 2))
    calibrator_path.write_text(json.dumps(calibrator, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not equal the saved one"):
        run_final_test(cfg)
    assert not any(p.exists() for p in outputs(cfg))


def test_labels_from_the_gap_on_change_no_frozen_score(prepared, final, tmp_path):
    # The frozen models learn from days 0-27. Flip the labels of the gap (days 28-29) and of the test
    # blocks (days 40-59); block 4's stay, as the stage 3 files and the calibrator were made with them.
    cfg = copy_of(prepared, tmp_path)
    blocked_path = path(cfg, "interim_dir", "blocked")
    blocked = pd.read_parquet(blocked_path)
    flip = blocked["day"].between(28, 29) | (blocked["block"] >= 5)
    label = blocked["isFraud"]
    blocked["isFraud"] = np.where(flip, 1 - label, label).astype(label.dtype)
    blocked.to_parquet(blocked_path, index=False)
    run_final_test(cfg)
    changed, original = read_scores(cfg), read_scores(final)
    assert not changed["isFraud"].equals(original["isFraud"])  # the test blocks' labels did change
    pd.testing.assert_frame_equal(changed[MODELS + [P]], original[MODELS + [P]], check_exact=True)


def test_a_drift_run_that_differs_from_the_frozen_lightgbm_stops_the_run(prepared, tmp_path, monkeypatch):
    cfg = copy_of(prepared, tmp_path)
    real_run_drift = final_test.run_drift

    def nudged_run_drift(cfg, run):
        paths = real_run_drift(cfg, run)
        drift = pd.read_parquet(paths[0])
        drift.loc[len(drift) - 1, "frozen"] = np.nextafter(drift.loc[len(drift) - 1, "frozen"], 2)
        drift.to_parquet(paths[0], index=False)
        return paths

    monkeypatch.setattr(final_test, "run_drift", nudged_run_drift)
    with pytest.raises(ValueError, match="frozen arm does not equal"):
        run_final_test(cfg)


def test_the_results_script_reads_the_final_tests_outputs(final):
    # Step 15.1b: the results script runs end to end on what the final test saved, and refits nothing.
    tables = write_results(final, "test")
    rq1 = tables["rq1"]
    pooled = read_csv(final, "test_results", "lgbm").set_index(["window", "k"]).loc["test (blocks 5-6)"]
    for k in BUDGETS:
        row = rq1[(rq1["metric"] == "precision_at_k") & (rq1["k"] == k)]
        assert row["lgbm"].item() == pytest.approx(pooled.loc[k, "precision_at_k"], rel=1e-12)
    months = tables["rq4_months"]
    assert list(zip(months["block"], months["arm"])) == [(4, "frozen"), (5, "frozen"), (5, "retrained"),
                                                         (6, "frozen"), (6, "retrained")]
    text = path(final, "reports_dir", "test_report").read_text(encoding="utf-8")
    assert text.startswith("# Milestone 3 results: test (blocks 5-6)\n")
    assert "Final test results on days 40-59: 600 transactions" in text
    assert "Frozen: LightGBM fitted once on days 0-27 and used unchanged on blocks 4-6." in text


def test_refused_while_locked_before_reading_anything(tmp_path):
    cfg = make_cfg(tmp_path, unlocked=False)  # no files at all: past the lock, reading would fail with another error
    with pytest.raises(ValueError, match="locked"):
        run_final_test(cfg)
    assert list(tmp_path.iterdir()) == []  # nothing was written
