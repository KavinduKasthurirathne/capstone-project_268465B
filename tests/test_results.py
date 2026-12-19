"""Tests for src/evaluation/results.py on tiny synthetic scores. Run with: pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.evaluation.metrics import (budget_results, daily_card_metrics, daily_metrics, ranking_metrics,
                                    summarise_card_days, summarise_days)
from src.evaluation.policy import flag_expected_loss, top_k_expected_loss, top_k_per_day
from src.evaluation.psi import psi
from src.evaluation.results import (NAMES, anomaly_answer, random_scores, rq1_answer, rq2_answer, rq3_answer,
                                    rq4_answer, room_table, with_interval, write_results)
from src.evaluation.stats import wilcoxon_p
from src.models.calibrate import calibrate, run_calibration
from src.models.final_test import results_tables
from src.models.train import EVAL_COLUMNS, MODELS

BUDGETS = [2, 5]


def save_model(processed, reports, model: str, scored: pd.DataFrame) -> None:
    """Save one model's scores and results table the way stage 3 does."""
    scored.to_parquet(processed / f"scores_{model}.parquet", index=False)
    results = budget_results(scored, BUDGETS, review_cost=5).assign(**ranking_metrics(scored))
    results.insert(0, "window", "validation (block 4)")
    results.insert(0, "model", model)
    results.to_csv(reports / f"results_{model}.csv", index=False)


DRIFT_COLUMNS = ["TransactionID", "day", "isFraud", "TransactionAmt", "uid", "block", "frozen", "retrained", "stable"]
PSI_FEATURES = [f"f{i}" for i in range(12)]


def block_rows(first_id: int, first_day: int, block: int, rng, fraud_rate: float = 0.25) -> pd.DataFrame:
    """8 days of 30 unscored transactions on 12 cards in one block."""
    n = 240
    return pd.DataFrame({
        "TransactionID": np.arange(first_id, first_id + n),
        "day": np.repeat(np.arange(first_day, first_day + 8), 30),
        "isFraud": (rng.random(n) < fraud_rate).astype("int8"),
        "TransactionAmt": rng.uniform(5, 500, size=n).astype("float32"),
        "uid": pd.Series(rng.choice([f"card{i}" for i in range(12)], size=n), dtype="category"),
        "block": block,
    })


def save_drift(processed, blocks: list[pd.DataFrame], run: str = "rehearsal") -> None:
    """The drift run's three files, as steps 14.3a and 14.4 save them: the scores of the three arms, a
    feature PSI table (12 made-up features, one column per block, across the three PSI bands), and the
    stability screen. The first block's values are 0, 0.05, ..., 0.55: two of them sit exactly on the band
    edges 0.1 and 0.25. Each later block's values are a multiple of them. The screen reuses them, so
    f6-f11 (above 0.25) are dropped and f5 (exactly 0.25) is kept. run: rehearsal or test."""
    pd.concat(blocks, ignore_index=True)[DRIFT_COLUMNS].to_parquet(processed / f"drift_scores_{run}.parquet",
                                                                    index=False)
    numbers = sorted({int(b["block"].iloc[0]) for b in blocks})
    base = np.arange(len(PSI_FEATURES)) * 0.05
    psi_values = {block: base * (i + 1) for i, block in enumerate(numbers)}
    features = pd.Index(PSI_FEATURES, name="feature")
    pd.DataFrame(psi_values, index=features).to_csv(processed / f"drift_psi_{run}.csv")
    pd.DataFrame({"psi": base, "dropped": base > 0.25}, index=features).to_csv(processed / f"drift_screen_{run}.csv")


def rehearsal_blocks(lgbm: pd.DataFrame, rng) -> list[pd.DataFrame]:
    """Block 3 (days 50-57, blocks of 25 days), where retrained = frozen, and block 4: exactly the stage 3
    rows, with the LightGBM scores as the retrained arm (the M2 model, as on the real data) and a
    noisier frozen arm. Block 3 has about 3 frauds a day, fewer than k = 5, so its perfect-ranking
    ceiling is below 1. The stable arm is another noisy score, drawn last so the other arms keep the
    values they had before step 14.4."""
    block3 = block_rows(1001, 50, 3, rng, fraud_rate=0.1)
    frozen3 = expit(block3["isFraud"] + 0.5 * rng.normal(size=len(block3)))
    block4 = lgbm.drop(columns="score").assign(block=4, retrained=lgbm["score"],
                                               frozen=expit(lgbm["isFraud"] + 0.8 * rng.normal(size=len(lgbm))))
    stable3 = expit(block3["isFraud"] + 0.6 * rng.normal(size=len(block3)))
    stable4 = expit(block4["isFraud"] + 0.6 * rng.normal(size=len(block4)))
    return [block3.assign(frozen=frozen3, retrained=frozen3, stable=stable3), block4.assign(stable=stable4)]


def make_cfg(tmp_path) -> dict:
    """Score files and results tables for all four stage 3 models, and a config dict pointing at them.

    8 days of 30 transactions on 12 cards, about 25% fraud. The less noise, the
    more closely a model's scores follow the label: LightGBM + anomaly score,
    then LightGBM, the baseline, and the anomaly score alone. Scores are put
    through expit so they lie in (0, 1) like probabilities, which the
    calibrator needs; that keeps their order. The config has no training
    tables and no model settings, so nothing could be refitted.

    Block 4 is days 75-99 here (blocks of 25 days) with a 4-day gap, so the
    calibrator is fitted on days 90-95 and checked on days 96-97. It is fitted
    and saved by step 13.1's own entry point. The drift rehearsal's files hold
    blocks 3 and 4, so its frozen window would be days 0-45.
    """
    rng = np.random.default_rng(0)
    n = 240
    fraud = (rng.random(n) < 0.25).astype("int8")
    rows = pd.DataFrame({
        "TransactionID": np.arange(1, n + 1),
        "day": np.repeat(np.arange(90, 98), 30),
        "isFraud": fraud,
        "TransactionAmt": rng.uniform(5, 500, size=n).astype("float32"),
        "uid": pd.Series(rng.choice([f"card{i}" for i in range(12)], size=n), dtype="category"),
    })
    processed, reports = tmp_path / "processed", tmp_path / "reports"
    processed.mkdir()
    reports.mkdir()
    for model, noise in [("baseline", 1.0), ("lgbm", 0.3), ("lgbm_if", 0.25), ("iforest", 2.0)]:
        save_model(processed, reports, model, rows.assign(score=expit(fraud + noise * rng.normal(size=n))))
    save_drift(processed, rehearsal_blocks(pd.read_parquet(processed / "scores_lgbm.parquet"), rng))
    cfg = {
        "seed": 42,
        "paths": {"processed_dir": processed, "reports_dir": reports, "figures_dir": reports / "figures"},
        "files": {"results": "results_{model}.csv", "scores": "scores_{model}.parquet",
                  "validation_report": "m3_validation.md", "calibrator": "calibrator.json",
                  "drift_scores": "drift_scores_{run}.parquet", "drift_psi": "drift_psi_{run}.csv",
                  "drift_screen": "drift_screen_{run}.csv"},
        "split": {"tune_blocks": [4], "block_days": 25, "gap_days": 4},
        "calibration": {"model": "lgbm", "bins": 10},
        "evaluation": {"budgets": BUDGETS, "review_cost": 5, "friction_cost": 0,
                       "review_costs": [2, 5], "friction_costs": [0, 20]},
        "stats": {"n_resamples": 50, "level": 0.95},
        "drift": {"model": "lgbm", "eval_blocks": [4, 5, 6], "rehearsal_blocks": [3, 4]},
        "psi": {"bins": 10, "floor": 0.0001, "large_shift": 0.25, "small_shift": 0.1},
        "results": {"decision_k": 5, "psi_top": 5,
                    "figures": {"validation": {"policies": "m3_val_policies.png", "drift": "m3_val_drift.png"}}},
    }
    run_calibration(cfg)
    return cfg


def test_values_equal_the_m2_results_and_the_file_is_written(tmp_path):
    cfg = make_cfg(tmp_path)
    table = write_results(cfg, "validation")["rq1"]
    for model in ["baseline", "lgbm"]:
        saved = pd.read_csv(tmp_path / "reports" / f"results_{model}.csv").set_index("k")
        for metric in ["precision_at_k", "recall_at_k", "savings"]:
            rows = table[table["metric"] == metric]
            assert rows[model].tolist() == pytest.approx(saved.loc[BUDGETS, metric].tolist(), rel=1e-12)
        for metric in ["roc_auc", "pr_auc"]:
            assert table.loc[table["metric"] == metric, model].item() == pytest.approx(saved[metric].iloc[0])
        # Card level: the same as calling step 11.1's functions directly.
        scored = pd.read_parquet(tmp_path / "processed" / f"scores_{model}.parquet")
        for k in BUDGETS:
            direct = summarise_card_days(daily_card_metrics(scored, top_k_per_day(scored, k)))
            row = table[(table["metric"] == "card_precision_at_k") & (table["k"] == k)]
            assert row[model].item() == direct["card_precision_at_k"]
    # Wilcoxon p is given on the precision@k rows only (D18).
    assert table["wilcoxon_p"].notna().tolist() == (table["metric"] == "precision_at_k").tolist()
    text = (tmp_path / "reports" / "m3_validation.md").read_text(encoding="utf-8")
    assert "## RQ1: LightGBM vs the logistic baseline" in text and "## Card level (D19)" in text
    assert "days 90-97" in text and "50 resamples of the 8 days, seed 42" in text
    assert "**Decision rule (M3 plan), rehearsed on block 4.** LightGBM - baseline precision@5" in text


def test_second_run_is_byte_identical_and_reads_saved_files_only(tmp_path):
    cfg = make_cfg(tmp_path)
    processed = tmp_path / "processed"
    inputs = {path.name: path.read_bytes() for path in processed.iterdir()}
    write_results(cfg, "validation")
    first = (tmp_path / "reports" / "m3_validation.md").read_bytes()
    figures = {name: (tmp_path / "reports" / "figures" / name).read_bytes()
               for name in ["m3_val_policies.png", "m3_val_drift.png"]}
    write_results(cfg, "validation")
    assert (tmp_path / "reports" / "m3_validation.md").read_bytes() == first
    for name, figure in figures.items():
        assert (tmp_path / "reports" / "figures" / name).read_bytes() == figure
    # The score files are only read: none changed and none was added.
    assert {path.name: path.read_bytes() for path in processed.iterdir()} == inputs


def test_identical_models_differ_by_exactly_zero(tmp_path):
    cfg = make_cfg(tmp_path)
    baseline = pd.read_parquet(tmp_path / "processed" / "scores_baseline.parquet")
    save_model(tmp_path / "processed", tmp_path / "reports", "lgbm", baseline)
    save_model(tmp_path / "processed", tmp_path / "reports", "lgbm_if", baseline)
    # The drift file's block 4 must match the new LightGBM scores, or RQ4 rightly stops the script.
    save_drift(tmp_path / "processed", rehearsal_blocks(baseline, np.random.default_rng(0)))
    tables = write_results(cfg, "validation")
    for table in [tables["rq1"], tables["rq2"]]:
        assert (table[["difference", "difference_low", "difference_high"]] == 0).all().all()
        assert not table["measurable"].any()
        assert table["wilcoxon_p"].dropna().tolist() == [1.0, 1.0]


def test_score_file_without_uid_is_rejected(tmp_path):
    cfg = make_cfg(tmp_path)
    path = tmp_path / "processed" / "scores_lgbm.parquet"
    pd.read_parquet(path).drop(columns="uid").to_parquet(path, index=False)
    with pytest.raises(ValueError, match="no uid column"):
        write_results(cfg, "validation")


def hand_table(low: float, high: float) -> pd.DataFrame:
    """ROC-AUC, PR-AUC and precision@k at k = 1 and 2 for the worked example below."""
    table = pd.DataFrame({
        "metric": ["roc_auc", "pr_auc", "precision_at_k", "precision_at_k"],
        "k": pd.array([pd.NA, pd.NA, 1, 2], dtype="Int64"),
        "baseline": [0.8, 0.4, 0.5, 0.25],
        "lgbm": [0.9, 0.5, 0.8, 0.45],
    })
    table["difference"] = table["lgbm"] - table["baseline"]
    table["difference_low"], table["difference_high"] = low, high
    return table


def test_room_and_rq1_answer_worked_by_hand():
    # Share of room = difference / (perfect - baseline):
    #   ROC-AUC 0.1 / (1 - 0.8) = 50%; PR-AUC 0.1 / (1 - 0.4) = 16.7%;
    #   precision@1 0.3 / (1 - 0.5) = 60%; precision@2 0.2 / (0.75 - 0.25) = 40%.
    perfect = pd.DataFrame({"k": [1, 2], "precision_at_k": [1.0, 0.75]})
    room = room_table(hand_table(0.1, 0.5), perfect)
    assert room["perfect"].tolist() == [1.0, 1.0, 1.0, 0.75]
    assert room["share_of_room"].tolist() == pytest.approx([0.5, 1 / 6, 0.6, 0.4])
    assert room["relative_change"].tolist() == pytest.approx([0.125, 0.25, 0.6, 0.8])
    # ROC-AUC's 50% is inside the precision@k range 40% to 60%, so the gap "matches".
    answer = rq1_answer(hand_table(0.1, 0.5), room, k=1)
    assert "precision@1 = +0.300 [+0.100 to +0.500]: the interval is above 0, so LightGBM is better" in answer
    assert "ROC-AUC closes 50.0%" in answer and "40.0% to 60.0%" in answer and "gap matches" in answer
    assert "neither is better" in rq1_answer(hand_table(-0.1, 0.5), room, k=1)
    assert "the baseline is better" in rq1_answer(hand_table(-0.5, -0.1), room, k=1)
    outside = room.assign(share_of_room=[0.9, 1 / 6, 0.6, 0.4])
    assert "does not match" in rq1_answer(hand_table(0.1, 0.5), outside, k=1)


def test_with_interval_uses_to_because_savings_have_commas():
    assert with_interval(0.5851, 0.5562, 0.6134, ".3f") == "0.585 [0.556 to 0.613]"
    assert with_interval(57132.4, -1000.0, 120000.0, "+,.0f") == "+57,132 [-1,000 to +120,000]"


def test_rq2_values_equal_the_stage3_results_and_the_section_is_written(tmp_path):
    cfg = make_cfg(tmp_path)
    tables = write_results(cfg, "validation")
    for name, model in [("rq2", "lgbm"), ("rq2", "lgbm_if"), ("anomaly", "iforest")]:
        table = tables[name]
        saved = pd.read_csv(tmp_path / "reports" / f"results_{model}.csv").set_index("k")
        for metric in ["precision_at_k", "recall_at_k", "savings"]:
            rows = table[table["metric"] == metric]
            assert rows[model].tolist() == pytest.approx(saved.loc[BUDGETS, metric].tolist(), rel=1e-12)
        for metric in ["roc_auc", "pr_auc"]:
            assert table.loc[table["metric"] == metric, model].item() == pytest.approx(saved[metric].iloc[0])
        assert table["wilcoxon_p"].notna().tolist() == (table["metric"] == "precision_at_k").tolist()
    # LightGBM is the candidate in RQ1 and the reference in RQ2, with the same values and intervals.
    for column in ["lgbm", "lgbm_low", "lgbm_high"]:
        assert tables["rq2"][column].tolist() == tables["rq1"][column].tolist()
    text = (tmp_path / "reports" / "m3_validation.md").read_text(encoding="utf-8")
    assert "## RQ2: does an anomaly score add lift? (D17)" in text and "### The anomaly score alone" in text
    assert "**Decision rule (M3 plan), rehearsed on block 4.** LightGBM + anomaly score - LightGBM precision@5" in text
    assert "Isolation Forest - random ranking precision@5" in text


def test_rq2_score_file_with_different_rows_is_rejected(tmp_path):
    cfg = make_cfg(tmp_path)
    scored = pd.read_parquet(tmp_path / "processed" / "scores_lgbm_if.parquet")
    scored.loc[0, "isFraud"] = 1 - scored.loc[0, "isFraud"]
    save_model(tmp_path / "processed", tmp_path / "reports", "lgbm_if", scored)  # its CSV matches its scores
    with pytest.raises(ValueError, match="baseline and lgbm_if score files hold different rows"):
        write_results(cfg, "validation")


def test_random_ranking_is_seeded_changes_only_the_score_and_has_no_skill():
    rng = np.random.default_rng(0)
    n = 20_000
    rows = pd.DataFrame({
        "TransactionID": np.arange(1, n + 1),
        "day": np.repeat(np.arange(10), n // 10),
        "isFraud": (rng.random(n) < 0.1).astype("int8"),
        "TransactionAmt": np.float32(100),
        "score": 1.0,
    })
    first = random_scores(rows, seed=42)
    pd.testing.assert_frame_equal(random_scores(rows, seed=42), first)
    assert not first["score"].equals(random_scores(rows, seed=7)["score"])
    pd.testing.assert_frame_equal(first.drop(columns="score"), rows.drop(columns="score"))
    # No link to the label: ROC-AUC near 0.5 and precision@k near the 10% fraud rate.
    assert ranking_metrics(first)["roc_auc"] == pytest.approx(0.5, abs=0.02)
    assert budget_results(first, [200], review_cost=5)["precision_at_k"].item() == pytest.approx(0.1, abs=0.02)


def test_rq2_and_anomaly_answers_worked_by_hand():
    # hand_table gives every row the same interval for the difference.
    above = rq2_answer(hand_table(0.1, 0.5), k=1)
    assert ("LightGBM + anomaly score - LightGBM precision@1 = +0.300 [+0.100 to +0.500]: the interval is above 0, "
            "so the anomaly score adds a measurable lift.") in above
    assert "PR-AUC, the second measure: +0.1000 [+0.1000 to +0.5000], which is above 0." in above
    assert "adds no measurable lift" in rq2_answer(hand_table(-0.1, 0.5), k=1)
    assert "which includes 0" in rq2_answer(hand_table(-0.1, 0.5), k=1)
    assert "makes LightGBM measurably worse" in rq2_answer(hand_table(-0.5, -0.1), k=1)
    assert "ranks fraud better than chance" in anomaly_answer(hand_table(0.1, 0.5), k=1)
    assert "ranks fraud no better than chance" in anomaly_answer(hand_table(-0.1, 0.5), k=1)
    assert "ranks fraud worse than chance" in anomaly_answer(hand_table(-0.5, -0.1), k=1)


# --- RQ3: Policies A, B and C (step 13.4) ---

def lgbm_scores_and_p(tmp_path) -> tuple[pd.DataFrame, np.ndarray]:
    """The LightGBM scores and their calibrated p, from the saved files."""
    scored = pd.read_parquet(tmp_path / "processed" / "scores_lgbm.parquet")
    calibrator = json.loads((tmp_path / "processed" / "calibrator.json").read_text(encoding="utf-8"))
    return scored, calibrate(scored["score"], calibrator)


def test_rq3_policy_a_equals_the_stage3_results_and_b_equals_the_policy(tmp_path):
    cfg = make_cfg(tmp_path)
    table = write_results(cfg, "validation")["rq3"]
    # Policy A at the headline costs (review 5, friction 0) is LightGBM's stage 3 result.
    saved = pd.read_csv(tmp_path / "reports" / "results_lgbm.csv").set_index("k")
    for metric in ["precision_at_k", "recall_at_k", "savings"]:
        rows = table[table["metric"] == metric]
        assert rows["policy_a"].tolist() == saved.loc[BUDGETS, metric].tolist()
    # Policy B: the same as calling step 13.2's policy on p from the saved calibrator.
    scored, p = lgbm_scores_and_p(tmp_path)
    for k in BUDGETS:
        direct = summarise_days(daily_metrics(scored, top_k_expected_loss(scored, p, k), review_cost=5))
        for metric in ["precision_at_k", "recall_at_k", "savings"]:
            row = table[(table["metric"] == metric) & (table["k"] == k)]
            assert row["policy_b"].item() == direct[metric]
            assert row["difference"].item() == pytest.approx(direct[metric] - row["policy_a"].item())
    assert table["wilcoxon_p"].notna().tolist() == (table["metric"] == "precision_at_k").tolist()


def test_rq3_friction_and_policy_c_tables(tmp_path):
    cfg = make_cfg(tmp_path)
    tables = write_results(cfg, "validation")
    headline, friction, c = tables["rq3"], tables["rq3_friction"], tables["rq3_c"]
    # 2 budgets x 2 friction costs; at friction 0 the B - A savings equal the headline table's.
    assert len(friction) == 4
    for k in BUDGETS:
        at_zero = friction[(friction["k"] == k) & (friction["friction_cost"] == 0)]
        row = headline[(headline["metric"] == "savings") & (headline["k"] == k)]
        assert at_zero["difference"].item() == pytest.approx(row["difference"].item())
    # Every cell equals B - A computed directly with that friction cost.
    scored, p = lgbm_scores_and_p(tmp_path)
    for row in friction.to_dict("records"):
        k, f = row["k"], row["friction_cost"]
        a = summarise_days(daily_metrics(scored, top_k_per_day(scored, k), 5, f))["savings"]
        b = summarise_days(daily_metrics(scored, top_k_expected_loss(scored, p, k), 5, f))["savings"]
        assert row["difference"] == pytest.approx(b - a)
    # Policy C: one row per cost setting, its alerts counted directly from step 13.2's policy.
    assert len(c) == 4
    for row in c.to_dict("records"):
        alerts = flag_expected_loss(scored, p, row["review_cost"], row["friction_cost"])
        assert row["alerts_mean"] == pytest.approx(alerts.groupby(scored["day"]).sum().mean())
        direct = summarise_days(daily_metrics(scored, alerts, row["review_cost"], row["friction_cost"]))
        assert row["savings"] == direct["savings"]
    # Review cost cancels in B - A at a fixed k (step 13.3): the same difference at both review costs.
    for f in [0, 20]:
        gaps = (c["policy_b"] - c["policy_a"])[c["friction_cost"] == f]
        assert gaps.iloc[0] == pytest.approx(gaps.iloc[1])
    # The figure has Policies A and B at each k and one point for Policy C.
    points = tables["rq3_points"]
    assert points["policy"].tolist() == ["policy_a"] * 2 + ["policy_b"] * 2 + ["policy_c"]
    assert points.loc[points["policy"] != "policy_c", "alerts_per_day"].tolist() == [2, 5, 2, 5]


def test_rq3_section_and_figure_are_written(tmp_path):
    cfg = make_cfg(tmp_path)
    write_results(cfg, "validation")
    text = (tmp_path / "reports" / "m3_validation.md").read_text(encoding="utf-8")
    assert "## RQ3: rank by probability or by expected loss? (D15, D16)" in text
    assert "**Development check, not the answer to RQ3.**" in text and "fitted on days 90-95" in text
    assert "**Decision rule (M3 plan), rehearsed on block 4.** Policy B - Policy A savings at k = 5" in text
    assert "### Calibration check (D14)" in text and "Checked on days 96-97, which it did not see" in text
    assert "![Savings by policy against alerts per day](figures/m3_val_policies.png)" in text
    assert (tmp_path / "reports" / "figures" / "m3_val_policies.png").stat().st_size > 0
    # RQ3 is added after RQ2, which stays as it was.
    assert text.index("## RQ2") < text.index("## RQ3")


@pytest.mark.parametrize("change", [{"model": "baseline"}, {"fit_rows": 1}, {"fit_days": [90, 97]}])
def test_rq3_calibrator_must_match_the_score_file(tmp_path, change):
    cfg = make_cfg(tmp_path)
    path = tmp_path / "processed" / "calibrator.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | change), encoding="utf-8")
    with pytest.raises(ValueError, match="calibrator does not match"):
        write_results(cfg, "validation")


def savings_table(low: float, high: float) -> pd.DataFrame:
    """Savings and precision@k rows at k = 1 for the worked example below."""
    return pd.DataFrame({
        "metric": ["precision_at_k", "savings"],
        "k": pd.array([1, 1], dtype="Int64"),
        "difference": [-0.2, 1500.0],
        "difference_low": [-0.3, low],
        "difference_high": [-0.1, high],
    })


def test_rq3_answer_worked_by_hand():
    above = rq3_answer(savings_table(500, 2500), k=1)
    assert ("Policy B - Policy A savings at k = 1 = +1,500 [+500 to +2,500] dollars: the interval is above 0, "
            "so Policy B (expected loss) saves more. Precision@1 changes by -0.200 [-0.300 to -0.100].") == above
    assert "so Policy A (score) saves more" in rq3_answer(savings_table(-2500, -500), k=1)
    assert "so neither policy saves more" in rq3_answer(savings_table(-500, 2500), k=1)


# --- RQ4: frozen vs retrained, and the PSI monitor (step 14.3) ---

def read_drift(tmp_path) -> pd.DataFrame:
    return pd.read_parquet(tmp_path / "processed" / "drift_scores_rehearsal.parquet")


def as_scored(rows: pd.DataFrame, arm: str) -> pd.DataFrame:
    return rows.assign(score=rows[arm])


@pytest.mark.parametrize("change", ["score", "rows"])
def test_rq4_drift_file_must_reproduce_stage3_on_the_tune_block(tmp_path, change):
    cfg = make_cfg(tmp_path)
    drift = read_drift(tmp_path)
    block4 = drift["block"] == 4
    if change == "score":  # one score off in the last digit
        drift.loc[drift.index[block4][0], "retrained"] = np.nextafter(drift.loc[drift.index[block4][0], "retrained"], 2)
    else:  # the same scores on a different amount
        drift.loc[drift.index[block4][0], "TransactionAmt"] += 1
    drift.to_parquet(tmp_path / "processed" / "drift_scores_rehearsal.parquet", index=False)
    with pytest.raises(ValueError, match="do not reproduce stage 3's lgbm scores"):
        write_results(cfg, "validation")
    assert not (tmp_path / "reports" / "m3_validation.md").exists()  # stopped before writing anything


def test_rq4_values_equal_the_metrics_computed_directly(tmp_path):
    cfg = make_cfg(tmp_path)
    tables = write_results(cfg, "validation")
    months, recovery = tables["rq4_months"], tables["rq4"]
    drift = read_drift(tmp_path)
    # Block 3 has only the frozen arm; block 4 has both.
    assert list(zip(months["block"], months["arm"])) == [(3, "frozen"), (4, "frozen"), (4, "retrained")]
    assert months.loc[0, "ceiling"] < 1  # block 3 has days with fewer frauds than k, so the share is not the value
    for row in months.to_dict("records"):
        rows = as_scored(drift[drift["block"] == row["block"]], row["arm"])
        ranking = ranking_metrics(rows)
        assert row["pr_auc"] == ranking["pr_auc"] and row["roc_auc"] == ranking["roc_auc"]
        assert row["precision_at_k"] == budget_results(rows, [5], review_cost=5)["precision_at_k"].item()
        ceiling = budget_results(rows.assign(score=rows["isFraud"]), [5], review_cost=5)["precision_at_k"].item()
        assert row["ceiling"] == ceiling and row["share_of_ceiling"] == pytest.approx(row["precision_at_k"] / ceiling)
        assert row["fraud_rate"] == rows["isFraud"].mean()
        assert row["pr_auc_low"] <= row["pr_auc"] <= row["pr_auc_high"]
    # Block 4's retrained row is stage 3's LightGBM.
    saved = pd.read_csv(tmp_path / "reports" / "results_lgbm.csv").set_index("k")
    retrained = months[months["arm"] == "retrained"].iloc[0]
    assert retrained["precision_at_k"] == pytest.approx(saved.loc[5, "precision_at_k"], rel=1e-12)
    assert retrained["pr_auc"] == pytest.approx(saved["pr_auc"].iloc[0], rel=1e-12)
    # Recovery: retrained - frozen on block 4's rows, paired; Wilcoxon on the precision@k rows only.
    block4 = drift[drift["block"] == 4]
    for k in BUDGETS:
        direct = [budget_results(as_scored(block4, arm), [k], review_cost=5)["precision_at_k"].item()
                  for arm in ["frozen", "retrained"]]
        row = recovery[(recovery["metric"] == "precision_at_k") & (recovery["k"] == k)]
        assert row["difference"].item() == pytest.approx(direct[1] - direct[0])
    assert recovery["wilcoxon_p"].notna().tolist() == (recovery["metric"] == "precision_at_k").tolist()
    # The month table's block-4 values and the recovery table's are the same numbers (reused, not recomputed).
    pr_auc = recovery[recovery["metric"] == "pr_auc"].iloc[0]
    assert pr_auc["frozen"] == months.loc[1, "pr_auc"] and pr_auc["retrained_low"] == months.loc[2, "pr_auc_low"]


def test_rq4_with_two_later_blocks_pairs_them_together(tmp_path):
    # The final test's shape: block 4 first (retrained = frozen = the M2 LightGBM), then blocks 5 and 6.
    cfg = make_cfg(tmp_path)
    rng = np.random.default_rng(1)
    lgbm = pd.read_parquet(tmp_path / "processed" / "scores_lgbm.parquet")
    blocks = [lgbm.drop(columns="score").assign(block=4, frozen=lgbm["score"], retrained=lgbm["score"])]
    for block, first_day, first_id in [(5, 100, 2001), (6, 125, 3001)]:
        rows = block_rows(first_id, first_day, block, rng)
        blocks.append(rows.assign(frozen=expit(rows["isFraud"] + 0.8 * rng.normal(size=len(rows))),
                                  retrained=expit(rows["isFraud"] + 0.4 * rng.normal(size=len(rows)))))
    save_drift(tmp_path / "processed", [b.assign(stable=b["frozen"]) for b in blocks])
    tables = write_results(cfg, "validation")
    assert list(zip(tables["rq4_months"]["block"], tables["rq4_months"]["arm"])) == [
        (4, "frozen"), (5, "frozen"), (5, "retrained"), (6, "frozen"), (6, "retrained")]
    # The stable arm is compared block by block, not pooled; here it equals frozen, so every difference is 0.
    stable = tables["rq4_stable"]
    assert stable["block"].unique().tolist() == [4, 5, 6]
    assert (stable[["difference", "difference_low", "difference_high"]] == 0).all().all()
    later = pd.concat(blocks[1:])
    pr_auc = tables["rq4"][tables["rq4"]["metric"] == "pr_auc"].iloc[0]
    assert pr_auc["frozen"] == ranking_metrics(as_scored(later, "frozen"))["pr_auc"]
    assert pr_auc["retrained"] == ranking_metrics(as_scored(later, "retrained"))["pr_auc"]
    assert tables["score_psi"].index.tolist() == [5, 6]
    text = (tmp_path / "reports" / "m3_validation.md").read_text(encoding="utf-8")
    assert "### Recovery: retrained - frozen on the same rows (blocks 5-6)" in text


def test_psi_section_numbers(tmp_path):
    cfg = make_cfg(tmp_path)
    tables = write_results(cfg, "validation")
    feature_psi = pd.read_csv(tmp_path / "processed" / "drift_psi_rehearsal.csv", index_col="feature")
    bands = tables["psi_bands"].set_index("block")
    assert {0.1, 0.25} <= set(feature_psi["3"])  # values exactly on the band edges count, as "moderate"
    for block in [3, 4]:
        values = feature_psi[str(block)]
        assert bands.loc[block, ["small", "moderate", "large"]].sum() == len(PSI_FEATURES)  # every feature in one band
        assert bands.loc[block, "large"] == (values > 0.25).sum() and bands.loc[block, "small"] == (values < 0.1).sum()
        assert bands.loc[block, "max"] == values.max()
    # The score's PSI: the frozen arm on block 4 against the frozen arm on block 3 (the first block).
    drift = read_drift(tmp_path)
    frozen = {b: drift.loc[drift["block"] == b, "frozen"] for b in [3, 4]}
    assert tables["score_psi"].to_dict() == {4: psi(frozen[3], frozen[4], 10, 0.0001)}


def test_rq4_and_psi_sections_and_figure_are_written(tmp_path):
    cfg = make_cfg(tmp_path)
    write_results(cfg, "validation")
    text = (tmp_path / "reports" / "m3_validation.md").read_text(encoding="utf-8")
    assert "## RQ4: how fast does a frozen model decay, and how much does retraining recover? (D20)" in text
    assert "**Rehearsal on validation data, not the answer to RQ4.** Frozen: LightGBM fitted once on days 0-45" in text
    # Windows end gap + 1 days before each block's first day in the file, as time_split does: block 4's rows
    # start on day 90 here. The final test's frozen window comes from config: (4 - 1) x 25 - 4 - 1 = day 70.
    assert "(days 0-85 for block 4)" in text and "final test (blocks 4-6, frozen on days 0-70)" in text
    assert "Days 50-70 of block 3 are Milestone 2 training rows" in text  # M2 training rows end on day 70 here
    assert "**Decision rule (M3 plan), rehearsed on block 4.** Retrained - frozen precision@5 on block 4" in text
    assert "## Drift monitor: PSI (D21)" in text and "The 5 features with the largest PSI in block 4:" in text
    assert "| f11 | 0.5500 | 1.1000 |" in text  # the largest in block 4 comes first
    assert "![Frozen and retrained LightGBM by month](figures/m3_val_drift.png)" in text
    assert (tmp_path / "reports" / "figures" / "m3_val_drift.png").stat().st_size > 0
    # RQ4 and the PSI section come after RQ3, which stays as it was.
    assert text.index("## RQ3") < text.index("## RQ4") < text.index("## Drift monitor")


def test_rq4_answer_worked_by_hand():
    # hand_table gives every row the same interval for the difference.
    above = rq4_answer(hand_table(0.1, 0.5), k=1, window="block 4")
    assert ("Retrained - frozen precision@1 on block 4 = +0.300 [+0.100 to +0.500]: the interval is above 0, "
            "so retraining recovers performance. PR-AUC, the second measure: +0.1000 [+0.1000 to +0.5000], "
            "which is above 0.") == above
    assert "recovers no measurable performance" in rq4_answer(hand_table(-0.1, 0.5), k=1, window="block 4")
    assert "makes the model measurably worse" in rq4_answer(hand_table(-0.5, -0.1), k=1, window="block 4")


# --- The stable arm and its screen (step 14.4) ---

def test_stable_values_equal_the_metrics_computed_directly(tmp_path):
    cfg = make_cfg(tmp_path)
    tables = write_results(cfg, "validation")
    table, months = tables["rq4_stable"], tables["rq4_months"]
    drift = read_drift(tmp_path)
    # Each block on its own (block 3 too, where retrained = frozen), precision at the decision k only.
    assert list(zip(table["block"], table["metric"], table["k"].fillna(0))) == [
        (block, metric, k) for block in [3, 4] for metric, k in [("pr_auc", 0), ("roc_auc", 0), ("precision_at_k", 5)]]
    for row in table.to_dict("records"):
        rows = drift[drift["block"] == row["block"]]
        if row["metric"] == "precision_at_k":
            direct = {arm: budget_results(as_scored(rows, arm), [5], review_cost=5)["precision_at_k"].item()
                      for arm in ["frozen", "stable"]}
        else:
            direct = {arm: ranking_metrics(as_scored(rows, arm))[row["metric"]] for arm in ["frozen", "stable"]}
        assert row["frozen"] == direct["frozen"] and row["stable"] == direct["stable"]
        assert row["difference"] == pytest.approx(direct["stable"] - direct["frozen"])  # stable - frozen
    # Wilcoxon on the precision@k rows only, from each block's own daily precision.
    assert table["wilcoxon_p"].notna().tolist() == (table["metric"] == "precision_at_k").tolist()
    block3 = drift[drift["block"] == 3]
    daily = {arm: daily_metrics(as_scored(block3, arm), top_k_per_day(as_scored(block3, arm), 5), 5)["precision"]
             for arm in ["frozen", "stable"]}
    p = table.loc[(table["block"] == 3) & (table["metric"] == "precision_at_k"), "wilcoxon_p"].item()
    assert p == wilcoxon_p(daily["stable"], daily["frozen"])
    # The frozen intervals are the by-month table's: the stable arm is resampled on the same drawn days.
    frozen = months[months["arm"] == "frozen"].set_index("block")
    for block in [3, 4]:
        row = table[(table["block"] == block) & (table["metric"] == "pr_auc")].iloc[0]
        assert (row["frozen_low"], row["frozen_high"]) == (frozen.loc[block, "pr_auc_low"],
                                                           frozen.loc[block, "pr_auc_high"])


def test_stable_section_is_written_and_changes_nothing_before_it(tmp_path):
    cfg = make_cfg(tmp_path)
    write_results(cfg, "validation")
    report, figure = tmp_path / "reports" / "m3_validation.md", tmp_path / "reports" / "figures" / "m3_val_drift.png"
    text, drawn = report.read_text(encoding="utf-8"), figure.read_bytes()
    header = "\n## Stability screen: the frozen model without its unstable features (D21)\n"
    assert text.index("## Drift monitor") < text.index(header)
    # The frozen window is days 0-45 here: its first block is days 0-24 and its last starts on day 25.
    assert "PSI between the window's first block (days 0-24) and its last (days 25-45)" in text
    assert "The screen dropped 6 of 12 features (50%); 4 more are between 0.1 and 0.25." in text
    assert "f5 (" not in text and "f6 (0.300), f7 (0.350)" in text  # exactly 0.25 is kept: dropped means above
    assert "| Block | Metric | k | Frozen LightGBM | Stable LightGBM | Difference |" in text
    # Different stable scores change the new section only: the text before it and the RQ4 figure stay as they were.
    path = tmp_path / "processed" / "drift_scores_rehearsal.parquet"
    drift = pd.read_parquet(path)
    drift.assign(stable=1 - drift["stable"]).to_parquet(path, index=False)
    write_results(cfg, "validation")
    new = report.read_text(encoding="utf-8")
    assert new[: new.index(header)] == text[: text.index(header)]
    assert new != text and figure.read_bytes() == drawn


# --- The final test: --split test (step 15.1b) ---

TEST_WINDOW = "test (blocks 5-6)"
NOISE = {"baseline": 1.0, "lgbm": 0.3, "lgbm_if": 0.25, "iforest": 2.0}  # as in make_cfg


def make_test_cfg(tmp_path) -> dict:
    """make_cfg's project after a final test, saved as step 15.1a saves it.

    The score file holds blocks 4-6. Block 4 is exactly the stage 3 rows and
    scores (the final test stops otherwise); blocks 5 (days 100-107) and 6
    (days 125-132) are new rows, scored with make_cfg's noise per model. p is
    the saved calibrator on the LightGBM scores, and the results tables come
    from the final test's own results_tables. The test drift run holds blocks
    4-6: its frozen arm is the LightGBM scores, and retrained = frozen on block 4.
    """
    cfg = make_cfg(tmp_path)
    processed, reports = tmp_path / "processed", tmp_path / "reports"
    cfg["files"] |= {"test_scores": "test_scores.parquet", "test_results": "test_results_{model}.csv",
                     "test_report": "m3_test.md"}
    cfg["split"]["test_blocks"] = [5, 6]
    cfg["results"]["figures"]["test"] = {"policies": "m3_test_policies.png", "drift": "m3_test_drift.png"}
    rng = np.random.default_rng(2)
    block4 = pd.read_parquet(processed / "scores_lgbm.parquet").drop(columns="score").assign(block=4)
    for model in MODELS:
        block4[model] = pd.read_parquet(processed / f"scores_{model}.parquet")["score"]
    parts = [block4]
    for block, first_day, first_id in [(5, 100, 2001), (6, 125, 3001)]:
        rows = block_rows(first_id, first_day, block, rng)
        parts.append(rows.assign(**{model: expit(rows["isFraud"] + noise * rng.normal(size=len(rows)))
                                    for model, noise in NOISE.items()}))
    scores = pd.concat(parts, ignore_index=True)[EVAL_COLUMNS + ["block"] + MODELS]
    calibrator = json.loads((processed / "calibrator.json").read_text(encoding="utf-8"))
    scores["p"] = calibrate(scores["lgbm"], calibrator)
    scores.to_parquet(processed / "test_scores.parquet", index=False)
    for model, table in results_tables(scores, cfg).items():
        table.to_csv(reports / f"test_results_{model}.csv", index=False)
    later = (scores["block"] > 4).to_numpy()
    drift = scores.assign(frozen=scores["lgbm"], retrained=scores["lgbm"],
                          stable=expit(scores["isFraud"] + 0.6 * rng.normal(size=len(scores))))
    drift.loc[later, "retrained"] = expit(drift.loc[later, "isFraud"] + 0.2 * rng.normal(size=later.sum()))
    save_drift(processed, [drift[drift["block"] == block] for block in [4, 5, 6]], run="test")
    return cfg


def saved_test_results(tmp_path, model: str) -> pd.DataFrame:
    return pd.read_csv(tmp_path / "reports" / f"test_results_{model}.csv").set_index(["window", "k"])


def test_test_split_values_equal_the_final_test_results_and_its_report_is_written(tmp_path):
    cfg = make_test_cfg(tmp_path)
    tables = write_results(cfg, "test")
    # Every RQ1 and RQ2 value is the saved final-test result on blocks 5-6 together.
    for name, models in [("rq1", ["baseline", "lgbm"]), ("rq2", ["lgbm", "lgbm_if"]), ("anomaly", ["iforest"])]:
        table = tables[name]
        for model in models:
            pooled = saved_test_results(tmp_path, model).loc[TEST_WINDOW]
            for metric in ["precision_at_k", "recall_at_k", "savings"]:
                assert table.loc[table["metric"] == metric, model].tolist() == pytest.approx(
                    pooled.loc[BUDGETS, metric].tolist(), rel=1e-12)
            for metric in ["roc_auc", "pr_auc"]:
                assert table.loc[table["metric"] == metric, model].item() == pytest.approx(pooled[metric].iloc[0],
                                                                                          rel=1e-12)
    # Policy A in RQ3 is LightGBM's final-test result too.
    rq3, pooled = tables["rq3"], saved_test_results(tmp_path, "lgbm").loc[TEST_WINDOW]
    for metric in ["precision_at_k", "recall_at_k", "savings"]:
        assert rq3.loc[rq3["metric"] == metric, "policy_a"].tolist() == pytest.approx(
            pooled.loc[BUDGETS, metric].tolist(), rel=1e-12)
    reports = tmp_path / "reports"
    text = (reports / "m3_test.md").read_text(encoding="utf-8")
    assert text.startswith("# Milestone 3 results: test (blocks 5-6)\n")
    assert "Final test results on days 100-132: 480 transactions" in text and "50 resamples of the 16 days" in text
    assert text.count("**Decision rule (M3 plan), on the final test") == 4  # RQ1, RQ2, RQ3 and RQ4
    for word in ["rehearsed", "Rehearsal", "Development check", "Validation results", "block-4 rows"]:
        assert word not in text
    assert "scored on the same test rows" in text
    assert text.index("## By block (D13)") < text.index("## RQ1")
    for name in ["m3_test_policies.png", "m3_test_drift.png"]:
        assert (reports / "figures" / name).stat().st_size > 0
    assert not (reports / "m3_validation.md").exists()  # the validation report is not touched
    write_results(cfg, "test")
    assert (reports / "m3_test.md").read_text(encoding="utf-8") == text  # a rerun gives the same text


def test_test_split_by_block_rq3_and_rq4_use_the_final_tests_rows(tmp_path):
    cfg = make_test_cfg(tmp_path)
    tables = write_results(cfg, "test")
    text = (tmp_path / "reports" / "m3_test.md").read_text(encoding="utf-8")
    # By block (D13): every model on every window at the decision k (5), as saved.
    for model in MODELS:
        saved = saved_test_results(tmp_path, model).reset_index()
        assert saved["window"].unique().tolist() == ["validation (block 4)", "test (block 5)", "test (block 6)",
                                                     TEST_WINDOW]
        for row in saved[saved["k"] == 5].to_dict("records"):
            assert (f"| {NAMES[model]} | {row['window']} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} | "
                    f"{row['precision_at_k']:.3f} | {row['recall_at_k']:.3f} | {row['savings']:,.0f} |") in text
    # RQ3: p is the saved calibrator on the test rows, and Policy B is step 13.2's policy on it.
    scores = pd.read_parquet(tmp_path / "processed" / "test_scores.parquet")
    test = scores[scores["block"] >= 5]
    scored = test[EVAL_COLUMNS].assign(score=test["lgbm"])
    calibrator = json.loads((tmp_path / "processed" / "calibrator.json").read_text(encoding="utf-8"))
    p = calibrate(scored["score"], calibrator)
    assert np.array_equal(p, test["p"])
    rq3 = tables["rq3"]
    for k in BUDGETS:
        direct = summarise_days(daily_metrics(scored, top_k_expected_loss(scored, p, k), review_cost=5))
        assert rq3.loc[(rq3["metric"] == "savings") & (rq3["k"] == k), "policy_b"].item() == direct["savings"]
    assert "**Final test.** Policies B and C use p" in text
    assert "fitted on days 90-95 of block 4, before the 4-day gap: it never saw these rows" in text
    assert "Checked on days 100-132, which it did not see" in text and "(test_results_lgbm.csv)" in text
    # RQ4: block 4 first (frozen only), then blocks 5 and 6, and recovery on blocks 5-6 together.
    months = tables["rq4_months"]
    assert list(zip(months["block"], months["arm"])) == [(4, "frozen"), (5, "frozen"), (5, "retrained"),
                                                         (6, "frozen"), (6, "retrained")]
    assert "**Final test.** Frozen: LightGBM fitted once on days 0-85 and used unchanged on blocks 4-6." in text
    assert "**Decision rule (M3 plan), on the final test (blocks 5-6).** Retrained - frozen precision@5" in text
    assert "**Final test.** Each of the frozen model's 12 features" in text


@pytest.mark.parametrize("change", ["label", "value", "window"])
def test_test_scores_must_reproduce_the_saved_test_results(tmp_path, change):
    cfg = make_test_cfg(tmp_path)
    if change == "label":  # one block-5 label flipped in the score file
        path = tmp_path / "processed" / "test_scores.parquet"
        scores = pd.read_parquet(path)
        i = scores.index[scores["block"] == 5][0]
        scores.loc[i, "isFraud"] = 1 - scores.loc[i, "isFraud"]
        scores.to_parquet(path, index=False)
    else:  # one value, or one window's name, changed in a results table
        path = tmp_path / "reports" / "test_results_iforest.csv"
        results = pd.read_csv(path)
        if change == "value":
            results.loc[0, "precision_at_k"] += 0.001
        else:
            results.loc[results["window"] == "test (block 6)", "window"] = "test (block 7)"
        results.to_csv(path, index=False)
    with pytest.raises(ValueError, match="saved test scores do not reproduce"):
        write_results(cfg, "test")
    assert not (tmp_path / "reports" / "m3_test.md").exists()


def test_test_drift_file_must_match_the_final_test_on_block_4(tmp_path):
    cfg = make_test_cfg(tmp_path)
    path = tmp_path / "processed" / "drift_scores_test.parquet"
    drift = pd.read_parquet(path)
    i = drift.index[drift["block"] == 4][0]
    drift.loc[i, "retrained"] = np.nextafter(drift.loc[i, "retrained"], 2)
    drift.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="rerun python -m src.models.final_test"):
        write_results(cfg, "test")
    assert not (tmp_path / "reports" / "m3_test.md").exists()


def test_test_calibrator_must_match_block_4_of_the_final_test(tmp_path):
    cfg = make_test_cfg(tmp_path)
    path = tmp_path / "processed" / "calibrator.json"
    calibrator = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(calibrator | {"fit_frauds": calibrator["fit_frauds"] + 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="calibrator does not match"):
        write_results(cfg, "test")
