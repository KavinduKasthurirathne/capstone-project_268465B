"""Tests for src/evaluation/results.py on tiny synthetic scores. Run with: pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.evaluation.metrics import (budget_results, daily_card_metrics, daily_metrics, ranking_metrics,
                                    summarise_card_days, summarise_days)
from src.evaluation.policy import flag_expected_loss, top_k_expected_loss, top_k_per_day
from src.evaluation.results import (anomaly_answer, random_scores, rq1_answer, rq2_answer, rq3_answer, room_table,
                                    with_interval, write_results)
from src.models.calibrate import calibrate, run_calibration

BUDGETS = [2, 5]


def save_model(processed, reports, model: str, scored: pd.DataFrame) -> None:
    """Save one model's scores and results table the way stage 3 does."""
    scored.to_parquet(processed / f"scores_{model}.parquet", index=False)
    results = budget_results(scored, BUDGETS, review_cost=5).assign(**ranking_metrics(scored))
    results.insert(0, "window", "validation (block 4)")
    results.insert(0, "model", model)
    results.to_csv(reports / f"results_{model}.csv", index=False)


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
    and saved by step 13.1's own entry point.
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
    cfg = {
        "seed": 42,
        "paths": {"processed_dir": processed, "reports_dir": reports, "figures_dir": reports / "figures"},
        "files": {"results": "results_{model}.csv", "scores": "scores_{model}.parquet",
                  "validation_report": "m3_validation.md", "calibrator": "calibrator.json"},
        "split": {"tune_blocks": [4], "block_days": 25, "gap_days": 4},
        "calibration": {"model": "lgbm", "bins": 10},
        "evaluation": {"budgets": BUDGETS, "review_cost": 5, "friction_cost": 0,
                       "review_costs": [2, 5], "friction_costs": [0, 20]},
        "stats": {"n_resamples": 50, "level": 0.95},
        "results": {"decision_k": 5, "figures": {"validation": {"policies": "m3_val_policies.png"}}},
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
    figure = (tmp_path / "reports" / "figures" / "m3_val_policies.png").read_bytes()
    write_results(cfg, "validation")
    assert (tmp_path / "reports" / "m3_validation.md").read_bytes() == first
    assert (tmp_path / "reports" / "figures" / "m3_val_policies.png").read_bytes() == figure
    # The score files are only read: none changed and none was added.
    assert {path.name: path.read_bytes() for path in processed.iterdir()} == inputs


def test_identical_models_differ_by_exactly_zero(tmp_path):
    cfg = make_cfg(tmp_path)
    baseline = pd.read_parquet(tmp_path / "processed" / "scores_baseline.parquet")
    save_model(tmp_path / "processed", tmp_path / "reports", "lgbm", baseline)
    save_model(tmp_path / "processed", tmp_path / "reports", "lgbm_if", baseline)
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
