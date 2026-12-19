"""Tests for app/dashboard.py with Streamlit's AppTest, on a tiny synthetic final-test score file. Run with: pytest -q

AppTest runs the page in this process, so replacing load_config here points the
page at the synthetic files, without giving the page a config option of its own.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from streamlit.testing.v1 import AppTest

from src.evaluation.metrics import daily_metrics, summarise_days
from src.evaluation.policy import expected_loss, flag_expected_loss, top_k_expected_loss, top_k_per_day
from src.models.final_test import results_tables
from src.models.train import MODELS

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")
TUNE, TEST = "Block 4 (validation)", "Blocks 5-6 (final test)"
WINDOWS = {TUNE: "validation (block 4)", TEST: "test (blocks 5-6)"}  # the same rows in results_tables
BLOCKS = {TUNE: [4], TEST: [5, 6]}
SUMMARY = ["precision_at_k", "recall_at_k", "alerts", "frauds", "caught", "savings"]


def make_cfg(tmp_path) -> dict:
    """Write a final-test score file for blocks 4-6 and return a config for it.

    Blocks of 4 days (block 4 = days 12-15, block 5 = 16-19, block 6 = 20-23),
    25 transactions a day, so a budget of 30 is more than a day holds. Fraud
    is more likely when x is high; every model's score follows x with noise,
    and the baseline's is rounded to one decimal so that ties occur.
    """
    rng = np.random.default_rng(0)
    block = np.repeat([4, 5, 6], 100)
    day = (block - 1) * 4 + np.tile(np.repeat(np.arange(4), 25), 3)
    n = len(day)
    x = rng.normal(size=n)
    scores = pd.DataFrame({
        "TransactionID": np.arange(1, n + 1),
        "day": day,
        "isFraud": (rng.random(n) < expit(2 * x - 2)).astype("int64"),
        "TransactionAmt": rng.uniform(5, 500, size=n).astype("float32"),
        "uid": pd.Series(rng.choice(["c1", "c2", "c3"], size=n), dtype="category"),
        "block": block,
        "baseline": np.round(expit(x + rng.normal(size=n)), 1),
        "lgbm": expit(2 * x + rng.normal(size=n)),
        "iforest": x + rng.normal(size=n),
        "lgbm_if": expit(2 * x + rng.normal(size=n)),
    })
    scores["p"] = expit(2 * x + rng.normal(size=n) - 2)
    scores.to_parquet(tmp_path / "test_scores.parquet", index=False)
    return {
        "seed": 42,
        "paths": {"processed_dir": tmp_path},
        "files": {"test_scores": "test_scores.parquet"},
        "split": {"block_days": 4, "gap_days": 1, "tune_blocks": [4], "test_blocks": [5, 6]},
        "calibration": {"model": "lgbm"},
        "evaluation": {"budgets": [3, 30], "review_cost": 5, "friction_cost": 0},
        "results": {"decision_k": 3},
    }


def open_page(cfg: dict, monkeypatch) -> AppTest:
    monkeypatch.setattr("src.utils.config.load_config", lambda: cfg)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def choose(at: AppTest, **choices) -> AppTest:
    """Set widgets by key, in the order given, rerunning the page after each, as a click would.

    Each widget is looked up again after every rerun: a rerun builds a new
    element tree, and an element from the old one would act on the old page.
    """
    kinds = {"model": "selectbox", "period": "radio", "policy": "radio", "k": "number_input",
             "review": "number_input", "friction": "number_input", "day": "selectbox"}
    for key, value in choices.items():
        getattr(at, kinds[key])(key=key).set_value(value).run()
        assert not at.exception
    return at


def period_rows(cfg: dict, period: str, model: str) -> pd.DataFrame:
    """The period's rows scored by one model, as the page and results_tables build them."""
    scores = pd.read_parquet(cfg["paths"]["processed_dir"] / "test_scores.parquet")
    rows = scores[scores["block"].isin(BLOCKS[period])]
    return rows.assign(score=rows[model])


def test_page_opens_with_the_config_defaults(tmp_path, monkeypatch):
    at = open_page(make_cfg(tmp_path), monkeypatch)
    assert at.selectbox(key="model").value == "lgbm"
    assert at.radio(key="period").value == TEST
    assert at.radio(key="policy").value == "policy_a"
    assert (at.number_input(key="k").value, at.number_input(key="review").value,
            at.number_input(key="friction").value) == (3, 5.0, 0.0)
    labels = [m.label for m in at.metric]
    assert labels[:2] + labels[3:] == ["Precision (mean daily)", "Recall (mean daily)", "Savings", "Alerts per day"]
    assert labels[2].startswith("Frauds caught (of ")
    assert not at.info  # the development-check note is for block 4 only


def test_policy_a_equals_the_final_test_results_for_every_model_period_and_k(tmp_path, monkeypatch):
    # At review 5 and friction 0, Policy A must give exactly what results_tables saved to test_results_*.csv
    cfg = make_cfg(tmp_path)
    tables = results_tables(pd.read_parquet(tmp_path / "test_scores.parquet"), cfg)
    at = open_page(cfg, monkeypatch)
    for model in MODELS:
        for period in [TUNE, TEST]:
            for k in cfg["evaluation"]["budgets"]:
                choose(at, model=model, period=period, k=k)
                table = tables[model]
                saved = table[(table["window"] == WINDOWS[period]) & (table["k"] == k)].iloc[0]
                daily = at.dataframe[0].value
                assert summarise_days(daily) == {column: saved[column] for column in SUMMARY}, (model, period, k)
                assert [m.value for m in at.metric] == [
                    f"{saved['precision_at_k']:.3f}", f"{saved['recall_at_k']:.3f}", f"{saved['caught']:,}",
                    f"${saved['savings']:,.0f}", f"{saved['alerts'] / len(daily):.1f}"]
                assert at.metric[2].label == f"Frauds caught (of {saved['frauds']:,})"


@pytest.mark.parametrize("policy", ["policy_b", "policy_c"])
def test_policies_b_and_c_equal_direct_calls_at_other_costs(tmp_path, monkeypatch, policy):
    cfg = make_cfg(tmp_path)
    at = choose(open_page(cfg, monkeypatch), policy=policy, review=10.0, friction=20.0)
    rows = period_rows(cfg, TEST, "lgbm")
    if policy == "policy_b":
        alerts = top_k_expected_loss(rows, rows["p"], 3)
    else:
        alerts = flag_expected_loss(rows, rows["p"], 10.0, 20.0)
    pd.testing.assert_frame_equal(at.dataframe[0].value, daily_metrics(rows, alerts, 10.0, 20.0))


def test_policy_c_has_no_budget_input(tmp_path, monkeypatch):
    at = choose(open_page(make_cfg(tmp_path), monkeypatch), policy="policy_c")
    assert [widget.key for widget in at.number_input] == ["review", "friction"]


@pytest.mark.parametrize("model", ["baseline", "iforest", "lgbm_if"])
def test_models_without_p_are_offered_policy_a_only(tmp_path, monkeypatch, model):
    at = open_page(make_cfg(tmp_path), monkeypatch)
    choose(at, policy="policy_b", model=model)  # B chosen first, then a model without p: back to A
    assert at.radio(key="policy").options == ["Policy A (score)"]
    assert at.radio(key="policy").value == "policy_a"


@pytest.mark.parametrize("period, days", [(TUNE, list(range(12, 16))), (TEST, list(range(16, 24)))])
def test_each_period_holds_its_own_days_only(tmp_path, monkeypatch, period, days):
    at = choose(open_page(make_cfg(tmp_path), monkeypatch), period=period)
    assert at.dataframe[0].value.index.to_list() == days
    assert at.selectbox(key="day").options == [str(day) for day in days]


@pytest.mark.parametrize("model, policy, k, expected", [
    ("lgbm", "policy_a", 3, 3), ("lgbm", "policy_b", 3, 3), ("lgbm", "policy_a", 30, 25), ("lgbm", "policy_c", None, None),
    ("baseline", "policy_a", 10, 10),  # rounded scores: tied rows must be listed by TransactionID, lowest first
])
def test_the_alert_list_is_that_days_queue_in_policy_order(tmp_path, monkeypatch, model, policy, k, expected):
    cfg = make_cfg(tmp_path)
    at = open_page(cfg, monkeypatch)
    choose(at, model=model, policy=policy, **({"k": k} if k else {}), day=18)
    shown = at.dataframe[1].value

    rows = period_rows(cfg, TEST, model)
    day = rows["day"] == 18
    if policy == "policy_a":
        alerts, rank = top_k_per_day(rows, k), rows["score"]
    elif policy == "policy_b":
        alerts, rank = top_k_expected_loss(rows, rows["p"], k), expected_loss(rows, rows["p"])
    else:
        alerts, rank = flag_expected_loss(rows, rows["p"], 5.0, 0.0), expected_loss(rows, rows["p"])
    queue = rows.assign(rank=rank)[alerts & day].sort_values(["rank", "TransactionID"], ascending=[False, True])

    assert shown["TransactionID"].to_list() == queue["TransactionID"].to_list()
    assert len(shown) == (expected if expected else int((alerts & day).sum()))  # a day of 25 rows gives 25, not 30
    assert shown["fraud"].to_list() == queue["isFraud"].map({1: "yes", 0: "no"}).to_list()
    if model == "lgbm":
        np.testing.assert_array_equal(shown["expected_loss"], expected_loss(queue, queue["p"]))
    else:
        assert shown["score"].duplicated().any()  # the case really holds a tie


def test_the_alert_list_has_no_p_for_a_model_without_one(tmp_path, monkeypatch):
    at = choose(open_page(make_cfg(tmp_path), monkeypatch), model="baseline")
    assert list(at.dataframe[1].value.columns) == ["TransactionID", "TransactionAmt", "score", "fraud"]


@pytest.mark.parametrize("period, policy, noted", [(TUNE, "policy_b", True), (TUNE, "policy_c", True),
                                                   (TUNE, "policy_a", False), (TEST, "policy_b", False)])
def test_block4_with_policy_b_or_c_is_marked_as_a_development_check(tmp_path, monkeypatch, period, policy, noted):
    at = choose(open_page(make_cfg(tmp_path), monkeypatch), period=period, policy=policy)
    assert [note.value for note in at.info] == (
        ["p comes from a calibrator fitted on days 12-14 of this block, so Policies B and C here are a "
         "development check, not a test result."] if noted else [])


def test_the_daily_chart_gives_each_line_its_own_colour(tmp_path, monkeypatch):
    # Streamlit sends the colour list without the line names, so Vega-Lite hands the colours to the lines in
    # alphabetical order of their names: "All frauds" first (orange), then "Caught" (blue).
    at = open_page(make_cfg(tmp_path), monkeypatch)
    spec = json.loads(at.get("arrow_vega_lite_chart")[0].proto.spec)
    color = spec["layer"][0]["encoding"]["color"]
    assert "domain" not in color["scale"]
    assert color["scale"]["range"] == ["#eb6834", "#2a78d6"]
