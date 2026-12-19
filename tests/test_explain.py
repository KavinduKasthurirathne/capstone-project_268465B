"""Tests for src/evaluation/explain.py on tiny synthetic stage 2 and stage 3 files. Run with: pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.explain import BASE, family_contributions, family_importance, feature_families, run_explain
from src.features.preprocess import fit_preprocessor, transform
from src.models.train import fit_model, train_and_evaluate
from src.utils.config import load_config

# Test families for the synthetic features below; the real ones are in config.
PATTERNS = {"card": r"card\d", "D": r"D\d+", "V": r"V\d+", "text": r"color_freq"}


def make_cfg(tmp_path) -> dict:
    """Write tiny stage 2 tables and stage 3's LightGBM score file, and return a config for them.

    30 transactions a day. Training rows: days 0-9. A 2-day gap. Tune rows
    ("block 4"): days 12-14. Fraud is more likely when card1 and D1 are high;
    V1 and V2 are noise. The features are card1, D1, V1, V2 and color_freq.
    """
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(15), 30)
    n = len(day)
    card1, d1 = rng.normal(size=n), rng.normal(size=n)
    fraud = rng.random(n) < 1 / (1 + np.exp(-(2 * card1 + d1 - 2)))
    df = pd.DataFrame({
        "TransactionID": np.arange(1, n + 1),
        "day": day,
        "isFraud": fraud.astype("int8"),
        "TransactionAmt": rng.uniform(5, 500, size=n).astype("float32"),
        "uid": pd.Series(rng.choice(["c1", "c2", "c3"], size=n), dtype="category"),
        "card1": card1.astype("float32"),
        "D1": d1.astype("float32"),
        "V1": rng.normal(size=n).astype("float32"),
        "V2": rng.normal(size=n).astype("float32"),
        "color": pd.Series(rng.choice(["red", "blue", None], size=n), dtype="category"),
    })
    train, tune = df[df["day"] <= 9], df[df["day"] >= 12]
    state = fit_preprocessor(train, max_missing=0.95)
    processed = tmp_path / "processed"
    processed.mkdir()
    transform(train, state).to_parquet(processed / "train.parquet", index=False)
    transform(tune, state).to_parquet(processed / "tune.parquet", index=False)
    (processed / "state.json").write_text(json.dumps(state), encoding="utf-8")
    cfg = {
        "seed": 42,
        "paths": {"processed_dir": processed, "reports_dir": tmp_path / "reports", "figures_dir": tmp_path / "figures"},
        "files": {"train_features": "train.parquet", "tune_features": "tune.parquet",
                  "preprocess_state": "state.json", "results": "results_{model}.csv",
                  "scores": "scores_{model}.parquet", "shap_families": "shap.parquet", "shap_importance": "shap.csv"},
        "split": {"gap_days": 2, "tune_blocks": [4]},
        "lgbm": {**load_config()["lgbm"], "holdout_days": 3, "n_jobs": 1},
        "evaluation": {"budgets": [2, 5], "review_cost": 5},
        "explain": {"model": "lgbm", "figure": "shap.png", "families": PATTERNS},
    }
    train_and_evaluate(cfg, "lgbm")  # stage 3: the score file the refit must reproduce
    return cfg


def fitted_model(cfg: dict) -> tuple[object, list[str], pd.DataFrame]:
    """The synthetic project's LightGBM, fitted as stage 3 fits it, and its tune rows."""
    processed = cfg["paths"]["processed_dir"]
    state = json.loads((processed / "state.json").read_text(encoding="utf-8"))
    model, columns = fit_model("lgbm", pd.read_parquet(processed / "train.parquet"), state, cfg)
    return model, columns, pd.read_parquet(processed / "tune.parquet")


def outputs(cfg: dict) -> list:
    return [cfg["paths"]["processed_dir"] / "shap.parquet", cfg["paths"]["reports_dir"] / "shap.csv",
            cfg["paths"]["figures_dir"] / "shap.png"]


@pytest.mark.parametrize("feature, family", [
    ("D1", "D"), ("D15", "D"), ("DeviceType_freq", "identity"), ("DeviceInfo_freq", "identity"),
    ("card1", "card"), ("card4_freq", "card"), ("card_prev_count", "card history"),
    ("card_secs_since_prev", "card history"), ("id_13", "identity"), ("id_31_freq", "identity"),
    ("M4_freq", "M"), ("C13", "C"), ("V339", "V"), ("addr1", "address and distance"),
    ("dist2", "address and distance"), ("P_emaildomain_freq", "email"), ("ProductCD_freq", "product"),
    ("log_amount", "amount"), ("hour", "time"), ("weekday", "time"),
])
def test_the_config_families_put_lookalike_names_in_the_right_family(feature, family):
    assert feature_families([feature], load_config()["explain"]["families"]) == {feature: family}


@pytest.mark.parametrize("patterns", [
    {"V": r"V\d+"},                                # card1 matches no family
    {"V": r"V\d+", "card": r"card\d", "c": r"c.*"},  # card1 matches two
])
def test_a_feature_in_no_family_or_in_two_is_refused(patterns):
    with pytest.raises(ValueError, match="card1"):
        feature_families(["V1", "card1"], patterns)


def test_patterns_must_match_the_whole_name():
    # 'D\d+' matches the start of D1_freq ("D1"), so with re.match or re.search D1_freq would be in two families
    assert feature_families(["D1", "D1_freq"], {"D": r"D\d+", "D text": r"D\d+_freq"}) == {"D1": "D",
                                                                                         "D1_freq": "D text"}


def test_contributions_plus_base_value_equal_the_raw_score(tmp_path):
    model, columns, tune = fitted_model(make_cfg(tmp_path))
    table = family_contributions(model, tune, columns, PATTERNS)
    raw = model.predict(tune[columns], raw_score=True)
    assert list(table.columns) == [BASE] + list(PATTERNS)
    np.testing.assert_allclose(table.sum(axis=1), raw, rtol=0, atol=1e-12)
    assert table[BASE].nunique() == 1  # the same base value on every row


def test_each_family_is_the_sum_of_its_features_values(tmp_path):
    model, columns, tune = fitted_model(make_cfg(tmp_path))
    table = family_contributions(model, tune, columns, PATTERNS)
    per_feature = pd.DataFrame(model.predict(tune[columns], pred_contrib=True)[:, :-1], columns=columns)
    np.testing.assert_array_equal(table["V"], (per_feature["V1"] + per_feature["V2"]).to_numpy())
    for family, feature in [("card", "card1"), ("D", "D1"), ("text", "color_freq")]:
        np.testing.assert_array_equal(table[family], per_feature[feature].to_numpy())
    # so the families add up to the total of every feature's value on each row
    np.testing.assert_allclose(table[list(PATTERNS)].sum(axis=1), per_feature.sum(axis=1), rtol=0, atol=1e-12)


def test_run_saves_every_block4_row_the_importance_and_the_figure(tmp_path):
    cfg = make_cfg(tmp_path)
    run_explain(cfg)
    saved = pd.read_parquet(outputs(cfg)[0])
    tune = pd.read_parquet(cfg["paths"]["processed_dir"] / "tune.parquet")
    assert list(saved.columns) == ["TransactionID", "day", BASE] + list(PATTERNS)
    pd.testing.assert_frame_equal(saved[["TransactionID", "day"]], tune[["TransactionID", "day"]])

    importance = pd.read_csv(outputs(cfg)[1])
    expected = {family: saved[family].abs().mean() for family in PATTERNS}
    assert importance["family"].to_list() == sorted(expected, key=expected.get, reverse=True)  # largest first
    for row in importance.itertuples():
        assert row.mean_abs_shap == pytest.approx(expected[row.family], rel=1e-12)
    assert dict(zip(importance["family"], importance["n_features"])) == {"card": 1, "D": 1, "V": 2, "text": 1}
    assert importance["share"].sum() == pytest.approx(1)
    assert outputs(cfg)[2].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


class FixedModel:
    """Stands in for LightGBM: fixed SHAP values (base value last) and a raw score, by default their sum."""

    def __init__(self, contrib, raw=None):
        self.contrib = np.array(contrib, dtype=float)
        self.raw = self.contrib.sum(axis=1) if raw is None else np.array(raw, dtype=float)

    def predict(self, X, pred_contrib=False, raw_score=False):
        return self.contrib if pred_contrib else self.raw


def test_a_family_is_summed_before_taking_the_absolute_value():
    # Worked by hand. Family a = x1 + x2, which cancel on both rows: a = 0 and 0, so its importance is 0
    # (taking absolute values first would give (2 + 4) / 2 = 3). Family b = x3: 0.5 and -0.5, importance 0.5.
    rows = pd.DataFrame({"x1": [1.0, -2.0], "x2": [-1.0, 2.0], "x3": [0.5, -0.5]})
    patterns = {"a": r"x[12]", "b": r"x3"}
    model = FixedModel([[1.0, -1.0, 0.5, 0.1], [-2.0, 2.0, -0.5, 0.1]])
    table = family_contributions(model, rows, ["x1", "x2", "x3"], patterns)
    assert table.to_dict("list") == {BASE: [0.1, 0.1], "a": [0.0, 0.0], "b": [0.5, -0.5]}
    importance = family_importance(table, ["x1", "x2", "x3"], patterns)
    assert importance.to_dict("list") == {"family": ["b", "a"], "n_features": [1, 2],
                                          "mean_abs_shap": [0.5, 0.0], "share": [1.0, 0.0]}


def test_values_that_do_not_add_up_to_the_raw_score_stop_the_run():
    rows = pd.DataFrame({"x1": [1.0], "x2": [2.0]})
    model = FixedModel([[0.3, -0.1, 0.1]], raw=[0.31])
    with pytest.raises(ValueError, match="do not add up"):
        family_contributions(model, rows, ["x1", "x2"], {"a": r"x\d"})


def test_block4_labels_are_never_read(tmp_path):
    cfg = make_cfg(tmp_path)
    run_explain(cfg)
    before = pd.read_parquet(outputs(cfg)[0])
    tune_path = cfg["paths"]["processed_dir"] / "tune.parquet"
    pd.read_parquet(tune_path).drop(columns="isFraud").to_parquet(tune_path, index=False)
    run_explain(cfg)
    pd.testing.assert_frame_equal(pd.read_parquet(outputs(cfg)[0]), before)


def test_training_labels_do_change_the_explanation(tmp_path):
    # The check above could pass on a run that ignores labels altogether; the model must learn from training labels.
    cfg = make_cfg(tmp_path)
    run_explain(cfg)
    before = pd.read_parquet(outputs(cfg)[0])
    train_path = cfg["paths"]["processed_dir"] / "train.parquet"
    train = pd.read_parquet(train_path)
    train.assign(isFraud=1 - train["isFraud"]).to_parquet(train_path, index=False)
    train_and_evaluate(cfg, "lgbm")  # stage 3 rerun on the new labels, so the score check still passes
    run_explain(cfg)
    assert not pd.read_parquet(outputs(cfg)[0])[list(PATTERNS)].equals(before[list(PATTERNS)])


@pytest.mark.parametrize("column", ["score", "TransactionID"])
def test_a_stage3_file_that_differs_by_one_step_stops_the_run_before_writing(tmp_path, column):
    cfg = make_cfg(tmp_path)
    path = cfg["paths"]["processed_dir"] / "scores_lgbm.parquet"
    scores = pd.read_parquet(path)
    if column == "score":
        scores.loc[5, column] = np.nextafter(scores.loc[5, column], 1)
    else:
        scores.loc[5, column] += 1
    scores.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="does not reproduce"):
        run_explain(cfg)
    assert not any(p.exists() for p in outputs(cfg))


def test_a_feature_without_family_stops_the_run_before_writing(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["explain"]["families"] = {k: v for k, v in PATTERNS.items() if k != "text"}
    with pytest.raises(ValueError, match="color_freq"):
        run_explain(cfg)
    assert not any(p.exists() for p in outputs(cfg))
