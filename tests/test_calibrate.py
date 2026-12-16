"""Tests for src/models/calibrate.py on small synthetic score tables. Run with: pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.evaluation.policy import top_k_per_day
from src.models.calibrate import (calibrate, daily_frauds, fit_end_day, fit_platt, reliability_table,
                                  run_calibration)
from src.utils.config import load_config

END_DAY = 113  # block 5 starts on day 120, minus the 7-day gap


def scored(n_per_day: int = 400, slope: float = 0.6, intercept: float = -2.0, seed: int = 0) -> pd.DataFrame:
    """A stage 3 score table for block 4 (days 90-119), with scores that are too high.

    The true chance of fraud is expit(slope x logit(score) + intercept), so a
    perfect calibrator would find this slope and intercept.
    """
    rng = np.random.default_rng(seed)
    day = np.repeat(np.arange(90, 120), n_per_day)
    log_odds = rng.normal(0, 2, size=len(day))
    fraud = rng.random(len(day)) < expit(slope * log_odds + intercept)
    return pd.DataFrame({
        "TransactionID": np.arange(len(day)),
        "day": day,
        "isFraud": fraud.astype("int64"),
        "TransactionAmt": rng.uniform(5, 500, size=len(day)).astype("float32"),
        "score": expit(log_odds),
    })


def test_fit_end_day_keeps_a_7_day_gap_before_block_5():
    # The real config: block 4 is days 90-119, so the calibrator stops at day 112.
    assert fit_end_day(load_config()) == END_DAY


def test_recovers_a_planted_calibration():
    calibrator = fit_platt(scored(n_per_day=2000), END_DAY)
    assert calibrator["slope"] == pytest.approx(0.6, abs=0.05)
    assert calibrator["intercept"] == pytest.approx(-2.0, abs=0.05)


def test_only_fit_rows_are_used():
    df = scored()
    calibrator = fit_platt(df, END_DAY)
    assert calibrator["fit_days"] == [90, END_DAY - 1]
    assert calibrator["fit_rows"] == (df["day"] < END_DAY).sum()
    # Changing the labels and scores of days 113-119 changes nothing.
    late = df["day"] >= END_DAY
    changed = df.assign(isFraud=df["isFraud"].where(~late, 1 - df["isFraud"]),
                        score=df["score"].where(~late, 1 - df["score"]))
    assert fit_platt(changed, END_DAY) == calibrator
    # Changing one fit-day label does change it, so the check above can fail.
    early = df.assign(isFraud=df["isFraud"].where(df.index != 0, 1 - df["isFraud"]))
    assert fit_platt(early, END_DAY) != calibrator


def test_mean_p_equals_fraud_rate_on_fit_rows():
    df = scored()
    fit = df[df["day"] < END_DAY]
    p = calibrate(fit["score"], fit_platt(df, END_DAY))
    # A logistic regression with an intercept and no penalty matches the mean of its labels
    # on the rows it was fitted on, up to the solver's tolerance (scikit-learn's default 1e-4).
    assert p.mean() == pytest.approx(fit["isFraud"].mean(), abs=1e-4)
    # The raw scores are far too high, so the check above is not trivially true.
    assert fit["score"].mean() > 2 * fit["isFraud"].mean()


def test_strictly_increasing_so_policy_a_alerts_are_identical():
    df = scored()
    p = calibrate(df["score"], fit_platt(df, END_DAY))
    order = np.argsort(df["score"].to_numpy())
    assert (np.diff(p[order]) > 0).all()
    for k in [1, 30, 100, 399, 400, 500]:
        assert top_k_per_day(df.assign(score=p), k).equals(top_k_per_day(df, k))


def test_negative_slope_raises():
    # Frauds get the LOWER scores, so the fitted slope is negative.
    df = scored()
    with pytest.raises(ValueError, match="not positive"):
        fit_platt(df.assign(score=1 - df["score"]), END_DAY)


@pytest.mark.parametrize("bad", [0.0, 1.0])
def test_scores_of_0_or_1_raise(bad):
    df = scored()
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        fit_platt(df.assign(score=df["score"].where(df.index != 5, bad)), END_DAY)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        calibrate([0.5, bad], {"slope": 1.0, "intercept": 0.0})


def test_reliability_and_daily_tables_worked_by_hand():
    labels, p = [0, 1, 0, 1], [0.05, 0.15, 0.12, 0.95]
    table = reliability_table(labels, p, bins=10)
    assert len(table) == 10 and table["rows"].tolist() == [1, 2, 0, 0, 0, 0, 0, 0, 0, 1]
    second = table.iloc[1]  # (0.1, 0.2]: p 0.15 and 0.12, one fraud
    assert second["mean_p"] == pytest.approx(0.135)
    assert second["fraud_rate"] == 0.5
    assert second["expected"] == pytest.approx(0.27) and second["actual"] == 1
    assert table["expected"].sum() == pytest.approx(sum(p)) and table["actual"].sum() == 2

    days = pd.DataFrame({"day": [113, 113, 114, 114], "isFraud": labels})
    daily = daily_frauds(days, p)
    assert daily["expected"].tolist() == pytest.approx([0.20, 1.07])
    assert daily["actual"].tolist() == [1, 1]


def test_run_saves_the_calibrator_it_fits(tmp_path):
    df = scored()
    df.to_parquet(tmp_path / "scores_lgbm.parquet", index=False)
    real = load_config()
    cfg = {"paths": {"processed_dir": tmp_path},
           "files": {"scores": "scores_{model}.parquet", "calibrator": "calibrator.json"},
           "split": real["split"], "calibration": real["calibration"]}
    returned = run_calibration(cfg)
    saved = json.loads((tmp_path / "calibrator.json").read_text(encoding="utf-8"))
    assert saved == returned == {"model": "lgbm", **fit_platt(df, END_DAY)}
