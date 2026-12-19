"""Decision-support dashboard (D23): what each alert policy would have caught and saved.

Run from the project root with: python -m streamlit run app/dashboard.py
after:                          python -m src.models.final_test

A fraud manager picks a model, a period, an alert policy, the daily budget k
and the two costs. The page fits nothing. It reads the final test's saved
scores (every frozen model on blocks 4-6, and the calibrated p from the saved
calibrator, D14) and runs the same policy and metric code as the results
scripts, so with Policy A at review cost 5 and friction 0 it gives exactly the
numbers in reports/test_results_*.csv. The labels are the outcomes found out
later: the page uses them only to score the alerts, as the reports do.

Policies B and C rank by p x amount, and p exists only for the calibrated
LightGBM (D14, D15), so the other models are offered Policy A only.

The day's alert list can be downloaded as a CSV file. An alert can be
explained by its SHAP value per feature family (D22), read from the file
python -m src.evaluation.explain saves; step 16.1 explained LightGBM on block
4 only, so alerts of blocks 5-6 or of other models get a note instead.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from src.data.load import KEY
from src.evaluation import compare
from src.evaluation.explain import BASE
from src.evaluation.metrics import daily_metrics, summarise_days
from src.evaluation.policy import (DAY, SCORE, expected_loss, flag_expected_loss, top_k_expected_loss,
                                   top_k_per_day)
from src.evaluation.results import NAMES, POLICY_A, POLICY_B, POLICY_C
from src.features.engineer import AMOUNT
from src.features.preprocess import LABEL
from src.models.calibrate import fit_end_day
from src.models.drift import BLOCK
from src.models.final_test import P
from src.models.train import MODELS
from src.utils.config import load_config, set_seed

LOSS = "expected_loss"  # column name in the alert list
# The daily chart's lines: the project's blue/orange pair, checked for colour blindness on light and dark
# backgrounds. Streamlit gives a colour list to the lines in alphabetical order of their names, so the list
# is always built in that order (see the chart below).
COLORS = {"All frauds": "#eb6834", "Caught": "#2a78d6"}
# Headers and number formats of the alert list; the table keeps its own column names.
ALERT_COLUMNS = {
    AMOUNT: st.column_config.NumberColumn("Amount", format="$%.2f"),
    SCORE: st.column_config.NumberColumn("Score", format="%.4f"),
    P: st.column_config.NumberColumn("p (calibrated)", format="%.4f"),
    LOSS: st.column_config.NumberColumn("Expected loss", format="$%.2f"),
    "fraud": st.column_config.TextColumn("Fraud"),
}
# An alert's family values: to the right of 0 they push the score towards fraud (orange), to the left away (blue).
TOWARDS, AWAY = "#eb6834", "#2a78d6"


@st.cache_data
def load_scores(path: Path) -> pd.DataFrame:
    """The final test's score file, read once and kept between reruns of the page."""
    return pd.read_parquet(path, columns=[KEY, DAY, LABEL, AMOUNT, BLOCK, *MODELS, P])


@st.cache_data
def load_shap(path: Path) -> pd.DataFrame:
    """Step 16.1's SHAP value per family of every row it explained, looked up by TransactionID."""
    return pd.read_parquet(path).set_index(KEY)


def plot_alert(values: pd.Series) -> Figure:
    """One alert's family values as bars, the largest effect on top, signed around 0 (log-odds)."""
    fig = Figure(figsize=(6.5, 3.8))
    ax = fig.subplots()
    ax.barh(values.index, values, height=0.6, color=[TOWARDS if v > 0 else AWAY for v in values])
    ax.invert_yaxis()  # largest effect at the top
    ax.axvline(0, color=compare.GREY, linewidth=0.8)
    ax.set_xlabel("SHAP value (log-odds): right of 0 towards fraud, left of 0 away from it")
    ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def policy_alerts(scored: pd.DataFrame, policy: str, k: int, review: float, friction: float) -> pd.Series:
    """The chosen policy's alerts (src/evaluation/policy.py): True for each alerted row."""
    if policy == POLICY_A:
        return top_k_per_day(scored, k)
    if policy == POLICY_B:
        return top_k_expected_loss(scored, scored[P], k)
    return flag_expected_loss(scored, scored[P], review, friction)


def alert_list(scored: pd.DataFrame, alerts: pd.Series, day: int, policy: str, with_p: bool) -> pd.DataFrame:
    """One day's alerts in queue order: by score for Policy A, by expected loss for B and C, ties by TransactionID."""
    rows = scored[alerts & (scored[DAY] == day)]
    table = rows[[KEY, AMOUNT, SCORE]]
    if with_p:
        table = table.assign(**{P: rows[P], LOSS: expected_loss(rows, rows[P])})
    table = table.assign(fraud=rows[LABEL].map({1: "yes", 0: "no"}))
    rank = SCORE if policy == POLICY_A else LOSS
    return table.sort_values([rank, KEY], ascending=[False, True], ignore_index=True)


cfg = load_config()
set_seed(cfg["seed"])
split, evaluation = cfg["split"], cfg["evaluation"]
calibrated = cfg["calibration"]["model"]  # the one model with p
tune, test = split["tune_blocks"], split["test_blocks"]
periods = {f"Block {tune[0]} (validation)": tune, f"Blocks {test[0]}-{test[-1]} (final test)": test}

st.set_page_config(page_title="Fraud alerts under a daily budget", layout="wide")
st.title("Fraud alerts under a daily review budget")
st.caption("Every number comes from the frozen models' saved scores, through the same code as the reports; "
           "nothing is refitted. Fraud labels are the outcomes found out later.")
scores = load_scores(cfg["paths"]["processed_dir"] / cfg["files"]["test_scores"])

with st.sidebar:
    model = st.selectbox("Model", MODELS, index=MODELS.index(calibrated), format_func=NAMES.get, key="model")
    period = st.radio("Period", list(periods), index=len(periods) - 1, key="period")
    policy = st.radio("Alert policy", [POLICY_A, POLICY_B, POLICY_C] if model == calibrated else [POLICY_A],
                      format_func=NAMES.get, key="policy")
    if model != calibrated:
        st.caption(f"Policies B and C need a calibrated probability, which only {NAMES[calibrated]} has.")
    k = 0  # Policy C has no daily cap
    if policy != POLICY_C:
        k = st.number_input("Daily budget k (alerts a day)", min_value=1, value=cfg["results"]["decision_k"], key="k")
    review = st.number_input("Review cost per alert ($)", min_value=0.0, value=float(evaluation["review_cost"]),
                             step=1.0, key="review")
    friction = st.number_input("Friction cost per false alert ($)", min_value=0.0,
                               value=float(evaluation["friction_cost"]), step=1.0, key="friction")

rows = scores[scores[BLOCK].isin(periods[period])]
scored = rows.assign(**{SCORE: rows[model]})
alerts = policy_alerts(scored, policy, k, review, friction)
daily = daily_metrics(scored, alerts, review, friction)
summary = summarise_days(daily)

if periods[period] == tune and policy != POLICY_A:
    st.info(f"p comes from a calibrator fitted on days {rows[DAY].min()}-{fit_end_day(cfg) - 1} of this block, "
            "so Policies B and C here are a development check, not a test result.")
tiles = st.columns(5)
tiles[0].metric("Precision (mean daily)", f"{summary['precision_at_k']:.3f}")
tiles[1].metric("Recall (mean daily)", f"{summary['recall_at_k']:.3f}")
tiles[2].metric(f"Frauds caught (of {summary['frauds']:,})", f"{summary['caught']:,}")
tiles[3].metric("Savings", f"${summary['savings']:,.0f}")
tiles[4].metric("Alerts per day", f"{summary['alerts'] / len(daily):.1f}")

st.subheader("Frauds each day: all of them, and those the alerts caught")
lines = pd.DataFrame({"Day": daily.index, "All frauds": daily["frauds"], "Caught": daily["caught"]})
names = sorted(COLORS)
st.line_chart(lines, x="Day", y=names, color=[COLORS[name] for name in names], y_label="Frauds")
with st.expander("Daily numbers"):
    st.dataframe(daily)

st.subheader("One day's alert list")
day = st.selectbox("Day", daily.index.tolist(), key="day")
day_alerts = alert_list(scored, alerts, day, policy, model == calibrated)
st.caption(f"{len(day_alerts)} alerts on day {day}, {(day_alerts['fraud'] == 'yes').sum()} of them fraud.")
st.dataframe(day_alerts, hide_index=True, column_config=ALERT_COLUMNS)
st.download_button("Download this day's alerts (CSV)", data=day_alerts.to_csv(index=False),
                   file_name=f"alerts_day{day}_{model}_{policy}.csv", mime="text/csv")

st.subheader("Why was this alert raised?")
explained_model, families = cfg["explain"]["model"], list(cfg["explain"]["families"])
shap = load_shap(cfg["paths"]["processed_dir"] / cfg["files"]["shap_families"])
if model != explained_model or not day_alerts[KEY].isin(shap.index).all():
    st.caption(f"Family explanations exist for {NAMES[explained_model]} on block {tune[0]} (validation) only "
               "(step 16.1).")
elif len(day_alerts):
    alert = st.selectbox("Alert (TransactionID, in queue order)", day_alerts[KEY].tolist(), key="alert")
    values = shap.loc[alert, families].sort_values(key=abs, ascending=False, kind="stable")
    base, raw = shap.loc[alert, BASE], shap.loc[alert, BASE] + values.sum()
    chart, table = st.columns([3, 2])  # the chart next to its values, so it is not stretched to the page width
    chart.pyplot(plot_alert(values))
    table.dataframe(pd.DataFrame({"family": values.index, "shap_value": values.to_numpy()}), hide_index=True,
                    column_config={"family": "Family", "shap_value": st.column_config.NumberColumn(
                        "SHAP value (log-odds)", format="%+.3f")})
    st.caption(f"Base value {base:+.3f} + family values {values.sum():+.3f} = {raw:+.3f} in log-odds, "
               f"a score of {1 / (1 + np.exp(-raw)):.4f}, as in the alert list.")
