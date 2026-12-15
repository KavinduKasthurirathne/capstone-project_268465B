"""Isolation Forest anomaly score for RQ2 (D17).

An Isolation Forest asks how easy a row is to separate from the others. Each
tree splits a small sample of rows again and again, each time on a random
feature at a random value between that feature's lowest and highest value,
until every row is alone. An unusual row is cut off after few splits, so a
short average path over the trees means "anomalous".

It uses no labels, so it can only help LightGBM (RQ2) if fraud tends to look
unusual. Like every fitted step (P1), it is fitted on the training rows only:
the median imputer and the forest are one pipeline, so later rows are filled
with the training medians and scored by the training forest. Gaps are filled
because the forest cannot take missing values. Nothing is scaled, because a
split value is always drawn inside one feature's own range.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline


def fit_iforest(train: pd.DataFrame, features: list[str], params: dict, seed: int) -> Pipeline:
    """Fit the median imputer and the forest on the training rows, without labels.

    Only the features columns are passed on, so the label, ID, day and raw
    amount cannot be inputs, and the label is never read. Each tree is grown on
    max_samples rows drawn without replacement: a small sample is enough to
    cut off unusual rows and keeps each tree shallow. contamination is left at
    its default because it only sets the cut-off used by predict(), which is
    never called here.

    Returns the fitted pipeline; anomaly_score gives each row's score.
    """
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        IsolationForest(n_estimators=params["n_estimators"], max_samples=params["max_samples"],
                        n_jobs=params["n_jobs"], random_state=seed),
    )
    return model.fit(train[features])


def anomaly_score(model: Pipeline, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Anomaly score of each row: higher = more unusual.

    scikit-learn's score_samples is higher for MORE normal rows, so it is
    negated. The score then ranks rows the same way as a fraud probability,
    so Policy A (top k per day by score) can use it as it is.
    """
    return -model.score_samples(df[features])
