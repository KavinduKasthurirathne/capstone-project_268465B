"""SHAP importance by feature family (D22): which kinds of information drive the frozen LightGBM.

Run with: python -m src.evaluation.explain
after:    python -m src.models.train --model lgbm

SHAP splits one row's raw score (log-odds) into a base value, the same for
every row, plus one value per feature: how far that feature moved this row's
score up or down. LightGBM computes these exactly for its own trees
(TreeSHAP, predict(..., pred_contrib=True)), so no extra library is needed.

With 427 features, 339 of them V columns, a per-feature chart is hard to read.
So every feature is put in one family (card, email, V, identity, ...) by a
name pattern in config, and a family's value on a row is the sum of its
features' values. Family importance is the mean of the absolute family value
over block 4. The sum comes before the absolute value, so features of one
family that push a row in opposite directions cancel out, as they do in the
score itself.

Milestone 2 saved no model file, so the frozen LightGBM (days 0-82) is
refitted by stage 3's own fit_model, and it must reproduce stage 3's block-4
scores exactly before anything is explained. Only stage 2's tables are read,
so blocks 5-6 are never touched, and block-4 labels are not read at all.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.data.load import KEY
from src.data.make_dataset import save_parquet
from src.evaluation import compare
from src.evaluation.policy import DAY, SCORE
from src.features.preprocess import LABEL
from src.models.train import fit_model, score_rows
from src.utils.config import load_config, set_seed

logger = logging.getLogger(__name__)

BASE = "base_value"  # column name: the model's average raw score, the same on every row
ROWS = [KEY, DAY]  # identify the rows; enough to compare with stage 3's score file without reading labels


def feature_families(features: list[str], patterns: dict[str, str]) -> dict[str, str]:
    """The family of each feature: the one family whose pattern matches the whole name.

    re.fullmatch anchors a pattern at both ends, so it must match the whole
    name, not just its start: 'D\\d+' takes D1 but would not take a column
    named D1_freq. A feature that matches no family, or several, stops the
    run: otherwise it would be lost from the chart or counted twice.
    """
    families = {}
    for feature in features:
        matches = [family for family, pattern in patterns.items() if re.fullmatch(pattern, feature)]
        if len(matches) != 1:
            raise ValueError(f"Feature {feature!r} matches {len(matches)} families {matches}; it must match exactly one")
        families[feature] = matches[0]
    return families


def family_contributions(model, rows: pd.DataFrame, features: list[str], patterns: dict[str, str]) -> pd.DataFrame:
    """Each row's SHAP value per family, in log-odds, plus the base value.

    pred_contrib gives one column per feature and the base value last. A
    family's value is the sum of its features' columns, so the base value and
    the family values add up to the row's raw score. The run stops if they do
    not, because then the explanation would not be of this model's scores.
    """
    family_of = np.array(list(feature_families(features, patterns).values()))
    contrib = model.predict(rows[features], pred_contrib=True)
    values = contrib[:, :-1]
    table = pd.DataFrame({family: values[:, family_of == family].sum(axis=1) for family in patterns},
                         index=rows.index)
    table.insert(0, BASE, contrib[:, -1])
    raw = model.predict(rows[features], raw_score=True)
    if not np.allclose(table.sum(axis=1), raw):
        raise ValueError("The family values and the base value do not add up to the raw score")
    logger.info("family values + base value = raw score on all %d rows (largest difference %.1e)",
                len(table), np.abs(table.sum(axis=1) - raw).max())
    return table


def family_importance(contributions: pd.DataFrame, features: list[str], patterns: dict[str, str]) -> pd.DataFrame:
    """Mean absolute family value over the rows (D22), largest first.

    Also gives each family's number of features, because a family's value is a
    sum over its features, and its share of all families' importances added together.
    """
    counts = pd.Series(feature_families(features, patterns)).value_counts()
    table = pd.DataFrame({
        "family": list(patterns),
        "n_features": [counts.get(family, 0) for family in patterns],
        "mean_abs_shap": [contributions[family].abs().mean() for family in patterns],
    })
    table["share"] = table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    return table.sort_values("mean_abs_shap", ascending=False, kind="stable", ignore_index=True)


def check_stage3(rows: pd.DataFrame, scores: np.ndarray, path: Path) -> None:
    """Stop unless the refitted model's scores equal stage 3's score file, row for row.

    Same transactions in the same order and the same score on every one: then
    the refit is the model whose results were reported, and the SHAP values
    explain those results.
    """
    stage3 = pd.read_parquet(path, columns=ROWS + [SCORE])
    if not (rows[ROWS].reset_index(drop=True).equals(stage3[ROWS]) and np.array_equal(scores, stage3[SCORE])):
        raise ValueError(f"The refitted model does not reproduce {path.name}; rerun python -m src.models.train")
    logger.info("the refitted model reproduces %s exactly (%d rows)", path.name, len(stage3))


def plot_importance(importance: pd.DataFrame, title: str, path: Path) -> None:
    """Horizontal bars, the most important family on top.

    Each label gives the family's number of features, so the reader can see
    when a family ranks high partly because it holds many features.
    """
    fig = Figure(figsize=(6.5, 4.5))
    ax = fig.subplots()
    labels = [f"{family} ({n})" for family, n in zip(importance["family"], importance["n_features"])]
    ax.barh(labels, importance["mean_abs_shap"], height=0.6, color=compare.COLORS[compare.IMPROVED])
    ax.invert_yaxis()  # largest first, at the top
    ax.set(xlabel="Mean |family SHAP value| (log-odds)", ylabel="Feature family (number of features)", title=title)
    ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def run_explain(cfg: dict) -> tuple[Path, Path, Path]:
    """Refit the frozen model, check it against stage 3, explain block 4 and save the results.

    Nothing is written before the stage 3 check and the add-up check pass.
    Returns the paths of the per-row family values, the importance table and
    the figure.
    """
    processed, files, explain = cfg["paths"]["processed_dir"], cfg["files"], cfg["explain"]
    name, patterns = explain["model"], explain["families"]
    state = json.loads((processed / files["preprocess_state"]).read_text(encoding="utf-8"))
    train = pd.read_parquet(processed / files["train_features"], columns=[DAY, LABEL] + state["features"])
    start = time.perf_counter()
    model, columns = fit_model(name, train, state, cfg)
    logger.info("refitted %s on %d training rows, days %d-%d, in %.0f s", name, len(train),
                train[DAY].min(), train[DAY].max(), time.perf_counter() - start)
    del train

    tune = pd.read_parquet(processed / files["tune_features"], columns=ROWS + columns)
    check_stage3(tune, score_rows(name, model, tune, columns), processed / files["scores"].format(model=name))
    start = time.perf_counter()
    contributions = pd.concat([tune[ROWS], family_contributions(model, tune, columns, patterns)], axis=1)
    logger.info("SHAP values of %d rows x %d features in %.0f s", len(tune), len(columns), time.perf_counter() - start)
    del tune
    importance = family_importance(contributions, columns, patterns)

    reports, figures = cfg["paths"]["reports_dir"], cfg["paths"]["figures_dir"]
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    contributions_path = processed / files["shap_families"]
    save_parquet(contributions, contributions_path)
    importance_path = reports / files["shap_importance"]
    importance.to_csv(importance_path, index=False)
    figure_path = figures / explain["figure"]
    tune_blocks = ", ".join(str(b) for b in cfg["split"]["tune_blocks"])
    plot_importance(importance, f"SHAP importance by feature family, LightGBM, block {tune_blocks} (validation)",
                    figure_path)
    logger.info("saved %s and %s", importance_path, figure_path)
    return contributions_path, importance_path, figure_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    set_seed(cfg["seed"])
    start = time.perf_counter()
    _, importance_path, _ = run_explain(cfg)
    logger.info("family importance:\n%s", pd.read_csv(importance_path).to_string(index=False))
    logger.info("done in %.0f s", time.perf_counter() - start)


if __name__ == "__main__":
    main()
