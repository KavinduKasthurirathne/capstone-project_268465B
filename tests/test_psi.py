"""Tests for src/evaluation/psi.py on small synthetic samples. Run with: pytest -q

No table here has an isFraud column, which shows PSI never needs labels.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.psi import bin_edges, bin_shares, psi, psi_table, stability_screen
from src.utils.config import load_config

CFG = load_config()["psi"]
BINS, FLOOR, LARGE = CFG["bins"], CFG["floor"], CFG["large_shift"]


def normal(n: int, mean: float, seed: int) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(mean, 1.0, size=n).astype("float32"))


def test_the_same_sample_gives_zero():
    x = normal(5_000, 0.0, seed=0)
    assert psi(x, x, BINS, FLOOR) == 0.0


def test_a_shift_is_large_and_a_fresh_sample_is_not():
    reference = normal(20_000, 0.0, seed=0)
    assert psi(reference, normal(20_000, 0.0, seed=1), BINS, FLOOR) < 0.01  # same distribution, new draw
    assert psi(reference, normal(20_000, 1.0, seed=1), BINS, FLOOR) > LARGE  # mean moved by one SD


def test_worked_example_by_hand():
    # Reference 0..99: cuts at 9, 19, ..., 89, so 10 bins of exactly 10 values each.
    reference = pd.Series(np.arange(100, dtype="float32"))
    assert bin_edges(reference, BINS).tolist() == [9, 19, 29, 39, 49, 59, 69, 79, 89]
    # Current: 50 values in 0..9 (first bin) and 50 at 1000 (above every cut: last bin).
    current = pd.Series(np.r_[np.tile(np.arange(10), 5), np.full(50, 1000)].astype("float32"))
    # Two bins hold 0.5 against 0.1; eight are empty (floored to 0.0001) against 0.1;
    # the missing bin is empty in both, so it adds 0.
    expected = 2 * (0.5 - 0.1) * np.log(0.5 / 0.1) + 8 * (FLOOR - 0.1) * np.log(FLOOR / 0.1)
    assert expected == pytest.approx(6.808, abs=1e-3)
    assert psi(reference, current, BINS, FLOOR) == pytest.approx(expected)


def test_bins_come_from_the_reference_only():
    reference = pd.Series(np.arange(100, dtype="float32"))
    edges = bin_edges(reference, BINS)
    near = pd.Series(np.r_[np.arange(50), np.full(50, 1000)].astype("float32"))
    far = pd.Series(np.r_[np.arange(50), np.full(50, 1e6)].astype("float32"))
    # However far out the later values go, they fill the same last bin: no new bins appear.
    assert len(bin_shares(far, edges, FLOOR)) == len(edges) + 2  # value bins + the missing bin
    assert np.array_equal(bin_shares(near, edges, FLOOR), bin_shares(far, edges, FLOOR))
    assert psi(reference, near, BINS, FLOOR) == psi(reference, far, BINS, FLOOR)


def test_missing_values_have_their_own_bin():
    reference = normal(10_000, 0.0, seed=0)
    current = reference.copy()
    current.iloc[:3_000] = np.nan  # same values, but 30% now missing
    edges = bin_edges(reference, BINS)
    assert bin_shares(current, edges, FLOOR)[-1] == pytest.approx(0.3)
    assert bin_shares(reference, edges, FLOOR)[-1] == FLOOR  # no missing values in the reference
    assert psi(reference, current, BINS, FLOOR) > LARGE  # only the missing share changed


def test_tied_deciles_merge_into_fewer_bins():
    # 90% zeros: every decile is 0, so one cut and two value bins (zero, above zero).
    reference = pd.Series(np.r_[np.zeros(90), np.ones(10)])
    current = pd.Series(np.r_[np.zeros(50), np.ones(50)])
    assert bin_edges(reference, BINS).tolist() == [0.0]
    expected = (0.5 - 0.9) * np.log(0.5 / 0.9) + (0.5 - 0.1) * np.log(0.5 / 0.1)  # missing bin adds 0
    assert expected == pytest.approx(0.879, abs=1e-3)
    assert psi(reference, current, BINS, FLOOR) == pytest.approx(expected)


def test_table_gives_each_column_and_refuses_the_label():
    reference = pd.DataFrame({"stable": normal(5_000, 0.0, seed=0), "moved": normal(5_000, 0.0, seed=1)})
    current = pd.DataFrame({"stable": normal(5_000, 0.0, seed=2), "moved": normal(5_000, 1.0, seed=3)})
    table = psi_table(reference, current, ["stable", "moved"], BINS, FLOOR)
    assert table.index.tolist() == ["stable", "moved"]
    assert table["moved"] == psi(reference["moved"], current["moved"], BINS, FLOOR)
    assert table["stable"] < LARGE < table["moved"]
    with pytest.raises(ValueError, match="label-free"):
        psi_table(reference.assign(isFraud=0), current.assign(isFraud=1), ["moved", "isFraud"], BINS, FLOOR)


def test_stability_screen_drops_only_columns_that_moved_more_than_the_threshold():
    early = pd.DataFrame({"steady": normal(5_000, 0.0, seed=0), "moved": normal(5_000, 0.0, seed=1)})
    late = pd.DataFrame({"steady": normal(5_000, 0.0, seed=2), "moved": normal(5_000, 1.0, seed=3)})
    screen = stability_screen(early, late, ["steady", "moved"], BINS, FLOOR, LARGE)
    assert screen.index.tolist() == ["steady", "moved"]
    assert screen["psi"].equals(psi_table(early, late, ["steady", "moved"], BINS, FLOOR).rename("psi"))
    assert screen["dropped"].tolist() == [False, True]
    # Strictly above: a threshold exactly at a column's PSI keeps it.
    at_moved = stability_screen(early, late, ["moved"], BINS, FLOOR, screen.loc["moved", "psi"])
    assert not at_moved.loc["moved", "dropped"]
    with pytest.raises(ValueError, match="label-free"):
        stability_screen(early.assign(isFraud=0), late.assign(isFraud=1), ["isFraud"], BINS, FLOOR, LARGE)
