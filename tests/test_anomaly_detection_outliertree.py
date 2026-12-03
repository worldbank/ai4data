"""The ``outliertree`` detector: its behaviour and its agreement with the R package.

The R reference files come from ``tests/fixtures/anomaly_detection/make_outliertree_reference.R``
(``macroanomaly::detect(.method="outliertree")``). Exact parity is not expected: the port is written from the
published method, and the R implementation applies further internal checks. What is tested is that the
strong outliers agree and that every outlier of R is also found here.
Run with ``pytest --noconftest`` when only the ``anomaly`` extra is installed.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai4data.anomaly.detection import DEFAULT_METHODS, detect, list_detectors, normalize
from ai4data.anomaly.detection.outliertree import outlier_tree

FIX = Path(__file__).parent / "fixtures" / "anomaly_detection"
SETTINGS = {
    "default": {},
    "z6": {"z_outlier": 6, "z_norm": 3},
    "z4": {"z_outlier": 4, "z_norm": 3.5},
    "z3": {"z_outlier": 3, "z_norm": 2.67},
}
KEY = ["indicator_id", "geography_id", "period"]


def _compare(panel_file, ref_file, setting):
    norm = normalize(pd.read_csv(FIX / panel_file))
    got = detect(norm, ["outliertree"], {"outliertree": SETTINGS[setting]}).table
    m = got.merge(pd.read_csv(FIX / ref_file), on=KEY)
    assert len(m) == len(got)
    return (
        m,
        m["outlier_outliertree"].to_numpy().astype(bool),
        m[f"flag_{setting}"].to_numpy() == 1,
    )


def test_registered_not_default():
    assert "outliertree" in list_detectors()
    assert "outliertree" not in DEFAULT_METHODS


@pytest.mark.parametrize("setting", ["default", "z6"])
def test_shock_matches_r_exactly(setting):
    m, py, r = _compare("outliertree_shock_panel.csv", "outliertree_shock.csv", setting)
    assert r.sum() == 2 and (py == r).all()
    assert set(m.loc[py, "geography_id"]) == {"G07", "G41"}


@pytest.mark.parametrize("setting", ["z4", "z3"])
def test_relaxed_thresholds_find_everything_r_finds(setting):
    _, py, r = _compare("outliertree_shock_panel.csv", "outliertree_shock.csv", setting)
    assert (
        r.sum() == 2 and (py & r).sum() == r.sum()
    )  # recall 1; extra flags are borderline groups
    assert (py & r).sum() / (py | r).sum() > 0.25  # documented Jaccard overlap


@pytest.mark.parametrize("setting", ["default", "z6"])
def test_panel_no_outliers_like_r(setting):
    _, py, r = _compare("panel.csv", "outliertree_panel.csv", setting)
    assert r.sum() == 0 and py.sum() == 0


def test_reason_names_the_conditions():
    norm = normalize(pd.read_csv(FIX / "outliertree_shock_panel.csv"))
    t = detect(norm, ["outliertree"]).table
    hit = t[t["outlier_outliertree"] == 1]
    assert len(hit) == 2
    for reason in hit["outliertree_reason"]:
        assert (
            reason.startswith("zscore=")
            and "period in [2010, 2010]" in reason
            and "usual range 4." in reason
        )
    assert set(hit["outliertree_target"]) == {"zscore"}
    assert (t.loc[t["outlier_outliertree"] == 0, "outliertree_reason"] == "").all()
    assert t["outliertree_score"].notna().sum() == 2


def test_numeric_outlier_given_a_category():
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"g": rng.choice(list("abc"), n), "x": rng.uniform(-1, 1, n)})
    df.loc[df.g == "a", "x"] += 10
    df.loc[5, ["g", "x"]] = ["a", 0.0]  # ordinary overall, extreme for group 'a'
    res = outlier_tree(df, targets=["x"])
    assert res.flag[5] and res.target[5] == "x"
    assert "g == 'a'" in res.reason[5] and "usual range" in res.reason[5]


def test_categorical_outlier():
    rng = np.random.default_rng(1)
    n = 600
    df = pd.DataFrame(
        {
            "x": np.where(
                np.arange(n) % 2, rng.uniform(0, 4, n), rng.uniform(6, 10, n)
            ),
            "c": "u",
        }
    )
    df.loc[df.x > 5, "c"] = "v"
    df.loc[3, ["x", "c"]] = [9.0, "u"]  # 'u' among the 'v' rows
    res = outlier_tree(df, targets=["c"], pct_outliers=0.02)
    assert res.flag[3] and res.target[3] == "c" and "c='u'" in res.reason[3]
    assert (
        res.flag.sum() <= 3
    )  # a few 'u' rows at the edge of the grid cell can join it


def test_missing_and_constant_columns_are_safe():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {"x": rng.normal(size=200), "k": 1.0, "s": rng.choice(["p", "q"], 200)}
    )
    df.loc[::7, "x"] = np.nan
    df.loc[::5, "s"] = None
    res = outlier_tree(df)
    assert (
        res.flag.shape == (200,)
        and not res.flag[np.isnan(df["x"].to_numpy()) & (df["s"].isna())].any()
    )


def test_speed_80k_rows():
    rng = np.random.default_rng(3)
    n = 80_000
    df = pd.DataFrame(
        {
            "zscore": rng.normal(size=n),
            "period": rng.integers(1990, 2020, n).astype(float),
            "indicator_id": rng.choice([f"I{i}" for i in range(100)], n),
            "geography_id": rng.choice([f"C{i}" for i in range(200)], n),
        }
    )
    df.loc[df.period == 2005, "zscore"] += 3.0
    t0 = time.time()
    outlier_tree(df, z_outlier=4, z_norm=3.5)
    assert time.time() - t0 < 20


def test_bad_backend():
    norm = normalize(pd.read_csv(FIX / "outliertree_shock_panel.csv"))
    with pytest.raises(ValueError, match="backend"):
        detect(norm, ["outliertree"], {"outliertree": {"backend": "nope"}})


def test_package_backend_finds_the_shock():
    pytest.importorskip("outliertree")
    norm = normalize(pd.read_csv(FIX / "outliertree_shock_panel.csv"))
    t = detect(norm, ["outliertree"], {"outliertree": {"backend": "outliertree"}}).table
    hit = t[t["outlier_outliertree"] == 1]
    assert "G41" in set(
        hit["geography_id"]
    )  # the package finds the stronger of the two planted outliers
    assert (hit["outliertree_reason"].str.startswith("zscore=")).all()
