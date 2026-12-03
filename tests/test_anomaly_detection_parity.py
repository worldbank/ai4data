"""Agreement of ai4data.anomaly.detection with the R packages it rebuilds.

The reference files in tests/fixtures/anomaly_detection come from ``make_reference.R``
(stats::supsmu, anomaly::capa, macroanomaly::normalize and detect) on seeded synthetic data.
Run with ``pytest --noconftest`` when only the ``anomaly`` extra is installed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai4data.anomaly.detection import detect, normalize
from ai4data.anomaly.detection.capa import capa
from ai4data.anomaly.detection.detectors import hampel_filter
from ai4data.anomaly.detection.smoothing import supsmu

FIX = Path(__file__).parent / "fixtures" / "anomaly_detection"


def _floats(s: str) -> np.ndarray:
    return np.array(s.split(), dtype=float)


def test_supsmu_matches_r():
    ref = pd.read_csv(FIX / "supsmu_random.csv")
    for row in ref.itertuples():
        x = _floats(row.x)
        got = supsmu(np.arange(1, len(x) + 1, dtype=float), x)
        np.testing.assert_allclose(got, _floats(row.smooth), rtol=0, atol=1e-12)


def test_capa_matches_r():
    ref = pd.read_csv(FIX / "capa_random.csv", keep_default_na=False)
    for row in ref.itertuples():
        res = capa(_floats(row.x), type=row.type, min_seg_len=row.min_seg_len)
        collective = ",".join(f"{a + 1}-{b + 1}" for a, b in res.collective)
        # anomaly::point_anomalies() leaves out a point anomaly at the first observation; capa keeps it
        points = ",".join(str(i + 1) for i in res.point if i != 0)
        assert (collective, points) == (str(row.collective), str(row.points)), (row.id, row.type, row.min_seg_len)


@pytest.fixture(scope="module")
def panel_result():
    panel = pd.read_csv(FIX / "panel.csv")
    norm = normalize(panel)
    return norm, detect(norm, ["zscore", "tsoutlier", "hampel", "capa"], {"tsoutlier": {"scope": "pooled"}})


def _joined(panel_result):
    ref = pd.read_csv(FIX / "reference.csv")
    t = panel_result[1].table
    return t.merge(ref, on=["indicator_id", "geography_id", "period"], suffixes=("", "_r"))


def test_normalize_matches_r(panel_result):
    j = _joined(panel_result)
    assert len(j) == len(panel_result[0]) == len(pd.read_csv(FIX / "reference.csv"))
    assert (j["is_imputed"] == j["is_imputed_r"]).all()
    np.testing.assert_allclose(j["value"], j["value_r"], rtol=1e-12)
    assert (j["zscore"].isna() == j["zscore_r"].isna()).all()
    np.testing.assert_allclose(j["zscore"].fillna(0), j["zscore_r"].fillna(0), atol=1e-6)


@pytest.mark.parametrize("method", ["zscore", "tsoutlier", "hampel"])
def test_flags_match_r(panel_result, method):
    j = _joined(panel_result)
    assert (j[f"outlier_{method}"].to_numpy() == j[f"{method}_flag"].fillna(0).astype(int).to_numpy()).all()


def test_capa_flags_match_r_up_to_constant_tails(panel_result):
    # a constant run has zero variance in R and rounding noise here; at most a handful of rows may differ
    j = _joined(panel_result)
    assert j["capa_flag"].sum() > 0
    differ = (j["outlier_capa"].to_numpy() != j["capa_flag"].astype(int).to_numpy()).sum()
    assert differ <= 0.005 * len(j)


def test_hampel_filter_edges_and_window():
    x = np.zeros(15)
    x[7] = 10.0
    flagged, cleaned = hampel_filter(x, k=3, t0=3)
    assert flagged.nonzero()[0].tolist() == [7]
    assert cleaned[7] == 0.0
    x[1] = 10.0  # inside the first k observations: never tested
    assert not hampel_filter(x, k=3, t0=3)[0][1]
