"""CAPA ``type="robustmean"`` and the ``kalman`` and ``seadec`` imputation methods.

References come from ``tests/fixtures/anomaly_detection/make_extras_reference.R`` (anomaly::capa and
imputeTS::na_kalman / na_seadec on seeded synthetic series). Run with ``pytest --noconftest``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai4data.anomaly.detection import detect, normalize
from ai4data.anomaly.detection.capa import _robust_cost, capa
from ai4data.anomaly.detection.normalize import _impute

FIX = Path(__file__).parent / "fixtures" / "anomaly_detection"


def _floats(s: str) -> np.ndarray:
    return np.array([np.nan if t == "NA" else float(t) for t in s.split()])


def test_robust_cost_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(30):
        v = rng.normal(size=rng.integers(1, 12)) * rng.uniform(0.5, 4)
        k = rng.uniform(0.5, 12)
        grid = np.linspace(v.min() - 1, v.max() + 1, 20001)
        brute = np.minimum((v[None, :] - grid[:, None]) ** 2, k).sum(1).min()
        exact = _robust_cost(v, k)
        assert exact <= brute + 1e-9 and exact == pytest.approx(brute, abs=1e-3)


def test_capa_robustmean_matches_r():
    ref = pd.read_csv(FIX / "capa_robustmean.csv", keep_default_na=False)
    for row in ref.itertuples():
        kw = (
            {"beta": float(row.beta), "beta_tilde": float(row.beta_tilde)}
            if row.beta != ""
            else {}
        )
        res = capa(_floats(row.x), type="robustmean", min_seg_len=row.min_seg_len, **kw)
        collective = ",".join(f"{a + 1}-{b + 1}" for a, b in res.collective)
        # anomaly::point_anomalies() leaves out a point anomaly at the first observation; capa keeps it
        points = ",".join(str(i + 1) for i in res.point if i != 0)
        assert (collective, points) == (str(row.collective), str(row.points)), (
            row.id,
            row.min_seg_len,
        )


def test_capa_robustmean_ignores_outlier_inside_a_run():
    x = np.random.default_rng(1).normal(size=50) * 0.3
    x[20:26] += 3.0
    x[22] = 9.0
    res = capa(x, type="robustmean", min_seg_len=2)
    assert (20, 25) in res.collective
    assert capa(x, type="robustmean").beta == pytest.approx(3 * np.log(50))
    with pytest.raises(ValueError, match="type"):
        capa(x, type="huber")


def test_capa_detector_accepts_robustmean():
    rng = np.random.default_rng(2)
    rows = []
    for g in ("A", "B"):
        x = rng.normal(size=30)
        x[10:14] += 4
        z = (x - x.mean()) / x.std(ddof=1)
        rows.append(
            pd.DataFrame(
                {
                    "indicator_id": "I",
                    "geography_id": g,
                    "period": range(2000, 2030),
                    "value": x,
                    "is_imputed": False,
                    "zscore": z,
                }
            )
        )
    table = pd.concat(rows, ignore_index=True)
    out = detect(table, ["capa"], {"capa": {"type": "robustmean"}})
    assert out.table["outlier_capa"].sum() >= 6


def test_kalman_close_to_r():
    ref = pd.read_csv(FIX / "impute_kalman.csv")
    rel = {1: [], 4: [], 12: []}
    for row in ref.itertuples():
        x, r = _floats(row.x), _floats(row.imputed)
        got = _impute(x, "kalman", None, int(row.period) if row.period > 1 else None)
        obs = ~np.isnan(x)
        np.testing.assert_array_equal(got[obs], x[obs])
        assert np.isfinite(got).all()
        rel[int(row.period)].append(np.abs(got - r).max() / np.nanstd(x, ddof=1))
    # Not exact: another optimiser, and R's seasonal initial state covariance differs (see the docs).
    assert np.median(rel[1]) < 0.05 and max(rel[1]) < 0.3
    assert np.median(rel[4] + rel[12]) < 0.3 and max(rel[4] + rel[12]) < 0.8


def test_seadec_matches_r():
    ref = pd.read_csv(FIX / "impute_seadec.csv")
    rel = []
    for row in ref.itertuples():
        x, r = _floats(row.x), _floats(row.imputed)
        with pytest.warns(UserWarning) if len(x) < 2 * row.period else _no_warning():
            got = _impute(x, "seadec", None, int(row.period))
        rel.append(np.abs(got - r).max() / np.nanstd(x, ddof=1))
    rel = np.array(rel)
    # Most series agree to rounding; in the rest R's robustness weights differ from statsmodels' STL.
    assert (rel < 1e-8).mean() > 0.7
    assert rel.max() < 0.25


class _no_warning:
    def __enter__(self):
        import warnings

        self._cm = warnings.catch_warnings()
        self._cm.__enter__()
        warnings.simplefilter("error")

    def __exit__(self, *exc):
        return self._cm.__exit__(*exc)


def _quarterly_panel(n=24, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    v = 10 + 0.2 * t + 3 * np.sin(2 * np.pi * t / 4) + rng.normal(0, 0.3, n)
    v[[7, 8, 15]] = np.nan
    periods = pd.period_range("2015Q1", periods=n, freq="Q").astype(str)
    return pd.DataFrame(
        {"indicator_id": "I", "geography_id": "G", "period": periods, "value": v}
    )


def test_normalize_seadec_needs_season_for_quarterly_data():
    df = _quarterly_panel()
    with pytest.raises(ValueError, match="season=4"):
        normalize(df, frequency="quarterly", impute_method="seadec")
    out = normalize(df, frequency="quarterly", impute_method="na_seadec", season=4)
    assert (
        out["is_imputed"].sum() == 3
        and out["value"].notna().all()
        and out.attrs["impute_method"] == "seadec"
    )


def test_normalize_seadec_yearly_falls_back_to_interpolation():
    df = pd.DataFrame(
        {
            "indicator_id": "I",
            "geography_id": "G",
            "period": range(2000, 2015),
            "value": np.arange(15.0) ** 1.5,
        }
    )
    df.loc[[4, 5], "value"] = np.nan
    with pytest.warns(UserWarning, match="interpolation"):
        a = normalize(df, impute_method="seadec")
    b = normalize(df, impute_method="interpolation")
    np.testing.assert_allclose(a["value"], b["value"])


def test_normalize_kalman_runs_and_flags():
    df = _quarterly_panel()
    out = normalize(df, frequency="quarterly", impute_method="kalman", season=4)
    assert out["is_imputed"].sum() == 3 and out["value"].notna().all()
    yearly = pd.DataFrame(
        {
            "indicator_id": "I",
            "geography_id": "G",
            "period": range(2000, 2020),
            "value": np.arange(20.0) + np.sin(np.arange(20)),
        }
    )
    yearly.loc[[6, 7], "value"] = np.nan
    out = normalize(yearly, impute_method="na_kalman")
    assert out["is_imputed"].sum() == 2 and out["zscore"].notna().all()
