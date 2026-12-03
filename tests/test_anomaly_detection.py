"""Tests of ai4data.anomaly.detection and its hand-off to the explanation pipeline.

Run with ``pytest --noconftest`` when only the ``anomaly`` extra is installed.
"""

import json

import numpy as np
import pandas as pd
import pytest

from ai4data.anomaly import detection
from ai4data.anomaly.detection import detect, detect_anomalies, normalize
from ai4data.anomaly.detection.capa import capa


def _panel(n_geo=6, years=range(2000, 2022), seed=0, spike=("G00", "IND.A", 2010, 12.0)):
    rng = np.random.default_rng(seed)
    rows = []
    for ind in ("IND.A", "IND.B"):
        for g in range(n_geo):
            geo = f"G{g:02d}"
            y = 20 + 0.5 * np.arange(len(years)) + rng.normal(0, 0.4, len(years))
            if (geo, ind) == spike[:2]:
                y[list(years).index(spike[2])] += spike[3]
            for yr, v in zip(years, y):
                rows.append({"indicator_id": ind, "indicator_name": f"Indicator {ind}", "geography_id": geo,
                             "geography_name": f"Country {geo}", "period": yr, "value": v})
    return pd.DataFrame(rows)


@pytest.fixture
def panel():
    return _panel()


# ---- schema and normalize ---------------------------------------------------

def test_mapping_and_auto_mapping():
    df = _panel().rename(columns={"indicator_id": "Indicator.Code", "geography_id": "Country.Code", "period": "Year", "value": "Value",
                                  "indicator_name": "Indicator.Name", "geography_name": "Country.Name"})
    explicit = {"indicator_id": "Indicator.Code", "geography_id": "Country.Code", "period": "Year", "value": "Value"}
    a = normalize(df, explicit)
    b = normalize(df, "auto")
    assert len(a) == len(b) == len(df)
    with pytest.raises(ValueError, match="missing canonical columns"):
        normalize(df)
    with pytest.raises(ValueError, match="does not have"):
        normalize(df, {**explicit, "value": "nope"})


def test_normalize_gaps_imputation_and_zscore(panel):
    df = panel.drop(panel.index[[5, 6]])          # a gap of two years in the first series
    df.loc[df.index[40], "value"] = np.nan        # and a missing value
    out = normalize(df)
    assert out.attrs["total_gaps"] == 2 and out.attrs["total_missing"] == 3
    assert out["is_imputed"].sum() == 3
    assert not out["value"].isna().any()
    z = out.groupby(["indicator_id", "geography_id"])["zscore"]
    assert np.allclose(z.mean(), 0, atol=1e-9) and np.allclose(z.std(), 1)
    first = out[(out.indicator_id == "IND.A") & (out.geography_id == "G00")]
    assert list(first["period"]) == list(range(2000, 2022))


def test_normalize_drops_short_series_or_raises(panel):
    short = pd.concat([panel, pd.DataFrame({"indicator_id": "IND.A", "geography_id": "TINY", "period": [2000, 2001], "value": [1.0, 2.0]})])
    with pytest.warns(UserWarning, match="dropped"):
        out = normalize(short)
    assert "TINY" not in set(out.geography_id)
    assert out.attrs["dropped_series"][0]["geography_id"] == "TINY"
    with pytest.raises(ValueError, match="observed values"):
        normalize(short, on_insufficient="raise")


def test_normalize_rejects_duplicates_and_unknown_options(panel):
    with pytest.raises(ValueError, match="repeat"):
        normalize(pd.concat([panel, panel.head(1)]))
    with pytest.raises(ValueError, match="unknown impute_method"):
        normalize(panel, impute_method="na_nonsense")
    with pytest.raises(ValueError, match="frequency"):
        normalize(panel, frequency="daily")


@pytest.mark.parametrize("method", ["interpolation", "locf", "mean", "ma", "random", "na_interpolation"])
def test_impute_methods_fill_everything(panel, method):
    df = panel.copy()
    df.loc[df.index[[3, 4, 21]], "value"] = np.nan
    out = normalize(df, impute_method=method)
    assert not out["value"].isna().any() and out["is_imputed"].sum() == 3


def test_quarterly_with_season():
    rng = np.random.default_rng(1)
    q = pd.period_range("2010Q1", periods=32, freq="Q")
    y = 10 + 3 * np.sin(2 * np.pi * np.arange(32) / 4) + rng.normal(0, 0.2, 32)
    df = pd.DataFrame({"indicator_id": "I", "geography_id": "G", "period": q.astype(str), "value": y})
    out = normalize(df, frequency="quarterly", season=4)
    assert len(out) == 32 and out["zscore"].notna().all()
    with pytest.raises(ValueError, match="yearly periods"):
        detect(out).to_canonical()


def test_season_is_removed_from_the_remainder():
    """The z-score of a seasonal series holds neither the trend nor the seasonal pattern."""
    rng = np.random.default_rng(3)
    n = 48
    y = 10 + 0.2 * np.arange(n) + 4 * np.sin(2 * np.pi * np.arange(n) / 4) + rng.normal(0, 0.2, n)
    q = pd.period_range("2008Q1", periods=n, freq="Q")
    df = pd.DataFrame({"indicator_id": "I", "geography_id": "G", "period": q.astype(str), "value": y})
    z = normalize(df, frequency="quarterly", season=4, keep_decomposition=True)
    by_quarter = pd.Series(z["remainder"].to_numpy()).groupby(np.arange(n) % 4).mean()
    assert by_quarter.abs().max() < 0.3   # a seasonal swing of 4 would show here
    assert z["remainder"].std() < 1.0


def test_command_line_takes_the_season(tmp_path):
    import subprocess
    import sys

    q = pd.period_range("2008Q1", periods=40, freq="Q")
    rng = np.random.default_rng(5)
    y = 10 + 3 * np.sin(2 * np.pi * np.arange(40) / 4) + rng.normal(0, 0.3, 40)
    y[[6, 7]] = np.nan
    src = tmp_path / "q.csv"
    pd.DataFrame({"indicator_id": "I", "geography_id": "G", "period": q.astype(str), "value": y}).to_csv(src, index=False)
    out = tmp_path / "out.csv"
    subprocess.run(
        [sys.executable, "-m", "ai4data.anomaly.detection", str(src), "--output", str(out), "--methods", "zscore",
         "--frequency", "quarterly", "--impute_method", "seadec", "--season", "4"],
        capture_output=True, text=True, check=True,
    )
    assert len(pd.read_csv(out)) == 40


# ---- detectors --------------------------------------------------------------

def test_default_methods_find_the_planted_spike(panel):
    res = detect_anomalies(panel)
    assert set(res.methods) == set(detection.DEFAULT_METHODS)
    top = res.flagged(3).iloc[0]
    assert (top.geography_id, top.indicator_id, top.period) == ("G00", "IND.A", 2010)
    assert top.outlier_count >= 3 and top.anomaly_score > 3
    assert res.table["outlier_count"].between(0, len(res.methods)).all()


def test_capa_segments_and_points():
    x = np.random.default_rng(5).normal(0, 1, 60)
    x[10:14] += 6.0
    x[40] = -9.0
    res = capa(x)
    assert (10, 13) in res.collective and 40 in res.point
    flagged, collective = res.flags(60)
    assert flagged[10:14].all() and flagged[40] and not collective[40]
    with pytest.raises(ValueError, match="robustmean"):
        capa(x, type="nonsense")
    with pytest.raises(ValueError, match="min_seg_len"):
        capa(x, min_seg_len=1)


def test_capa_robust_scale_flags_less_on_a_shifted_series():
    rng = np.random.default_rng(2)
    z = np.concatenate([rng.normal(0, 0.3, 25), rng.normal(3, 0.3, 10)])
    z = (z - z.mean()) / z.std()
    df = pd.DataFrame({"indicator_id": "I", "geography_id": "G", "period": range(2000, 2035), "zscore": z, "is_imputed": False})
    plain = detection.detectors.capa(df)["outlier_capa"].sum()
    robust = detection.detectors.capa(df, robust_scale=True)["outlier_capa"].sum()
    assert robust <= plain


def test_detector_options_and_registry(panel):
    norm = normalize(panel)
    strict = detect(norm, ["zscore"], {"zscore": {"threshold": 3}}).table["outlier_zscore"].sum()
    loose = detect(norm, ["zscore"], {"zscore": {"threshold": 1.5}}).table["outlier_zscore"].sum()
    assert loose > strict
    with pytest.raises(ValueError, match="nonexistent"):
        detect(norm, ["nonexistent"])
    with pytest.raises(ValueError, match="not run"):
        detect(norm, ["zscore"], {"capa": {}})

    @detection.register_detector("always_first")
    def always_first(table, **_):
        return pd.DataFrame({"outlier_always_first": (table["period"] == 2000).astype(int)}, index=table.index)

    res = detect(norm, ["zscore", "always_first"])
    assert res.table["outlier_always_first"].sum() == panel.groupby(["indicator_id", "geography_id"]).ngroups


def test_isotree_scores_and_threshold(panel):
    norm = normalize(panel)
    res = detect(norm, ["isotree"], {"isotree": {"threshold": 0.6, "random_state": 3}})
    t = res.table
    assert t["isotree_score"].between(0, 1).all()
    assert t.loc[t["outlier_isotree"] == 1, "isotree_score"].min() > 0.6
    assert (detect(norm, ["isotree"], {"isotree": {"random_state": 3, "threshold": 0.6}}).table["isotree_score"] == t["isotree_score"]).all()


def test_tsoutlier_scopes(panel):
    norm = normalize(panel)
    per_series = detect(norm, ["tsoutlier"]).table["outlier_tsoutlier"].sum()
    pooled = detect(norm, ["tsoutlier"], {"tsoutlier": {"scope": "pooled"}}).table["outlier_tsoutlier"].sum()
    assert per_series >= pooled
    with pytest.raises(ValueError):
        detect(norm, ["tsoutlier"], {"tsoutlier": {"scope": "weird"}})


# ---- result and the explanation hand-off ------------------------------------

def test_summary_shortlist_and_plot(panel):
    res = detect_anomalies(panel)
    s = res.summary()
    assert s["series"] == 12 and set(s["flagged_by_method"]) == set(res.methods)
    short = res.shortlist(min_outlier_count=3)
    assert list(short.columns) == ["indicator_id", "geography_id", "anomaly_score"]
    assert short.iloc[0][["indicator_id", "geography_id"]].tolist() == ["IND.A", "G00"]
    assert short["anomaly_score"].is_monotonic_decreasing
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    fig = res.plot("G00", "IND.A")
    assert len(fig.axes) == 2
    with pytest.raises(ValueError, match="no data"):
        res.plot("NOPE", "IND.A")


def test_output_is_canonical_for_the_explanation_adapter(tmp_path, panel):
    from ai4data.anomaly.explanation import CANONICAL_COLUMNS, adapter_from_config

    res = detect_anomalies(panel)
    canon = res.to_canonical()
    assert all(c in canon.columns for c in CANONICAL_COLUMNS)
    assert canon["period"].dtype.kind == "i"
    # the CSV round-trips through the explanation adapter
    path = res.to_csv(tmp_path / "detections.csv")
    mapping = {c: c for c in ("indicator_id", "indicator_name", "geography_id", "geography_name", "period", "value",
                              "is_imputed", "anomaly_score", "outlier_count")}
    back = adapter_from_config(mapping).load_csv(path)
    assert len(back) == len(res.table) and back["is_imputed"].dtype == bool


def test_contexts_and_batch_file_from_detection(tmp_path, panel):
    from ai4data.anomaly.explanation import extract_anomaly_contexts

    res = detect_anomalies(panel)
    inputs = res.explanation_inputs(min_outlier_count=3)
    key = ("IND.A", "G00")
    series = inputs["source_df"].loc[[key]].reset_index()
    ctx = extract_anomaly_contexts(series, inputs["geography_name_map"], inputs["indicator_name_map"], min_outlier_count=3)
    assert ctx and ctx[0]["Country"] == "Country G00"
    assert any(row["YEAR"] == 2010 for row in ctx[0]["Series"])

    path, n = res.build_explanation_batch(tmp_path / "batch.jsonl", provider="openai", min_outlier_count=3)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert n == len(rows) >= 1
    assert "Country G00" in json.dumps(rows[0])
    assert (tmp_path / "batch_custom_id_map.json").exists()


def test_review_export_round_trip(tmp_path, panel):
    res = detect_anomalies(panel)
    explanations = pd.DataFrame([{
        "indicator_code": "IND.A", "indicator": "Indicator IND.A", "country_code": "G00", "country": "Country G00",
        "window": [2009, 2011], "window_str": "2009-2011", "is_anomaly": True, "classification": "data_error", "confidence": 0.8,
        "explanation": "test", "evidence_strength": "no_evidence", "evidence_source": [], "source": "llm_inferred",
    }])
    out = tmp_path / "review.json"
    res.export_for_review(explanations, out)
    payload = json.loads(out.read_text())
    item = payload["items"][0]
    assert payload["count"] == 1 and item["indicator_code"] == "IND.A"
    assert {p["period"] for p in item["timeseries"]} >= {2009, 2010, 2011}


def test_command_line(tmp_path, panel):
    import subprocess
    import sys

    src = tmp_path / "in.csv"
    panel.to_csv(src, index=False)
    out = tmp_path / "out.csv"
    batch = tmp_path / "batch.jsonl"
    proc = subprocess.run(
        [sys.executable, "-m", "ai4data.anomaly.detection", str(src), "--output", str(out), "--methods", "zscore,capa,hampel",
         "--batch", str(batch), "--min_outlier_count", "2"],
        capture_output=True, text=True, check=True,
    )
    assert "flagged_by_method" in proc.stdout
    t = pd.read_csv(out)
    assert {"outlier_zscore", "outlier_capa", "outlier_hampel", "outlier_count", "anomaly_score"} <= set(t.columns)
    assert batch.exists() and batch.read_text().strip()


def test_end_to_end_with_a_fake_model(tmp_path, panel):
    """detect -> batch file -> (model answers) -> parsed explanations -> review payload."""
    res = detect_anomalies(panel)
    path, n = res.build_explanation_batch(tmp_path / "batch.jsonl", provider="openai", min_outlier_count=3)
    answer = {"anomalies": [{
        "window": [2009, 2011], "is_anomaly": True, "classification": "data_error", "confidence": 0.7,
        "explanation": "Isolated jump.", "evidence_strength": "no_evidence", "evidence_source": [], "source": "llm_inferred",
    }]}
    lines = [
        json.dumps({"custom_id": json.loads(row)["custom_id"], "response": {"body": {"choices": [{"message": {"content": json.dumps(answer)}}]}}})
        for row in path.read_text().splitlines()
    ]
    out = tmp_path / "batch_output.jsonl"
    out.write_text("\n".join(lines) + "\n")
    parsed = res.parse_explanations(out, "openai", batch_path=path)
    assert len(parsed) == n and set(parsed["classification"]) == {"data_error"}
    assert parsed.iloc[0]["country"].startswith("Country G")
    review = tmp_path / "review.json"
    res.export_for_review(parsed, review)
    items = json.loads(review.read_text())["items"]
    assert len(items) == n and all(item["timeseries"] for item in items)
