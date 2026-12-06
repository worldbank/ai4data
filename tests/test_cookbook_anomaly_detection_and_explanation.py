"""Tests for the scripts shipped with the anomaly-detection-and-explanation cookbook.

Run with ``pytest --noconftest`` when only the ``anomaly`` extra is installed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("statsmodels")
pytest.importorskip("sklearn")

REPO = Path(__file__).resolve().parents[1]
FILES = (
    REPO / "website" / "static" / "cookbook-files" / "anomaly-detection-and-explanation"
)
PANEL = FILES / "indicator_panel.csv"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, FILES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def scripts():
    return {
        n: load_script(n)
        for n in [
            "prepare_series",
            "detect_and_shortlist",
            "stand_in_answers",
            "review_export",
            "compare_runs",
            "score_against_planted",
            "review_summary",
            "extend_panel",
        ]
    }


@pytest.fixture(scope="module")
def run1(scripts, tmp_path_factory):
    out = tmp_path_factory.mktemp("run1")
    assert scripts["detect_and_shortlist"].main([str(PANEL), "--outdir", str(out)]) == 0
    return out


def test_example_panel_is_fictional_and_complete():
    panel = pd.read_csv(PANEL)
    assert panel["indicator_id"].nunique() == 4
    assert panel["geography_id"].nunique() == 8
    assert panel["period"].min() == 2000 and panel["period"].max() == 2024
    assert len(panel) < 4 * 8 * 25  # some years are missing on purpose


def test_prepare_reports_gaps_and_scale(scripts, capsys):
    status = scripts["prepare_series"].main(
        [str(PANEL), "--series", "EG.ELC.ACCS", "FFF", "--years", "2005", "2009"]
    )
    out = capsys.readouterr().out
    assert status == 0
    assert "gaps filled: 20; imputed observations: 20" in out
    assert "series dropped for too few observations: 0" in out
    assert "71.42" in out


def test_prepare_drops_a_short_series(scripts, tmp_path, capsys):
    table = pd.read_csv(PANEL)
    keep = table[
        (table["indicator_id"] != "SH.MORT.U5") | (table["geography_id"] != "AAA")
    ]
    short = table[
        (table["indicator_id"] == "SH.MORT.U5") & (table["geography_id"] == "AAA")
    ].head(2)
    path = tmp_path / "short.csv"
    pd.concat([keep, short]).to_csv(path, index=False)
    assert scripts["prepare_series"].main([str(path)]) == 2
    assert "series dropped for too few observations: 1" in capsys.readouterr().out


def test_detect_writes_files(run1):
    names = {p.name for p in run1.iterdir()}
    assert {
        "detections.csv",
        "flagged.csv",
        "shortlist.csv",
        "batch.jsonl",
        "batch_custom_id_map.json",
        "run_record.json",
    } <= names
    record = json.loads((run1 / "run_record.json").read_text())
    assert record["summary"]["flagged_observations"] == 40
    assert record["summary"]["observations"] == 800
    assert record["shortlisted_series"] == 7
    assert record["batch_requests"] == 8
    assert len((run1 / "batch.jsonl").read_text().splitlines()) == 8


def test_detect_finds_the_planted_jump(run1):
    flagged = pd.read_csv(run1 / "flagged.csv")
    top = flagged.iloc[0]
    assert (top["indicator_id"], top["geography_id"], top["period"]) == (
        "EG.ELC.ACCS",
        "FFF",
        2007,
    )
    assert top["outlier_count"] == 5


def test_default_parameters_flag_far_more(scripts, tmp_path):
    assert (
        scripts["detect_and_shortlist"].main(
            [str(PANEL), "--outdir", str(tmp_path), "--params", "{}"]
        )
        == 0
    )
    record = json.loads((tmp_path / "run_record.json").read_text())
    assert record["summary"]["flagged_observations"] > 300


def test_detect_rejects_missing_columns(scripts, tmp_path, capsys):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n")
    assert (
        scripts["detect_and_shortlist"].main(
            [str(path), "--outdir", str(tmp_path / "o")]
        )
        == 1
    )
    assert "Missing columns" in capsys.readouterr().err


def test_empty_shortlist_writes_no_batch(scripts, tmp_path, capsys):
    status = scripts["detect_and_shortlist"].main(
        [str(PANEL), "--outdir", str(tmp_path), "--min-count", "6"]
    )
    assert status == 0
    assert not (tmp_path / "batch.jsonl").exists()
    assert "shortlist is empty" in capsys.readouterr().err


def test_empty_shortlist_removes_a_stale_batch(scripts, tmp_path):
    scripts["detect_and_shortlist"].main([str(PANEL), "--outdir", str(tmp_path)])
    assert (tmp_path / "batch.jsonl").exists() and (
        tmp_path / "batch_custom_id_map.json"
    ).exists()
    scripts["detect_and_shortlist"].main(
        [str(PANEL), "--outdir", str(tmp_path), "--min-count", "6"]
    )
    assert not (tmp_path / "batch.jsonl").exists()
    assert not (tmp_path / "batch_custom_id_map.json").exists()


def test_stand_in_answers_and_review_export(scripts, run1, tmp_path, capsys):
    answers = tmp_path / "batch_output.jsonl"
    assert (
        scripts["stand_in_answers"].main(
            [
                str(run1 / "batch.jsonl"),
                str(run1 / "detections.csv"),
                "--output",
                str(answers),
            ]
        )
        == 0
    )
    review = tmp_path / "review.json"
    status = scripts["review_export"].main(
        [
            str(run1 / "detections.csv"),
            str(run1 / "batch.jsonl"),
            str(answers),
            "--review",
            str(review),
        ]
    )
    assert status == 0
    items = json.loads(review.read_text())["items"]
    assert len(items) == 8
    assert all(item["timeseries"] for item in items)
    assert {i["explanation"]["classification"] for i in items} == {"insufficient_data"}
    out = capsys.readouterr().out
    assert "8 of 8 requests answered, 8 explanations read" in out
    assert "by classification: insufficient_data 8" in out


def test_review_export_fails_without_answers(scripts, run1, tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    status = scripts["review_export"].main(
        [
            str(run1 / "detections.csv"),
            str(run1 / "batch.jsonl"),
            str(empty),
            "--review",
            str(tmp_path / "r.json"),
        ]
    )
    assert status == 1


def test_repeat_run_on_extended_panel(scripts, run1, tmp_path, capsys):
    extended = tmp_path / "panel_2025.csv"
    assert scripts["extend_panel"].main([str(PANEL), str(extended)]) == 0
    assert extended.read_bytes() == (FILES / "indicator_panel_2025.csv").read_bytes()
    run2 = tmp_path / "run2"
    assert (
        scripts["detect_and_shortlist"].main([str(extended), "--outdir", str(run2)])
        == 0
    )
    capsys.readouterr()
    status = scripts["compare_runs"].main(
        [str(run1 / "flagged.csv"), str(run2 / "flagged.csv")]
    )
    out = capsys.readouterr().out
    assert status == 0
    assert "persisting: 7" in out
    assert "SH.MORT.U5 BBB 2025" in out and "SI.POV.HEAD FFF 2025" in out


def test_compare_runs_rejects_other_files(scripts, tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a\n1\n")
    assert scripts["compare_runs"].main([str(path), str(path)]) == 1


def test_score_against_planted(scripts, run1, capsys):
    status = scripts["score_against_planted"].main(
        [
            str(run1 / "flagged.csv"),
            str(FILES / "planted_anomalies.csv"),
            str(PANEL),
        ]
    )
    out = capsys.readouterr().out
    assert status == 0
    assert "found 6, missed 6, not in the data 1, weak 3" in out
    assert "SI.POV.HEAD EEE jump 2008-2008: not in the data" in out


def test_score_rejects_other_files(scripts, tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a\n1\n")
    assert scripts["score_against_planted"].main([str(path), str(path), str(path)]) == 1


def test_review_summary_reports_open_items(scripts, run1, tmp_path, capsys):
    answers = tmp_path / "batch_output.jsonl"
    scripts["stand_in_answers"].main(
        [
            str(run1 / "batch.jsonl"),
            str(run1 / "detections.csv"),
            "--output",
            str(answers),
        ]
    )
    review = tmp_path / "review.json"
    scripts["review_export"].main(
        [
            str(run1 / "detections.csv"),
            str(run1 / "batch.jsonl"),
            str(answers),
            "--review",
            str(review),
        ]
    )
    capsys.readouterr()
    status = scripts["review_summary"].main(
        [str(review), str(FILES / "feedback_example.csv")]
    )
    out = capsys.readouterr().out
    assert status == 2
    assert "items with a verdict: 5" in out
    assert "EG.ELC.ACCS FFF 2007-2007 (suggested: data_error)" in out
    assert "SI.POV.HEAD GGG 2019-2019" in out


def test_review_summary_rejects_other_files(scripts, tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a\n1\n")
    assert scripts["review_summary"].main([str(path), str(path)]) == 1
