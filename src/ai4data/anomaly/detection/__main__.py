"""Command line: detect anomalies in a long-format file and, optionally, prepare their explanation.

    python -m ai4data.anomaly.detection data.csv --output detections.csv
    python -m ai4data.anomaly.detection data.xlsx --mapping '{"indicator_id": "INDICATOR", ...}' \\
        --methods zscore,capa,hampel --batch batch.jsonl --provider openai
"""

from __future__ import annotations

import json
from pathlib import Path

from .detectors import DEFAULT_METHODS
from .pipeline import detect_anomalies


def _jsonish(value):
    """Fire turns a JSON object into a dict already; a string is parsed."""
    return json.loads(value) if isinstance(value, str) else value


def run(
    input: str,
    output: str = "detections.csv",
    mapping="auto",
    methods=None,
    frequency: str = "yearly",
    impute_method: str = "interpolation",
    season: int | None = None,
    params=None,
    batch: str | None = None,
    provider: str = "openai",
    model_id: str | None = None,
    min_outlier_count: int = 3,
    max_series: int | None = None,
) -> None:
    """Detect anomalies in ``input`` (CSV or Excel, one row per indicator, geography and period).

    Parameters
    ----------
    input, output : str
        Data file and the CSV to write (canonical columns, flags, ``outlier_count``, ``anomaly_score``).
    mapping : str
        ``auto`` to guess the columns from the headers, or a JSON object ``{canonical: source}``.
    methods : str, optional
        Comma-separated methods; default: all of ``zscore,tsoutlier,hampel,capa,isotree``.
    frequency, impute_method : str
        Passed to ``normalize``.
    season : int, optional
        Seasonal period of quarterly (4) or monthly (12) data. Removes the seasonal component, and is
        required by ``--impute_method seadec`` on such data.
    params : str, optional
        JSON of options per method, for example ``'{"isotree": {"threshold": 0.7}}'``.
    batch : str, optional
        Also write the LLM batch file explaining the flagged series (yearly data only).
    provider, model_id, min_outlier_count, max_series :
        Options of the explanation batch.
    """
    import pandas as pd

    path = Path(input)
    df = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    result = detect_anomalies(
        df,
        mapping if mapping == "auto" else _jsonish(mapping),
        methods=(methods.split(",") if isinstance(methods, str) else list(methods)) if methods else DEFAULT_METHODS,
        params=_jsonish(params) if params else None,
        frequency=frequency,
        impute_method=impute_method,
        season=season,
    )
    result.to_csv(output)
    print(json.dumps(result.summary(), indent=2))
    print(f"wrote {output}")
    if batch:
        out, n = result.build_explanation_batch(batch, provider=provider, model_id=model_id, min_outlier_count=min_outlier_count, max_series=max_series)
        print(f"wrote {n} explanation requests to {out}")


def main() -> None:
    import fire

    fire.Fire(run)


if __name__ == "__main__":
    main()
