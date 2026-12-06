"""Input schema of the detection suite.

The suite works on the *canonical* long format of ``ai4data.anomaly.explanation``
(``indicator_id``, ``geography_id``, ``period``, ``value`` and, optionally, the
two name columns), so that the output of detection is the input of explanation
without an adapter in between.

Data in any other layout is mapped with a ``{canonical name: source column}``
dictionary, the same convention that ``adapter_from_config`` uses.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

INDICATOR_ID = "indicator_id"
INDICATOR_NAME = "indicator_name"
GEOGRAPHY_ID = "geography_id"
GEOGRAPHY_NAME = "geography_name"
PERIOD = "period"
VALUE = "value"
IS_IMPUTED = "is_imputed"
ZSCORE = "zscore"
ANOMALY_SCORE = "anomaly_score"
OUTLIER_COUNT = "outlier_count"

#: Columns every input needs.
REQUIRED_INPUT = (INDICATOR_ID, GEOGRAPHY_ID, PERIOD, VALUE)
#: Columns used when present; created from the ids when absent.
NAME_COLUMNS = {INDICATOR_NAME: INDICATOR_ID, GEOGRAPHY_NAME: GEOGRAPHY_ID}
#: Key of one series.
SERIES_KEY = [INDICATOR_ID, GEOGRAPHY_ID]


def standardize_input(
    df: pd.DataFrame,
    mapping: Mapping[str, str] | str | None = None,
) -> pd.DataFrame:
    """Return ``df`` with canonical column names.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format data: one row per indicator, geography and period.
    mapping : dict, ``"auto"`` or None
        ``{canonical name: source column}``. ``"auto"`` guesses the mapping from
        the headers with :func:`ai4data.anomaly.explanation.suggest_column_mapping`.
        ``None`` expects canonical names already.
    """
    if isinstance(mapping, str):
        if mapping != "auto":
            raise ValueError("mapping must be a dict, 'auto' or None")
        from ai4data.anomaly.explanation.mapping_suggest import suggest_column_mapping

        mapping = suggest_column_mapping(list(df.columns))
    out = df
    if mapping:
        missing = [src for src in mapping.values() if src not in df.columns]
        if missing:
            raise ValueError(f"mapping names columns that the data does not have: {missing}")
        out = df.rename(columns={src: canon for canon, src in mapping.items()})
    missing = [c for c in REQUIRED_INPUT if c not in out.columns]
    if missing:
        raise ValueError(
            f"missing canonical columns {missing}; pass mapping={{canonical: source}} "
            f"or mapping='auto' (columns present: {list(df.columns)})"
        )
    out = out.copy()
    for name_col, id_col in NAME_COLUMNS.items():
        if name_col not in out.columns:
            out[name_col] = out[id_col]
    out[VALUE] = pd.to_numeric(out[VALUE], errors="coerce")
    return out


def name_maps(df: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    """``(geography_id -> name, indicator_id -> name)`` as the explanation pipeline expects."""
    geo = df.drop_duplicates(GEOGRAPHY_ID).set_index(GEOGRAPHY_ID)[GEOGRAPHY_NAME].to_dict()
    ind = df.drop_duplicates(INDICATOR_ID).set_index(INDICATOR_ID)[INDICATOR_NAME].to_dict()
    return geo, ind
