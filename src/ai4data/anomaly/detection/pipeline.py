"""Run detection methods over a normalised table and carry the result into explanation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .detectors import DEFAULT_METHODS, get_detector
from .normalize import normalize
from .schema import (
    ANOMALY_SCORE,
    GEOGRAPHY_ID,
    INDICATOR_ID,
    IS_IMPUTED,
    OUTLIER_COUNT,
    PERIOD,
    SERIES_KEY,
    ZSCORE,
    name_maps,
)


@dataclass
class DetectionResult:
    """Detections over a set of series, in the canonical format of the explanation pipeline.

    ``table`` has one row per indicator, geography and period with the canonical columns
    (``indicator_id`` … ``value``, ``is_imputed``), the standardised ``zscore``, one flag
    ``outlier_<method>`` per method, the number of flags ``outlier_count`` and
    ``anomaly_score`` (``|zscore|``). ``outlier_count`` and ``anomaly_score`` are the two
    columns that :func:`ai4data.anomaly.explanation.extract_anomaly_contexts` reads.
    """

    table: pd.DataFrame
    methods: Sequence[str]
    params: dict[str, dict[str, Any]] = field(default_factory=dict)
    normalization: dict[str, Any] = field(default_factory=dict)

    # ---- reading the result -------------------------------------------------

    @property
    def flag_columns(self) -> list[str]:
        return [f"outlier_{m}" for m in self.methods]

    def flagged(self, min_count: int = 1, *, include_imputed: bool = False) -> pd.DataFrame:
        """Rows flagged by at least ``min_count`` methods, most flagged and most extreme first."""
        t = self.table
        keep = t[OUTLIER_COUNT] >= min_count
        if not include_imputed:
            keep &= ~t[IS_IMPUTED]
        return t[keep].sort_values([OUTLIER_COUNT, ANOMALY_SCORE], ascending=False)

    def summary(self, min_count: int = 1) -> dict[str, Any]:
        """Counts of what was flagged: by method, by number of methods in agreement, and where."""
        t, f = self.table, self.flagged(min_count)
        by_count = t[OUTLIER_COUNT].value_counts().sort_index()
        return {
            "methods": list(self.methods),
            "series": int(t.groupby(SERIES_KEY).ngroups),
            "observations": len(t),
            "flagged_observations": len(f),
            "flagged_by_method": {m: int(t[f"outlier_{m}"].sum()) for m in self.methods},
            "observations_by_methods_in_agreement": {int(k): int(v) for k, v in by_count.items()},
            "series_with_flags": int(f.groupby(SERIES_KEY).ngroups),
            "geographies_with_flags": int(f[GEOGRAPHY_ID].nunique()),
            "indicators_with_flags": int(f[INDICATOR_ID].nunique()),
            "imputed_observations": int(t[IS_IMPUTED].sum()),
        }

    def to_canonical(self) -> pd.DataFrame:
        """The table in the canonical format of ``ai4data.anomaly.explanation`` (a copy).

        ``period`` is an integer year, as the explanation pipeline reads it. Only yearly data
        can be explained; quarterly and monthly detections raise ``ValueError``.
        """
        t = self.table.copy()
        if self.normalization.get("frequency", "yearly") != "yearly":
            raise ValueError("the explanation pipeline reads yearly periods; detections on quarterly or monthly data cannot be explained")
        t[PERIOD] = t[PERIOD].astype(int)
        t["freq"] = "A"
        return t

    def shortlist(self, min_outlier_count: int = 3, max_series: int | None = None) -> pd.DataFrame:
        """Series to explain: those with an observation flagged by ``min_outlier_count`` methods or more.

        Imputed observations are left out. Series are ranked by the sum of ``anomaly_score``
        over their flagged observations, most extreme first; the columns are
        ``indicator_id``, ``geography_id`` and ``anomaly_score``, as the explanation notebook builds them.
        """
        f = self.flagged(min_outlier_count)
        ranked = f.groupby(SERIES_KEY)[ANOMALY_SCORE].sum().sort_values(ascending=False).reset_index()
        return ranked.head(max_series) if max_series else ranked

    # ---- exports ------------------------------------------------------------

    def to_csv(self, path: str | Path, **kwargs: Any) -> Path:
        """Write the table; ``ai4data.anomaly.explanation.adapter_from_config`` reads it back."""
        path = Path(path)
        self.table.to_csv(path, index=False, **kwargs)
        return path

    def plot(self, geography_id: str, indicator_id: str, **kwargs: Any):
        """Plot one series with its flags; see :func:`ai4data.anomaly.detection.plotting.plot_series`."""
        from .plotting import plot_series

        return plot_series(self, geography_id, indicator_id, **kwargs)

    # ---- explanation --------------------------------------------------------

    def explanation_inputs(self, min_outlier_count: int = 3, max_series: int | None = None) -> dict[str, Any]:
        """Arguments of :func:`ai4data.anomaly.explanation.build_batch_file` for this result.

        Returns ``shortlist``, ``source_df``, ``geography_name_map``, ``indicator_name_map``,
        and ``min_outlier_count``, so that ``build_batch_file(path, **result.explanation_inputs())``
        works.
        """
        canonical = self.to_canonical()
        geo, ind = name_maps(canonical)
        return {
            "shortlist": self.shortlist(min_outlier_count, max_series),
            "source_df": canonical.set_index(SERIES_KEY).sort_index(),
            "geography_name_map": geo,
            "indicator_name_map": ind,
            "min_outlier_count": min_outlier_count,
        }

    def build_explanation_batch(
        self,
        output_path: str | Path,
        *,
        provider: str = "openai",
        model_id: str | None = None,
        min_outlier_count: int = 3,
        max_series: int | None = None,
        period_window: int = 3,
        **kwargs: Any,
    ):
        """Write the LLM batch file that explains the flagged series.

        Equivalent to ``build_batch_file(output_path, **self.explanation_inputs(...), provider=...)``.
        Returns what ``build_batch_file`` returns; run it with ``run_batch`` and read the answers with
        ``parse_batch_output``, then ``export_for_review(parsed, timeseries_df=result.to_canonical())``.
        """
        from ai4data.anomaly.explanation import build_batch_file

        args = self.explanation_inputs(min_outlier_count, max_series)
        return build_batch_file(output_path, **args, provider=provider, model_id=model_id, period_window=period_window, **kwargs)

    def parse_explanations(
        self,
        output_path: str | Path,
        provider: str = "openai",
        *,
        batch_path: str | Path | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Read the provider's batch output into a table of explanations for this result's series.

        ``batch_path`` is the file that :meth:`build_explanation_batch` wrote; the sidecar that maps
        request ids back to series is found next to it. Equivalent to ``parse_batch_output`` with this
        result's name maps.
        """
        from ai4data.anomaly.explanation import CUSTOM_ID_MAP_SUFFIX, parse_batch_output

        geo, ind = name_maps(self.table)
        if batch_path is not None and "custom_id_map_path" not in kwargs:
            bp = Path(batch_path)
            kwargs["custom_id_map_path"] = bp.with_name(bp.stem + CUSTOM_ID_MAP_SUFFIX)
        return parse_batch_output(output_path, provider, ind, geo, **kwargs)

    def export_for_review(self, explanations: pd.DataFrame, output_path: str | Path, **kwargs: Any):
        """Write the reviewer-app payload for parsed explanations of this result's series."""
        from ai4data.anomaly.explanation import export_for_review

        return export_for_review(explanations, timeseries_df=self.to_canonical(), output_path=output_path, **kwargs)


def detect(
    normalized: pd.DataFrame,
    methods: Iterable[str] = DEFAULT_METHODS,
    params: dict[str, dict[str, Any]] | None = None,
) -> DetectionResult:
    """Run detection methods on the output of :func:`~ai4data.anomaly.detection.normalize`.

    Parameters
    ----------
    normalized : pd.DataFrame
        Table with ``zscore`` and ``is_imputed``, one row per indicator, geography and period.
    methods : iterable of str
        Any of ``zscore``, ``tsoutlier``, ``hampel``, ``capa``, ``isotree`` or a registered method.
    params : dict, optional
        Options per method, for example ``{"isotree": {"threshold": 0.7}, "hampel": {"trim": True}}``.
    """
    methods = list(dict.fromkeys(methods))
    if not methods:
        raise ValueError("name at least one detection method")
    for col in (ZSCORE, IS_IMPUTED, PERIOD, INDICATOR_ID, GEOGRAPHY_ID):
        if col not in normalized.columns:
            raise ValueError(f"column {col!r} is missing; run normalize() first")
    params = params or {}
    unknown = set(params) - set(methods)
    if unknown:
        raise ValueError(f"params given for methods that are not run: {sorted(unknown)}")
    table = normalized.reset_index(drop=True)
    parts = [get_detector(m)(table, **params.get(m, {})) for m in methods]
    out = pd.concat([table, *parts], axis=1)
    flags = [f"outlier_{m}" for m in methods]
    out[OUTLIER_COUNT] = out[flags].sum(axis=1).astype(int)
    out[ANOMALY_SCORE] = out[ZSCORE].abs().fillna(0.0)
    out.attrs.update(normalized.attrs)
    return DetectionResult(out, methods, params, dict(normalized.attrs))


def detect_anomalies(
    df: pd.DataFrame,
    mapping=None,
    *,
    methods: Iterable[str] = DEFAULT_METHODS,
    params: dict[str, dict[str, Any]] | None = None,
    **normalize_options: Any,
) -> DetectionResult:
    """Prepare and detect in one call: :func:`normalize` then :func:`detect`.

    ``normalize_options`` go to :func:`normalize` (``frequency``, ``impute_method``, ``detrend`` …).

    Example
    -------
    >>> result = detect_anomalies(df, mapping="auto", methods=["zscore", "capa", "hampel"])
    >>> result.summary()
    >>> result.build_explanation_batch("batch.jsonl", provider="openai")
    """
    return detect(normalize(df, mapping, **normalize_options), methods, params)
