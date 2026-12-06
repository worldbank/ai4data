"""ai4data.anomaly.detection - find anomalies in indicator time series.

A rebuild, in Python, of the three-step workflow of the ``macroanomaly`` R package
(World Bank): **prepare** (impute, detrend, standardise), **detect** (several
methods, with the number that agree), **report** (flags, summaries, plots). Its
output is the input of :mod:`ai4data.anomaly.explanation`, so a detected series
goes to the explanation pipeline without conversion::

    from ai4data.anomaly.detection import detect_anomalies

    result = detect_anomalies(df, mapping="auto")       # df: one row per indicator, geography, year
    print(result.summary())
    result.plot("KEN", "SE.PRM.ENRR")

    path, n = result.build_explanation_batch("batch.jsonl", provider="openai")

Needs ``pip install ai4data[anomaly]``.
"""

from .capa import CapaResult
from .capa import capa as capa_segments
from .detectors import DEFAULT_METHODS, hampel_filter, list_detectors, register_detector
from .normalize import IMPUTE_METHODS, normalize
from .pipeline import DetectionResult, detect, detect_anomalies
from .schema import standardize_input

__all__ = [
    "DEFAULT_METHODS",
    "IMPUTE_METHODS",
    "CapaResult",
    "DetectionResult",
    "capa_segments",
    "detect",
    "detect_anomalies",
    "hampel_filter",
    "list_detectors",
    "normalize",
    "register_detector",
    "standardize_input",
]
