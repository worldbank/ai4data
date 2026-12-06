"""Detection methods.

Each detector reads the ``zscore`` of a normalised table (see
:func:`ai4data.anomaly.detection.normalize`) and returns the columns it adds:
a 0/1 flag ``outlier_<name>`` and, where the method has one, a score. Methods
that look at one series at a time (``tsoutlier``, ``hampel``, ``capa``) never
mix observations of different series.

===============  ======================================================================  =========================
name             what it flags                                                           rebuilt from
===============  ======================================================================  =========================
``zscore``       ``|zscore|`` above a threshold                                          macroanomaly
``tsoutlier``    ``zscore`` outside the Tukey fences                                     forecast::tsoutliers
``hampel``       ``zscore`` far from its running median                                  pracma::hampel
``capa``         collective and point anomalies, by penalised likelihood                 anomaly::capa
``isotree``      observations that an isolation forest isolates quickly                  isotree::isolation.forest
``outliertree``  values extreme given period, indicator, geography, with the conditions  outliertree::outlier.tree
===============  ======================================================================  =========================

``register_detector`` adds a method. ``outliertree`` is registered but not in :data:`DEFAULT_METHODS`
(``macroanomaly`` runs ``zscore`` unless told otherwise).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd

from .capa import capa as _capa
from .outliertree import outlier_tree as _outlier_tree
from .schema import GEOGRAPHY_ID, INDICATOR_ID, IS_IMPUTED, PERIOD, SERIES_KEY, ZSCORE

Detector = Callable[..., pd.DataFrame]
_REGISTRY: dict[str, Detector] = {}

#: Methods run when none are named.
DEFAULT_METHODS: tuple[str, ...] = ("zscore", "tsoutlier", "hampel", "capa", "isotree")


def register_detector(name: str) -> Callable[[Detector], Detector]:
    """Register ``fn(table, **params) -> DataFrame`` as detection method ``name``.

    The function receives the normalised table and returns a frame with the same
    index holding the column ``outlier_<name>`` (0/1) and any extra columns.
    """

    def wrap(fn: Detector) -> Detector:
        _REGISTRY[name] = fn
        return fn

    return wrap


def list_detectors() -> list[str]:
    """Names of the registered detection methods."""
    return sorted(_REGISTRY)


def get_detector(name: str) -> Detector:
    if name not in _REGISTRY:
        raise ValueError(
            f"unknown detection method {name!r}; available: {list_detectors()}"
        )
    return _REGISTRY[name]


def _series(table: pd.DataFrame) -> Iterator[np.ndarray]:
    """Row positions of each series, in period order."""
    order = table[PERIOD].map(lambda p: p.ordinal if hasattr(p, "ordinal") else p)
    for idx in (
        table.assign(_o=order.to_numpy())
        .groupby(SERIES_KEY, sort=False)
        .indices.values()
    ):
        yield idx[np.argsort(order.to_numpy()[idx], kind="stable")]


def _flag(name: str, flags: np.ndarray, index) -> pd.DataFrame:
    return pd.DataFrame({f"outlier_{name}": flags.astype(np.int8)}, index=index)


@register_detector("zscore")
def zscore(table: pd.DataFrame, *, threshold: float = 3.0) -> pd.DataFrame:
    """Flag ``|zscore| > threshold`` (3 strict, 2.5 moderate, 2 sensitive)."""
    z = table[ZSCORE].to_numpy(float)
    return _flag("zscore", np.nan_to_num(np.abs(z), nan=0.0) > threshold, table.index)


@register_detector("tsoutlier")
def tsoutlier(
    table: pd.DataFrame, *, threshold: float = 3.0, scope: str = "series"
) -> pd.DataFrame:
    """Flag ``zscore`` outside ``[Q1 - k*IQR, Q3 + k*IQR]``, with ``k = threshold``.

    ``scope="series"`` (default) takes the quartiles of each series.
    ``scope="pooled"`` takes them over every series at once, which is what the
    R package does; with series standardised to unit variance that fence is far
    out and flags little.
    """
    z = table[ZSCORE].to_numpy(float)
    flags = np.zeros(len(z), dtype=bool)
    if scope == "pooled":
        groups = [np.arange(len(z))]
    elif scope == "series":
        groups = list(_series(table))
    else:
        raise ValueError("scope must be 'series' or 'pooled'")
    for idx in groups:
        v = z[idx]
        ok = ~np.isnan(v)
        if ok.sum() < 4:
            continue
        q1, q3 = np.percentile(v[ok], [25, 75])
        iqr = q3 - q1
        flags[idx] = ok & ((v < q1 - threshold * iqr) | (v > q3 + threshold * iqr))
    return _flag("tsoutlier", flags, table.index)


def hampel_filter(x: np.ndarray, k: int, t0: float) -> tuple[np.ndarray, np.ndarray]:
    """Hampel filter as in ``pracma::hampel``: the observations ``k`` or more from both ends
    are tested against the median and scaled MAD of the ``2k + 1`` around them.

    Returns ``(flagged, cleaned)``; ``cleaned`` replaces each flagged value by its window median.
    """
    n = len(x)
    flagged = np.zeros(n, dtype=bool)
    cleaned = x.astype(float).copy()
    if n <= 2 * k:
        return flagged, cleaned
    win = np.lib.stride_tricks.sliding_window_view(
        x, 2 * k + 1
    )  # row i is the window of x[i + k]
    med = np.median(win, axis=1)
    mad = 1.4826 * np.median(np.abs(win - med[:, None]), axis=1)
    centre = x[k : n - k]
    hit = np.abs(centre - med) > t0 * mad
    flagged[k : n - k] = hit
    cleaned[k : n - k][hit] = med[hit]
    return flagged, cleaned


@register_detector("hampel")
def hampel(
    table: pd.DataFrame,
    *,
    k: int = 5,
    t0: float = 5.0,
    use_zscore: bool = True,
    trim: bool = False,
    trim_sd: float = 1.0,
) -> pd.DataFrame:
    """Flag observations far from the median of their ``2k + 1`` neighbours.

    Parameters
    ----------
    k : int
        Half-window: observations on each side. Series of ``2k`` or fewer
        observations are not tested, and neither are the first and last ``k``.
    t0 : float
        Flag when the deviation exceeds ``t0`` scaled MADs.
    use_zscore : bool
        Filter the ``zscore`` (default) or the ``value``.
    trim : bool
        Second filter: un-flag a value within ``trim_sd`` standard deviations of the
        mean of the series' unflagged values. Cuts false positives in noisy series.
    """
    col = ZSCORE if use_zscore else "value"
    v = table[col].to_numpy(float)
    flags = np.zeros(len(v), dtype=bool)
    repl = v.copy()
    for idx in _series(table):
        x = v[idx]
        ok = np.flatnonzero(~np.isnan(x))
        if len(ok) <= 2 * k:
            continue
        f, c = hampel_filter(x[ok], k, t0)
        flag = np.zeros(len(x), dtype=bool)
        flag[ok[f]] = True
        r = x.copy()
        r[ok] = c
        if trim:
            keep = x[~flag & ~np.isnan(x)]
            if len(keep) >= 2:
                m, s = keep.mean(), keep.std(ddof=1)
                safe = ~np.isnan(x) & (x >= m - trim_sd * s) & (x <= m + trim_sd * s)
                flag &= ~safe
        flags[idx], repl[idx] = flag, r
    out = _flag("hampel", flags, table.index)
    out["hampel_replacement"] = repl
    return out


@register_detector("capa")
def capa(
    table: pd.DataFrame,
    *,
    type: str = "meanvar",
    min_seg_len: int = 2,
    max_seg_len: int | None = None,
    beta: float | None = None,
    beta_tilde: float | None = None,
    robust_scale: bool = False,
) -> pd.DataFrame:
    """Flag collective and point anomalies (see :mod:`ai4data.anomaly.detection.capa`).

    ``type`` is ``"meanvar"`` (default), ``"mean"`` or ``"robustmean"``.

    CAPA reads its input as a baseline of mean 0 and variance 1 with anomalies on top, and the
    ``zscore`` of a series with many anomalies has a baseline that is narrower than that, so long runs
    can be flagged as collective anomalies. ``robust_scale=True`` first centres each series on its
    median and scales it by its MAD, which keeps the baseline at variance 1. The default (``False``)
    reproduces the R package.

    Adds ``capa_type`` (``"point"`` or ``"collective"``) and ``capa_strength``
    (``|zscore|`` of point anomalies). Observations without a ``zscore`` are left out
    of the search, and so are the positions around them.
    """
    z = table[ZSCORE].to_numpy(float)
    flags = np.zeros(len(z), dtype=bool)
    kind = np.full(len(z), None, dtype=object)
    strength = np.full(len(z), np.nan)
    for idx in _series(table):
        ok = idx[~np.isnan(z[idx])]
        if len(ok) < max(min_seg_len, 2):
            continue
        series = z[ok]
        if robust_scale:
            med = np.median(series)
            mad = 1.4826 * np.median(np.abs(series - med))
            if mad < 1e-13:
                continue
            series = (series - med) / mad
        res = _capa(
            series,
            type=type,
            min_seg_len=min_seg_len,
            max_seg_len=max_seg_len,
            beta=beta,
            beta_tilde=beta_tilde,
        )
        f, coll = res.flags(len(ok))
        flags[ok[f]] = True
        kind[ok[f]] = "point"
        kind[ok[coll]] = "collective"
        pts = ok[res.point]
        strength[pts] = np.abs(series[res.point])
    out = _flag("capa", flags, table.index)
    out["capa_type"] = kind
    out["capa_strength"] = strength
    return out


@register_detector("isotree")
def isotree(
    table: pd.DataFrame,
    *,
    features: tuple[str, ...] = (ZSCORE, "period"),
    ntrees: int = 10,
    sample_size: float = 1.0,
    threshold: float = 0.5,
    ndim: int = 1,
    backend: str = "sklearn",
    random_state: int = 0,
    nthreads: int = 2,
) -> pd.DataFrame:
    """Flag observations that an isolation forest isolates in few splits.

    The score lies in (0, 1); values near 1 are quickly isolated, near 0.5 are average.
    The forest is fitted on all series together, so an observation is rare relative to
    every series and period, not only its own.

    Parameters
    ----------
    features : tuple of str
        Columns the forest splits on: ``zscore`` and the ``period`` (as a number) by
        default. Other numeric columns of the table can be added.
    ntrees, sample_size, threshold :
        Trees, fraction of rows per tree (``1.0`` = all), and the score above which a
        row is flagged. ``0.5`` is the R default; ``0.7`` is stricter.
    ndim : int
        Variables combined in each split (``1`` = axis-parallel). Above ``1`` needs
        ``backend="isotree"``.
    backend : {"sklearn", "isotree"}
        scikit-learn (default) or the ``isotree`` package of the R implementation.
    """
    cols = {}
    for f in features:
        if f == "period":
            cols[f] = (
                table[PERIOD]
                .map(lambda p: p.ordinal if hasattr(p, "ordinal") else p)
                .astype(float)
            )
        else:
            cols[f] = pd.to_numeric(table[f], errors="coerce").astype(float)
    X = pd.DataFrame(cols, index=table.index)
    ok = X.notna().all(axis=1).to_numpy()
    score = np.full(len(X), np.nan)
    if ok.sum() >= 2:
        if backend == "sklearn":
            if ndim != 1:
                raise ValueError("ndim > 1 needs backend='isotree'")
            from sklearn.ensemble import IsolationForest

            model = IsolationForest(
                n_estimators=ntrees, max_samples=sample_size, random_state=random_state
            ).fit(X[ok])
            score[ok] = -model.score_samples(X[ok])
        elif backend == "isotree":
            try:
                from isotree import IsolationForest as IF
            except ImportError as e:  # pragma: no cover - optional dependency
                raise ImportError(
                    "backend='isotree' needs the isotree package: pip install isotree"
                ) from e
            n = int(ok.sum())
            model = IF(
                ndim=ndim,
                ntrees=ntrees,
                sample_size=max(2, round(sample_size * n)),
                nthreads=nthreads,
                random_seed=random_state,
            ).fit(X[ok])
            score[ok] = model.predict(X[ok])
        else:
            raise ValueError("backend must be 'sklearn' or 'isotree'")
    out = _flag("isotree", np.nan_to_num(score, nan=0.0) > threshold, table.index)
    out["isotree_score"] = score
    return out


def _outliertree_reason(rec) -> str:
    """One-line explanation from a record of the ``outliertree`` package."""

    def num(v):
        if not isinstance(v, (int, float, np.floating)):
            return repr(v)
        return str(int(v)) if float(v).is_integer() else f"{v:.4g}"

    sv, stats = rec["suspicious_value"], rec.get("group_statistics", {})
    conds = [
        f"{c['column']} {c['comparison']} {num(c['value_comp'])}"
        for c in rec.get("conditions", [])
    ]
    out = f"{sv['column']}={num(sv['value'])}"
    if conds:
        out += " where " + " and ".join(conds)
    if "mean" in stats and "sd" in stats:
        out += f" (usual mean {num(stats['mean'])}, sd {num(stats['sd'])})"
    return out


@register_detector("outliertree")
def outliertree(
    table: pd.DataFrame,
    *,
    features: tuple[str, ...] = (
        ZSCORE,
        "period",
        INDICATOR_ID,
        GEOGRAPHY_ID,
        IS_IMPUTED,
    ),
    targets: tuple[str, ...] | None = None,
    backend: str = "numpy",
    max_depth: int = 4,
    min_gain: float = 0.01,
    z_norm: float = 2.67,
    z_outlier: float = 8.0,
    pct_outliers: float = 0.01,
    min_size_numeric: int = 25,
    min_size_categ: int = 50,
    nthreads: int = 2,
) -> pd.DataFrame:
    """Flag values that are extreme given the other columns, and say under which conditions.

    A decision-tree method (Cortes 2020, the ``outliertree`` of the R package): for each target column
    a tree on the others finds groups of rows in which the target is concentrated, and a value far
    outside its group is an outlier. The group is the explanation, for instance ``zscore=9.1 where
    period in [2008, 2010] and geography_id == 'KEN' (usual range -1.2..1.4)``.

    ``macroanomaly`` gives the method every column of the table but ``value``: the ``zscore``, the
    period, the indicator and geography ids and ``is_imputed``, which are the defaults of ``features``.
    The defaults of the thresholds are those of the R package; its ``z_outlier=8`` is strict, and
    series standardised to unit variance seldom reach it, so ``z_outlier=4`` to ``6`` finds more.

    Adds ``outliertree_reason`` (``""`` when not flagged), ``outliertree_target`` (the column that
    is an outlier) and ``outliertree_score`` (its z-value).

    Parameters
    ----------
    features : tuple of str
        Columns that condition the tree and are tested; ``period`` becomes a number.
    targets : tuple of str, optional
        Columns to test for outliers (default ``features``). ``("zscore",)`` tests only the ``zscore``.
    backend : {"numpy", "outliertree"}
        Built-in implementation (default) or the ``outliertree`` Python package (C++, same code as
        the R package, ``pip install outliertree``).
    max_depth, min_gain, z_norm, z_outlier, pct_outliers, min_size_numeric, min_size_categ :
        See :func:`ai4data.anomaly.detection.outliertree.outlier_tree`.
    nthreads : int
        Threads of the ``outliertree`` package.
    """
    cols = {}
    for f in features:
        if f == "period":
            cols[f] = (
                table[PERIOD]
                .map(lambda p: p.ordinal if hasattr(p, "ordinal") else p)
                .astype(float)
            )
        else:
            cols[f] = table[f]
    X = pd.DataFrame(cols, index=table.index).reset_index(drop=True)
    n = len(X)
    reason = np.full(n, "", dtype=object)
    tgt = np.full(n, None, dtype=object)
    score = np.full(n, np.nan)
    if backend == "numpy":
        res = _outlier_tree(
            X,
            targets=list(targets) if targets else None,
            max_depth=max_depth,
            min_gain=min_gain,
            z_norm=z_norm,
            z_outlier=z_outlier,
            pct_outliers=pct_outliers,
            min_size_numeric=min_size_numeric,
            min_size_categ=min_size_categ,
        )
        flags, reason, tgt, score = res.flag, res.reason, res.target, res.score
    elif backend == "outliertree":
        try:
            from outliertree import OutlierTree
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError(
                "backend='outliertree' needs the outliertree package: pip install outliertree"
            ) from e
        for c in X.columns:
            if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(
                X[c]
            ):
                X[c] = X[c].astype(str).astype("category")
        model = OutlierTree(
            max_depth=max_depth,
            min_gain=min_gain,
            z_norm=z_norm,
            z_outlier=z_outlier,
            pct_outliers=pct_outliers,
            min_size_numeric=min_size_numeric,
            min_size_categ=min_size_categ,
            nthreads=nthreads,
        )
        cols_ignore = [c for c in X.columns if targets and c not in targets]
        res = model.fit(
            X, cols_ignore=cols_ignore or None, outliers_print=0, return_outliers=True
        )
        flags = res["outlier_score"].notna().to_numpy()
        for i in np.flatnonzero(flags):
            rec = res.iloc[i]
            reason[i] = _outliertree_reason(rec)
            tgt[i] = rec["suspicious_value"]["column"]
            score[i] = rec["outlier_score"]
    else:
        raise ValueError("backend must be 'numpy' or 'outliertree'")
    out = _flag("outliertree", flags, table.index)
    out["outliertree_reason"] = reason
    out["outliertree_target"] = tgt
    out["outliertree_score"] = score
    return out
