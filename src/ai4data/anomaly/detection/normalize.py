"""Prepare indicator series for detection: fill gaps, impute, detrend, standardise.

This is the first step of the workflow of the ``macroanomaly`` R package
(``normalize()``), rebuilt on pandas, numpy and statsmodels:

1. gaps in the time index are filled with missing values;
2. missing values are imputed and flagged in ``is_imputed``;
3. the trend (and the season, when there is one) is removed, leaving the
   remainder: Friedman's super smoother for a series without a season, STL with one;
4. the remainder is standardised within each series to give ``zscore``, which
   every detector reads.

Series too short for these steps are dropped and listed in
``result.attrs["dropped_series"]``; ``on_insufficient="raise"`` fails instead.
"""

from __future__ import annotations

import math
import warnings
from typing import Literal

import numpy as np
import pandas as pd

from .schema import (
    GEOGRAPHY_ID,
    INDICATOR_ID,
    IS_IMPUTED,
    PERIOD,
    SERIES_KEY,
    VALUE,
    ZSCORE,
    standardize_input,
)
from .smoothing import _nextodd, stl_components, supsmu

Frequency = Literal["yearly", "quarterly", "monthly"]
_FREQ = {
    "yearly": ("Y", 1),
    "year": ("Y", 1),
    "quarterly": ("Q", 4),
    "quarter": ("Q", 4),
    "monthly": ("M", 12),
    "month": ("M", 12),
}

#: Imputation methods and the fewest observed values each needs (macroanomaly names in the aliases).
IMPUTE_METHODS = {
    "interpolation": 2,
    "locf": 1,
    "mean": 1,
    "ma": 2,
    "random": 2,
    "kalman": 3,
    "seadec": 3,
}
_ALIASES = {f"na_{m}": m for m in IMPUTE_METHODS}


def _impute_kalman(y: np.ndarray, season: int | None) -> np.ndarray:
    """``imputeTS::na_kalman`` with its defaults (``model="StructTS"``, ``smooth=TRUE``).

    A structural time series is fitted by maximum likelihood and the Kalman smoother's estimate of the
    signal replaces the missing values: a local linear trend (``StructTS(type="trend")``), plus a
    stochastic seasonal of period ``season`` when there is one (``type="BSM"``). The fit is by
    statsmodels' ``UnobservedComponents``, whose optimiser and starting values differ from R's, so the
    result matches R closely but not exactly. A series with two distinct values is interpolated,
    as ``na_kalman`` does.
    """
    from statsmodels.tsa.statespace.structural import UnobservedComponents

    miss = np.isnan(y)
    if len(np.unique(y[~miss])) == 2:
        return _impute(y, "interpolation", None)
    data = y.copy()
    if miss[0]:  # StructTS cannot start on a gap
        data[0] = data[np.flatnonzero(~miss)[0]]
    seasonal = int(season) if season and season > 1 else None
    mod = UnobservedComponents(
        data,
        level="local linear trend",
        seasonal=seasonal,
        stochastic_seasonal=seasonal is not None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.fit(disp=False, maxiter=500)
    design = np.asarray(mod.ssm["design"]).reshape(-1)[
        : mod.k_states
    ]  # constant in this model
    signal = design @ np.asarray(
        res.smoothed_state
    )  # (k_states, nobs) -> signal at each time
    out = y.copy()
    out[miss] = signal[miss]
    return out


def _impute_seadec(y: np.ndarray, season: int | None) -> np.ndarray:
    """``imputeTS::na_seadec`` with its defaults (``algorithm="interpolation"``).

    The gaps are interpolated, the series is split by a robust STL (``stl(robust=TRUE, s.window=11)``),
    the series without its season is made missing again at the gaps and interpolated, and the season is
    added back. Without a seasonal period, or with fewer than two periods of data, ``na_seadec`` goes on
    with plain interpolation, and so does this (with a warning).
    """
    from statsmodels.tsa.seasonal import STL

    if not season or season < 2:
        warnings.warn(
            "no seasonal period: seadec imputation falls back to interpolation",
            stacklevel=3,
        )
        return _impute(y, "interpolation", None)
    if len(y) < 2 * season:
        warnings.warn(
            "fewer than two seasonal periods: seadec imputation falls back to interpolation",
            stacklevel=3,
        )
        return _impute(y, "interpolation", None)
    miss = np.isnan(y)
    s_win = 11
    t_win = _nextodd(math.ceil(1.5 * season / (1 - 1.5 / s_win)))
    l_win = _nextodd(season)
    fit = STL(
        _impute(y, "interpolation", None),
        period=season,
        seasonal=s_win,
        trend=t_win,
        low_pass=l_win,
        seasonal_deg=0,
        trend_deg=1,
        low_pass_deg=1,
        seasonal_jump=math.ceil(s_win / 10),
        trend_jump=math.ceil(t_win / 10),
        low_pass_jump=math.ceil(l_win / 10),
        robust=True,
    ).fit(inner_iter=1, outer_iter=15)
    seasonal = np.asarray(fit.seasonal)
    deseasoned = np.asarray(fit.trend + fit.resid)
    deseasoned[miss] = np.nan
    out = y.copy()
    out[miss] = (_impute(deseasoned, "interpolation", None) + seasonal)[miss]
    return out


def _impute(
    y: np.ndarray,
    method: str,
    rng: np.random.Generator | None,
    season: int | None = None,
) -> np.ndarray:
    """Fill the NaN of y. Edges take the nearest observed value (as imputeTS does)."""
    y = y.astype(float).copy()
    miss = np.isnan(y)
    if not miss.any():
        return y
    obs = np.flatnonzero(~miss)
    idx = np.arange(len(y))
    if method == "kalman":
        return _impute_kalman(y, season)
    if method == "seadec":
        return _impute_seadec(y, season)
    if method == "interpolation":
        y[miss] = np.interp(idx[miss], obs, y[obs])
    elif method == "locf":
        s = pd.Series(y)
        y = s.ffill().bfill().to_numpy()
    elif method == "mean":
        y[miss] = np.nanmean(y)
    elif method == "ma":
        # exponentially weighted moving average of the observed neighbours, window k=4 each side,
        # widened until an observed value is inside (imputeTS::na_ma defaults)
        out = y.copy()
        for i in np.flatnonzero(miss):
            k = 4
            while True:
                lo, hi = max(0, i - k), min(len(y), i + k + 1)
                win, pos = y[lo:hi], np.arange(lo, hi)
                ok = ~np.isnan(win)
                if ok.any():
                    w = 1.0 / 2.0 ** np.abs(pos[ok] - i)
                    out[i] = np.sum(win[ok] * w) / np.sum(w)
                    break
                k += 1
        y = out
    elif method == "random":
        y[miss] = rng.uniform(np.nanmin(y), np.nanmax(y), miss.sum())
    return y


def _decompose(
    y: np.ndarray, season: int | None, trend_window: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """``(trend, seasonal)`` of one series: Friedman's super smoother, or STL when there is a seasonal period.

    This is what ``feasts::STL`` does for a series without and with a season. Without a season the
    seasonal component is zero.
    """
    if season and season > 1:
        return stl_components(y, season, trend_window=trend_window)
    return supsmu(np.arange(1, len(y) + 1, dtype=float), y), np.zeros(len(y))


def _time_index(period: pd.Series, freq_code: str) -> pd.Series:
    """Period values as a sortable, gap-checkable integer ordinal."""
    if freq_code == "Y":
        vals = pd.to_numeric(period, errors="coerce")
        if vals.isna().any() or (vals % 1 != 0).any():
            raise ValueError("yearly data needs whole-number periods such as 2019")
        return vals.astype(int)
    if isinstance(period.dtype, pd.PeriodDtype):
        p = period
    elif pd.api.types.is_datetime64_any_dtype(period):
        p = period.dt.to_period(freq_code)
    else:
        text = period.astype(str)
        try:
            p = pd.Series(
                pd.PeriodIndex(text, freq=freq_code), index=period.index
            )  # "2019Q2", "2019-04"
        except (ValueError, TypeError):
            p = pd.Series(
                pd.PeriodIndex(pd.to_datetime(text), freq=freq_code), index=period.index
            )
    return p.map(lambda v: v.ordinal)


def _ordinal_to_period(ordinals: np.ndarray, freq_code: str) -> pd.Series:
    if freq_code == "Y":
        return pd.Series(ordinals.astype(int))
    return pd.Series([pd.Period(ordinal=int(o), freq=freq_code) for o in ordinals])


def normalize(
    df: pd.DataFrame,
    mapping=None,
    *,
    frequency: Frequency = "yearly",
    detrend: bool = True,
    season: int | None = None,
    trend_window: int | None = None,
    impute: bool = True,
    impute_method: str = "interpolation",
    min_obs: int | None = None,
    on_insufficient: Literal["drop", "raise"] = "drop",
    keep_decomposition: bool = False,
    random_state: int = 0,
) -> pd.DataFrame:
    """Prepare long-format indicator series for detection.

    Parameters
    ----------
    df : pd.DataFrame
        One row per indicator, geography and period. Canonical column names, or a
        ``mapping`` ``{canonical: source}`` (``"auto"`` to guess it).
    frequency : {"yearly", "quarterly", "monthly"}
        Periodicity of every series. Yearly periods are integers such as ``2019``;
        the others are dates, ``pandas.Period`` values or strings such as ``"2019-Q2"``.
    detrend : bool
        Remove the trend before standardising. When False, the standardised value
        itself is scored.
    season : int, optional
        Seasonal period (4 or 12 for quarterly and monthly data); removes a seasonal
        component as well as the trend. Default ``None``: trend only. Seasonal
        decomposition uses statsmodels' STL, which differs slightly from R's ``stl``.
    trend_window : int, optional
        Trend window of the seasonal (STL) decomposition. Default: that of ``stats::stl``.
        Ignored for series without a season, whose smoother picks its own span.
    impute : bool
        Fill missing values (including gaps in the time index) and flag them in ``is_imputed``.
    impute_method : str
        ``"interpolation"`` (default), ``"locf"``, ``"mean"``, ``"ma"``, ``"random"``, ``"kalman"``
        (structural time series, Kalman smoother) or ``"seadec"`` (seasonal decomposition; needs
        ``season`` for quarterly and monthly data, and falls back to interpolation for yearly data);
        the ``na_`` names of the R package are accepted.
    min_obs : int, optional
        Fewest observed values a series needs. Default: what the imputation method
        needs, and at least 3 when detrending.
    on_insufficient : {"drop", "raise"}
        What to do with a series that has too few observed values.
    keep_decomposition : bool
        Keep the ``trend`` and ``remainder`` columns.
    random_state : int
        Seed of the ``"random"`` imputation.

    Returns
    -------
    pd.DataFrame
        Canonical long format sorted by series and period, with ``value`` (imputed),
        ``is_imputed`` and ``zscore``. ``attrs`` records the options and what was
        counted (gaps, missing values, dropped series).
    """
    if frequency not in _FREQ:
        raise ValueError("frequency must be 'yearly', 'quarterly' or 'monthly'")
    freq_code = _FREQ[frequency][0]
    method = _ALIASES.get(impute_method, impute_method)
    if impute and method not in IMPUTE_METHODS:
        raise ValueError(
            f"unknown impute_method {impute_method!r}; use one of {sorted(IMPUTE_METHODS)}"
        )
    if (
        impute
        and method == "seadec"
        and frequency != "yearly"
        and not (season and season > 1)
    ):
        raise ValueError(
            f"impute_method='seadec' needs the seasonal period of {frequency} data: pass season={_FREQ[frequency][1]}"
        )
    data = standardize_input(df, mapping)
    ordinal = _time_index(data[PERIOD], freq_code)
    data = data.assign(_t=ordinal.to_numpy())
    dup = data.duplicated(SERIES_KEY + ["_t"])
    if dup.any():
        raise ValueError(
            f"{int(dup.sum())} rows repeat an indicator, geography and period; keep one row per period"
        )
    need = max(IMPUTE_METHODS[method] if impute else 1, 3 if detrend else 1)
    if min_obs is not None:
        need = min_obs

    rng = np.random.default_rng(random_state)
    name_cols = [c for c in data.columns if c not in (PERIOD, VALUE, "_t", IS_IMPUTED)]
    pieces: list[pd.DataFrame] = []
    dropped: list[dict[str, object]] = []
    total_gaps = total_missing = 0
    for key, g in data.groupby(SERIES_KEY, sort=True):
        g = g.sort_values("_t")
        full = np.arange(g["_t"].iloc[0], g["_t"].iloc[-1] + 1)
        y = g.set_index("_t")[VALUE].reindex(full).to_numpy(dtype=float)
        gaps = int(len(full) - len(g))
        miss = np.isnan(y)
        observed = int((~miss).sum())
        if observed < need:
            if on_insufficient == "raise":
                raise ValueError(
                    f"series {key} has {observed} observed values; {need} are needed. Use on_insufficient='drop' to skip such series"
                )
            dropped.append(
                {
                    INDICATOR_ID: key[0],
                    GEOGRAPHY_ID: key[1],
                    "observed": observed,
                    "needed": need,
                }
            )
            continue
        total_gaps += gaps
        total_missing += int(miss.sum())
        imputed = miss.copy()
        y_filled = _impute(y, method, rng, season) if impute else y
        if not impute:
            keep = ~miss
            full, y_filled, imputed = full[keep], y_filled[keep], imputed[keep]
        if detrend:
            if np.isnan(y_filled).any():
                raise ValueError(
                    f"series {key} has missing values; set impute=True to detrend"
                )
            trend, seasonal = _decompose(y_filled, season, trend_window)
            remainder = y_filled - trend - seasonal
        else:
            trend, remainder = np.full(len(y_filled), np.nan), y_filled
        sd = np.nanstd(remainder, ddof=1) if len(remainder) > 1 else np.nan
        z = (
            (remainder - np.nanmean(remainder)) / sd
            if sd >= 1e-13
            else np.full(len(remainder), np.nan)
        )
        piece = pd.DataFrame(
            {
                PERIOD: _ordinal_to_period(full, freq_code).to_numpy(),
                VALUE: y_filled,
                IS_IMPUTED: imputed,
                ZSCORE: z,
            }
        )
        if keep_decomposition:
            piece["trend"], piece["remainder"] = trend, remainder
        for col, val in zip(SERIES_KEY, key):
            piece[col] = val
        for col in name_cols:
            if col not in SERIES_KEY:
                piece[col] = (
                    g[col].iloc[0]
                    if g[col].nunique(dropna=False) == 1
                    else g[col].iloc[-1]
                )
        pieces.append(piece)
    if not pieces:
        raise ValueError("no series has enough observed values to prepare")
    out = pd.concat(pieces, ignore_index=True)
    lead = [
        INDICATOR_ID,
        "indicator_name",
        GEOGRAPHY_ID,
        "geography_name",
        PERIOD,
        VALUE,
        IS_IMPUTED,
        ZSCORE,
    ]
    out = out[
        [c for c in lead if c in out.columns]
        + [c for c in out.columns if c not in lead]
    ]
    if dropped:
        warnings.warn(
            f"{len(dropped)} series dropped for too few observed values (see attrs['dropped_series'])",
            stacklevel=2,
        )
    out.attrs.update(
        frequency=frequency,
        detrend=detrend,
        season=season,
        impute=impute,
        impute_method=method,
        total_gaps=total_gaps,
        total_missing=total_missing,
        dropped_series=dropped,
    )
    return out
