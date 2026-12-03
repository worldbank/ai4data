"""Trend estimation: Friedman's super smoother and the STL seasonal decomposition.

``feasts::STL`` (the decomposition of the R package) estimates the trend of a
series without a seasonal period with ``stats::supsmu``, Friedman's (1984)
super smoother, and otherwise with ``stats::stl``. Both are rebuilt here so
that ``zscore`` agrees with the R package.
"""

from __future__ import annotations

import math

import numpy as np

# Tweeter, midrange and woofer spans. The Fortran of R's supsmu writes these constants as single-precision
# literals, so they are rounded to float32 here to reproduce its results to 1e-14.
_SPANS = tuple(float(np.float32(v)) for v in (0.05, 0.2, 0.5))
_BIG, _SML, _EPS = (float(np.float32(v)) for v in (1e20, 1e-7, 1e-3))


def _smooth(x: np.ndarray, y: np.ndarray, w: np.ndarray, span: float, cv: bool, vsmlsq: float):
    """Running-lines smoother of the Fortran ``smooth`` (non-periodic). Returns ``(smo, acvr)``."""
    n = len(x)
    ibw = int(0.5 * span * n + 0.5)
    ibw = max(ibw, 2)
    it = min(2 * ibw + 1, n)
    xm = ym = var = cvar = fbw = 0.0
    for j in range(it):
        wt, xti = w[j], x[j]
        fbo, fbw = fbw, fbw + wt
        if fbw > 0:
            xm = (fbo * xm + wt * xti) / fbw
            ym = (fbo * ym + wt * y[j]) / fbw
        tmp = fbw * wt * (xti - xm) / fbo if fbo > 0 else 0.0
        var += tmp * (xti - xm)
        cvar += tmp * (y[j] - ym)
    smo = np.empty(n)
    acvr = np.zeros(n)
    for j in range(n):
        out, inn = j - ibw - 1, j + ibw  # 0-based positions of the point leaving and entering
        if out >= 0 and inn < n:
            wo, xo, yo = w[out], x[out], y[out]
            fbo, fbw = fbw, fbw - wo
            tmp = fbo * wo * (xo - xm) / fbw if fbw > 0 else 0.0
            var -= tmp * (xo - xm)
            cvar -= tmp * (yo - ym)
            if fbw > 0:
                xm = (fbo * xm - wo * xo) / fbw
                ym = (fbo * ym - wo * yo) / fbw
            wi, xi, yi = w[inn], x[inn], y[inn]
            fbo, fbw = fbw, fbw + wi
            if fbw > 0:
                xm = (fbo * xm + wi * xi) / fbw
                ym = (fbo * ym + wi * yi) / fbw
            tmp = fbw * wi * (xi - xm) / fbo if fbo > 0 else 0.0
            var += tmp * (xi - xm)
            cvar += tmp * (yi - ym)
        a = cvar / var if var > vsmlsq else 0.0
        smo[j] = a * (x[j] - xm) + ym
        if cv:
            h = 1.0 / fbw if fbw > 0 else 0.0
            if var > vsmlsq:
                h += (x[j] - xm) ** 2 / var
            a = 1.0 - w[j] * h
            if a > 0:
                acvr[j] = abs(y[j] - smo[j]) / a
            elif j > 0:
                acvr[j] = acvr[j - 1]
    # average over tied x
    j = 0
    while j < n:
        j0 = j
        sy, fb = smo[j] * w[j], w[j]
        while j < n - 1 and x[j + 1] <= x[j]:
            j += 1
            sy += w[j] * smo[j]
            fb += w[j]
        if j > j0:
            smo[j0 : j + 1] = sy / fb if fb > 0 else 0.0
        j += 1
    return smo, acvr


def supsmu(x, y, span: float | None = None, bass: float = 0.0) -> np.ndarray:
    """Friedman's super smoother (``stats::supsmu``) of ``y`` against ``x``, cross-validated span.

    ``x`` must be increasing. ``span`` (a fraction of the points) fixes the span instead of choosing it.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    w = np.ones(n)
    if n < 3 or x[-1] <= x[0]:
        return np.full(n, y.mean())
    i, j = n // 4, 3 * (n // 4)
    i, j = max(i, 1), max(j, 1)
    scale = x[j - 1] - x[i - 1]
    while scale <= 0:
        if j < n:
            j += 1
        if i > 1:
            i -= 1
        scale = x[j - 1] - x[i - 1]
    vsmlsq = (_EPS * scale) ** 2
    if span:
        return _smooth(x, y, w, span, False, vsmlsq)[0]
    sc = np.empty((n, 7))
    for k in range(3):
        smo, acvr = _smooth(x, y, w, _SPANS[k], True, vsmlsq)
        sc[:, 2 * k] = smo
        sc[:, 6] = acvr
        sc[:, 2 * k + 1] = _smooth(x, sc[:, 6].copy(), w, _SPANS[1], False, vsmlsq)[0]
    for jj in range(n):
        resmin = _BIG
        for k in range(3):
            if sc[jj, 2 * k + 1] < resmin:
                resmin = sc[jj, 2 * k + 1]
                sc[jj, 6] = _SPANS[k]
        if 0 < bass <= 10 and resmin < sc[jj, 5] and resmin > 0:
            sc[jj, 6] += (_SPANS[2] - sc[jj, 6]) * max(_SML, resmin / sc[jj, 5]) ** (10 - bass)
    sc[:, 1] = _smooth(x, sc[:, 6].copy(), w, _SPANS[1], False, vsmlsq)[0]
    for jj in range(n):
        s = min(max(sc[jj, 1], _SPANS[0]), _SPANS[2])
        sc[jj, 1] = s
        f = s - _SPANS[1]
        if f >= 0:
            f /= _SPANS[2] - _SPANS[1]
            sc[jj, 3] = (1 - f) * sc[jj, 2] + f * sc[jj, 4]
        else:
            f = -f / (_SPANS[1] - _SPANS[0])
            sc[jj, 3] = (1 - f) * sc[jj, 2] + f * sc[jj, 0]
    return _smooth(x, sc[:, 3].copy(), w, _SPANS[0], False, vsmlsq)[0]


def _nextodd(v: float) -> int:
    v = round(v)
    return v + 1 if v % 2 == 0 else v


def stl_components(y, period: int, seasonal_window: int = 11, trend_window: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(trend, seasonal)`` of an STL decomposition with the defaults of ``stats::stl`` (as ``feasts::STL`` calls it).

    Uses ``statsmodels``. ``seasonal_window`` is ``7 + 4`` for one season, as in ``feasts``.
    What is left after subtracting both is the remainder.
    """
    from statsmodels.tsa.seasonal import STL

    y = np.asarray(y, dtype=float)
    s_win = int(seasonal_window)
    l_win = _nextodd(period)
    t_win = trend_window or _nextodd(math.ceil(1.5 * period / (1 - 1.5 / s_win)))
    fit = STL(
        y,
        period=period,
        seasonal=s_win,
        trend=t_win,
        low_pass=l_win,
        seasonal_deg=0,
        trend_deg=1,
        low_pass_deg=1,
        seasonal_jump=math.ceil(s_win / 10),
        trend_jump=math.ceil(t_win / 10),
        low_pass_jump=math.ceil(l_win / 10),
        robust=False,
    ).fit()
    return np.asarray(fit.trend), np.asarray(fit.seasonal)


def stl_trend(y, period: int, seasonal_window: int = 11, trend_window: int | None = None) -> np.ndarray:
    """Trend of the STL decomposition of :func:`stl_components`."""
    return stl_components(y, period, seasonal_window, trend_window)[0]
