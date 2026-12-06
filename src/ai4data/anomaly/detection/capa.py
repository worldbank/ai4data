"""CAPA: collective and point anomalies in a univariate series.

A numpy implementation of the algorithm of Fisch, Eckley and Fearnhead (2022),
"A linear time method for the detection of collective and point anomalies"
(Statistical Analysis and Data Mining 15(4)), as released in the R package
``anomaly``. The series is read as a baseline of mean 0 and variance 1 (the
``zscore`` of ``normalize``) with two kinds of departure:

* a *collective anomaly*: a run of at least ``min_seg_len`` observations with
  its own mean and variance (``type="meanvar"``) or its own mean (``type="mean"``);
  ``type="robustmean"`` is the mean change with a loss that stops counting an
  observation once it is more than ``sqrt(beta_tilde)`` from the segment mean, so a
  point anomaly inside a collective one does not split or stretch it;
* a *point anomaly*: a single observation too far from the baseline.

The segmentation that minimises the penalised cost is found by dynamic
programming, so no threshold is chosen by hand. Penalties follow the package
defaults: ``beta = 4 log(n)`` (``3 log(n)`` for ``"mean"`` and ``"robustmean"``) per collective
anomaly and ``beta_tilde = 3 log(n)`` per point anomaly.

Series in this package have a few dozen observations, so the exact search over
all segment starts is used (``O(n * max_seg_len)``); no pruning is applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_TINY = np.finfo(float).tiny


@dataclass
class CapaResult:
    """Anomalies of one series; positions are 0-based."""

    collective: list[tuple[int, int]] = field(
        default_factory=list
    )  #: (first, last), both inclusive
    point: list[int] = field(default_factory=list)  #: indices of point anomalies
    beta: float = 0.0
    beta_tilde: float = 0.0

    def flags(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """``(flagged, is_collective)`` boolean arrays of length ``n``."""
        flagged = np.zeros(n, dtype=bool)
        collective = np.zeros(n, dtype=bool)
        for a, b in self.collective:
            flagged[a : b + 1] = True
            collective[a : b + 1] = True
        for i in self.point:
            flagged[i] = True
        return flagged, collective


def _robust_cost(v: np.ndarray, k: float) -> float:
    """``min over mu of sum(min((v - mu)**2, k))``: the truncated squared-error cost of a segment.

    The sum is piecewise quadratic in ``mu`` with breaks at ``v +/- sqrt(k)``. On each piece the set
    of observations within ``sqrt(k)`` of ``mu`` is fixed, so the minimum is at the mean of that set
    (clipped to the piece) or at a break; all of these are evaluated exactly with cumulative sums.
    """
    r = np.sqrt(k)
    vs = np.sort(v)
    m = len(vs)
    c1 = np.concatenate(([0.0], np.cumsum(vs)))
    c2 = np.concatenate(([0.0], np.cumsum(vs**2)))
    brk = np.unique(np.concatenate((vs - r, vs + r)))
    mid = (brk[:-1] + brk[1:]) / 2
    lo, hi = np.searchsorted(vs, mid - r, "left"), np.searchsorted(vs, mid + r, "right")
    cnt = np.maximum(hi - lo, 1)
    mu = np.concatenate((brk, np.clip((c1[hi] - c1[lo]) / cnt, brk[:-1], brk[1:])))
    lo, hi = np.searchsorted(vs, mu - r, "left"), np.searchsorted(vs, mu + r, "right")
    inside = hi - lo
    return float(
        (
            c2[hi]
            - c2[lo]
            - 2 * mu * (c1[hi] - c1[lo])
            + mu**2 * inside
            + k * (m - inside)
        ).min()
    )


def capa(
    x,
    *,
    type: str = "meanvar",
    min_seg_len: int = 2,
    max_seg_len: int | None = None,
    beta: float | None = None,
    beta_tilde: float | None = None,
) -> CapaResult:
    """Detect collective and point anomalies in ``x``.

    Parameters
    ----------
    x : array-like
        The series, already standardised (``zscore``). Must not contain NaN.
    type : {"meanvar", "mean", "robustmean"}
        Change in mean and variance, in mean only, or in mean only with outliers allowed
        inside the segment (each observation costs at most ``beta_tilde`` there).
    min_seg_len : int
        Fewest observations of a collective anomaly (at least 2 for ``"meanvar"``).
    max_seg_len : int, optional
        Most observations of a collective anomaly. Default: the series length.
    beta, beta_tilde : float, optional
        Penalties of a collective and of a point anomaly. Defaults: ``4 log n``
        (``3 log n`` for ``"mean"`` and ``"robustmean"``) and ``3 log n``.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if np.isnan(x).any():
        raise ValueError("capa needs a series without missing values")
    if type not in ("meanvar", "mean", "robustmean"):
        raise ValueError("type must be 'meanvar', 'mean' or 'robustmean'")
    if min_seg_len < (2 if type == "meanvar" else 1):
        raise ValueError(
            "min_seg_len must be at least 2 for type='meanvar' and 1 for type='mean' or 'robustmean'"
        )
    if n < min_seg_len:
        return CapaResult()
    max_seg_len = n if max_seg_len is None else min(int(max_seg_len), n)
    if max_seg_len < min_seg_len:
        raise ValueError("max_seg_len must not be smaller than min_seg_len")
    logn = np.log(n)
    beta = (
        (4 * logn if type == "meanvar" else 3 * logn) if beta is None else float(beta)
    )
    beta_tilde = 3 * logn if beta_tilde is None else float(beta_tilde)

    cost = np.zeros(n + 1)  # cost[t]: best penalised cost of x[:t]
    choice = np.zeros(
        n + 1, dtype=np.int8
    )  # 0 baseline, 1 point, 2 collective ending at t
    cut = np.zeros(
        n + 1, dtype=np.int64
    )  # start (exclusive) of the collective anomaly ending at t
    # Running mean and mean of squares of the segment that starts after s, updated one observation
    # at a time as `anomaly` does. A constant run then has variance exactly 0 (floored at the smallest
    # float), whereas differences of cumulative sums would leave rounding noise.
    m1 = np.zeros(n)
    m2 = np.zeros(n)

    # Costs are the penalised negative log-likelihood of the series up to t. Ties go to the
    # baseline, then to a point anomaly, then to the earliest collective start (as in `anomaly`).
    point_floor = max(_TINY, np.exp(-(1.0 + beta_tilde)))
    for t in range(1, n + 1):
        obs = x[t - 1] ** 2
        factor = np.arange(
            t, 0, -1, dtype=float
        )  # segment length for starts s = 0 .. t-1
        m1[:t] += (x[t - 1] - m1[:t]) / factor
        m2[:t] += (obs - m2[:t]) / factor
        if type == "meanvar":
            best = cost[t - 1] + obs
            point = cost[t - 1] + 1.0 + np.log(obs + point_floor) + beta_tilde
        elif type == "mean":
            best = cost[t - 1]
            point = cost[t - 1] - obs + beta_tilde
        else:  # robustmean: baseline costs x^2, a point anomaly beta_tilde, a segment as below
            best = cost[t - 1] + obs
            point = cost[t - 1] + beta_tilde
        opt, best_s = 0, 0
        if point < best:
            best, opt = point, 1
        lo, hi = max(0, t - max_seg_len), t - min_seg_len
        if hi >= lo:
            s = np.arange(lo, hi + 1)
            length = factor[lo : hi + 1]
            if type == "meanvar":
                var = np.maximum(m2[lo : hi + 1] - m1[lo : hi + 1] ** 2, _TINY)
                seg = length * (1.0 + np.log(var))
            elif type == "robustmean":
                seg = np.array([_robust_cost(x[a:t], beta_tilde) for a in s])
            else:
                seg = -(m1[lo : hi + 1] ** 2) * length
            total = cost[s] + seg + beta
            k = int(np.argmin(total))
            if total[k] < best:
                best, opt, best_s = total[k], 2, int(s[k])
        cost[t], choice[t], cut[t] = best, opt, best_s

    res = CapaResult(beta=beta, beta_tilde=beta_tilde)
    t = n
    while t > 0:
        if choice[t] == 2:
            res.collective.append((int(cut[t]), t - 1))
            t = int(cut[t])
        else:
            if choice[t] == 1:
                res.point.append(t - 1)
            t -= 1
    res.collective.reverse()
    res.point.reverse()
    return res
