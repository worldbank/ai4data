"""Explainable outlier detection by decision-tree conditioning.

A numpy/pandas implementation of the method of Cortes (2020), *Explainable outlier detection
through decision tree conditioning* (arXiv:2001.00636), the method behind the ``outliertree`` R
package that ``macroanomaly`` calls. It is written from the published description of the method, not
from the reference implementation, so it agrees with the R package on the strong outliers and not on
every borderline case (see ``docs/anomaly-detection/detection.md``).

The idea. A value can be ordinary overall and odd *given* the other columns: a ``zscore`` of 3 is
usual in 2009 and rare in 2004, in one geography and not in another. For each column (the *target*) the
method grows a small tree on the other columns, each split narrowing the rows to a group in which the
target is concentrated. In every group it tests the extremes of the target:

* **numeric target.** An observation is an outlier when, against the mean and standard deviation of the
  other observations of the group, its z-value exceeds ``z_outlier`` while every other observation, on both sides,
  lies within ``z_norm``. The gap between the two thresholds is what makes the flag trustworthy: the
  group must be tight, and the outlier clearly outside it. A group can have
  ``pct_outliers`` of its observations as outliers, and at least three (one in ten at most), and it needs
  ``min_size_numeric`` observations.
* **categorical target.** A category is an outlier when, in a group of ``min_size_categ`` rows or more, the
  rarest categories together make up at most ``pct_outliers`` of it while every other category is
  common (at least ten times ``pct_outliers``).

The conditions that define the group are the explanation: ``zscore=7.9 where period in [2008, 2010]
and geography_id == 'KEN' (usual range -1.2..1.4)``.

Splits. A numeric column is split at a threshold (``x <= t`` against ``x > t``, over up to 256
candidate thresholds); a categorical column is binarised, one category against the rest
(``categ_split="binarize"``). A split is chosen by its *gain*: the relative reduction in the standard
deviation of a numeric target, or in the Gini impurity of a categorical one, and kept when it exceeds
``min_gain`` and leaves ``min_size_numeric`` (or ``min_size_categ``) rows on both sides. Both children
are tested and grown further, to ``max_depth``. Missing values of a column are left out of the branches
that split on it.

Differences from the reference implementation: the reference chooses splits with an internal
criterion and applies further consistency checks that this version does not, so it can flag or miss
different borderline observations; ``categ_outliers`` and ``numeric_split`` have one setting each here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_MAX_THRESHOLDS = 256


@dataclass
class OutlierTreeResult:
    """Per-row outcome of :func:`outlier_tree`; arrays are aligned with the input rows."""

    flag: np.ndarray  #: bool, whether any column of the row is an outlier
    reason: np.ndarray  #: object, short explanation (``""`` when not flagged)
    target: (
        np.ndarray
    )  #: object, name of the column that is the outlier (``None`` when not flagged)
    score: np.ndarray  #: float, z-value of the outlier (``nan`` when not flagged)
    findings: list[dict] = field(
        default_factory=list
    )  #: every outlier found, with its conditions

    def to_frame(self, index=None) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "outlier": self.flag.astype(np.int8),
                "reason": self.reason,
                "target": self.target,
                "score": self.score,
            },
            index=index,
        )


class _Col:
    """One column, as the tree sees it."""

    def __init__(self, name: str, values: pd.Series, categorical: bool):
        self.name = name
        self.categorical = categorical
        if categorical:
            codes, uniques = pd.factorize(values, sort=True)
            self.codes = codes.astype(np.int64)  # -1 for missing
            self.labels = list(uniques)
            self.nbin = len(uniques)
            self.bin = self.codes
        else:
            x = pd.to_numeric(values, errors="coerce").to_numpy(float).copy()
            x[~np.isfinite(x)] = np.nan
            self.x = x
            ok = x[~np.isnan(x)]
            uniq = np.unique(ok)
            if len(uniq) <= 1:
                self.thr = np.empty(0)
            elif len(uniq) <= _MAX_THRESHOLDS + 1:
                self.thr = uniq[
                    :-1
                ]  # x <= thr[k]; the largest value cannot be a threshold
            else:
                q = np.unique(
                    np.quantile(ok, np.linspace(0, 1, _MAX_THRESHOLDS + 2)[1:-1])
                )
                self.thr = q[q < uniq[-1]]
            self.nbin = len(self.thr) + 1
            self.bin = np.where(
                np.isnan(x), -1, np.searchsorted(self.thr, x, side="left")
            ).astype(np.int64)


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() and abs(v) < 1e15 else f"{v:.3g}"


def _gini(counts: np.ndarray) -> np.ndarray:
    n = counts.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, 1.0 - (counts**2).sum(axis=-1) / (n * n), 0.0)


def _sd(n, s, q):
    with np.errstate(invalid="ignore", divide="ignore"):
        var = q / n - (s / n) ** 2
    return np.sqrt(np.maximum(np.nan_to_num(var), 0.0))


class _Tree:
    def __init__(
        self,
        cols: list[_Col],
        *,
        max_depth,
        min_gain,
        z_norm,
        z_outlier,
        pct_outliers,
        min_size_numeric,
        min_size_categ,
        gain_as_pct,
    ):
        self.cols = cols
        self.max_depth, self.min_gain = max_depth, min_gain
        self.z_norm, self.z_outlier, self.pct = z_norm, z_outlier, pct_outliers
        self.min_num, self.min_cat = min_size_numeric, min_size_categ
        self.gain_as_pct = gain_as_pct
        self.findings: list[dict] = []

    # ---- split search -------------------------------------------------------

    def _best_split(self, t: _Col, c: _Col, idx: np.ndarray, valid: np.ndarray):
        """Best split of rows ``idx`` on column ``c`` for target ``t``: ``(gain, mask_left, desc)`` or None."""
        min_size = self.min_cat if t.categorical else self.min_num
        sel = idx[valid & (c.bin[idx] >= 0)]
        if len(sel) < 2 * min_size or c.nbin < 2:
            return None
        b = c.bin[sel]
        nb = c.nbin
        if t.categorical:
            k = len(t.labels)
            cm = (
                np.bincount(b * k + t.codes[sel], minlength=nb * k)
                .reshape(nb, k)
                .astype(float)
            )
            total = cm.sum(axis=0)
            parent = _gini(total)
            if parent <= 0:
                return None
            if c.categorical:
                left, right = cm, total - cm
            else:
                left = np.cumsum(cm, axis=0)[:-1]
                right = total - left
            nl, nr = left.sum(axis=1), right.sum(axis=1)
            child = (nl * _gini(left) + nr * _gini(right)) / (nl + nr)
        else:
            y = t.x[sel]
            n = len(sel)
            cnt = np.bincount(b, minlength=nb).astype(float)
            s = np.bincount(b, weights=y, minlength=nb)
            q = np.bincount(b, weights=y * y, minlength=nb)
            sd0 = _sd(n, s.sum(), q.sum())
            if sd0 <= 0:
                return None
            parent = sd0
            if c.categorical:
                nl, sl, ql = cnt, s, q
            else:
                nl, sl, ql = np.cumsum(cnt)[:-1], np.cumsum(s)[:-1], np.cumsum(q)[:-1]
            nr, sr, qr = n - nl, s.sum() - sl, q.sum() - ql
            child = (nl * _sd(nl, sl, ql) + nr * _sd(nr, sr, qr)) / n
        gain = parent - child
        if self.gain_as_pct:
            gain = gain / parent
        gain = np.where((nl >= min_size) & (nr >= min_size), gain, -np.inf)
        k = int(np.argmax(gain))
        if not np.isfinite(gain[k]) or gain[k] < self.min_gain:
            return None
        if c.categorical:
            desc = ("cat", c.name, k)
            mask = c.bin[idx] == k
        else:
            desc = ("num", c.name, float(c.thr[k]))
            mask = c.bin[idx] <= k
        return float(gain[k]), mask & (c.bin[idx] >= 0), desc, (c.bin[idx] >= 0) & ~mask

    # ---- outlier tests ------------------------------------------------------

    def _numeric_outliers(self, t: _Col, idx: np.ndarray):
        rows = idx[~np.isnan(t.x[idx])]
        n = len(rows)
        if n < self.min_num:
            return
        order = np.argsort(t.x[rows], kind="stable")
        rows, ys = rows[order], t.x[rows][order]
        cs, cq = (
            np.concatenate([[0.0], np.cumsum(ys)]),
            np.concatenate([[0.0], np.cumsum(ys * ys)]),
        )
        kmax = max(1, min(n // 10, max(3, int(np.ceil(self.pct * n)))))
        for side in ("upper", "lower"):
            for k in range(1, min(kmax, n - 2) + 1):
                if side == "upper":
                    m = n - k  # base is ys[:m]
                    mean, sd = cs[m] / m, float(_sd(m, cs[m], cq[m]))
                    out = ys[m]
                    lo, hi = ys[0], ys[m - 1]
                else:
                    m = n - k  # base is ys[k:]
                    s, q = cs[n] - cs[k], cq[n] - cq[k]
                    mean, sd = s / m, float(_sd(m, s, q))
                    out = ys[k - 1]
                    lo, hi = ys[k], ys[-1]
                if sd <= 0:
                    continue
                z_out, z_near = (
                    abs(out - mean) / sd,
                    max(abs(lo - mean), abs(hi - mean)) / sd,
                )
                if (
                    z_out > self.z_outlier
                    and z_near < self.z_norm
                    and out != (ys[m - 1] if side == "upper" else ys[k])
                ):
                    hit = rows[n - k :] if side == "upper" else rows[:k]
                    yield (
                        hit,
                        ys[n - k :] if side == "upper" else ys[:k],
                        mean,
                        sd,
                        (lo, hi),
                    )
                    break

    def _categorical_outliers(self, t: _Col, idx: np.ndarray):
        rows = idx[t.codes[idx] >= 0]
        n = len(rows)
        if n < self.min_cat:
            return
        cnt = np.bincount(t.codes[rows], minlength=len(t.labels))
        present = np.flatnonzero(cnt)
        if len(present) < 2:
            return
        order = present[np.argsort(cnt[present], kind="stable")]
        cum = np.cumsum(cnt[order]) / n
        ntail = int(np.searchsorted(cum, self.pct, side="right"))
        if ntail == 0 or ntail >= len(order):
            return
        if cnt[order[ntail]] / n < 10 * self.pct:
            return
        tail = order[:ntail]
        yield rows[np.isin(t.codes[rows], tail)], tail, cnt, n

    # ---- recursion ----------------------------------------------------------

    def grow(self, ti: int):
        t = self.cols[ti]
        others = [c for i, c in enumerate(self.cols) if i != ti]
        valid_all = (t.codes >= 0) if t.categorical else ~np.isnan(t.x)
        self._node(t, others, np.flatnonzero(valid_all), valid_all, [], 0)

    def _node(self, t, others, idx, valid_all, path, depth):
        self._test(t, idx, path)
        if depth >= self.max_depth:
            return
        best = None
        for c in others:
            r = self._best_split(t, c, idx, valid_all[idx])
            if r is not None and (best is None or r[0] > best[0]):
                best = r
        if best is None:
            return
        _, left, desc, right = best
        for mask, side in ((left, True), (right, False)):
            sub = idx[mask]
            if len(sub):
                self._node(t, others, sub, valid_all, [*path, (*desc, side)], depth + 1)

    def _conditions(self, path, idx) -> str:
        by_col: dict[str, dict] = {}
        for kind, name, arg, side in path:
            d = by_col.setdefault(name, {"num": False, "eq": None, "ne": []})
            if kind == "num":
                d["num"] = True
            elif side:
                d["eq"] = arg
            else:
                d["ne"].append(arg)
        parts = []
        for name, d in by_col.items():
            col = next(c for c in self.cols if c.name == name)
            if d["num"]:
                v = col.x[idx]
                v = v[~np.isnan(v)]
                parts.append(f"{name} in [{_fmt(v.min())}, {_fmt(v.max())}]")
            elif d["eq"] is not None:
                parts.append(f"{name} == {col.labels[d['eq']]!r}")
            else:
                labs = [col.labels[k] for k in d["ne"]]
                parts.append(
                    f"{name} != {labs[0]!r}"
                    if len(labs) == 1
                    else f"{name} not in {labs!r}"
                )
        return " and ".join(parts)

    def _test(self, t: _Col, idx: np.ndarray, path):
        if t.categorical:
            for rows, tail, cnt, n in self._categorical_outliers(t, idx):
                cond = self._conditions(path, idx)
                usual = t.labels[int(np.argmax(cnt))]
                for r in rows:
                    v = t.labels[t.codes[r]]
                    share = cnt[t.codes[r]] / n
                    why = (
                        f"{t.name}={v!r}"
                        + (f" where {cond}" if cond else "")
                        + f" ({share:.1%} of {n} such rows; usual {usual!r})"
                    )
                    self.findings.append(
                        {
                            "row": int(r),
                            "target": t.name,
                            "value": v,
                            "score": self.z_outlier,
                            "reason": why,
                            "conditions": cond,
                            "depth": len(path),
                        }
                    )
        else:
            for rows, vals, mean, sd, (lo, hi) in self._numeric_outliers(t, idx):
                cond = self._conditions(path, idx)
                for r, v in zip(rows, vals):
                    z = (v - mean) / sd
                    why = (
                        f"{t.name}={_fmt(v)}"
                        + (f" where {cond}" if cond else "")
                        + f" (usual range {_fmt(lo)}..{_fmt(hi)})"
                    )
                    self.findings.append(
                        {
                            "row": int(r),
                            "target": t.name,
                            "value": float(v),
                            "score": float(abs(z)),
                            "reason": why,
                            "conditions": cond,
                            "depth": len(path),
                        }
                    )


def outlier_tree(
    df: pd.DataFrame,
    *,
    columns: list[str] | None = None,
    targets: list[str] | None = None,
    categorical: list[str] | None = None,
    max_depth: int = 4,
    min_gain: float = 0.01,
    z_norm: float = 2.67,
    z_outlier: float = 8.0,
    pct_outliers: float = 0.01,
    min_size_numeric: int = 25,
    min_size_categ: int = 50,
    gain_as_pct: bool = True,
) -> OutlierTreeResult:
    """Find outliers that are unusual given the other columns (Cortes 2020).

    Parameters
    ----------
    df : pd.DataFrame
        One row per observation. Numeric columns are numeric, others (strings, categories,
        booleans) categorical.
    columns : list of str, optional
        Columns to use, as conditions and as targets; default all.
    targets : list of str, optional
        Columns to look for outliers in; default ``columns``.
    categorical : list of str, optional
        Numeric-looking columns to treat as categorical (codes).
    max_depth, min_gain, z_norm, z_outlier, pct_outliers, min_size_numeric, min_size_categ, gain_as_pct :
        As in the R package, with the same defaults; see the module docstring.

    Returns
    -------
    OutlierTreeResult
        ``flag``, ``reason``, ``target`` and ``score`` per row of ``df``; a row with several outliers
        keeps the one with the largest z-value.
    """
    columns = list(columns if columns is not None else df.columns)
    targets = list(targets if targets is not None else columns)
    forced = set(categorical or [])
    cols = []
    for name in columns:
        s = df[name]
        is_cat = (
            name in forced
            or not pd.api.types.is_numeric_dtype(s)
            or pd.api.types.is_bool_dtype(s)
        )
        cols.append(_Col(name, s.reset_index(drop=True), is_cat))
    tree = _Tree(
        cols,
        max_depth=max_depth,
        min_gain=min_gain,
        z_norm=z_norm,
        z_outlier=z_outlier,
        pct_outliers=pct_outliers,
        min_size_numeric=min_size_numeric,
        min_size_categ=min_size_categ,
        gain_as_pct=gain_as_pct,
    )
    for name in targets:
        tree.grow(columns.index(name))
    n = len(df)
    flag = np.zeros(n, dtype=bool)
    reason = np.full(n, "", dtype=object)
    target = np.full(n, None, dtype=object)
    score = np.full(n, np.nan)
    best: dict[int, dict] = {}
    for f in tree.findings:
        cur = best.get(f["row"])
        if cur is None or f["score"] > cur["score"]:
            best[f["row"]] = f
    for r, f in best.items():
        flag[r], reason[r], target[r], score[r] = (
            True,
            f["reason"],
            f["target"],
            f["score"],
        )
    return OutlierTreeResult(flag, reason, target, score, tree.findings)
