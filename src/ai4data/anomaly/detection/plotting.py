"""Plots of one series with its flags (needs matplotlib)."""

from __future__ import annotations

from .schema import (
    GEOGRAPHY_ID,
    INDICATOR_ID,
    IS_IMPUTED,
    OUTLIER_COUNT,
    PERIOD,
    VALUE,
    ZSCORE,
)


def plot_series(result, geography_id: str, indicator_id: str, *, min_count: int = 1, title: str | None = None, figsize=(9, 6)):
    """Value and ``zscore`` of one series; flagged observations are circled, imputed ones are hollow.

    Parameters
    ----------
    result : DetectionResult
    geography_id, indicator_id : str
        The series to draw.
    min_count : int
        Circle observations flagged by at least this many methods.

    Returns
    -------
    matplotlib.figure.Figure
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("plotting needs matplotlib: pip install matplotlib") from e
    t = result.table
    s = t[(t[GEOGRAPHY_ID] == geography_id) & (t[INDICATOR_ID] == indicator_id)].sort_values(PERIOD)
    if s.empty:
        raise ValueError(f"no data for geography {geography_id!r} and indicator {indicator_id!r}")
    x = s[PERIOD].map(lambda p: p.to_timestamp() if hasattr(p, "to_timestamp") else p)
    hit = (s[OUTLIER_COUNT] >= min_count).to_numpy()
    imp = s[IS_IMPUTED].to_numpy()
    fig, (a, b) = plt.subplots(2, 1, figsize=figsize, sharex=True)
    for ax, col, label in ((a, VALUE, "value"), (b, ZSCORE, "zscore")):
        ax.plot(x, s[col], color="#1558d6", alpha=0.35, lw=1.5)
        ax.scatter(x[~imp], s[col][~imp], color="#16191d", s=22, zorder=3, label="observed")
        if imp.any():
            ax.scatter(x[imp], s[col][imp], facecolors="none", edgecolors="#b42318", s=30, zorder=3, label="imputed")
        if hit.any():
            ax.scatter(x[hit], s[col][hit], facecolors="none", edgecolors="#e0b100", s=150, linewidths=2, zorder=4, label=f"flagged by ≥{min_count}")
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    b.axhline(0, color="#8a929a", lw=0.8)
    a.legend(loc="best", frameon=False, fontsize=8)
    a.set_title(title or f"{s['geography_name'].iloc[0]} · {s['indicator_name'].iloc[0]}", fontsize=11, loc="left")
    fig.tight_layout()
    return fig
