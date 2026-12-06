"""Demonstration data and animated pictures for the detection notebook.

Every picture is one SVG that the notebook displays as an HTML output. The animations are SMIL, which is part of
SVG: they loop, need no packages or scripts, and show every element at its final state where animation is not
supported. The colours follow the training sessions: blue for the data, orange for a flag, green and red for a check.

    demo_panel()                        a seeded, fictional panel of indicator series with planted anomalies
    pipeline_diagram()                  the five steps from raw series to a reviewed explanation
    stages(...)                         one series through gap filling, imputation, trend removal and standardising
    imputation_compare(...)             the same gaps filled by several imputation methods
    detector_sweep(...)                 a cursor that moves along one series while each method raises its flags
    capa_view(...)                      the segments CAPA finds in one series
    agreement(...)                      the observations flagged by most methods, with the methods that flag them
    shortlist_bars(...)                 the series to explain, ranked by the size of their flagged observations
    reason_card(...)                    one flagged observation with the conditions that make it unusual
"""

from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
from IPython.display import HTML, display

INK, MUTED, FAINT, LINE, SOFT = "#16191D", "#565F68", "#8A939C", "#E2E5E8", "#EEF2F5"
BLUE, BLUE_SOFT, BLUE_TEXT = "#2A78D6", "#E3EEFA", "#1F5FAE"
ORANGE, ORANGE_SOFT, ORANGE_TEXT = "#EB6834", "#FBE6DC", "#A9431B"
GREEN, GREEN_SOFT, RED, RED_SOFT = "#1A7F37", "#DCF2E3", "#B42318", "#FBE4E1"
SANS = "Helvetica, Arial, sans-serif"
METHOD_COLOUR = {
    "zscore": "#2A78D6",
    "tsoutlier": "#7A4FD0",
    "hampel": "#12857A",
    "capa": "#EB6834",
    "isotree": "#B8860B",
    "outliertree": "#C2185B",
}

# --------------------------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------------------------

_COUNTRIES = {
    "AAA": "Aldoria",
    "BBB": "Brenvale",
    "CCC": "Caldmere",
    "DDD": "Dovenia",
    "EEE": "Estrella",
    "FFF": "Fenmark",
    "GGG": "Garmoor",
    "HHH": "Halvern",
}
_INDICATORS = {
    "SH.MORT.U5": "Under-five mortality rate (per 1,000 live births)",
    "SE.PRM.NENR": "School enrolment, primary (% net)",
    "EG.ELC.ACCS": "Access to electricity (% of population)",
    "SI.POV.HEAD": "Poverty headcount ratio (% of population)",
}


def demo_panel(seed: int = 2026) -> pd.DataFrame:
    """A fictional panel: 4 indicators x 8 countries x 2000-2024, with planted anomalies and gaps.

    The values are generated, not measured. Each series is a trend with noise. About a third of the series get
    one jump (a point anomaly), one run of shifted values (a collective anomaly) or a constant tail, and some have
    missing years, so that every step of the workflow has something to do.
    """
    rng = np.random.default_rng(seed)
    years = np.arange(2000, 2025)
    rows = []
    base = {
        "SH.MORT.U5": (60, -1.6, 1.2),
        "SE.PRM.NENR": (70, 0.7, 1.0),
        "EG.ELC.ACCS": (45, 1.8, 1.0),
        "SI.POV.HEAD": (40, -0.9, 1.1),
    }
    for ind, (level, slope, noise) in base.items():
        for cc, country in _COUNTRIES.items():
            start = level + rng.normal(0, 8)
            y = (
                start
                + slope * (years - years[0]) * rng.uniform(0.6, 1.4)
                + np.cumsum(rng.normal(0, noise * 0.5, len(years)))
                + rng.normal(0, noise, len(years))
            )
            kind = rng.choice(["none", "none", "jump", "run", "tail"])
            if kind == "jump":
                y[rng.integers(5, 20)] += rng.choice([-1, 1]) * rng.uniform(9, 14)
            elif kind == "run":
                s = rng.integers(5, 17)
                y[s : s + 3] += rng.choice([-1, 1]) * 8
            elif kind == "tail":
                y[-4:] = y[-5]
            y = np.clip(y, 0.5, 100)
            keep = np.ones(len(years), bool)
            if rng.random() < 0.5:
                keep[
                    rng.choice(np.arange(3, 22), size=rng.integers(1, 4), replace=False)
                ] = False
            for yr, v, k in zip(years, y, keep):
                if k:
                    rows.append(
                        {
                            "indicator_id": ind,
                            "indicator_name": _INDICATORS[ind],
                            "geography_id": cc,
                            "geography_name": country,
                            "period": int(yr),
                            "value": round(float(v), 2),
                        }
                    )
    # one famous demonstration series, so that the pictures have a recognisable subject
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------------------
# drawing helpers
# --------------------------------------------------------------------------------------------------------------


def _t(x, y, s, size=12.5, fill=INK, weight=400, anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(str(s))}</text>'


def _open(w, h, title, subtitle=""):
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="max-width:100%;height:auto" font-family="{SANS}">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="{LINE}"/>',
        _t(24, 34, title, 16.5, INK, 700),
    ]
    if subtitle:
        p.append(_t(24, 54, subtitle, 12.5, MUTED))
    return p


def _show(display_, w, h, parts):
    display_(HTML("".join(parts) + "</svg>"))


def _appear(inner, start, end, total, fade=0.35):
    """Group visible from `start` to `end` seconds of a loop of `total` seconds."""
    pts = [(0.0, 0.0)]
    if start > 0:
        pts.append((start, 0.0))
    pts.append((start + fade, 1.0))
    if end < total:
        pts += [(end, 1.0), (min(end + fade, total), 0.0), (total, 0.0)]
    else:
        pts.append((total, 1.0))
    keys = [pts[0]]
    for t, v in pts[1:]:
        if t > keys[-1][0] + 1e-9:
            keys.append((t, v))
    kt = ";".join(f"{t / total:.4f}" for t, _ in keys)
    vv = ";".join(f"{v:g}" for _, v in keys)
    return f'<g opacity="1"><animate attributeName="opacity" dur="{total}s" repeatCount="indefinite" keyTimes="{kt}" values="{vv}"/>{inner}</g>'


class _Axes:
    """A plot area with linear scales, light grid lines and tick labels."""

    def __init__(self, x, y, w, h, xs, ylim, xlabel_every=4, ticks=4, fmt="{:.0f}"):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.xs = np.asarray(xs, float)
        lo, hi = ylim
        pad = (hi - lo) * 0.08 or 1.0
        self.lo, self.hi = lo - pad, hi + pad
        self.xlabel_every, self.ticks, self.fmt = xlabel_every, ticks, fmt

    def px(self, v):
        span = (self.xs[-1] - self.xs[0]) or 1.0
        return self.x + (np.asarray(v, float) - self.xs[0]) / span * self.w

    def py(self, v):
        return (
            self.y
            + self.h
            - (np.asarray(v, float) - self.lo) / ((self.hi - self.lo) or 1.0) * self.h
        )

    def frame(self, ylabel=""):
        p = []
        for i in range(self.ticks + 1):
            v = self.lo + (self.hi - self.lo) * i / self.ticks
            y = float(self.py(v))
            p.append(
                f'<line x1="{self.x}" x2="{self.x + self.w}" y1="{y:.1f}" y2="{y:.1f}" stroke="{LINE}" stroke-width="1"/>'
            )
            p.append(_t(self.x - 8, y + 4, self.fmt.format(v), 11, FAINT, anchor="end"))
        for i, xv in enumerate(self.xs):
            if i % self.xlabel_every == 0:
                p.append(
                    _t(
                        float(self.px(xv)),
                        self.y + self.h + 18,
                        int(xv),
                        11,
                        FAINT,
                        anchor="middle",
                    )
                )
        if ylabel:
            p.append(_t(self.x, self.y - 8, ylabel, 11.5, MUTED))
        return p

    def line(self, ys, colour=BLUE, width=2.2, dash=None, draw=None):
        ys = np.asarray(ys, float)
        segs, cur = [], []
        for x, y in zip(self.xs, ys):
            if np.isnan(y):
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append(f"{float(self.px(x)):.1f},{float(self.py(y)):.1f}")
        if cur:
            segs.append(cur)
        out = []
        for s in segs:
            d = "M" + " L".join(s)
            extra = f' stroke-dasharray="{dash}"' if dash else ""
            anim = ""
            if draw is not None:
                begin, dur = draw
                length = max(1, len(s) - 1) * (self.w / max(1, len(self.xs) - 1)) * 1.5
                extra = (
                    f' stroke-dasharray="{length:.0f}" stroke-dashoffset="{length:.0f}"'
                )
                anim = f'<animate attributeName="stroke-dashoffset" from="{length:.0f}" to="0" begin="{begin}s" dur="{dur}s" fill="freeze"/>'
            out.append(
                f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{extra}>{anim}</path>'
            )
        return out

    def dots(self, ys, colour=BLUE, r=3.4, hollow=False, mask=None):
        out = []
        for i, (x, y) in enumerate(zip(self.xs, np.asarray(ys, float))):
            if np.isnan(y) or (mask is not None and not mask[i]):
                continue
            fill = "#ffffff" if hollow else colour
            out.append(
                f'<circle cx="{float(self.px(x)):.1f}" cy="{float(self.py(y)):.1f}" r="{r}" fill="{fill}" stroke="{colour}" stroke-width="1.8"/>'
            )
        return out


def _series(table: pd.DataFrame, indicator_id: str, geography_id: str) -> pd.DataFrame:
    s = table[
        (table["indicator_id"] == indicator_id)
        & (table["geography_id"] == geography_id)
    ]
    return s.sort_values("period").reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------------
# pictures
# --------------------------------------------------------------------------------------------------------------


def pipeline_diagram(show=display):
    """The five steps, lit one after the other, with the object each step hands to the next."""
    steps = [
        ("Prepare", "fill gaps, impute,\nremove the trend", "z-scores", BLUE),
        ("Detect", "five methods read\nthe z-scores", "flags per method", BLUE),
        (
            "Shortlist",
            "series flagged by\nthree methods or more",
            "series to explain",
            ORANGE,
        ),
        (
            "Explain",
            "a language model reads\nthe window of years",
            "explanations",
            ORANGE,
        ),
        ("Review", "a person accepts,\nrejects or edits", "a decision", GREEN),
    ]
    w, h = 900, 232
    total = 12.5
    p = _open(
        w,
        h,
        "From a table of indicator series to a reviewed explanation",
        "Detection is the new first half; explanation and review already existed.",
    )
    bx, by, bw, bh, gap = 24, 92, 150, 86, 24
    for i, (name, what, out, colour) in enumerate(steps):
        x = bx + i * (bw + gap)
        on = 0.4 + i * 2.2
        p.append(
            f'<rect x="{x}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#ffffff" stroke="{LINE}" stroke-width="1.5"/>'
        )
        p.append(_t(x + bw / 2, by + 30, name, 15, INK, 700, "middle"))
        for j, ln in enumerate(what.split("\n")):
            p.append(_t(x + bw / 2, by + 52 + 15 * j, ln, 11.5, MUTED, anchor="middle"))
        lit = (
            f'<rect x="{x}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="{colour}" fill-opacity="0.12" stroke="{colour}" stroke-width="2.5"/>'
            + _t(x + bw / 2, by + bh + 28, out, 12.5, colour, 700, "middle")
        )
        p.append(_appear(lit, on, on + 2.0, total))
        if i < len(steps) - 1:
            ax = x + bw + 3
            p.append(
                f'<path d="M{ax},{by + bh / 2} l{gap - 6},0" stroke="{FAINT}" stroke-width="2" marker-end="url(#ar)" fill="none"/>'
            )
    p.insert(
        1,
        f'<defs><marker id="ar" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{FAINT}"/></marker></defs>',
    )
    p.append(_t(24, 210, "ai4data.anomaly.detection", 12, BLUE_TEXT, 700))
    p.append(
        _t(
            24 + 3 * (bw + gap) - 6,
            210,
            "ai4data.anomaly.explanation",
            12,
            ORANGE_TEXT,
            700,
        )
    )
    _show(show, w, h, p)


def stages(
    prepared: pd.DataFrame,
    raw: pd.DataFrame,
    indicator_id: str,
    geography_id: str,
    show=display,
):
    """One series, four views in turn: as observed, after imputation, with its trend, and as z-scores.

    `prepared` is the output of ``normalize(..., keep_decomposition=True)``; `raw` the table before it.
    """
    s = _series(prepared, indicator_id, geography_id)
    r = _series(raw, indicator_id, geography_id)
    years = s["period"].to_numpy()
    observed = r.set_index("period")["value"].reindex(years).to_numpy()
    filled, trend, z = (
        s["value"].to_numpy(),
        s["trend"].to_numpy(),
        s["zscore"].to_numpy(),
    )
    imputed = s["is_imputed"].to_numpy()
    name = f"{s['indicator_name'].iloc[0]} · {s['geography_name'].iloc[0]}"
    w, h, total = 860, 360, 20.0
    p = _open(w, h, name, "")
    ax_v = _Axes(70, 96, 740, 200, years, (np.nanmin(filled), np.nanmax(filled)))
    ax_z = _Axes(70, 96, 740, 200, years, (np.nanmin(z), np.nanmax(z)), fmt="{:.1f}")
    phases = [
        (
            "1 · The series as observed",
            "Years with no value leave gaps in the line.",
            ax_v,
            lambda a: a.line(observed) + a.dots(observed),
            (0.0, 5.0),
        ),
        (
            "2 · Missing years imputed",
            "Interpolated values (hollow) are flagged in is_imputed and never reported as anomalies.",
            ax_v,
            lambda a: (
                a.line(filled, BLUE, 1.6)
                + a.dots(filled, BLUE, mask=~imputed)
                + a.dots(filled, ORANGE, hollow=True, mask=imputed, r=4.4)
            ),
            (5.0, 10.0),
        ),
        (
            "3 · The trend removed",
            "The smooth curve is the trend; what is left over is the remainder.",
            ax_v,
            lambda a: (
                a.line(filled, FAINT, 1.4, dash="4 4")
                + a.dots(filled, FAINT, 2.6)
                + a.line(trend, ORANGE, 3.2, draw=(10.2, 2.0))
            ),
            (10.0, 15.0),
        ),
        (
            "4 · Standardised to z-scores",
            "Every series now has mean 0 and standard deviation 1, so one threshold fits all of them.",
            ax_z,
            lambda a: (
                a.line(z, BLUE, 2.2)
                + a.dots(z, BLUE, 3.2)
                + [
                    f'<line x1="{a.x}" x2="{a.x + a.w}" y1="{float(a.py(0)):.1f}" y2="{float(a.py(0)):.1f}" stroke="{INK}" stroke-width="1.2"/>'
                ]
            ),
            (15.0, 20.0),
        ),
    ]
    for title, note, ax, draw, (a, b) in phases:
        inner = (
            "".join(ax.frame("z-score" if ax is ax_z else "value"))
            + "".join(draw(ax))
            + _t(24, 54, title, 13.5, INK, 700)
            + _t(24, 74, note, 12, MUTED)
        )
        p.append(_appear(inner, a, b, total, fade=0.4))
    for i, (title, *_rest) in enumerate(phases):
        p.append(
            f'<circle cx="{w / 2 - 36 + i * 24}" cy="{h - 22}" r="4" fill="{LINE}"/>'
        )
        p.append(
            _appear(
                f'<circle cx="{w / 2 - 36 + i * 24}" cy="{h - 22}" r="4.5" fill="{BLUE}"/>',
                phases[i][4][0],
                phases[i][4][1],
                total,
                0.1,
            )
        )
    _show(show, w, h, p)


def imputation_compare(
    years,
    observed,
    filled_by_method: dict[str, np.ndarray],
    title="The same gaps, filled in different ways",
    show=display,
):
    """The observed series with each method's fill drawn in turn over the missing years."""
    years = np.asarray(years)
    observed = np.asarray(observed, float)
    w, h = 860, 360
    all_v = np.concatenate(
        [observed[~np.isnan(observed)]]
        + [np.asarray(v, float) for v in filled_by_method.values()]
    )
    ax = _Axes(70, 90, 740, 190, years, (np.nanmin(all_v), np.nanmax(all_v)))
    p = _open(
        w,
        h,
        title,
        "Observed values are blue dots; each method draws its fill over the gaps in turn.",
    )
    p += ax.frame("value")
    p += ax.line(observed, "#B9C2CB", 1.4, dash="3 4") + ax.dots(observed, BLUE)
    palette = ["#EB6834", "#12857A", "#7A4FD0", "#B8860B", "#C2185B"]
    total = 3.2 * len(filled_by_method) + 1.6
    for i, (m, v) in enumerate(filled_by_method.items()):
        c = palette[i % len(palette)]
        v = np.asarray(v, float)
        miss = np.isnan(observed)
        near = miss | np.roll(miss, 1) | np.roll(miss, -1)
        shown = np.where(near, v, np.nan)
        inner = "".join(
            ax.line(shown, c, 3.0) + ax.dots(v, c, hollow=True, r=4.4, mask=miss)
        )
        inner += (
            f'<rect x="{70}" y="{h - 34}" width="14" height="14" rx="3" fill="{c}"/>'
            + _t(92, h - 22, m, 13, INK, 700)
        )
        p.append(_appear(inner, 0.4 + 3.2 * i, 0.4 + 3.2 * i + 3.0, total))
    _show(show, w, h, p)


def detector_sweep(
    detected: pd.DataFrame,
    indicator_id: str,
    geography_id: str,
    methods=None,
    show=display,
):
    """A cursor moves along one series; each method raises a flag when the cursor reaches a year it flags."""
    s = _series(detected, indicator_id, geography_id)
    methods = list(
        methods
        or [
            c[len("outlier_") :]
            for c in s.columns
            if c.startswith("outlier_") and c != "outlier_count"
        ]
    )
    years, z = s["period"].to_numpy(), s["zscore"].to_numpy()
    w = 860
    top, ph = 84, 190
    row = 24
    h = top + ph + 54 + row * len(methods) + 18
    total = 14.0
    sweep = 10.0
    ax = _Axes(130, top, 690, ph, years, (np.nanmin(z), np.nanmax(z)), fmt="{:.1f}")
    name = f"{s['indicator_name'].iloc[0]} · {s['geography_name'].iloc[0]}"
    p = _open(
        w,
        h,
        name,
        "Every method reads the same z-scores. A flag appears when the cursor reaches the year that a method flags.",
    )
    p += ax.frame("z-score")
    p += ax.line(z, BLUE, 2.2) + ax.dots(z, BLUE, 3.0)
    ymid = float(ax.py(0))
    p.append(
        f'<line x1="{ax.x}" x2="{ax.x + ax.w}" y1="{ymid:.1f}" y2="{ymid:.1f}" stroke="{INK}" stroke-width="1"/>'
    )
    base = top + ph + 40
    for k, m in enumerate(methods):
        y = base + k * row
        c = METHOD_COLOUR.get(m, ORANGE)
        p.append(_t(ax.x - 12, y + 5, m, 12.5, c, 700, "end"))
        p.append(
            f'<line x1="{ax.x}" x2="{ax.x + ax.w}" y1="{y}" y2="{y}" stroke="{LINE}"/>'
        )
        flags = s[f"outlier_{m}"].to_numpy().astype(bool)
        for i in np.flatnonzero(flags):
            x = float(ax.px(years[i]))
            at = 0.5 + sweep * i / max(1, len(years) - 1)
            mark = f'<circle cx="{x:.1f}" cy="{y}" r="7" fill="{c}"/>'
            ring = (
                f'<circle cx="{x:.1f}" cy="{float(ax.py(z[i])):.1f}" r="9" fill="none" stroke="{c}" stroke-width="2.2"/>'
                if not np.isnan(z[i])
                else ""
            )
            p.append(_appear(mark + ring, at, total - 1.2, total, 0.2))
    x0, x1 = float(ax.px(years[0])), float(ax.px(years[-1]))
    cursor = (
        f'<g><line x1="0" x2="0" y1="{top - 6}" y2="{base + row * len(methods) - 12}" stroke="{INK}" stroke-width="1.6" stroke-dasharray="3 3"/>'
        f'<animateTransform attributeName="transform" type="translate" dur="{total}s" repeatCount="indefinite" '
        f'keyTimes="0;{0.5 / total:.4f};{(0.5 + sweep) / total:.4f};1" values="{x0:.1f} 0;{x0:.1f} 0;{x1:.1f} 0;{x1:.1f} 0"/></g>'
    )
    p.append(cursor)
    _show(show, w, h, p)


def capa_view(
    detected: pd.DataFrame, indicator_id: str, geography_id: str, show=display
):
    """The z-scores of one series with the collective and point anomalies that CAPA finds."""
    s = _series(detected, indicator_id, geography_id)
    years, z = s["period"].to_numpy(), s["zscore"].to_numpy()
    kind = s["capa_type"].to_numpy()
    w, h = 860, 330
    ax = _Axes(70, 90, 740, 190, years, (np.nanmin(z), np.nanmax(z)), fmt="{:.1f}")
    name = f"{s['indicator_name'].iloc[0]} · {s['geography_name'].iloc[0]}"
    p = _open(
        w,
        h,
        name,
        "CAPA looks for runs with their own mean and variance (collective) and for single values that are too far out (point).",
    )
    p += ax.frame("z-score")
    ymid = float(ax.py(0))
    p.append(
        f'<line x1="{ax.x}" x2="{ax.x + ax.w}" y1="{ymid:.1f}" y2="{ymid:.1f}" stroke="{INK}" stroke-width="1"/>'
    )
    # runs of collective flags
    i = 0
    n = len(years)
    step = ax.w / max(1, n - 1)
    while i < n:
        if kind[i] == "collective":
            j = i
            while j + 1 < n and kind[j + 1] == "collective":
                j += 1
            x = float(ax.px(years[i])) - step / 2
            ww = float(ax.px(years[j])) - float(ax.px(years[i])) + step
            band = (
                f'<rect x="{x:.1f}" y="{ax.y}" width="{ww:.1f}" height="{ax.h}" fill="{ORANGE}" fill-opacity="0.16">'
                f'<animate attributeName="opacity" from="0" to="1" begin="1.2s" dur="0.8s" fill="freeze"/></rect>'
            )
            p.append(band)
            p.append(
                _t(
                    x + ww / 2,
                    ax.y + 14,
                    f"collective {int(years[i])}–{int(years[j])}",
                    11,
                    ORANGE_TEXT,
                    700,
                    "middle",
                )
            )
            i = j + 1
        else:
            i += 1
    p += ax.line(z, BLUE, 2.2) + ax.dots(z, BLUE, 3.0)
    for i in np.flatnonzero(kind == "point"):
        cx, cy = float(ax.px(years[i])), float(ax.py(z[i]))
        p.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="none" stroke="{RED}" stroke-width="2.4"><animate attributeName="r" from="3" to="11" begin="2.4s" dur="0.6s" fill="freeze"/></circle>'
        )
        p.append(_t(cx, cy - 16, f"point {int(years[i])}", 11, RED, 700, "middle"))
    _show(show, w, h, p)


def agreement(detected: pd.DataFrame, methods=None, top: int = 12, show=display):
    """The observations flagged by the most methods: one row each, with a dot for every method that flags it."""
    methods = list(
        methods
        or [
            c[len("outlier_") :]
            for c in detected.columns
            if c.startswith("outlier_") and c != "outlier_count"
        ]
    )
    f = (
        detected[(detected["outlier_count"] > 0) & ~detected["is_imputed"]]
        .sort_values(["outlier_count", "anomaly_score"], ascending=False)
        .head(top)
    )
    w, rowh, left = 860, 30, 360
    h = 96 + rowh * len(f) + 26
    p = _open(
        w,
        h,
        "Where the methods agree",
        "The more methods flag an observation, the more likely it is a real anomaly. Observations flagged by three or more are explained.",
    )
    colx = {m: left + 50 + i * 74 for i, m in enumerate(methods)}
    for m in methods:
        p.append(_t(colx[m], 84, m, 11.5, METHOD_COLOUR.get(m, ORANGE), 700, "middle"))
    for r, (_, row) in enumerate(f.iterrows()):
        y = 100 + r * rowh
        label = (
            f"{row['geography_name']} · {int(row['period'])} · {row['indicator_id']}"
        )
        explained = row["outlier_count"] >= 3
        inner = f'<rect x="16" y="{y - 4}" width="{w - 32}" height="{rowh - 4}" rx="6" fill="{ORANGE_SOFT if explained else SOFT}"/>'
        inner += _t(28, y + 15, label, 12.5, INK, 600 if explained else 400)
        inner += _t(
            left - 4, y + 15, f"{row['anomaly_score']:.1f}σ", 12, MUTED, anchor="end"
        )
        for m in methods:
            if row[f"outlier_{m}"]:
                inner += f'<circle cx="{colx[m]}" cy="{y + 11}" r="7" fill="{METHOD_COLOUR.get(m, ORANGE)}"/>'
            else:
                inner += f'<circle cx="{colx[m]}" cy="{y + 11}" r="3" fill="{LINE}"/>'
        inner += _t(
            w - 28,
            y + 15,
            f"{int(row['outlier_count'])} of {len(methods)}",
            12.5,
            ORANGE_TEXT if explained else MUTED,
            700,
            "end",
        )
        p.append(
            f'<g opacity="0"><animate attributeName="opacity" from="0" to="1" begin="{0.15 * r:.2f}s" dur="0.4s" fill="freeze"/>{inner}</g>'
        )
    _show(show, w, h, p)


def shortlist_bars(
    shortlist: pd.DataFrame, names: dict[str, str], top: int = 10, show=display
):
    """The series to explain, as bars that grow: the sum of |z| over their flagged observations."""
    s = shortlist.head(top).reset_index(drop=True)
    w, rowh, left = 860, 32, 330
    h = 90 + rowh * len(s) + 20
    p = _open(
        w,
        h,
        "Series to explain",
        "Ranked by the summed size of their flagged observations, imputed values left out.",
    )
    scale = float(s["anomaly_score"].max()) or 1.0
    for i, row in s.iterrows():
        y = 76 + i * rowh
        p.append(
            _t(
                left - 12,
                y + 17,
                f"{names.get(row['geography_id'], row['geography_id'])} · {row['indicator_id']}",
                12.5,
                INK,
                anchor="end",
            )
        )
        bw = 440 * row["anomaly_score"] / scale
        p.append(
            f'<rect x="{left}" y="{y + 3}" width="{max(bw, 2):.1f}" height="20" rx="4" fill="{ORANGE if i == 0 else BLUE}"><animate attributeName="width" from="0" to="{max(bw, 2):.1f}" begin="{0.12 * i:.2f}s" dur="0.6s" fill="freeze"/></rect>'
        )
        p.append(
            _t(left + bw + 8, y + 18, f"{row['anomaly_score']:.1f}", 12.5, INK, 700)
        )
    _show(show, w, h, p)


def reason_card(
    window: pd.DataFrame,
    flagged_period: int,
    reason: str,
    title: str = "",
    context: pd.DataFrame | None = None,
    show=display,
):
    """A short window of a series with the flagged year highlighted and the conditions that make it unusual.

    `context` holds the same window of other series (columns ``geography_id``, ``period``, ``value``); they are drawn in grey.
    """
    years, v = window["period"].to_numpy(), window["value"].to_numpy(float)
    w, h = 860, 300
    lo, hi = v.min(), v.max()
    if context is not None and len(context):
        lo, hi = min(lo, context["value"].min()), max(hi, context["value"].max())
    ax = _Axes(70, 110, 740, 130, years, (lo, hi), xlabel_every=1)
    p = _open(w, h, title or "Why this value is unusual", "")
    p.append(
        f'<rect x="24" y="48" width="{w - 48}" height="40" rx="8" fill="{ORANGE_SOFT}"/>'
    )
    p.append(_t(40, 73, reason, 13, ORANGE_TEXT, 600))
    p += ax.frame("value")
    if context is not None:
        for _, g in context.groupby("geography_id"):
            p += ax.line(
                g.set_index("period")["value"].reindex(years).to_numpy(float),
                "#C9D0D6",
                1.2,
            )
        p.append(
            _t(
                ax.x + ax.w,
                ax.y - 8,
                "grey: the other countries",
                11.5,
                FAINT,
                anchor="end",
            )
        )
    p += ax.line(v, BLUE, 2.4) + ax.dots(v, BLUE, 3.6)
    i = int(np.flatnonzero(years == flagged_period)[0])
    cx, cy = float(ax.px(years[i])), float(ax.py(v[i]))
    p.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="none" stroke="{ORANGE}" stroke-width="2.6"><animate attributeName="r" values="5;14;5" dur="2.4s" repeatCount="indefinite"/></circle>'
    )
    _show(show, w, h, p)


def shock_panel(seed: int = 7) -> pd.DataFrame:
    """A fictional panel for outlier trees: 40 countries share a 2009 shock in one indicator, and two do not.

    A method that reads each series alone sees the shock as an anomaly in every country, and sees nothing in the
    two countries that stayed on trend. An outlier tree conditions on the year, so the two that did not move are
    the unusual ones.
    """
    rng = np.random.default_rng(seed)
    years = np.arange(2000, 2025)
    rows = []
    for k in range(40):
        y = (
            50
            + 0.8 * (years - 2000)
            + np.cumsum(rng.normal(0, 0.4, len(years)))
            + rng.normal(0, 0.7, len(years))
        )
        if k not in (11, 27):
            y[years == 2009] -= 9
        for yr, v in zip(years, y):
            rows.append(
                {
                    "indicator_id": "NY.GDP.PCAP.KD.ZG",
                    "indicator_name": "GDP per capita index (fictional)",
                    "geography_id": f"S{k:02d}",
                    "geography_name": f"Shockland {k:02d}",
                    "period": int(yr),
                    "value": round(float(v), 2),
                }
            )
    return pd.DataFrame(rows)
