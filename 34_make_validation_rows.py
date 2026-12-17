#!/usr/bin/env python3
"""The ten redesigned pairs as three horizontal panels with the replicates.

    validation_row_1_per_mL     plasmid DNA per mL of culture
    validation_row_2_density    culture density at harvest
    validation_row_3_per_OD     plasmid DNA per OD600

Together 180 mm. Place at 100%.

Why horizontal, and why the replicates are on the page
-----------------------------------------------------
Ten four-digit construct numbers do not fit on a vertical bar chart's x axis
at a readable size. On the y axis they fit with room to spare, and the three
panels then share one set of row labels printed once.

Each bar is the mean of the three matched replicate ratios and the three
ratios are drawn on top of it. Three replicates is few enough that the
reader should see them rather than a summary of them. Where the dots are
tight, as in 796 and 1564, the mean means something; where they are spread
over a hundred points, as in 1276 and 1303, it does not, and no error bar
communicates that as directly as the dots themselves.

All three panels, on purpose
----------------------------
Yield per mL is the product of culture density and yield per OD600, so the
middle panel is derivable from the other two. It is still worth the space,
because the question the figure has to answer is how much of the yield gain is
extra biomass and how much is extra plasmid per cell. Showing the product and
both of its factors answers it directly.

What was cut from the version this is based on
----------------------------------------------
Direction was encoded three times over, in the bar colour, the dot colour and
a footer arrow under every panel. It is now in the bar colour only, with the
zero line to read it against. The unexplained tick mark on each bar is gone.
Row labels, the axis label and the arrow appear once, on the first panel,
rather than three times.
"""

import sys
from pathlib import Path

import matplotlib
try:
    from IPython.display import display as _display
except Exception:
    _display = None
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from figure_panels import BLUE, INK, MID, REP, find

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
OUT = HERE / "part_row"
OUT.mkdir(exist_ok=True)

DPI = 600
PAGE = 180 / 25.4
LEFT_FIRST, LEFT_REST, RIGHT = 0.62, 0.14, 0.10
# A SQUARE plot area, set here rather than derived from the page width. Two
# square panels come to 120 mm, which leaves 60 mm in the row for the
# composition table, so D and E can sit side by side with their plasmid rows
# aligned. Deriving the width from 180 mm gave a 3.1 x 2.0 in letterbox.
PLOT_W = PLOT_H = 1.88
BOTTOM, TOP = 0.46, 0.40
CANVAS_H = PLOT_H + BOTTOM + TOP
LAB, TICK, NAME, TTL, SUB = 6.8, 6.0, 6.0, 7.2, 6.2
GRID = dict(linestyle="-", linewidth=0.7, color="#E3E6EA")
# Pale bars, saturated dots, in the same red and blue as the profile panel:
# red is the original winning, blue is the redesign winning.
BAR_UP, BAR_DOWN = "#AFC9DF", "#EBC4B6"
DOT_UP, DOT_DOWN = "#4A7FAE", "#C0563A"
TICK_STEP = 50
NAME_OUT = "validation_panel_E"

COLS = [("per_mL", "yield_ug_per_ml",
         "Plasmid DNA per mL of culture"),
        ("per_OD", "yield_per_od",
         "Plasmid DNA per OD$_{600}$")]
# Culture density is computed and printed for the legend, but NOT plotted.
# Yield per mL = yield per OD600 x OD600, which add exactly in log space, so
# any two of the three panels determine the third and a density panel carries
# no information the other two do not already contain. The two kept are the
# two that answer different questions: what a prep returns, and whether each
# cell carries more plasmid.
DENSITY = ("harvest_od600", "culture density at harvest")

N = len(COLS)
W_FIRST = LEFT_FIRST + PLOT_W + RIGHT
W_REST = LEFT_REST + PLOT_W + RIGHT

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": "white"})


def per_replicate(d, col):
    """The three matched replicate ratios per pair, as percentages."""
    out = {}
    for p, g in d.groupby("pair"):
        a = g[g["arm"] == "Original"].set_index("replicate")[col]
        b = g[g["arm"] == "Redesign"].set_index("replicate")[col]
        reps = sorted(set(a.index) & set(b.index))
        out[p] = np.array([(b[k] / a[k] - 1) * 100 for k in reps])
    return out


def geomean(v):
    """Geometric mean of ratios given as percentage changes, back in %.

    GEOMETRIC, not arithmetic. These are ratios, so the arithmetic mean of
    them is biased upward by Jensen's inequality, and badly so when the
    replicates are spread: a pair whose three runs give +10%, +50% and +220%
    averages to +93% arithmetically and +65% geometrically.

    This is not a style preference. Averaging the ratios arithmetically put
    the headline at +60% when the manuscript, the deposited per-pair table
    and the unpaired estimate all say +55%, and it moved yield per OD600
    from P = 0.048 to P = 0.031, which flattered the weakest result in the
    experiment. The geometric mean reproduces the deposited table exactly.
    """
    return (2 ** np.mean(np.log2(1 + np.asarray(v) / 100)) - 1) * 100


def main():
    # Through find(), not HERE, so the script runs from a deposited tree
    # where the data sits in a sibling folder rather than beside it.
    d = pd.read_csv(find("validation_yield_replicates.csv"))
    # Older copies of this table carried a used column, because a fourth
    # plate was listed in it. That plate is not a biological replicate of
    # this experiment and is no longer written, so the column is optional.
    if "used" in d.columns:
        d = d[d["used"]] if d["used"].dtype == bool else \
            d[d["used"].astype(str).str.lower().isin(["true", "1", "yes"])]
    d["pair"] = d["pair"].astype(str)

    reps = {c: per_replicate(d, c) for _, c, _ in COLS}
    means = {c: {p: geomean(v) for p, v in reps[c].items()}
             for _, c, _ in COLS}
    order = sorted(means["yield_ug_per_ml"],
                   key=lambda p: -means["yield_ug_per_ml"][p])
    ys = np.arange(len(order))[::-1]
    # One scale for both panels, rounded out to whole ticks, so the two are
    # the same shape AND the same scale and can be read against each other.
    every = np.concatenate([v for s in reps.values() for v in s.values()])
    global XLO, XHI
    XLO = np.floor(every.min() / TICK_STEP - 0.35) * TICK_STEP
    XHI = np.ceil(every.max() / TICK_STEP + 0.35) * TICK_STEP
    print("Validation, ten pairs, three matched replicates each")
    print(f"   shared scale {XLO:+.0f} to {XHI:+.0f}%, ticks every "
          f"{TICK_STEP}%")

    # The density number for the legend, since it has no panel of its own.
    dm = np.array([geomean(v)
                   for v in per_replicate(d, DENSITY[0]).values()])
    dl = np.log2(1 + dm / 100)
    dci = stats.t.interval(0.95, len(dl) - 1, dl.mean(), stats.sem(dl))
    print(f"   for the legend, {DENSITY[1]} "
          f"{(2 ** dl.mean() - 1) * 100:+.0f}% "
          f"[{(2 ** dci[0] - 1) * 100:+.0f},{(2 ** dci[1] - 1) * 100:+.0f}]  "
          f"P {stats.ttest_1samp(dl, 0).pvalue:.4f}  "
          f"{(dm > 0).sum()}/{len(dm)} up, not plotted")

    # ONE figure holding both panels, not a file each. The other exports in
    # this folder are split so they can be dropped into different slots of a
    # 180 mm row, but these two are always used together and always in this
    # order, so splitting them only moved assembly work into Illustrator.
    CW = W_FIRST + W_REST
    fig = plt.figure(figsize=(CW, CANVAS_H))

    for i, (name, col, title) in enumerate(COLS):
        first = i == 0
        x0 = LEFT_FIRST if first else W_FIRST + LEFT_REST
        ax = fig.add_axes([x0 / CW, BOTTOM / CANVAS_H, PLOT_W / CW,
                           PLOT_H / CANVAS_H])
        m = np.array([means[col][p] for p in order])

        # ys counts DOWN the page, so the row for a pair is at
        # len(order) - 1 - its index in order, not at the index itself.
        yrep = len(order) - 1 - order.index(REP)
        ax.axhspan(yrep - 0.5, yrep + 0.5, color="#F3F5F8", lw=0, zorder=1)
        ax.barh(ys, m, height=0.62, zorder=3, edgecolor="none",
                color=[BAR_UP if v > 0 else BAR_DOWN for v in m])
        # Each replicate in the colour of whichever construct won it, so a
        # pair that is up on average but had one replicate go the other way
        # shows that rather than hiding it under one colour.
        for y, p in zip(ys, order):
            v = reps[col][p]
            for u in v:
                ax.plot([u], [y], "o", ms=3.0,
                        color=DOT_UP if u > 0 else DOT_DOWN,
                        mec="white", mew=0.4, zorder=5)
        ax.axvline(0, color=INK, lw=0.8, zorder=4)
        ax.set_yticks(ys)
        ax.set_yticklabels(order if first else [], fontsize=NAME)
        if first:
            for t in ax.get_yticklabels():
                if t.get_text() == REP:
                    t.set_fontweight("bold")
            ax.set_ylabel("Plasmid pair", fontsize=LAB, labelpad=3)
        # BOTH panels get the x-axis label. They are separate files that may
        # end up anywhere in the layout, and an unlabelled axis of bare
        # numbers is not something a reader should have to source from its
        # neighbour.
        ax.set_xlabel("Change in yield relative to original (%)",
                      fontsize=LAB, labelpad=2)
        ax.set_ylim(-0.6, len(order) - 0.4)
        # One shared scale across both panels, and ticks every 50 rather than
        # an automatic locator, which chose 0, 100, 200 and gave a reader
        # three gridlines to place twenty points against.
        ax.set_xlim(XLO, XHI)
        ax.xaxis.set_major_locator(
            matplotlib.ticker.MultipleLocator(TICK_STEP))

        # The pooled result, in the subtitle, where the reader looks first.
        v = np.array([means[col][p] for p in order])
        lv = np.log2(1 + v / 100)
        ci = stats.t.interval(0.95, len(lv) - 1, lv.mean(), stats.sem(lv))
        P = stats.ttest_1samp(lv, 0).pvalue
        pct = (2 ** lv.mean() - 1) * 100
        ax.set_title(title, fontsize=TTL, loc="left", pad=13, color=INK)
        ax.text(0.0, 1.015, f"{pct:+.0f}% across the ten pairs, "
                + (f"P = {P:.3f}" if P >= 0.001 else "P < 0.001"),
                transform=ax.transAxes, ha="left", va="bottom", fontsize=SUB,
                color="#3d444c")
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", **GRID)
        ax.tick_params(length=2.6, top=False, right=False, labelsize=TICK)

        print(f"   {title:<34} {pct:+5.1f}% "
              f"[{(2 ** ci[0] - 1) * 100:+.0f},"
              f"{(2 ** ci[1] - 1) * 100:+.0f}]  P {P:.4f}  "
              f"{(v > 0).sum()}/{len(v)} up")

    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{NAME_OUT}.{ext}", dpi=DPI, facecolor="white")
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)

    print(f"\n   {NAME_OUT}  {CW:.3f} x {CANVAS_H:.2f} in = "
          f"{CW * 25.4:.0f} x {CANVAS_H * 25.4:.0f} mm, one file")
    print("written to", OUT)


if __name__ == "__main__":
    main()
