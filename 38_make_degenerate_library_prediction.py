#!/usr/bin/env python3
"""Figure S13. Prediction of relative propagation in the degenerate library.

Self contained. Every number is in this file, so it reads nothing and runs
anywhere with numpy and matplotlib.

    python make_degenerate_library_prediction.py

Writes S13_degenerate_library.svg, .png and .pdf at 600 dpi beside itself and
prints every value it plots.

  A  the U-Net against three sequence baselines, five-fold
  B  the same held-out predictions rescored on Start-count subsets, with
     replicate agreement recalculated inside each subset
  C  ranking inside the lowest 10% and 20% of measured scores
  D  fresh models trained at five library sizes, three seeds

The dotted line is replicate LFC agreement, the Spearman correlation between
the two LFC measurements taken against the shared Start sample. It is computed
three different ways. A uses the whole library, the same number as the Fig.
S10A scatter. B recalculates it inside each subset. D recalculates it on the
24,701 held-out test inserts. A and D both round to 0.75 and are not the same
quantity.

Sources. A, B and C come from the consistent saved evaluator
(benchmark_values.json, measurement_statistics.json). D comes from the fifteen
training runs in learning_curve_runs.csv.
"""

from pathlib import Path

import matplotlib
try:
    from IPython.display import display as _display
except Exception:
    _display = None
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()

DPI = 600

# ------------------------------------------------------------------ data --
# A, per-fold Spearman on the 123,504 variant library
FOLDS = {
    "U-Net":            [0.5865, 0.5784, 0.5768, 0.5853, 0.5732],
    "4-mer ridge":      [0.525212, 0.516395, 0.511647, 0.515678, 0.512086],
    "6-mer ridge":      [0.520057, 0.511357, 0.504439, 0.509890, 0.508066],
    "Annotation ridge": [0.319316, 0.314617, 0.316275, 0.321143, 0.317280],
}

# B, (min Start count, n kept, U-Net, 4-mer ridge, Annotation ridge).
# The thresholds are the minimum, median, 75th and 90th percentiles of Start
# count, so the first row is the whole library rather than a real filter.
SUBSETS = [(5, 123504, 0.580, 0.516, 0.318),
           (134, 62117, 0.677, 0.597, 0.339),
           (249, 30919, 0.683, 0.600, 0.310),
           (395, 12425, 0.672, 0.583, 0.277)]
SUBSET_LABELS = ["All", "Top 50%", "Top 25%", "Top 10%"]
REP_SUBSET = [0.7491, 0.7090, 0.6862, 0.6716]   # recalculated per subset
REP_ALL = 0.7491                                 # whole library, Fig. S10A
REP_TEST = 0.7459                                # the 24,701 test inserts

# C, (fraction, n, U-Net, 4-mer ridge, Annotation ridge)
TAILS = [(0.10, 12351, -0.021, -0.017, -0.010),
         (0.20, 24701, 0.153, 0.122, 0.064)]

# D, (inserts trained on, U-Net mean, SD, ridge mean, SD) over three seeds
CURVE = [(1000, 0.4722, 0.0188, 0.4150, 0.0093),
         (5000, 0.5323, 0.0016, 0.4814, 0.0046),
         (25000, 0.5750, 0.0026, 0.5164, 0.0006),
         (50000, 0.5817, 0.0016, 0.5218, 0.0001),
         (88923, 0.5841, 0.0019, 0.5247, 0.0000)]
CURVE_LABELS = ["1k", "5k", "25k", "50k", "89k"]
SEEDS = 3

# ----------------------------------------------------------------- style --
INK, BLUE, GREY = "#1f2328", "#5B8DB8", "#B8BEC5"
MID, DARK = "#8E96A0", "#5C6671"
GRID = dict(linestyle="-", linewidth=0.7, alpha=1.0, color="#E3E6EA")
RHO = "$\\rho$"
# The convention the other supplementary figures use. bar_colour() in
# make_figure4_panels.py gives the U-Net blue and every baseline grey, so the
# baselines are separated by darkness and no new colour is introduced.
COL = {"U-Net": BLUE, "4-mer ridge": GREY, "6-mer ridge": MID,
       "Annotation ridge": DARK}
SHORT = {"U-Net": "U-Net", "4-mer ridge": "4-mer\nridge",
         "6-mer ridge": "6-mer\nridge",
         "Annotation ridge": "Annotation\nridge"}
THREE = ("U-Net", "4-mer ridge", "Annotation ridge")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": "white"})


def benchmark(ax, value):
    """The dotted reference line, labelled centrally beneath itself."""
    ax.axhline(value, color=INK, lw=0.9, ls=(0, (1.5, 1.8)), zorder=2)
    ax.text(0.5, value - 0.015,
            f"Replicate LFC agreement, {RHO} = {value:.2f}",
            transform=ax.get_yaxis_transform(), fontsize=6.6,
            color="#5c6671", ha="center", va="top")


def main():
    # THREE panels in one row, not four in a square. The old panel A, the
    # five-fold benchmark against the three sequence baselines with the
    # replicate-agreement line, is now Figure 4C in the main text, drawn by
    # draw_benchmark_library from the same numbers. Keeping it here as well
    # would print the identical chart twice in one paper.
    #
    # Laid out with explicit axes rather than subplots, for two reasons.
    #
    # The row is 180 mm, the Nature Communications maximum. The earlier
    # version was 7.4 in, which is 188 mm, so it would have been scaled down
    # on placement and every type size with it.
    #
    # tight_layout gives each panel whatever its own labels need, so the
    # three frames came out unequal. Fixed margins make the three plot areas
    # identical, which is what lets the row read as one figure.
    #
    # Labels appear once each. "Spearman rho" was on all three panels, the
    # model names were in three separate legends, and the subset sizes were
    # on a second line under every tick. Together those cost about a third of
    # the row. The key now sits once above the row, the y axis is named once
    # on A, and the counts move to the caption.
    PAGE = 180 / 25.4
    LEFT, INNER, RIGHT = 0.56, 0.42, 0.06
    PLOT_W = (PAGE - LEFT - 2 * INNER - RIGHT) / 3
    PLOT_H = 1.58
    BOTTOM, TITLE, LETTER, KEY = 0.60, 0.22, 0.24, 0.24
    CANVAS_H = BOTTOM + PLOT_H + TITLE + LETTER + KEY
    fig = plt.figure(figsize=(PAGE, CANVAS_H))
    axes = []
    for k in range(3):
        x0 = LEFT + k * (PLOT_W + INNER)
        axes.append(fig.add_axes([x0 / PAGE, BOTTOM / CANVAS_H,
                                  PLOT_W / PAGE, PLOT_H / CANVAS_H]))

    # -- A --------------------------------------- Start-count subsets ----
    ax = axes[0]
    xs = list(range(len(SUBSETS)))
    for i, lab in enumerate(THREE):
        ax.plot(xs, [r[2 + i] for r in SUBSETS], "-o", color=COL[lab],
                lw=1.5, ms=4.0, zorder=5)
    ax.plot(xs, REP_SUBSET, ls=(0, (1.5, 1.8)), color=INK, lw=1.1,
            marker="s", ms=3.2, mfc="white", zorder=4)
    # The axis states the criterion, not an interpretation of it. Calling
    # these the best-measured variants would contradict the dotted line on
    # this panel, which falls as read count rises.
    ax.set_xticks(xs)
    ax.set_xticklabels(SUBSET_LABELS, fontsize=7.0)
    ax.set_xlabel("Variants kept, by Start read count", fontsize=7.6)
    ax.set_ylabel("Spearman " + RHO, fontsize=7.6)
    ax.set_ylim(0.14, 0.82)
    ax.set_title("Accuracy rises on high-count variants", fontsize=7.6,
                 loc="left", pad=6)
    print("  A  U-Net " + " ".join(f"{r[2]:.3f}" for r in SUBSETS)
          + " | replicate " + " ".join(f"{v:.3f}" for v in REP_SUBSET))

    # -- B ------------------------------------------- the poor tail ------
    ax = axes[1]
    w, base = 0.26, np.arange(len(TAILS))
    for i, lab in enumerate(THREE):
        ax.bar(base + (i - 1) * w, [t[2 + i] for t in TAILS], width=w,
               color=COL[lab], edgecolor="none", zorder=2)
    ax.axhline(0, color=INK, lw=0.8, zorder=3)
    ax.set_xticks(base)
    ax.set_xticklabels([f"Lowest {int(100 * t[0])}%" for t in TAILS],
                       fontsize=7.0)
    ax.set_xlabel("Variants ranked by measured LFC", fontsize=7.6)
    ax.set_ylim(-0.06, 0.21)
    ax.set_title("No model ranks the worst decile", fontsize=7.6,
                 loc="left", pad=6)
    print(f"  B  lowest10 {TAILS[0][2]:+.3f}  lowest20 {TAILS[1][2]:+.3f}")

    # -- C ---------------------------------------- the learning curve ----
    ax = axes[2]
    n = np.array([c[0] for c in CURVE], float)
    # No labelled text on the line here. The key above the row names it, and
    # the label sat across the top of this panel at the width it needs.
    ax.axhline(REP_TEST, color=INK, lw=0.9, ls=(0, (1.5, 1.8)), zorder=2)
    for idx, colour, lab in ((1, BLUE, "U-Net"), (3, GREY, "4-mer ridge")):
        ax.errorbar(n, [c[idx] for c in CURVE],
                    yerr=[c[idx + 1] for c in CURVE], fmt="-o", color=colour,
                    lw=1.5, ms=4.0, capsize=2.5, elinewidth=0.9,
                    zorder=5 if colour == BLUE else 4)
    ax.set_xscale("log")
    ax.set_xlim(n[0] * 0.62, n[-1] * 1.9)
    ax.set_ylim(0.34, 0.82)
    ax.set_xticks(list(n))
    # 50k and 89k are a quarter of a decade apart on a log axis 1.9 in wide,
    # so their labels touched. The point of the panel is where the curve
    # flattens, which the 25k and 89k labels carry on their own.
    ax.set_xticklabels([c if c != "50k" else "" for c in CURVE_LABELS],
                       fontsize=7.0)
    ax.minorticks_off()
    ax.set_xlabel("Inserts used for training", fontsize=7.6)
    ax.set_title("Gains flatten above 25,000 inserts", fontsize=7.6,
                 loc="left", pad=6)
    print("  C  " + " ".join(f"{c[1]:.3f}" for c in CURVE))

    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(True, **GRID)
        ax.tick_params(length=3, top=False, right=False, labelsize=6.8)

    # The panel letter sits above its own title, at the left edge of its own
    # plot area, so the three line up down the row.
    ly = (BOTTOM + PLOT_H + TITLE + 0.03) / CANVAS_H
    for k, letter in enumerate("ABC"):
        fig.text((LEFT + k * (PLOT_W + INNER)) / PAGE, ly, letter,
                 fontsize=9.5, fontweight="bold", va="bottom", ha="left",
                 color=INK)

    # One key for the whole row. Every panel draws some subset of these four
    # series in these four styles, so naming them three times told the reader
    # nothing the first time had not.
    h = [plt.Line2D([], [], color=COL[k], lw=1.5, marker="o", ms=4.0,
                    label=k) for k in THREE]
    # No number on this entry. The dotted line means the same thing on A and
    # C but does NOT carry the same value: on A it is recalculated for each
    # subset and falls from 0.75 to 0.67 across the panel, while on C it is
    # the single test-set figure of 0.75. One number in the key would have
    # been wrong for one of the two panels. Both belong in the caption.
    h.append(plt.Line2D([], [], color=INK, lw=1.1, ls=(0, (1.5, 1.8)),
                        marker="s", ms=3.2, mfc="white",
                        label="Replicate LFC agreement"))
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(LEFT / PAGE,
               0.995), ncol=4, frameon=False, fontsize=6.8,
               handletextpad=0.5, columnspacing=1.5, handlelength=1.8,
               borderpad=0)

    for ext in ("svg", "png", "pdf"):
        fig.savefig(HERE / f"S13_degenerate_library.{ext}", dpi=DPI,
                    facecolor="white")
    print(f"written at {DPI} dpi:", HERE / "S13_degenerate_library.svg")
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)


if __name__ == "__main__":
    main()
