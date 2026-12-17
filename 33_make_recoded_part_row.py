#!/usr/bin/env python3
"""The four recoded-part graphs as one aligned row, sized for A4 width.

    part_row_1_score        predicted propagation score
    part_row_2_at_tracts    AT tracts
    part_row_3_minus10      predicted sigma70 -10-like matches
    part_row_4_gc3          GC at third codon positions

Codon adaptation index is dropped: it moved little and in both directions,
and it is in S17.

Placed side by side the four come to 180 mm exactly, the Nature
Communications maximum, so they cross an A4 page in one row. Part names and
MTK identifiers are printed once, on the first graph, because all four share
the same five rows. Repeating them four times would cost 2.6 in of a 7.09 in
row.

Colour follows the supplement: CDS parts orange, tags green, using the same
CDS_FILL and TAG_FILL from make_figure4_panels.py with a darker edge of the
same hue so the markers read at this size. Open circle is the original,
filled circle the redesign, in the part's own colour.

Naming. The x axis of the first graph is "Predicted propagation score", not
"risk". Risk implies a probability of plasmid failure, which the model does
not estimate, and it would invert the direction so that an improved redesign
pointed downward. As plotted, higher is better predicted relative
propagation, the same direction as measured LFC in Figure 4 and as measured
yield later in Figure 5.

Place at 100%. The type is already at final size.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from figure_panels import INK, find

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
OUT = HERE / "part_row"
OUT.mkdir(exist_ok=True)

DPI = 600
GRID = dict(linestyle="-", linewidth=0.7, alpha=1.0, color="#E3E6EA")
# The supplement's part fills, with a darker edge of the same hue so a 4.4 pt
# marker still reads.
FILL = {"CDS": "#F5C9A3", "Tag": "#D5E3D0"}
EDGE = {"CDS": "#C87F3C", "Tag": "#6E9A6E"}

# The row is 180 mm across. The first graph carries the part labels, so it is
# wider; the other three share one narrower width and the frames all align.
PAGE = 180 / 25.4
H_CANVAS = 2.16
BOTTOM, TOP = 0.42, 0.28
PLOT_H = H_CANVAS - BOTTOM - TOP
LEFT_FIRST, LEFT_REST, RIGHT = 0.70, 0.16, 0.10
GAP = 0.0
W_FIRST = 2.08
W_REST = (PAGE - W_FIRST - 3 * GAP) / 3
PLOT_FIRST = W_FIRST - LEFT_FIRST - RIGHT
PLOT_REST = W_REST - LEFT_REST - RIGHT
LAB, TICK, NAME, TTL = 6.8, 6.0, 5.8, 7.2

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": "white"})

# file, original column, redesigned column, title, axis label, integer ticks,
# negate. The title says what is being measured and the axis label carries the
# quantity and its unit, so no label needs two lines and the row stays short.
COLUMNS = [
    ("part_row_1_score", "bur_o", "bur_r",
     "Mean local TRACE score", "Score", False, True),
    ("part_row_2_at_tracts", "at_o", "at_r",
     "AT-rich tracts", "Count per part", True, False),
    ("part_row_3_minus10", "m10_o", "m10_r",
     "$\\sigma^{70}$ $-$10-like motifs", "Predicted matches per part",
     True, False),
    ("part_row_4_gc3", "gc3_o", "gc3_r",
     "Codon third-position GC", "GC3 (%)", False, False),
]


def main():
    pp = pd.read_csv(find("part_parameters.csv")).reset_index(drop=True)
    labels = [f"{m}" + chr(10) + f"{p}"
              for m, p in zip(pp["mtk"], pp["part"])]
    kinds = list(pp["kind"])
    ys = np.arange(len(pp))[::-1]
    print(f"Recoded-part row, {PAGE * 25.4:.0f} mm across in total")

    for i, (name, ca, cb, title, xlab, is_count, negate) in enumerate(
            COLUMNS):
        # The stored column for the score is burden, so it is negated. Higher
        # predicted propagation then means better, and redesign moves right.
        o = (-pp[ca] if negate else pp[ca]).values
        r = (-pp[cb] if negate else pp[cb]).values
        first = i == 0
        wc = W_FIRST if first else W_REST
        lf = LEFT_FIRST if first else LEFT_REST
        pw = PLOT_FIRST if first else PLOT_REST

        fig = plt.figure(figsize=(wc, H_CANVAS))
        ax = fig.add_axes([lf / wc, BOTTOM / H_CANVAS, pw / wc,
                           PLOT_H / H_CANVAS])
        for y, j in zip(ys, range(len(pp))):
            k = kinds[j]
            if o[j] == r[j]:
                # The two VALUES coincide. One marker, half open and half
                # filled, rather than two stacked on top of each other: a
                # white-faced original would hide the redesign and read as a
                # missing value, and two identical markers at one x read as a
                # plotting error.
                #
                # The legend says "Same in both", NOT "Unchanged". Every one
                # of these five parts was recoded. d4 PEST is the row this
                # applies to and its TRACE score moved +0.94 to +1.32. What
                # coincides is the count, which was zero before and after,
                # because it had no AT tracts and no -10 matches to remove.
                # Calling it unchanged says the part was never redesigned.
                ax.plot([o[j]], [y], "o", ms=4.8, fillstyle="left",
                        mfc=EDGE[k], mfcalt="white", mec=EDGE[k], mew=1.1,
                        zorder=5)
                continue
            # The connector is a light bar in the part's own fill, thinner
            # than the markers and drawn behind them, so the eye reads two
            # endpoints joined rather than three objects of equal weight. It
            # is butt-capped, so it does not poke out past the markers.
            ax.plot([o[j], r[j]], [y, y], "-", color=FILL[k], lw=1.1,
                    zorder=2, solid_capstyle="butt")
            # White face on the original, so the bar stops at its edge
            # instead of running through the middle of the ring.
            ax.plot([o[j]], [y], "o", ms=4.8, mfc="white", mec=EDGE[k],
                    mew=1.1, zorder=4)
            ax.plot([r[j]], [y], "o", ms=4.8, color=EDGE[k], mec=EDGE[k],
                    mew=1.1, zorder=5)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels if first else [], fontsize=NAME)
        if first:
            for t, k in zip(ax.get_yticklabels(), kinds):
                t.set_color(EDGE[k])
        ax.set_ylim(-0.6, len(pp) - 0.4)
        lo, hi = min(o.min(), r.min()), max(o.max(), r.max())
        # 0.24, not 0.17, so no gridline lands on top of the left spine.
        pad = (hi - lo) * 0.24 or 0.5
        ax.set_xlim(lo - pad, hi + pad)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(
            integer=is_count, nbins=4))
        ax.set_xlabel(xlab, fontsize=LAB, labelpad=2)
        # The title says what the graph measures, left-aligned over the plot
        # area so the four titles sit on one baseline across the row.
        ax.set_title(title, fontsize=TTL, loc="left", pad=4, color=INK)
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", **GRID)
        ax.tick_params(length=2.6, top=False, right=False, labelsize=TICK)

        for ext in ("png", "svg", "pdf"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=DPI, facecolor="white")
        print(f"   {name:<22} {wc:.2f} x {H_CANVAS:.2f} in   "
              + "  ".join(f"{a:+.2f}->{b:+.2f}" for a, b in zip(o, r)))
        if _display is not None:
            try:
                _display(fig)
            except Exception:
                pass
        plt.close(fig)

    # The legend is its own file at EXACTLY the width of the row, 180 mm, so
    # it butts against the row with no measuring. Place it above the four
    # graphs, flush left. It covers both encodings at once, the marker
    # (original against redesigned, and the ringed dot for a part that did not
    # change) and the colour (CDS against tag).
    fig = plt.figure(figsize=(PAGE, 0.30))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    grey = "#5C6671"
    h = [plt.Line2D([], [], ls="none", marker="o", ms=4.8, mfc="white",
                    mec=grey, mew=1.1, label="Original"),
         plt.Line2D([], [], ls="none", marker="o", ms=4.8, color=grey,
                    mec=grey, mew=1.1, label="Redesigned"),
         # Half open, half filled, which is one marker and so legends
         # correctly, and reads as the two states sitting at one value.
         plt.Line2D([], [], ls="none", marker="o", ms=4.8, fillstyle="left",
                    mfc=grey, mfcalt="white", mec=grey, mew=1.1,
                    label="Same in both"),
         plt.Line2D([], [], ls="-", lw=1.1, marker="o", ms=4.8,
                    color=EDGE["CDS"], mfc=FILL["CDS"], mec=EDGE["CDS"],
                    mew=1.1, label="Coding sequence"),
         plt.Line2D([], [], ls="-", lw=1.1, marker="o", ms=4.8,
                    color=EDGE["Tag"], mfc=FILL["Tag"], mec=EDGE["Tag"],
                    mew=1.1, label="Tag")]
    ax.legend(handles=h, labels=["Original", "Redesigned", "Same in both",
                                 "Coding sequence", "Tag"],
              frameon=False, fontsize=6.4, loc="center left", ncol=5,
              handletextpad=0.35, columnspacing=1.3, borderpad=0,
              bbox_to_anchor=(LEFT_FIRST / PAGE, 0.5))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / "part_row_0_key.{}".format(ext), dpi=DPI,
                    facecolor="white")
    print("   part_row_0_key")
    plt.close(fig)

    total = W_FIRST + 3 * W_REST
    print(f"\n   total width {total:.3f} in = {total * 25.4:.0f} mm")
    print("written to", OUT)


if __name__ == "__main__":
    main()
