#!/usr/bin/env python3
"""The four data graphs of Figure 4, exported to drop straight into artwork.

Panels A and D are the Illustrator schematics and are not produced here.

    fig4_B_benchmark        benchmark on the degenerate library
    fig4_C1_at_tracts       which sites accumulate with AT tracts
    fig4_C2_unet            what the U-Net highlights
    fig4_E_transfer         transfer and fine-tuning on four-part plasmids
    fig4_F_partholdout      prediction when whole parts are withheld

Every panel is drawn by the same draw_* function Figure 4 itself calls, so
these cannot drift from the assembled figure.

Fitting them together
---------------------
All four are exported at the SAME plot-area height, 1.45 in, and with the
same type sizes, so they sit on a shared baseline and need no rescaling.
Widths differ because the content differs, a bar chart with four short labels
needs less room than a dumbbell chart with "Exact combination" down the side.

Do not scale these in Illustrator. The type is already at final size for a
180 mm figure. Scaling one panel and not another is what makes a figure look
assembled from parts. Place them at 100% and move them.

Suggested arrangement, which is what Figure4_A4.pdf uses
    row 1   A schematic
    row 2   B, then C
    row 3   the TRACE banner
    row 4   D schematic
    row 5   E, then F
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from figure_panels import (RHO, draw_benchmark_library,
                             draw_library_scatter,
                             draw_part_holdout, draw_transfer)

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
OUT = HERE / "figure4_graphs"
OUT.mkdir(exist_ok=True)

DPI = 600
# One spec for every panel. Equal plot areas, one label size, one tick size,
# no rotated tick labels anywhere, every legend above its own axes. B and the
# two halves of C are the same square, so the top row reads as three panels
# of one design rather than three different charts.
PLOT_W = PLOT_H = 1.45
LAB, TICK = 7.2, 6.2


def save(fig, name):
    # No bbox_inches="tight". Cropping each file to its own content is what
    # stopped these aligning: equal plot areas came out as unequal canvases,
    # so the frames sat at different heights when placed side by side. Every
    # panel is now the same canvas height with its axes at the same y.
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=DPI, facecolor="white")
    print("  ", name)
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)


def harmonise(ax, xlab=None, ylab=None):
    """One type size across every panel, applied after the draw function."""
    ax.tick_params(length=2.6, top=False, right=False, labelsize=TICK)
    if xlab is not None:
        ax.set_xlabel(xlab, fontsize=LAB, labelpad=2)
    elif ax.get_xlabel():
        ax.xaxis.label.set_size(LAB)
    if ylab is not None:
        ax.set_ylabel(ylab, fontsize=LAB, labelpad=2)
    elif ax.get_ylabel():
        ax.yaxis.label.set_size(LAB)
    leg = ax.get_legend()
    if leg is not None:
        for t in leg.get_texts():
            t.set_fontsize(6.0)


# B and the two halves of C export as THREE SEPARATE FILES on an identical
# canvas, with the axes frame at an identical position in each. Earlier C was
# one file holding two sub-panels, so there were never three graphs to match,
# only two files of different widths. LEFT is set by the widest thing any of
# them needs in the margin, the feature names on the enrichment bars, and the
# other two simply carry extra white space. That is what makes the three
# interchangeable: same canvas, same frame, drop them anywhere in a row.
CANVAS_W, CANVAS_H = 3.16, 2.62
LEFT, BOTTOM = 1.18, 0.68


WIDE_W, WIDE_H = 2.20, 1.45      # the plot area of a half-width Figure 4 slot


def wide(name, drawer, left, bottom=0.62, right=0.12, top=0.16, after=None):
    """A landscape panel shaped for the half-width slots B and C sit in."""
    fw, fh = WIDE_W + left + right, WIDE_H + bottom + top
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([left / fw, bottom / fh, WIDE_W / fw, WIDE_H / fh])
    drawer(ax)
    harmonise(ax)
    if after:
        after(ax)
    save(fig, name)


def square(name, drawer, after=None):
    """One graph on the shared canvas, with the frame at the shared position."""
    fig = plt.figure(figsize=(CANVAS_W, CANVAS_H))
    ax = fig.add_axes([LEFT / CANVAS_W, BOTTOM / CANVAS_H,
                       PLOT_W / CANVAS_W, PLOT_H / CANVAS_H])
    drawer(ax)
    harmonise(ax)
    if after:
        after(ax)
    save(fig, name)


def panel(name, drawer, width, left, bottom=None, right=0.10, top=0.12,
          after=None):
    """A graph at its own width, for E and F, which are a matched pair."""
    fw, fh = width + left + right, CANVAS_H
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([left / fw, BOTTOM / fh, width / fw, PLOT_H / fh])
    drawer(ax)
    harmonise(ax)
    if after:
        after(ax)
    save(fig, name)


def main():
    print("Figure 4 graphs")

    # -- B and C, the two library panels, as a landscape matched pair -----
    # Sized for the half-width slots they occupy in Figure 4: plot area
    # 2.20 x 1.45 in, which is the shape of that space, rather than the
    # square used for the three-across layout that is now gone.
    def c_after(ax):
        ax.texts[-1].set_text(f"Replicate LFC agreement, {RHO} = 0.75")
        ax.texts[-1].set_fontsize(6.0)
        ax.set_xticklabels([t.get_text() for t in ax.get_xticklabels()],
                           fontsize=6.2, rotation=0, ha="center")
    # Same left margin on both, so the two canvases are identical and the
    # frames align when they are placed side by side.
    wide("fig4_B_prediction", draw_library_scatter, left=0.72)
    wide("fig4_C_benchmark", draw_benchmark_library, left=0.72,
         after=c_after)

    # -- F and G, the whole-plasmid pair, matched to each other ------------
    panel("fig4_E_transfer", draw_transfer, 1.95, 1.10, top=0.14)
    panel("fig4_F_partholdout", draw_part_holdout, 1.95, 1.02, top=0.14)

    print("\nwritten to", OUT)
    print("Place at 100%. The type is already at final size for 180 mm.")


if __name__ == "__main__":
    main()
