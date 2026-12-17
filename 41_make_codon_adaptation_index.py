#!/usr/bin/env python3
"""The codon adaptation index panel that is all the old S17 still needs.

    si_cai    original and redesigned CAI for the five recoded parts

Why this figure shrank from six panels to one
---------------------------------------------
The old S17 carried six panels. Four of them, GC3, AT tracts, sigma70 -10
elements and predicted burden, are now Figure 5C in the main text, drawn from
the same five parts with the same open-and-filled encoding, so keeping them
here would put the identical comparison in the paper twice.

The fifth, amino acid identity, was five dots sitting on 100%. A panel whose
every value is the same number is a sentence, not a figure, so it moves into
the caption.

That leaves CAI, which has no counterpart in Figure 5C and does carry
information, because it is the one design constraint that is a tolerance
rather than an absolute.

The CAI claim is corrected here
-------------------------------
The old caption said codon adaptation index "is preserved, moving from a mean
of 0.754 to 0.764". It was not preserved. It was CONSTRAINED. audit_gates.py
accepts a candidate when cai(redesign) >= cai(original) - 0.03, a one-sided
floor, and within that floor CAI moved in both directions. A mean that rises
by 0.010 hides both ends.

The floor is therefore drawn, as a tick at cai_o - 0.03 on every row. The
reader can then see that no redesign fell through it, which is the claim the
design rule actually supports, rather than a claim that CAI did not move.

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
FILL = {"CDS": "#F5C9A3", "Tag": "#D5E3D0"}
EDGE = {"CDS": "#C87F3C", "Tag": "#6E9A6E"}
CAI_DROP_MAX = 0.03          # audit_gates.py

# The same square plot area and type sizes as the Figure 5C row, so the
# supplement and the main figure read as one system. Half a text column.
PLOT_W = PLOT_H = 1.88
BOTTOM, TOP = 0.46, 0.84
# LEFT fits "PKA-SPARK  MTK3_029", the longest row label. At 0.90 it was
# clipped to "A-SPARK".
LEFT, RIGHT = 1.22, 0.12
CANVAS_W = LEFT + PLOT_W + RIGHT
CANVAS_H = PLOT_H + BOTTOM + TOP
LAB, TICK, NAME, TTL, SUB = 6.8, 6.0, 5.8, 7.2, 6.2

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": "white"})


def main():
    # Through find(), not HERE, so the script runs from a deposited tree
    # where the data sits in a sibling folder rather than beside it.
    df = pd.read_csv(find("redesign_parameters.csv"))
    y = np.arange(len(df))[::-1]
    fig = plt.figure(figsize=(CANVAS_W, CANVAS_H))
    ax = fig.add_axes([LEFT / CANVAS_W, BOTTOM / CANVAS_H,
                       PLOT_W / CANVAS_W, PLOT_H / CANVAS_H])

    print("Codon adaptation index, five recoded parts")
    for yi, (_, r) in zip(y, df.iterrows()):
        e = EDGE[r["kind"]]
        floor = r["cai_o"] - CAI_DROP_MAX
        ax.plot([floor, floor], [yi - 0.28, yi + 0.28], "-",
                color="#9AA2AB", lw=0.9, zorder=3)
        ax.plot([r["cai_o"], r["cai_r"]], [yi, yi], "-",
                color=FILL[r["kind"]], lw=1.1, zorder=2,
                solid_capstyle="butt")
        ax.plot([r["cai_o"]], [yi], "o", ms=4.8, mfc="white", mec=e,
                mew=1.1, zorder=4)
        ax.plot([r["cai_r"]], [yi], "o", ms=4.8, color=e, mec=e,
                mew=1.1, zorder=5)
        print(f"   {r['part']:<10} {r['cai_o']:.3f} -> {r['cai_r']:.3f}  "
              f"{r['cai_r'] - r['cai_o']:+.3f}  floor {floor:.3f}  "
              f"{'ok' if r['cai_r'] >= floor else 'BREACH'}")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{p}  {m}" for p, m in zip(df["part"], df["mtk"])],
                       fontsize=NAME)
    ax.set_ylim(-0.6, len(df) - 0.4)
    lo = min((df["cai_o"] - CAI_DROP_MAX).min(), df["cai_r"].min())
    hi = max(df["cai_o"].max(), df["cai_r"].max())
    pad = (hi - lo) * 0.10
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel("Codon adaptation index", fontsize=LAB, labelpad=2)
    # x is in axes coordinates and TX is the canvas left edge, because the
    # row labels take up a third of the canvas in the left margin. Anchored
    # at the axes, the title runs past the right edge and is clipped.
    TX = (0.06 - LEFT) / PLOT_W
    ax.set_title("Codon usage held within 0.03 of the original",
                 fontsize=TTL, loc="left", x=TX, pad=13, color=INK)
    d = df["cai_r"] - df["cai_o"]
    ax.text(TX, 1.015, f"change {d.min():+.3f} to {d.max():+.3f}, "
            "none below its floor", transform=ax.transAxes, ha="left",
            va="bottom", fontsize=SUB, color="#3d444c")
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", **GRID)
    ax.tick_params(length=2.6, top=False, right=False, labelsize=TICK)

    h = [plt.Line2D([], [], ls="none", marker="o", ms=4.8, mfc="white",
                    mec=INK, mew=1.1, label="Original"),
         plt.Line2D([], [], ls="none", marker="o", ms=4.8, color=INK,
                    label="Redesigned"),
         plt.Line2D([], [], color="#9AA2AB", lw=0.9,
                    label="Lower limit set by the design rule"),
         plt.Line2D([], [], color=EDGE["CDS"], lw=1.6,
                    label="Coding sequence"),
         plt.Line2D([], [], color=EDGE["Tag"], lw=1.6, label="Tag")]
    # Three rows above the title, because five entries will not fit one row
    # of a 3.2 in canvas at a readable size. ncol=2 fills column-major, so
    # the marker entries stack in the left column and the colour key in the
    # right, which is the order a reader needs them in.
    fig.legend(handles=h, frameon=False, fontsize=6.4, loc="upper left",
               bbox_to_anchor=(0.019, 0.995), ncol=2, handletextpad=0.5,
               columnspacing=1.2, handlelength=1.5, labelspacing=0.35,
               borderpad=0)

    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"si_cai.{ext}", dpi=DPI, facecolor="white")
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)
    print(f"\n   si_cai  {CANVAS_W:.2f} x {CANVAS_H:.2f} in = "
          f"{CANVAS_W * 25.4:.0f} x {CANVAS_H * 25.4:.0f} mm")
    print(f"   for the caption, amino acid identity "
          f"{df['aa_identity'].min():.0f}% in all {len(df)} parts")
    print("written to", OUT)


if __name__ == "__main__":
    main()
