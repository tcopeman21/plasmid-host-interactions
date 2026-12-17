#!/usr/bin/env python3
"""The predicted-propagation profile of pair 796, original and redesigned.

    profile_full     part track, profile, difference track
    profile_clean    part track and profile only

Both are 180 mm wide, the Nature Communications maximum, because this is a
genome track across 5,845 bp and there is no honest way to put it in half a
page. Place at 100%.

What changed from the earlier version
-------------------------------------
The earlier panel shaded every run of the lowest-scoring decile as a separate
salmon band, which striped the whole plot and fought with the grid. The
low-scoring regions are now a fill between the trace and the decile
threshold, so they sit under the curve where they belong and the threshold
itself is one dashed line that says what it is.

The two dashed verticals marking the recoded span are gone. The span is a
single pale band behind everything, which is one object instead of two, and
the part track above already shows which parts it covers.

The legend is above the axes rather than inside it. Inside, it needed 22% of
extra head room in the y range, which flattened the trace it was describing.

Part labels sit above the track on two staggered rows with leaders, so PGK,
which is 239 bp and far too narrow to label inside its own box, is named like
the rest. Every label carries the MTK identifier.

Sign
----
This is the model SCORE, not burden. The npz holds the score and
make_plasmid_burden_profiles.py negates it. Plotted as the score, higher means better
predicted propagation, the redesigned trace rises across the recoded region,
and the direction matches the row of part graphs and the measured yield.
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

from figure_panels import (BB_FILL, BLUE, CDS_FILL, GREY, INK, PROM_FILL,
                             REP, SHADE, SMOOTH, TAG_FILL, TERM_FILL, boxcar,
                             find, read_fasta)

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
OUT = HERE / "part_row"
OUT.mkdir(exist_ok=True)

DPI = 600
PAGE = 180 / 25.4
LEFT, RIGHT = 0.62, 0.10
PLOT_W = PAGE - LEFT - RIGHT
H_TRACK, H_PROF, H_DIFF = 0.42, 1.12, 0.36
# Top to bottom: legend, part track, profile. The legend hangs off the TOP of
# the track axes, so TOP is the band it sits in, and the track sits directly
# on the profile with only GAP_TR between them.
TOP, BOTTOM, GAPD, GAP_TR = 0.22, 0.40, 0.09, 0.05
LAB, TICK, NAME, TTL = 7.2, 6.4, 5.8, 7.6
GRID = dict(linestyle="-", linewidth=0.7, color="#E3E6EA")
# The original trace, red to match the schematic in panel A. Deeper than the
# SHADE fill beneath it (#F2D4C8), which marks the same plasmid's lowest
# decile, so the line reads clearly over its own fill rather than merging.
ORIG = "#C0563A"

# name, start, end, fill, which of the two label rows it sits on.
# The element name leads and the MTK identifier follows it. A reader who has
# just read the text knows what R-FlincA is and does not know what MTK3_038
# is, so the name is what lets them follow 796 from here to the composition
# table. The identifier stays because it is the only unambiguous handle.
PARTS = [("EF1$\\alpha$  MTK2_007", 0, 1182, PROM_FILL, 0),
         ("R-FlincA  MTK3_038", 1182, 2787, CDS_FILL, 1),
         ("mRuby2  MTK4a_021", 2787, 3740, TAG_FILL, 0),
         ("PGK  MTK4b_001", 3740, 3979, TERM_FILL, 1),
         ("backbone", 3979, 5845, BB_FILL, 0)]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": "white"})


def load():
    z = np.load(find("burden_profiles.npz"), allow_pickle=True)
    sq = read_fasta(find("built_plasmids.fa"))
    o, rr = sq[REP], sq[REP + "R"]
    po = boxcar(np.asarray(z[REP], float), SMOOTH)
    pr = boxcar(np.asarray(z[REP + "R"], float), SMOOTH)
    if len(o) != len(po) or len(rr) != len(pr):
        raise SystemExit(f"{REP}: profile and sequence lengths disagree")
    sub = [i for i in range(min(len(o), len(rr))) if o[i] != rr[i]]
    return po, pr, sub[0], sub[-1], len(sub)


def track(ax, n):
    """The part track, with every part named above it."""
    for nm, s0, s1, col, row in PARTS:
        ax.add_patch(plt.Rectangle((s0, 0.0), s1 - s0, 0.30, facecolor=col,
                                   edgecolor="white", lw=1.0, zorder=3))
        mid = (s0 + s1) / 2
        y = 0.46 if row == 0 else 0.76
        # A leader, so a 239 bp part can be named outside its own box without
        # the reader having to guess which box the name belongs to.
        ax.plot([mid, mid], [0.30, y - 0.04], color="#B8BEC5", lw=0.6,
                zorder=2)
        ax.text(mid, y, nm, ha="center", va="bottom", fontsize=NAME,
                color="#3d444c", zorder=4)
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1.06)
    ax.axis("off")


def profile(ax, po, pr, lo, hi, n, bare):
    x = np.arange(n)
    thr = np.quantile(po, 0.10)
    # The recoded span, one pale band behind everything.
    ax.axvspan(lo, hi, color="#EFF2F6", lw=0, zorder=1)
    # The low-scoring regions, filled between the trace and the threshold
    # rather than shaded floor to ceiling.
    ax.fill_between(x, po, thr, where=po <= thr, color=SHADE, lw=0,
                    interpolate=True, zorder=2)
    # The threshold line is neutral grey now that the trace above it is red.
    # In terracotta it read as a third member of the red family and competed
    # with both the trace and its own fill.
    ax.axhline(thr, color="#9AA2AB", lw=0.7, ls=(0, (2.4, 1.8)), zorder=3)
    # The original is true along the whole plasmid. The redesigned trace is
    # drawn ONLY where it actually differs, because outside the recoded span
    # the two plasmids carry identical sequence and a blue line there would
    # claim a redesign that was never made. That caveat is no longer in the
    # key, so it has to be in the figure legend text instead.
    ax.plot(x, po, color=ORIG, lw=1.3, zorder=4)
    ax.plot(x, np.where(np.abs(pr - po) > 0, pr, np.nan), color=BLUE, lw=1.3,
            zorder=5)
    ax.set_xlim(0, n)
    ax.set_ylabel("Local TRACE score", fontsize=LAB, labelpad=3)
    # Fewer y ticks, because the panel is now short and wide.
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
    ax.set_axisbelow(True)
    ax.grid(True, **GRID)
    ax.tick_params(length=2.6, top=False, right=False, labelsize=TICK)
    if bare:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("Position in plasmid (bp)", fontsize=LAB, labelpad=2)
    h = [plt.Line2D([], [], color=ORIG, lw=1.3, label="Original"),
         plt.Line2D([], [], color=BLUE, lw=1.3, label="Redesigned"),
         plt.Rectangle((0, 0), 1, 1, color=SHADE,
                       label="Lowest-scoring 10% of the original"),
         plt.Rectangle((0, 0), 1, 1, color="#EFF2F6", label="Recoded span")]
    # The handles go back to build, which hangs the legend off the top of the
    # part track instead. Order down the page is legend, part colours,
    # profile, so the colour key sits against the thing it describes.
    return thr, h


def difference(ax, po, pr, lo, hi, n, nsub):
    x = np.arange(n)
    d = pr - po
    ax.axhline(0, color=INK, lw=0.7, zorder=3)
    ax.fill_between(x, 0, d, color=BLUE, alpha=0.70, lw=0, zorder=2)
    ax.set_xlim(0, n)
    ax.set_ylabel("$\\Delta$ score", fontsize=LAB, labelpad=3)
    ax.set_xlabel("Position in plasmid (bp)", fontsize=LAB, labelpad=2)
    # Headroom, so the fill does not run into the frame top and bottom.
    ax.set_ylim(min(0, d.min()) - 0.06, d.max() * 1.14)
    ax.text(0.995, 0.70, f"{nsub} synonymous substitutions over "
            f"{hi - lo + 1:,} bp. Sequence identical elsewhere",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8,
            color="#3d444c")
    ax.set_axisbelow(True)
    ax.grid(True, **GRID)
    ax.tick_params(length=2.6, top=False, right=False, labelsize=TICK)


def build(name, with_diff, po, pr, lo, hi, nsub):
    n = len(po)
    h = (TOP + H_TRACK + GAP_TR + H_PROF + BOTTOM
         + ((H_DIFF + GAPD) if with_diff else 0))
    fig = plt.figure(figsize=(PAGE, h))

    def box(bot, height):
        return [LEFT / PAGE, bot / h, PLOT_W / PAGE, height / h]

    ybot = BOTTOM + ((H_DIFF + GAPD) if with_diff else 0)
    axp = fig.add_axes(box(ybot, H_PROF))
    axt = fig.add_axes(box(ybot + H_PROF + GAP_TR, H_TRACK))
    track(axt, n)
    thr, hd = profile(axp, po, pr, lo, hi, n, with_diff)
    axt.legend(handles=hd, frameon=False, fontsize=6.4, loc="lower left",
               bbox_to_anchor=(0.0, 1.00), ncol=4, handletextpad=0.5,
               columnspacing=1.4, borderpad=0, handlelength=1.6)
    if with_diff:
        difference(fig.add_axes(box(BOTTOM, H_DIFF)), po, pr, lo, hi, n, nsub)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=DPI, facecolor="white")
    print(f"   {name:<16} {PAGE:.2f} x {h:.2f} in   "
          f"decile threshold {thr:+.3f}")
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)


def main():
    po, pr, lo, hi, nsub = load()
    bs = pd.read_csv(find("burden_profile_summary.csv"))
    r = bs[bs["pair"].astype(str) == REP].iloc[0]
    print(f"Profile of pair {REP}, {len(po):,} bp, {nsub} substitutions "
          f"over {lo}-{hi}")
    print(f"   score inside the recoded span {-r['inside_original']:+.3f} -> "
          f"{-r['inside_redesign']:+.3f}, outside "
          f"{-r['outside_original']:+.3f} -> {-r['outside_redesign']:+.3f}")
    build("profile_full", True, po, pr, lo, hi, nsub)
    build("profile_clean", False, po, pr, lo, hi, nsub)
    print("written to", OUT)


if __name__ == "__main__":
    main()
