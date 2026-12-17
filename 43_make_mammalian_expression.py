#!/usr/bin/env python3
"""Supplementary Figure S18. The recoded parts still work in mammalian cells.

Three original and redesigned pairs imaged in mammalian culture. Each source
file is a strip of four sub-panels, merge, brightfield, green channel and red
channel, separated by a narrow bright gap. This script finds those gaps rather
than assuming quarters, because the strips are not all the same width, and
lays the panels out as

        Original                     Redesigned
    brightfield   fluorescence   brightfield   fluorescence

one row per pair.

What the figure shows, and what it does not. Every redesigned construct still
produces its fluorescent reporter, which is the point. The number of
expressing cells in a single field is not evidence of an expression
difference. These are representative fields, the red channel display settings
differ between captures, and the counts do not run in one direction. In pair
796 more cells express after recoding, in 508 fewer, and in 828 the same.

Pair 508 carries both a green and a red reporter and they colocalise in the
same cells. The red channel is shown for all three so the columns are
comparable, and the green channel of 508 is described in the caption.

Reads the six PNG files from the Output folder. Nothing in the images is
altered. Sub-panels are cropped out whole, scale bars included.
"""

import os
import re
from pathlib import Path

import matplotlib
try:
    from IPython.display import display as _display
except Exception:
    _display = None
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
SEARCH = [HERE / "Output", HERE, Path.cwd() / "Output"]

# (pair, original file, redesigned file, the CDS that pair carries).
# Part identities are from the four-part assembly table. All three share the
# MTK4a_021 mRuby2 tag and the pTC_13 terminator, so the red channel reports
# the same protein in every row.
PAIRS = [("508", "508_original_2.png", "508_redesigned_2.png",
          "PKA-SPARK", "MTK3_029"),
         ("796", "796_original.png", "796_redesigned.png",
          "R-FlincA", "MTK3_038"),
         ("828", "828_original_1.png", "828_redesigned_2.png",
          "ABA", "MTK3_034")]

MERGE, BRIGHTFIELD, GREEN, FLUOR = 0, 1, 2, 3   # sub-panels in each strip
DPI = 600
INK = "#1f2328"

# ZOOM crops to the expressing cells. It is off by default because cropping
# removes the 25 um scale bar burnt into each source panel, and those bars
# are not all the same length. Measured: 508 original 48 px, 508 redesigned
# 47, 796 original 58, 828 original 30, 828 redesigned 48, and 796 redesigned
# carries no bar at all. One redrawn bar for every panel would therefore be
# wrong everywhere. With ZOOM off, every bar in the figure is the original. The claim this figure supports is that a recoded part still makes a
# working protein in the right place, which is a per-cell observation. A wide
# field invites a reader to count cells and read it as a transfection
# efficiency comparison, which these images cannot support, because the
# fields were chosen for illustration and the counts do not run one way.
ZOOM = False
CROP_PX = 240                  # source pixels around the chosen cell

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "text.color": INK, "figure.facecolor": "white"})


# Added by build_deposit.py. The deposited tree is self-contained, so
# the sibling data folder is searched BEFORE any machine-specific path
# left in the list below. Those paths are kept so the script still runs
# unchanged in its original working folder.
_DD = [a / "data" for a in Path(__file__).resolve().parents
       if (a / "data").is_dir()]
SEARCH = _DD + [q for d in _DD for q in sorted(d.rglob("*"))
                if q.is_dir()] + list(SEARCH)


def find(name):
    for d in SEARCH:
        if (d / name).exists():
            return d / name
    raise SystemExit(f"could not find {name}. Put the Output folder beside "
                     f"this script.")


def split_strip(path):
    """Return the four sub-panels, found from the bright separator columns."""
    a = np.array(Image.open(path).convert("RGB"))
    col = a.mean(axis=(0, 2))
    # A separator is a narrow strip brighter than its own neighbourhood. A
    # global threshold does not work, because the merge and brightfield
    # sub-panels are bright all the way across while the two fluorescence
    # sub-panels are nearly black.
    pad = np.pad(col, 14, mode="edge")
    local = np.array([np.median(pad[i:i + 29]) for i in range(len(col))])
    bright = (col - local) > 30
    runs, i = [], 0
    while i < len(bright):
        if bright[i]:
            j = i
            while j + 1 < len(bright) and bright[j + 1]:
                j += 1
            if 2 <= j - i + 1 <= 10:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    if len(runs) != 3:
        # fall back on equal quarters if the gaps cannot be read
        q = a.shape[1] // 4
        return [a[:, k * q:(k + 1) * q] for k in range(4)], "quarters"
    edges = [0] + [r[0] for r in runs] + [a.shape[1]]
    starts = [0] + [r[1] + 1 for r in runs]
    panels = [a[:, s:e] for s, e in zip(starts, edges[1:])]
    return panels, f"{len(runs)} gaps"


def cell_window(fluor, size=CROP_PX):
    """Centre a square on the largest expressing cell in this panel.

    The centroid of the biggest bright object, not the median of all bright
    pixels, which a second cell or a noisy background pulls off target. Each
    capture has its own background, so the threshold comes from the panel's
    own distribution.
    """
    from scipy import ndimage
    r = fluor[:, :, 0].astype(float)
    h, w = r.shape
    mask = r >= max(np.percentile(r, 99.3), r.mean() + 4 * r.std())
    lab, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        cy, cx = ndimage.center_of_mass(mask, lab, int(np.argmax(sizes)) + 1)
    else:
        cy, cx = h / 2, w / 2
    half = size // 2
    cy = int(np.clip(cy, half, h - half))
    cx = int(np.clip(cx, half, w - half))
    return slice(cy - half, cy + half), slice(cx - half, cx + half)


def bar_px(panel):
    """Length in pixels of the 25 um bar burnt into a source panel, or None.

    A bright cell near the bottom right can be mistaken for the bar, so the
    caller takes a consensus across panels rather than trusting one.
    """
    h, w, _ = panel.shape
    sub = (panel[int(h * 0.85):, int(w * 0.5):] > 230).all(axis=2)
    for row in np.where(sub.any(axis=1))[0]:
        xs = np.where(sub[row])[0]
        if len(xs) > 20:
            n = int(xs.max() - xs.min() + 1)
            if 40 <= n <= 80:          # anything else is not the bar
                return n
    return None


def consensus_bar(default=58):
    """One bar length for the whole figure. Every panel is the same field of
    view at the same magnification, so a per-panel measurement only adds a
    way to be wrong."""
    seen = []
    for _, orig, redes, _c, _m in PAIRS:
        for f in (orig, redes):
            panels, _ = split_strip(find(f))
            for idx in (GREEN, FLUOR):
                n = bar_px(panels[idx])
                if n:
                    seen.append(n)
    return int(np.median(seen)) if seen else default


def scale_bar(ax, length_frac):
    """A 25 um bar, redrawn rather than relying on the cropped-out original."""
    import matplotlib.patheffects as pe
    y, x1 = 0.055, 0.95
    x0 = x1 - length_frac
    ax.plot([x0, x1], [y, y], transform=ax.transAxes, color="white", lw=2.4,
            solid_capstyle="butt", zorder=9,
            path_effects=[pe.withStroke(linewidth=3.6, foreground="black")])
    ax.text((x0 + x1) / 2, y + 0.035, "25 µm", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=5.6, color="white", zorder=9,
            path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])


def construct_schematic(ax):
    """What the reader needs before the images mean anything.

    Which element was recoded, and where the red comes from. All three pairs
    share the architecture, so one drawing serves the whole figure and the
    CDS that differs between them is named beside each row.
    """
    import matplotlib.patches as mp
    BOXES = [("Promoter", 0.00, 0.17, "#E8EDF3", False),
             ("CDS", 0.18, 0.30, "#CFE0EF", True),
             ("Tag\nmRuby2", 0.49, 0.20, "#E8A9A0", True),
             ("polyA", 0.70, 0.15, "#E8EDF3", False)]
    y, h = 0.46, 0.30
    for lab, x0, w, fc, recoded in BOXES:
        ax.add_patch(mp.FancyBboxPatch(
            (x0, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=fc, edgecolor=INK, linewidth=0.8,
            hatch="///" if recoded else None, zorder=3))
        ax.text(x0 + w / 2, y + h / 2, lab, ha="center", va="center",
                fontsize=7.0, zorder=4, linespacing=1.2)
    # backbone line through the parts
    ax.plot([-0.03, 0.88], [y + h / 2, y + h / 2], color=INK, lw=0.9, zorder=1)

    # the recoded span
    x0, x1 = 0.18, 0.69
    ax.plot([x0, x1], [y - 0.10, y - 0.10], color=INK, lw=0.9)
    for xv in (x0, x1):
        ax.plot([xv, xv], [y - 0.13, y - 0.07], color=INK, lw=0.9)
    ax.text((x0 + x1) / 2, y - 0.145, "synonymously recoded", ha="center",
            va="top", fontsize=6.8, style="italic")

    ax.annotate("red channel", xy=(0.59, y + h), xytext=(0.59, y + h + 0.26),
                ha="center", va="bottom", fontsize=6.8, color="#B5564A",
                arrowprops=dict(arrowstyle="-|>", color="#B5564A", lw=0.9,
                                shrinkA=0, shrinkB=2))
    ax.text(0.92, y + h / 2, "amino-acid sequence\nunchanged", ha="left",
            va="center", fontsize=6.6, color="#5c6671", linespacing=1.35)
    ax.set_xlim(-0.05, 1.22)
    ax.set_ylim(0.02, 0.98)
    ax.axis("off")


def main():
    # SCHEMATIC draws the construct across the top. construct_schematic() is
    # kept below so it can be switched back on in one line.
    SCHEMATIC = False
    rows = len(PAIRS) + (1 if SCHEMATIC else 0)
    fig = plt.figure(figsize=(7.4, 6.9 if SCHEMATIC else 5.9))
    gs = fig.add_gridspec(rows, 4, wspace=0.04, hspace=0.06,
                          height_ratios=([0.70] if SCHEMATIC else []) + [1] * len(PAIRS))
    off = 0
    if SCHEMATIC:
        construct_schematic(fig.add_subplot(gs[0, :]))
        off = 1
    axes = np.array([[fig.add_subplot(gs[r + off, c]) for c in range(4)]
                     for r in range(len(PAIRS))], dtype=object)

    BAR = consensus_bar()
    print(f"  25 um scale bar = {BAR} px")
    cols = (MERGE, FLUOR) if ZOOM else (BRIGHTFIELD, FLUOR)
    heads = ("Merge", "mRuby2") if ZOOM else ("Brightfield", "mRuby2")

    for r, (pair, orig, redes, cds, mtk) in enumerate(PAIRS):
        for c, (path, idx) in enumerate(((orig, cols[0]), (orig, cols[1]),
                                         (redes, cols[0]), (redes, cols[1]))):
            panels, how = split_strip(find(path))
            img = panels[idx]
            if ZOOM:
                sy, sx = cell_window(panels[FLUOR])
                img = img[sy, sx]
            ax = axes[r, c]
            ax.imshow(img)
            # No bar is drawn. The one in the image is the real one.
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor("#c8ccd0")
                s.set_linewidth(0.6)
            if r == 0:
                ax.set_title(heads[c % 2], fontsize=7.6, pad=4)
            if c == 0:
                # The CDS and the tag are fused in frame, so the red
                # channel reports the whole fusion protein and not the CDS
                # alone. Naming the CDS by itself beside a red image invites
                # the reader to think the CDS is the fluorophore.
                ax.set_ylabel(f"Pair {pair}" + chr(10) + cds + "-mRuby2",
                              fontsize=7.6, labelpad=6)
        print(f"  {pair}  {orig} and {redes}  split by {how}"
              + (f", cropped to {CROP_PX} px" if ZOOM else ""))

    # Group headers over columns 1-2 and 3-4.
    for cols, lab in (((0, 1), "Original"), ((2, 3), "Redesigned")):
        a0 = axes[0, cols[0]].get_position()
        a1 = axes[0, cols[1]].get_position()
        fig.text((a0.x0 + a1.x1) / 2, a0.y1 + 0.050, lab, ha="center",
                 va="bottom", fontsize=9.4, fontweight="bold", color=INK)

    for ext in ("svg", "png", "pdf"):
        fig.savefig(HERE / f"figure_S18_mammalian_expression.{ext}", dpi=DPI,
                    bbox_inches="tight", facecolor="white")
    print(f"written at {DPI} dpi:", HERE / "figure_S18_mammalian_expression.png")
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)


if __name__ == "__main__":
    main()
