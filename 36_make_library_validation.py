#!/usr/bin/env python3
"""Supplementary Figure S11, library composition, coverage and robustness.

As the reprocessing notebook drew the panels, unchanged except for three
titles that asserted more than the data shows.

  B  "Mild GC bias in representation" called the association a bias. The
     caption is careful not to, because nothing here says whether it arose
     during library preparation, propagation or sequencing.
  C  "Library coverage & attrition (N% modelled)" duplicated the numbers
     already printed on the bars.
  D  "Two independent pipelines agree" was wrong. Both analyses run on the
     same reads, so they are not independent, and the revised caption says so.

Everything else, including the sampling seed in scat(), is as the notebook
had it, so the panels are otherwise identical.
"""

import os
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
from scipy.stats import pearsonr, spearmanr

# Every input is resolved inside the deposited tree, so this runs from a
# clean checkout.
def _intree(name):
    for _a in Path(__file__).resolve().parents:
        _d = _a / "data"
        if _d.is_dir():
            for _q in sorted(_d.rglob(name)):
                return _q
    raise SystemExit("run this from inside the deposited tree, "
                     "could not find " + name)

LOGFC = _intree("insert_log_fold_change.csv")
COUNTS = _intree("counts_matrix.csv")
OLD = _intree("insert_log_fold_change_superseded.csv")
OUT = Path(__file__).resolve().parent if "__file__" in dir() else Path.cwd()

SCAR5, SCAR3 = "AAGC", "AATG"
MIN_START = 5
RECOVERED, DESIGNED, TRANSFORMED = 907591, None, None

# The scatter panels are rasterised, so the raster resolution is what the png
# and the embedded images inside the pdf and svg are drawn at. 600 is well
# above any journal requirement. Submit the pdf or the svg where you can,
# since the axes, text and bars in those stay vector at any size.
DPI = 600

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 11, "axes.grid": True,
    "grid.color": "#dcdcdc", "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.spines.top": True, "axes.spines.right": True,
    "axes.titlepad": 10, "savefig.dpi": DPI})

SKY, CORAL, GREEN, GREY = "#7EB0D5", "#E1812C", "#3A923A", "#8c8c8c"


def statbox(ax, t):
    ax.text(0.04, 0.96, t, transform=ax.transAxes, va="top",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.7", lw=0.8))


def letter(ax, L):
    # Sits clear of the title rather than level with it, so a long title
    # cannot run into the panel letter.
    ax.text(-0.16, 1.14, L, transform=ax.transAxes, fontsize=14,
            fontweight="bold", va="top")


def scat(ax, x, y, n=7000, c=SKY):
    if len(x) > n:
        i = np.random.default_rng(0).choice(len(x), n, replace=False)
        x, y = x[i], y[i]
    ax.scatter(x, y, s=9, c=c, alpha=0.35, edgecolors="none", rasterized=True)


def main():
    df = pd.read_csv(LOGFC)
    df.columns = [c.strip() for c in df.columns]
    cm = pd.read_csv(COUNTS)
    cm = cm[cm["start"] >= MIN_START].reset_index(drop=True)
    s = cm["start"].values.astype(float)
    print(f"  {len(cm):,} variants at Start >= {MIN_START}")

    f2, B = plt.subplots(2, 2, figsize=(9.5, 8.4))
    B = B.ravel()

    # -- A ------------------------------------------- abundance -----------
    for col, lab, c in (("start", "Start", SKY), ("end1", "End-1", CORAL),
                        ("end2", "End-2", GREEN)):
        v = cm[col].values.astype(float)
        print(f"     {lab:<6} {int((v == 0).sum()):,} zero counts")
        v = v[v > 0]
        B[0].hist(np.log10(v), bins=70, histtype="step", lw=1.6, color=c,
                  label=lab)
    B[0].set_xlabel("log$_{10}$ read count")
    B[0].set_ylabel("Variants")
    B[0].legend(frameon=False)
    B[0].set_title("Per-timepoint abundance")
    letter(B[0], "A")

    # -- B ---------------------------------- GC and representation --------
    seqs = cm["sequence"].astype(str)
    gc = seqs.apply(lambda z: (z.count("G") + z.count("C")) / max(1, len(z))).values
    mm = s > 0
    rgc = spearmanr(gc[mm], np.log10(s[mm]))[0]
    scat(B[1], gc[mm], np.log10(s[mm]))
    B[1].set_xlabel("Insert GC fraction")
    B[1].set_ylabel("log$_{10}$ Start count")
    B[1].set_title("GC fraction and initial representation")
    statbox(B[1], f"GC vs count  $\\rho$ = {rgc:.2f}")
    letter(B[1], "B")
    print(f"  B  GC vs Start count rho = {rgc:.3f}")

    # -- C ------------------------------- recovery and filtering ----------
    modelled = len(df)
    stg, val = [], []
    if DESIGNED:
        stg += ["Designed"]; val += [DESIGNED]
    if TRANSFORMED:
        stg += ["Transformed"]; val += [TRANSFORMED]
    stg += ["Recovered inserts", f"Modelled (Start$\\geq${MIN_START})"]
    val += [RECOVERED, modelled]
    B[2].barh(range(len(stg)), val, color=SKY, edgecolor="#4f7ea8", lw=0.6)
    B[2].set_yticks(range(len(stg)))
    B[2].set_yticklabels(stg)
    B[2].invert_yaxis()
    for i, v in enumerate(val):
        B[2].text(v, i, f" {v:,}", va="center", fontsize=9)
    B[2].set_xlabel("Unique insert sequences")
    B[2].set_title("Sequence recovery and filtering")
    letter(B[2], "C")
    print(f"  C  {RECOVERED:,} recovered, {modelled:,} modelled "
          f"({100 * modelled / RECOVERED:.0f}%)")

    # -- D ------------------------- original against reprocessed ----------
    if OLD.exists():
        old = pd.read_csv(OLD)
        old.columns = [c.strip() for c in old.columns]
        om = ("log2FC_mean" if "log2FC_mean" in old.columns
              else [c for c in old.columns if "mean" in c.lower()][0])
        nn = df[["sequence", "log2FC_mean"]].copy()
        nn["ws"] = SCAR5 + nn["sequence"].astype(str) + SCAR3
        mg = nn.merge(old[["sequence", om]].rename(columns={"sequence": "os",
                                                            om: "ol"}),
                      left_on="ws", right_on="os", how="inner")
        ox = mg["ol"].values.astype(float)
        oy = mg["log2FC_mean"].values.astype(float)
        gd = np.isfinite(ox) & np.isfinite(oy)
        ox, oy = ox[gd], oy[gd]
        scat(B[3], ox, oy)
        lim = [min(ox.min(), oy.min()), max(ox.max(), oy.max())]
        B[3].plot(lim, lim, "--", color=GREY, lw=1)
        statbox(B[3], f"r = {pearsonr(ox, oy)[0]:.3f}\n"
                      f"$\\rho$ = {spearmanr(ox, oy)[0]:.3f}\n"
                      f"n = {len(ox):,}")
        print(f"  D  n = {len(ox):,}, r = {pearsonr(ox, oy)[0]:.4f}, "
              f"rho = {spearmanr(ox, oy)[0]:.4f}")
    B[3].set_xlabel("log$_2$FC (original analysis)")
    B[3].set_ylabel("log$_2$FC (reprocessed)")
    # Shortened to one line. The full wording from the caption needs about
    # five inches at this font size against three and a half of panel, so on
    # one line it ran under the panel letter and on two it crowded it.
    B[3].set_title("Original versus reprocessed estimates")
    letter(B[3], "D")

    f2.suptitle("Library composition and analysis robustness",
                fontsize=13, y=0.995)
    f2.tight_layout()
    for ext in ("png", "pdf", "svg"):
        f2.savefig(OUT / f"S11_library_validation.{ext}", dpi=DPI,
                   bbox_inches="tight", facecolor="white")
    print(f"written at {DPI} dpi:", OUT / "S11_library_validation.png")
    if _display is not None:
        try:
            _display(f2)
        except Exception:
            pass
    plt.close(f2)


if __name__ == "__main__":
    main()
