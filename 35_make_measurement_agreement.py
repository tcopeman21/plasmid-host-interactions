#!/usr/bin/env python3
"""Supplementary Figure S10, replicate agreement in the insert library.

As the reprocessing notebook drew it, unchanged except where it claimed more
than the data shows.

  C  was a single curve titled "Reproducibility is saturated at this depth".
     It thinned the Start sample alongside the two End samples, and because
     both replicates are divided by that one Start, thinning it injects a
     counting error common to both. Common error inflates agreement, most
     where thinning is heaviest, so the curve ran backwards and only looked
     saturated. Holding Start at full depth and thinning the End samples
     alone gives the quantity the reviewer asked for, and it rises with depth
     from 0.52 to 0.75. Both curves are drawn, because the contrast is the
     point.

  D  was titled "Measurement noise decreases with read depth". The quantity
     is the raw count ratio between the two End samples, which carries
     differences in sequencing depth and culture composition as well as
     counting noise, so the title now says what is plotted.

Needs counts_matrix.csv and insert_log_fold_change.csv from the reprocessing
folder. Writes S10_measurement_agreement.svg, .png and .pdf at 600 dpi.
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
try:
    OUT = Path(__file__).resolve().parent
except NameError:
    OUT = Path.cwd()

MIN_START = 5
FRACTIONS = [0.05, 0.10, 0.25, 0.50, 0.75, 1.0]
DRAWS = 5          # random draws per fraction, for the error bars
SEED = 0
DPI = 600

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5,
    "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": "#dcdcdc", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.titlepad": 10, "savefig.dpi": DPI})
SKY, CORAL, GREEN, GREY = "#7EB0D5", "#E1812C", "#3A923A", "#8c8c8c"


def statbox(ax, text):
    ax.text(0.04, 0.96, text, transform=ax.transAxes, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.7", lw=0.8))


def letter(ax, L):
    ax.text(-0.16, 1.14, L, transform=ax.transAxes, fontsize=14,
            fontweight="bold", va="top", ha="left")


def scatter(ax, x, y, n=7000, c=SKY):
    if len(x) > n:
        i = np.random.default_rng(0).choice(len(x), n, replace=False)
        x, y = x[i], y[i]
    ax.scatter(x, y, s=9, c=c, alpha=0.35, edgecolors="none", rasterized=True)


def cpm(c):
    return c / c.sum() * 1e6


def main():
    df = pd.read_csv(LOGFC)
    df.columns = [c.strip() for c in df.columns]
    cm = pd.read_csv(COUNTS)
    cm = cm[cm["start"] >= MIN_START].reset_index(drop=True)
    st = cm["start"].values.astype(np.int64)
    e1 = cm["end1"].values.astype(np.int64)
    e2 = cm["end2"].values.astype(np.int64)
    x = df["log2FC_end1"].values
    y = df["log2FC_end2"].values
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    print(f"  {len(cm):,} variants at Start >= {MIN_START}")

    fig, A = plt.subplots(2, 2, figsize=(9.5, 8.4))
    A = A.ravel()

    # -- A ------------------------------------- replicate scatter --------
    scatter(A[0], x, y)
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    A[0].plot(lim, lim, "--", color=GREY, lw=1)
    A[0].set_xlabel("Replicate 1 log$_2$FC")
    A[0].set_ylabel("Replicate 2 log$_2$FC")
    A[0].set_title("Replicate reproducibility")
    statbox(A[0], f"r = {pearsonr(x, y)[0]:.2f}" + chr(10)
            + f"$\\rho$ = {spearmanr(x, y)[0]:.2f}" + chr(10)
            + f"n = {len(x):,}")
    letter(A[0], "A")
    print(f"  A  r {pearsonr(x, y)[0]:.4f}  rho {spearmanr(x, y)[0]:.4f}")

    # -- B --------------------------------- agreement across deciles -----
    ml = (x + y) / 2
    q = pd.qcut(ml, 10, labels=False, duplicates="drop")
    md = [float(np.mean(np.abs(x[q == b] - y[q == b]))) for b in np.unique(q)]
    A[1].bar(range(len(md)), md, color=SKY, edgecolor="#4f7ea8", lw=0.6)
    A[1].set_xlabel("Measured score decile (low to high)")
    A[1].set_ylabel("Mean |rep 1 $-$ rep 2| (log$_2$FC)")
    A[1].set_title("Agreement across the measured range")
    letter(A[1], "B")
    print(f"  B  deciles {min(md):.3f} to {max(md):.3f}")

    # -- C ---------------------------------- reproducibility vs depth ----
    rng = np.random.default_rng(SEED)
    keep, drop = [], []
    for f in FRACTIONS:
        kk, dd = [], []
        for _ in range(1 if f >= 1 else DRAWS):
            if f >= 1:
                a1, a2, s_ = e1.copy(), e2.copy(), st.copy()
            else:
                a1, a2 = rng.binomial(e1, f), rng.binomial(e2, f)
                s_ = rng.binomial(st, f)
            # identical End counts in both, only the denominator differs
            kk.append(spearmanr(np.log2((cpm(a1) + 1) / (cpm(st) + 1)),
                                np.log2((cpm(a2) + 1) / (cpm(st) + 1)))[0])
            dd.append(spearmanr(np.log2((cpm(a1) + 1) / (cpm(s_) + 1)),
                                np.log2((cpm(a2) + 1) / (cpm(s_) + 1)))[0])
        keep.append((np.mean(kk), np.std(kk)))
        drop.append((np.mean(dd), np.std(dd)))
    pc = [f * 100 for f in FRACTIONS]
    A[2].errorbar(pc, [k[0] for k in keep], yerr=[k[1] for k in keep],
                  fmt="o-", color=SKY, mec="#4f7ea8", ms=8, lw=1.8,
                  capsize=3, label="Start held at full depth")
    A[2].errorbar(pc, [d[0] for d in drop], yerr=[d[1] for d in drop],
                  fmt="s--", color=CORAL, ms=6, lw=1.4, capsize=3,
                  label="Start thinned as well")
    A[2].set_ylim(0.3, 0.9)
    A[2].set_xlabel("% of End-sample reads retained")
    A[2].set_ylabel("Replicate Spearman $\\rho$")
    A[2].set_title("Reproducibility rises with End-sample depth")
    A[2].legend(frameon=False, loc="lower right")
    letter(A[2], "C")
    print("  C  fixed Start  " + " ".join(f"{k[0]:.3f}" for k in keep))
    print("     thinned      " + " ".join(f"{d[0]:.3f}" for d in drop))

    # -- D --------------------------------- count ratio against depth ----
    em = (e1 + e2) / 2
    ratio = np.abs(np.log2((e1 + 1) / (e2 + 1)))
    edges = [0, 20, 50, 100, 200, 500, 1000, 10 ** 9]
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (em >= lo) & (em < hi)
        if sel.sum() > 50:
            xs.append(f"{lo}-{hi if hi < 1e9 else '+'}")
            ys.append(float(np.median(ratio[sel])))
    A[3].bar(range(len(xs)), ys, color=SKY, edgecolor="#4f7ea8", lw=0.6)
    A[3].set_xticks(range(len(xs)))
    A[3].set_xticklabels(xs, rotation=45, ha="right")
    A[3].set_xlabel("Mean End read count")
    A[3].set_ylabel("Median |log$_2$(End 1 / End 2)|")
    # Not called noise. The raw count ratio also carries differences in
    # sequencing depth and in culture composition.
    A[3].set_title("Count ratio between End samples by depth")
    letter(A[3], "D")
    print(f"  D  {ys[0]:.3f} at the lowest bin to {ys[-1]:.3f} at the highest")

    fig.suptitle("Reliability of the degenerate-library measurements",
                 fontsize=13, y=0.995)
    fig.tight_layout()
    for ext in ("svg", "png", "pdf"):
        fig.savefig(OUT / f"S10_measurement_agreement.{ext}", dpi=DPI,
                    bbox_inches="tight", facecolor="white")
    print(f"written at {DPI} dpi:", OUT / "S10_measurement_agreement.svg")
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)


if __name__ == "__main__":
    main()
