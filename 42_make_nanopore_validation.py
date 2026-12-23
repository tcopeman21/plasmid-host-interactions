#!/usr/bin/env python3
"""Supplementary Figure S1, Nanopore read counts against input.

Two checks on the pooled assay, both from the validation run of 19 January
2024, three replicates each.

  A  Reads per million against plasmid size, from an equimolar pool spanning
     2 to 6 kb. Tests whether longer plasmids are counted differently.

  B  Reads per million against the femtomoles loaded, from a pool of
     similarly sized plasmids. Tests whether counts track input across two
     orders of magnitude.

Points are the mean over replicates and error bars their standard deviation.
Correlations are Spearman, over the per-plasmid means.

Reads the two deposited tables. Writes S1_nanopore_validation.svg, .png and
.pdf at 600 dpi.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def _intree(name):
    for _a in Path(__file__).resolve().parents:
        _d = _a / "data"
        if _d.is_dir():
            for _q in sorted(_d.rglob(name)):
                return _q
    raise SystemExit("run this from inside the deposited tree, "
                     "could not find " + name)


SIZE = _intree("nanopore_rpm_against_plasmid_size.csv")
FMOL = _intree("nanopore_rpm_against_femtomole_input.csv")
OUT = Path(__file__).resolve().parent
DPI = 600

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": "#dcdcdc", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.titlepad": 10, "savefig.dpi": DPI})
SKY, CORAL = "#7EB0D5", "#E1812C"


def summarise(path, xcol):
    """One row per plasmid: the x value, and the mean and spread of RPM."""
    d = pd.read_csv(path)
    g = d.groupby(["plasmid", xcol])["reads_per_million"]
    out = g.agg(["mean", "std", "count"]).reset_index()
    return out.sort_values(xcol)


def panel(ax, d, xcol, xlabel, title, colour, logx):
    ax.errorbar(d[xcol], d["mean"], yerr=d["std"], fmt="o", color=colour,
                ecolor=colour, elinewidth=1.0, capsize=3, markersize=6,
                markeredgecolor="white", markeredgewidth=0.6, linestyle="none")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Reads per million")
    ax.set_title(title)
    rho, rp = spearmanr(d[xcol], d["mean"])
    r, pp = pearsonr(d[xcol], d["mean"])
    ax.text(0.04, 0.96,
            "Spearman %s = %.2f, p = %.3f\nPearson r = %.2f, p = %.3f\n"
            "n = %d plasmids" % (chr(0x3C1), rho, rp, r, pp, len(d)),
            transform=ax.transAxes, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      edgecolor="#bdbdbd", linewidth=0.7))
    return rho, rp


def main():
    size = summarise(SIZE, "plasmid_size_bp")
    fmol = summarise(FMOL, "femtomoles_loaded")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    a = panel(axes[0], size, "plasmid_size_bp", "Plasmid size (bp)",
              "Read count against plasmid size", SKY, False)
    b = panel(axes[1], fmol, "femtomoles_loaded",
              "Input (femtomoles)", "Read count against input amount",
              CORAL, True)
    fig.tight_layout()
    for ext in ("svg", "png", "pdf"):
        fig.savefig(OUT / ("S1_nanopore_validation." + ext),
                    bbox_inches="tight")
    plt.close(fig)

    print("A  size      rho = %+.2f  p = %.3f  over %d plasmids"
          % (a[0], a[1], len(size)))
    print("B  input     rho = %+.2f  p = %.3f  over %d plasmids"
          % (b[0], b[1], len(fmol)))
    print("wrote S1_nanopore_validation.svg, .png and .pdf to", OUT)


if __name__ == "__main__":
    main()
