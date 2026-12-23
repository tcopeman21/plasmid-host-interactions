#!/usr/bin/env python3
"""Supplementary Figure S2, fitness against standard plasmid and host metrics.

Three scatter plots of log fold change in DH5a against measurements made on
the same plasmids in isolation.

  A  Plasmid copy number per cell, from qPCR.
  B  Maximum population density reached in culture.
  C  Growth rate.

Each metric is the mean over three biological replicates, with its standard
deviation as the error bar, and fitness carries its own standard deviation
across the three End cultures. Correlations are Spearman.

Reads the deposited host metric table. Writes S2_host_metric_correlations.svg,
.png and .pdf at 600 dpi.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr


def _intree(name):
    for _a in Path(__file__).resolve().parents:
        _d = _a / "data"
        if _d.is_dir():
            for _q in sorted(_d.rglob(name)):
                return _q
    raise SystemExit("run this from inside the deposited tree, "
                     "could not find " + name)


TABLE = _intree("host_metrics_and_copy_number.csv")
OUT = Path(__file__).resolve().parent
DPI = 600

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": "#dcdcdc", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.titlepad": 10, "savefig.dpi": DPI})

PANELS = [
    ("copy_number_per_cell", "copy_number_per_cell_SD",
     "Plasmid copy number per cell", "Copy number per cell", "#7EB0D5"),
    ("maximum_cell_density_OD600", "maximum_cell_density_SD",
     "Maximum population density", "Maximum OD$_{600}$", "#E1812C"),
    ("growth_rate", "growth_rate_SD",
     "Growth rate", "Growth rate (h$^{-1}$)", "#3A923A"),
]


def main():
    d = pd.read_csv(TABLE)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    for ax, (col, sd, title, xlabel, colour) in zip(axes, PANELS):
        s = d.dropna(subset=[col, "average_LFC_DH5a"])
        ax.errorbar(s[col], s["average_LFC_DH5a"],
                    xerr=s[sd] if sd in s else None,
                    yerr=s["LFC_StdDev_DH5a"],
                    fmt="o", color=colour, ecolor=colour, elinewidth=0.9,
                    capsize=2.5, markersize=6, markeredgecolor="white",
                    markeredgewidth=0.6, linestyle="none")
        ax.axhline(0.0, color="#8c8c8c", linewidth=0.9, linestyle="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Log fold change in DH5$\\alpha$")
        ax.set_title(title)
        rho, p = spearmanr(s[col], s["average_LFC_DH5a"])
        ax.text(0.04, 0.96,
                "Spearman %s = %.2f\np = %.3f\nn = %d"
                % (chr(0x3C1), rho, p, len(s)),
                transform=ax.transAxes, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor="#bdbdbd", linewidth=0.7))
        print("%-28s rho = %+.2f  p = %.3f  n = %d"
              % (title, rho, p, len(s)))

    fig.tight_layout()
    for ext in ("svg", "png", "pdf"):
        fig.savefig(OUT / ("S2_host_metric_correlations." + ext),
                    bbox_inches="tight")
    plt.close(fig)
    print("wrote S2_host_metric_correlations.svg, .png and .pdf to", OUT)


if __name__ == "__main__":
    main()
