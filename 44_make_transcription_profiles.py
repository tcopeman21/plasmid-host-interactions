#!/usr/bin/env python3
"""Supplementary Figure S5, strand-resolved transcription profiles.

Forward and reverse transcription at every base of the eight plasmids the
figure shows, chosen to span the range of fitness outcomes. Forward is drawn
above the axis and reverse below it, so the two strands can be compared at a
glance, and each panel is annotated with its peak on either strand.

The values are per-base transcription, not read counts, so the vertical scale
is shared across panels to keep the plasmids comparable.

Reads the deposited profile table. Writes S5_transcription_profiles.svg, .png
and .pdf at 600 dpi.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _intree(name):
    for _a in Path(__file__).resolve().parents:
        _d = _a / "data"
        if _d.is_dir():
            for _q in sorted(_d.rglob(name)):
                return _q
    raise SystemExit("run this from inside the deposited tree, "
                     "could not find " + name)


TABLE = _intree("strand_resolved_transcription_profiles.csv")
OUT = Path(__file__).resolve().parent
DPI = 600

# In the order the legend discusses them, strongest effect first.
ORDER = ["MTK8b_004", "MTK3_009", "MTK4a_021", "MTK4a_018",
         "MTK2_007", "MTK2_008", "MTK5_010", "MTK5_011"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.0, "axes.grid": True, "grid.color": "#e8e8e8",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlepad": 8,
    "savefig.dpi": DPI})
FORWARD, REVERSE = "#7EB0D5", "#E1812C"


def main():
    d = pd.read_csv(TABLE)
    present = [p for p in ORDER if p in set(d["plasmid"])]
    if not present:
        raise SystemExit("none of the eight plasmids are in " + str(TABLE))

    top = max(d["forward_strand"].max(), d["reverse_strand"].max())
    fig, axes = plt.subplots(len(present), 1, sharex=False,
                             figsize=(8.4, 1.55 * len(present)))
    axes = [axes] if len(present) == 1 else list(axes)

    for ax, name in zip(axes, present):
        s = d[d["plasmid"] == name].sort_values("position_bp")
        ax.fill_between(s["position_bp"], 0, s["forward_strand"],
                        color=FORWARD, linewidth=0, label="Forward strand")
        ax.fill_between(s["position_bp"], 0, -s["reverse_strand"],
                        color=REVERSE, linewidth=0, label="Reverse strand")
        ax.axhline(0.0, color="#4d4d4d", linewidth=0.8)
        ax.set_ylim(-top * 1.08, top * 1.08)
        ax.set_xlim(0, s["position_bp"].max())
        ax.set_ylabel(name, rotation=0, ha="right", va="center", labelpad=12)
        ax.set_yticks([])
        ax.text(0.995, 0.93,
                "peak forward %.0f, reverse %.0f"
                % (s["forward_strand"].max(), s["reverse_strand"].max()),
                transform=ax.transAxes, va="top", ha="right", fontsize=8.5,
                color="#4d4d4d")
        print("%-12s %5d bases  peak forward %9.1f  peak reverse %9.1f"
              % (name, len(s), s["forward_strand"].max(),
                 s["reverse_strand"].max()))

    axes[-1].set_xlabel("Position in plasmid (bp)")
    axes[0].legend(loc="upper left", frameon=False, ncol=2,
                   bbox_to_anchor=(0.0, 1.45))
    fig.tight_layout()
    for ext in ("svg", "png", "pdf"):
        fig.savefig(OUT / ("S5_transcription_profiles." + ext),
                    bbox_inches="tight")
    plt.close(fig)
    print("wrote S5_transcription_profiles.svg, .png and .pdf to", OUT)


if __name__ == "__main__":
    main()
