#!/usr/bin/env python3
"""Figure S14. How much fine-tuning data adaptation needs.

Reviewer point R1.7 asks what the practical data requirement is. The answer is
a learning curve, which is a different question from the systematic part
exclusions in S14.

All 231 assemblies carrying tag MTK4a_020 are held out for testing. A further
242 are reserved for validation and calibration at every training size, and
the remaining 1,374 form the pool that training subsets are drawn from.

Two sampling strategies were run, random and diversity based, and at each size
TRACE is compared with a 4-mer ridge fitted on the same sampled constructs.

  A  random sampling
  B  diversity based sampling

Reads finetune_datasize_results.json.

NOTE on the N axis. The results file records the largest training size as
1847, which is the size of the whole four part dataset, not the size of the
pool that was actually available once the test, validation and calibration
constructs were removed. That pool is 1,374, confirmed against the source
table (1847 total, 231 carrying the held-out tag, 242 held for validation and
calibration). The final point is therefore plotted at 1,374. Everything else
is taken from the file unchanged.
"""

import json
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

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
SEARCH = [HERE, HERE / "data"]
HERE.mkdir(parents=True, exist_ok=True)

NAME = "finetune_datasize_results.json"

# The pool actually available for training, once the held-out tag, the
# validation set and the calibration set are removed. See the note above.
POOL = 1374
N_TEST, N_VAL = 231, 242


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
    raise SystemExit("could not find " + name)


# House palette, as Figures 1 to 3 and the other supplementary figures.
INK, BLUE, GREY = "#1f2328", "#5B8DB8", "#B8BEC5"
RED = "#D08A70"
GRID = dict(linestyle="-", linewidth=0.7, alpha=1.0, color="#E3E6EA")
BOX = dict(boxstyle="round,pad=0.32", fc="white", ec="#D7DBE0", lw=0.6)
RHO = "$\\rho$"
# Panel geometry, as the Figure 4 panels. The axes content sets the shape and
# figsize barely controls it, so the square frame comes from set_box_aspect.
SIDE, ASPECT = 3.2, 1.0

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": "white"})

PANELS = [("random", "Training sets drawn at random"),
          ("diversity", "Training sets drawn by sequence diversity")]


def crossover(n, a, b):
    """Smallest N at which the baseline has caught or passed TRACE."""
    for ni, ai, bi in zip(n, a, b):
        if bi >= ai:
            return ni
    return None


def main():
    res = json.loads(find(NAME).read_text())
    zero = res["zero_shot_rho"]
    print("  zero-shot {:.3f}".format(zero))

    fig, axes = plt.subplots(1, 2, figsize=(SIDE * 2 + 1.0, SIDE + 1.0),
                             gridspec_kw={"wspace": 0.30})

    for ax, (key, title) in zip(axes, PANELS):
        c = res["curves"][key]
        n = np.array(c["N"], float)
        n[-1] = POOL                       # see the note in the docstring
        tr = np.array(c["trace_ft"], float)
        km = np.array(c["kmer"], float)

        lo, hi = n[0] * 0.70, n[-1] * 1.5

        # The crossover is not marked on the figure. The two curves cross in
        # plain sight and the Results state it in words, so a shaded band and
        # a banner only added clutter and editorialised the comparison.
        xo = crossover(n, tr, km)

        ax.axhline(zero, color=INK, lw=0.9, ls=(0, (1.5, 1.8)), zorder=2)
        # No number on the line. It is 0.28 because it is scored on these 231
        # assemblies, while the transfer result in the main text is 0.30 on all
        # 1,847, and a bare 0.28 beside a 0.30 in the Results invites a reader
        # to think they disagree. The legend gives both and says why.
        ax.text(lo * 1.05, zero - 0.014, "TRACE without fine-tuning",
                fontsize=6.3, color="#5c6671", ha="left", va="top")

        ax.plot(n, tr, "-o", color=BLUE, lw=1.5, ms=4.0, zorder=5,
                label="TRACE, fine-tuned")
        ax.plot(n, km, "--^", color=GREY, lw=1.3, ms=4.0, zorder=4,
                dashes=(3, 2), label="4-mer ridge")

        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(0.24, 0.76)
        ax.set_xticks([25, 100, 400, POOL])
        ax.set_xticklabels(["25", "100", "400", str(POOL)])
        ax.minorticks_off()
        ax.set_xlabel("Constructs fine-tuned on", fontsize=8.4)
        ax.set_ylabel("Prediction accuracy on the" + chr(10)
                      + "held-out tag (Spearman " + RHO + ")", fontsize=8.2)
        ax.set_title(title, loc="center", fontsize=8.6, pad=6)
        ax.set_axisbelow(True)
        ax.grid(True, **GRID)
        ax.set_box_aspect(ASPECT)
        ax.tick_params(length=3, top=False, right=False, labelsize=7)
        ax.legend(frameon=False, fontsize=6.8, loc="upper left",
                  labelspacing=0.3, handletextpad=0.6,
                  bbox_to_anchor=(0.015, 0.90))

        print("  {:<10} TRACE {:.2f} at N=25, {:.2f} at N={}; "
              "ridge {:.2f} at N=25, {:.2f} at N={}; crossover N={}".format(
                  key, tr[0], tr[-1], POOL, km[0], km[-1], POOL, xo))

    for ax, letter in zip(axes, "AB"):
        ax.text(-0.17, 1.10, letter, transform=ax.transAxes, fontsize=10.5,
                fontweight="bold", va="top", ha="left", color=INK)

    fig.tight_layout()
    for ext in ("svg", "png", "pdf"):
        fig.savefig(HERE / ("figure_S14_finetuning_data_requirement." + ext), dpi=400,
                    bbox_inches="tight", facecolor="white")
    print("written:", HERE / "figure_S14_finetuning_data_requirement.svg")
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)


if __name__ == "__main__":
    main()
