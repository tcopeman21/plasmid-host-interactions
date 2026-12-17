#!/usr/bin/env python3
"""Figure S12. How AT-tract load acts on the host.

Three panels, one chain, read left to right.

  A  what the model learned. Inserts binned by AT-tract load, measured log2
     fold change beside the U-Net prediction. The model reproduces the dose
     response without being given any compositional feature.

  B  how AT content acts. AT tracts are not themselves a host interaction.
     They are the substrate two classes of host binding site are built from.
     sigma70 -10 elements rise more than six-fold across the series, because
     the -10 consensus TATAAT is itself entirely A and T, and binding sites
     for the nucleoid-associated and global regulators rise more than
     twelve-fold, because those proteins bind AT-rich DNA.

  C  and the cost. Inserts carrying more of either site class propagate less
     well, and the model predicts that decline.

The chain is compositional throughout. AT content, the elements it builds and
the fitness cost are not separable measurements at this resolution, which is
why counting elements adds nothing to counting composition, and why
composition is the variable a redesign can act on.

Reads library_mechanism_features.csv.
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
from scipy import stats

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
SEARCH = [HERE, HERE / "data"]
HERE.mkdir(parents=True, exist_ok=True)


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


INK, BLUE, GREY = "#1f2328", "#5B8DB8", "#B8BEC5"
RED = "#D08A70"
# Panel A shows all inserts rather than one motif class, so it is drawn in a
# neutral mid grey. Black read as a fourth category beside the three colours.
SLATE = "#6F767D"
GRID = dict(linestyle="-", linewidth=0.7, alpha=1.0, color="#E3E6EA")
BOX = dict(boxstyle="round,pad=0.32", fc="white", ec="#D7DBE0", lw=0.6)
RHO, GEQ = "$\\rho$", "$\\geq$"
SIGMA = "$\\sigma^{70}$"
S70 = "$\\sigma^{70}$ $-$10"
MAXAT, MAXSITE = 10, 5

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": "white"})

SERIES = ((RED, "minus10_like", S70 + " elements"),
          (BLUE, "global_sites", "TFBS, global class"))


LABELS = []


def _place_labels(fig):
    """Lift labels just far enough that no two of them overlap.

    Each label starts directly above its own marker. Only pairs that actually
    share horizontal space are separated, and separation is always upward, so
    a label never drops onto its marker and never drifts sideways away from
    the point it names. Measuring the text extent from the renderer means this
    holds at whatever size the figure is finally saved.
    """
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for ax, texts in LABELS:
        inv = ax.transData.inverted()
        x0, x1, h = [], [], []
        for t, *_ in texts:
            b = t.get_window_extent(renderer=rend)
            p0, p1 = inv.transform((b.x0, b.y0)), inv.transform((b.x1, b.y1))
            x0.append(min(p0[0], p1[0]))
            x1.append(max(p0[0], p1[0]))
            h.append(abs(p1[1] - p0[1]))
        y = np.array([t.get_position()[1] for t, *_ in texts], float)

        up = np.array([u for *_, u in texts], bool)

        def clash(i, j):
            return up[i] == up[j] and not (x1[i] < x0[j] or x1[j] < x0[i])

        # Labels set above a marker are only ever lifted further, those set
        # below are only ever lowered, so no label crosses its own point.
        for _ in range(40):
            moved = False
            for j in np.argsort(np.where(up, y, -y)):
                for i in range(len(texts)):
                    if i == j or not clash(i, j):
                        continue
                    need = 0.62 * (h[i] + h[j])
                    if up[j] and y[i] <= y[j] and y[j] - y[i] < need:
                        y[j] = y[i] + need
                        moved = True
                    elif not up[j] and y[i] >= y[j] and y[i] - y[j] < need:
                        y[j] = y[i] - need
                        moved = True
            if not moved:
                break

        lo, hi = ax.get_ylim()
        for (t, _, _, _), yy in zip(texts, y):
            t.set_y(min(max(yy, lo + 0.6 * max(h)), hi - 0.6 * max(h)))


def band(ax, xs, v, sel, color, label=None, dashed=None):
    mu = np.array([v[sel == k].mean() for k in xs])
    se = np.array([v[sel == k].std(ddof=1) / np.sqrt((sel == k).sum())
                   for k in xs])
    ax.fill_between(xs, mu - 1.96 * se, mu + 1.96 * se, color=color,
                    alpha=0.20, lw=0)
    ax.plot(xs, mu, "-o", color=color, lw=1.4, ms=3.4, label=label)
    if dashed is not None:
        dm = np.array([dashed[sel == k].mean() for k in xs])
        ax.plot(xs, dm, "--", color=color, lw=1.1, dashes=(3, 2))
    return mu


def main():
    d = pd.read_csv(find("library_mechanism_features.csv"))
    lfc, pred = d["LFC"].values, d["prediction"].values
    at = np.minimum(d["AT_tracts"].values, MAXAT)
    xs_at = np.arange(MAXAT + 1)
    tk_at = [str(k) for k in xs_at[::2][:-1]] + [str(MAXAT) + "+"]
    print("  {:,} inserts".format(len(d)))

    g = pd.read_csv(find("motif_at_dependence.csv"))
    GLOB = {"arcA", "crp", "fis", "fnr", "fur", "hns", "ihf", "lrp",
            "ompR", "narL", "narP"}
    SIG = {"rpoD15", "rpoD16", "rpoD17", "rpoD18", "rpoD19"}
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.4),
                             gridspec_kw={"wspace": 0.38, "hspace": 0.50})
    axes = axes.ravel()

    # -- A ------------------------------------------ what it learned ------
    ax = axes[0]
    band(ax, xs_at, lfc, at, SLATE, "Measured")
    mu = np.array([pred[at == k].mean() for k in xs_at])
    ax.plot(xs_at, mu, "--", color=SLATE, lw=1.2, dashes=(3, 2),
            label="U-Net predicted")
    ax.set_xlabel("AT tracts per insert (" + GEQ + " 6 bp)", fontsize=8.4)
    ax.set_ylabel("log$_2$ fold change", fontsize=8.4)
    ax.set_xticks(xs_at[::2])
    ax.set_xticklabels(tk_at)
    ax.legend(frameon=False, fontsize=7.2, loc="lower left")
    ax.set_title("Fitness falls as AT tracts accumulate", loc="center",
                 fontsize=8.6, pad=6)
    ax.set_axisbelow(True)
    ax.grid(True, **GRID)
    ax.tick_params(length=3, top=False, right=False, labelsize=7)
    num = den = 0.0
    for k in xs_at:
        s = at == k
        if s.sum() > 50:
            num += stats.spearmanr(pred[s], lfc[s]).statistic * s.sum()
            den += s.sum()
    w = num / den
    o = stats.spearmanr(pred, lfc).statistic
    ax.text(0.96, 0.96,
            "within a tract count " + RHO + " = {:.2f}".format(w) + chr(10)
            + "across all inserts " + RHO + " = {:.2f}".format(o),
            transform=ax.transAxes, ha="right", va="top", fontsize=6.6,
            bbox=BOX, linespacing=1.45)

    # -- B ---------------------------------- which motifs AT content picks --
    ax = axes[1]
    atm = g["motif_AT"].values * 100
    rhom = g["rho_with_AT_tracts"].values
    mot = g["motif"].values
    glob = np.array([m in GLOB for m in mot])
    sig = np.array([m in SIG for m in mot])
    other = ~(glob | sig)
    ax.scatter(atm[other], rhom[other], s=15, facecolor=GREY,
               edgecolor="white", lw=0.4, zorder=3, label="other classes")
    ax.scatter(atm[sig], rhom[sig], s=28, facecolor=RED, edgecolor="white",
               lw=0.6, zorder=5, label=SIGMA + "-like")
    ax.scatter(atm[glob], rhom[glob], s=28, facecolor=BLUE,
               edgecolor="white", lw=0.6, zorder=5, label="global")
    # Name only the four nucleoid-associated proteins the legend calls out.
    # Labelling all eleven global-class points made them collide with each
    # other and with unrelated markers, and the remaining points are already
    # identified as global by their colour.
    # Name every global-class motif, each centred directly above its own
    # marker. _place_labels then lifts only those that would overlap another
    # label. The faint white backing keeps a label legible where it crosses
    # one of the grey points, which is unavoidable with 68 motifs in a panel.
    xr = atm.max() - atm.min()
    yr = rhom.max() - rhom.min()
    texts = []
    gi = np.where(glob)[0]
    for rank, i in enumerate(gi[np.argsort(atm[gi])]):
        # Alternate above and below along the x axis. Four of these motifs sit
        # within three AT-content points of each other at almost the same
        # correlation, so stacking them all above one marker carried the
        # topmost label a long way from the point it names. Alternating splits
        # that run into two sets that no longer overlap, and every label stays
        # next to its own marker.
        up = rank % 2 == 0
        t = ax.text(atm[i], rhom[i] + (0.040 if up else -0.040) * yr, mot[i],
                    fontsize=6.4, color="#2f5d85", ha="center",
                    va="bottom" if up else "top", zorder=6, clip_on=False,
                    bbox=dict(boxstyle="square,pad=0.10", fc="white",
                              ec="none", alpha=0.72))
        texts.append((t, atm[i], rhom[i], up))
    LABELS.append((ax, texts))

    rr = stats.spearmanr(atm, rhom)
    ax.set_xlabel("AT content of the motif consensus (%)", fontsize=8.4)
    ax.set_ylabel("Correlation of site count" + chr(10)
                  + "with AT-tract load (" + RHO + ")", fontsize=8.2)
    ax.set_title("AT-rich motifs track AT-tract load", loc="center",
                 fontsize=8.6, pad=6)
    ax.set_axisbelow(True)
    ax.grid(True, **GRID)
    ax.tick_params(length=3, top=False, right=False, labelsize=7)
    pad = 0.08 * (rhom.max() - rhom.min())
    ax.set_ylim(rhom.min() - pad, rhom.max() + 2.6 * pad)
    ax.set_xlim(atm.min() - 0.05 * xr, atm.max() + 0.11 * xr)
    ax.legend(frameon=False, fontsize=6.4, loc="lower right",
              handletextpad=0.3, borderpad=0.2, labelspacing=0.25)
    ax.text(0.035, 0.97,
            RHO + " = {:.2f}, P = {:.0g}".format(rr.statistic, rr.pvalue),
            transform=ax.transAxes, ha="left", va="top", fontsize=6.8,
            bbox=BOX)

    # -- C --------------------------------------- what AT content builds --
    ax = axes[2]
    for col, key, lab in SERIES:
        band(ax, xs_at, d[key].values.astype(float), at, col, lab)
    ax.set_xlabel("AT tracts per insert (" + GEQ + " 6 bp)", fontsize=8.4)
    ax.set_ylabel("Binding sites per insert", fontsize=8.4)
    ax.set_xticks(xs_at[::2])
    ax.set_xticklabels(tk_at)
    # Driven by the data. A fixed upper limit clipped the global-class line
    # and its confidence band at the highest tract counts.
    top = max(d[k].values[at == MAXAT].mean() for _, k, _ in SERIES)
    ax.set_ylim(0, top * 1.22)
    ax.legend(frameon=False, fontsize=7.2, loc="upper left")
    ax.set_title("AT tracts build host binding sites", loc="center",
                 fontsize=8.6, pad=6)
    ax.set_axisbelow(True)
    ax.grid(True, **GRID)
    ax.tick_params(length=3, top=False, right=False, labelsize=7)
    r10 = stats.spearmanr(d["AT_tracts"], d["minus10_like"]).statistic
    rnp = stats.spearmanr(d["AT_tracts"], d["global_sites"]).statistic
    ax.text(0.96, 0.05,
            S70 + " " + RHO + " = {:.2f}".format(r10) + chr(10)
            + "global class " + RHO + " = {:.2f}".format(rnp) + chr(10)
            + "sequence counts, not" + chr(10) + "model output",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.6,
            bbox=BOX, linespacing=1.45)

    # -- D --------------------------------------------- and the cost ------
    ax = axes[3]
    for col, key, lab in SERIES:
        v = np.minimum(d[key].values, MAXSITE)
        xs = np.array([k for k in range(MAXSITE + 1) if (v == k).sum() > 200])
        band(ax, xs, lfc, v, col, lab + ", measured", dashed=pred)
        ax.plot([], [], "--", color=col, lw=1.2, dashes=(3, 2),
                label=lab + ", predicted")
    ax.set_xlabel("Binding sites per insert", fontsize=8.4)
    ax.set_ylabel("log$_2$ fold change", fontsize=8.4)
    ax.set_xticks(np.arange(MAXSITE + 1))
    ax.set_xticklabels([str(k) for k in range(MAXSITE)]
                       + [str(MAXSITE) + "+"])
    h, l = ax.get_legend_handles_labels()
    order = [0, 2, 1, 3]
    ax.legend([h[i] for i in order], [l[i] for i in order], frameon=False,
              fontsize=6.6, loc="lower left", labelspacing=0.3)
    ax.set_title("More binding sites, lower fitness", loc="center",
                 fontsize=8.6, pad=6)
    ax.set_axisbelow(True)
    ax.grid(True, **GRID)
    ax.tick_params(length=3, top=False, right=False, labelsize=7)

    for ax, letter in zip(axes, "ABCD"):
        ax.text(-0.17, 1.10, letter, transform=ax.transAxes, fontsize=10.5,
                fontweight="bold", va="top", ha="left", color=INK)

    fig.tight_layout()
    _place_labels(fig)
    for ext in ("svg", "png", "pdf"):
        fig.savefig(HERE / ("S12_unet_mechanism." + ext), dpi=400,
                    bbox_inches="tight", facecolor="white")
    print("written:", HERE / "S12_unet_mechanism.svg")
    print("  A  within-bin {:.3f}, overall {:.3f}".format(w, o))
    m10, nap = d["minus10_like"].values, d["global_sites"].values
    print("  B  -10 {:.2f} -> {:.2f} (rho {:.2f});  nucleoid {:.2f} -> {:.2f}"
          " (rho {:.2f})".format(m10[at == 0].mean(), m10[at == MAXAT].mean(),
                                 r10, nap[at == 0].mean(),
                                 nap[at == MAXAT].mean(), rnp))
    for _, key, lab in SERIES:
        v = np.minimum(d[key].values, MAXSITE)
        print("  C  {:<24} LFC {:+.3f} -> {:+.3f}".format(
            key, lfc[v == 0].mean(), lfc[v == MAXSITE].mean()))
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)


if __name__ == "__main__":
    main()
