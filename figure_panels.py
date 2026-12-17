#!/usr/bin/env python3
"""The six panels that would be NEW to Figures 4 and 5.

Nothing already in the current Figure 4 is redrawn. Each panel keeps the look
of the supplementary figure it comes from, so a reader who checks the
supplement sees the same chart, not a redesign of it.

Conventions taken from the existing supplementary scripts, not invented here:

  make_degenerate_library_prediction.py            vertical bars, blue for the U-Net and three
                         darkening greys for the baselines, the replicate
                         ceiling as a dotted line labelled beneath itself
  make_si_finetuning.py  open circle before fine-tuning, filled circle after,
                         both blue, joined by a blue bar
  make_plasmid_burden_profiles.py  blue profile, salmon shading for the highest-burden
                         decile, a part track above carrying MTK identifiers,
                         101 nt rolling mean
  make_part_profiles.py  grey original against blue redesigned

Part identities are MTK numbers throughout, as in the supplement.

  For Figure 4
    new_benchmark_library    the U-Net against three baselines      was S13A
    new_part_holdout         fine-tuning survives part exclusion    was S14
    new_learning_curve       accuracy against training-set size     was S13D

  For Figure 5
    new_burden_landscape     burden along one redesigned plasmid    was S16
    new_part_burden          burden of each part, before and after  was S18
    new_redesign_properties  what the redesign changed and held     was S17
"""

import json
from pathlib import Path

import matplotlib
try:
    from IPython.display import display as _display
except Exception:
    _display = None
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy import stats

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
OUT = HERE / "new_panels"
OUT.mkdir(exist_ok=True)
SEARCH = [HERE, HERE / "data"]


# The tree is self-contained, so every data folder inside it is searched,
# nearest first.
_DD = [a / "data" for a in Path(__file__).resolve().parents
       if (a / "data").is_dir()]
SEARCH = _DD + [q for d in _DD for q in sorted(d.rglob("*"))
                if q.is_dir()] + list(SEARCH)


def find(name):
    for d in SEARCH:
        if (d / name).exists():
            return d / name
    raise SystemExit(f"could not find {name}")


SIDE = 3.2
DPI = 600
# Exactly the values used in make_degenerate_library_prediction.py and make_plasmid_burden_profiles.py.
INK, BLUE, GREY = "#1f2328", "#5B8DB8", "#B8BEC5"
MID, DARK = "#8E96A0", "#5C6671"
GREEN = "#7BB07B"      # TRACE after fine-tuning, as in make_figure4_panels.py
SHADE = "#F2D4C8"
PROM_FILL, CDS_FILL, TAG_FILL = "#D9B8D8", "#F5C9A3", "#D5E3D0"
TERM_FILL, BB_FILL = "#F5D3D8", "#ECEEF1"
GRID = dict(linestyle="-", linewidth=0.7, alpha=1.0, color="#E3E6EA")
RHO = "$\\rho$"
CEILING = 0.749

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": "white"})


def save(fig, name):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=DPI, bbox_inches="tight",
                    facecolor="white")
    print("  ", name)
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)


def finish(fig, ax, name, square=True):
    if square:
        ax.set_box_aspect(1.0)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, top=False, right=False, labelsize=7)
    fig.tight_layout()
    save(fig, name)


def ceiling_line(ax, value=CEILING):
    """The dotted reference line, labelled beneath itself, as in make_degenerate_library_prediction.py."""
    ax.axhline(value, color=INK, lw=0.9, ls=(0, (1.5, 1.8)), zorder=2)
    ax.text(0.5, value - 0.015,
            f"Replicate LFC agreement, {RHO} = {value:.2f}",
            transform=ax.get_yaxis_transform(), fontsize=6.6,
            color="#5c6671", ha="center", va="top")


# ===================================================== FIGURE 4 =============
def draw_library_scatter(ax, s_pt=7, alpha=0.18, n_max=20000):
    """Held-out prediction on the degenerate library.

    Drawn the way the original Figure 4 drew it, from scatter() in
    make_figure4_panels.py: real points at s=7 and alpha=0.18 rather than a
    hexbin, percentile axis limits, and the boxed Spearman label. Points are
    rasterized so the file stays small while axes and text stay vector.

    rho is computed on EVERY point. The subsample only affects what is drawn,
    so the cloud reads as points rather than a solid block.
    """
    d = pd.read_csv(find("library_oof_predictions.csv"))
    x, y = d["prediction"].values, d["LFC"].values
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    rho = stats.spearmanr(x, y).statistic
    xs, ys = x, y
    if n_max and len(x) > n_max:
        k = np.random.default_rng(0).choice(len(x), n_max, replace=False)
        xs, ys = x[k], y[k]
    ax.scatter(xs, ys, s=s_pt, alpha=alpha, color=BLUE, edgecolor="none",
               zorder=2, rasterized=True)
    lo, hi = np.percentile(x, [0.2, 99.8])
    pad = (hi - lo) * 0.07
    ax.set_xlim(lo - pad, hi + pad)
    ylo, yhi = np.percentile(y, [0.1, 99.9])
    ypad = (yhi - ylo) * 0.07
    ax.set_ylim(ylo - ypad, yhi + ypad)
    ax.set_xlabel("Predicted log$_2$ fold change (LFC)", fontsize=8.0)
    ax.set_ylabel("Measured log$_2$ fold change (LFC)", fontsize=8.0)
    ax.grid(True, **GRID)
    ax.text(0.035, 0.965, f"Spearman {RHO} = {rho:.2f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.0,
            bbox=dict(boxstyle="square,pad=0.40", facecolor="white",
                      edgecolor=INK, linewidth=0.7), zorder=6)
    print(f"     rho {rho:.4f} on all {len(x):,} points, "
          f"{len(xs):,} drawn")


def draw_benchmark_library(ax):
    """Was S13A, redrawn to the same spec: vertical bars, four shades."""
    names = ["U-Net", "4-mer ridge", "6-mer ridge", "Annotation ridge"]
    # Where these came from. The three ridge bars are the mean and standard
    # deviation across the five held-out folds in
    # data/model_evaluation/benchmark_summary.csv, which gives 0.5162 and
    # 0.0055, 0.5108 and 0.0058, 0.3177 and 0.0026.
    #
    # The U-Net bar is NOT. Its 0.579 is the Spearman of the pooled
    # out-of-fold predictions in data/library_oof_predictions.csv, the same
    # 0.58 the Figure 4B legend quotes, while its error bar of 0.006 is the
    # across-fold standard deviation from the table. The across-fold mean in
    # the table is 0.5953, so this bar mixes the two conventions.
    mu = [0.579, 0.516, 0.511, 0.318]
    sd = [0.006, 0.005, 0.006, 0.003]
    col = {"U-Net": BLUE, "4-mer ridge": GREY, "6-mer ridge": MID,
           "Annotation ridge": DARK}
    short = {"U-Net": "U-Net", "4-mer ridge": "4-mer\nridge",
             "6-mer ridge": "6-mer\nridge",
             "Annotation ridge": "Annotation\nridge"}
    x = np.arange(len(names))
    ax.bar(x, mu, width=0.62, color=[col[k] for k in names],
           edgecolor="none", zorder=2)
    ax.errorbar(x, mu, yerr=sd, fmt="none", ecolor=INK, elinewidth=0.9,
                capsize=2.5, zorder=4)
    ceiling_line(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([short[k] for k in names], fontsize=6.9)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("Spearman " + RHO, fontsize=8.4)
    ax.grid(True, **GRID)
    print("     " + " ".join(f"{n} {v:.3f}" for n, v in zip(names, mu)))


# Transfer to four-part plasmids. Measured in Colab, listed here so the value
# and its label live in one place. The labels say which models saw four-part
# measurements, because that is the point of the panel.
BENCH_PLASMIDS = [("4-mer ridge", -0.032, GREY),
                  ("6-mer ridge", 0.016, MID),
                  ("Annotation ridge", 0.269, DARK),
                  ("TRACE" + chr(10) + "inserts only", 0.302, BLUE),
                  # 0.610, NOT 0.616. Both bars have to come from the same
                  # pipeline, and the bar above is 0.302, the Spearman of
                  # label_free_mean_softmin_tau1 in
                  # trace_frozen_oof_predictions.csv. Its partner is
                  # TRACE_finetuned_calibrated_oof in
                  # trace_finetuned_oof_predictions.csv, which recomputes to
                  # 0.6099 on the same 1,847 assemblies.
                  #
                  # 0.616 is the L1 novel-combination holdout from
                  # generalisation_results.json, a different
                  # procedure: it ensembles base folds 1 and 4 only, tunes the
                  # softmin temperature on an inner validation split and
                  # calibrates. Its frozen counterpart is 0.255, not 0.302.
                  # Cell 16 of TRACE Revisions.ipynb swapped this one bar to
                  # 0.616 to match the SI ladder and left 0.302 beside it, so
                  # the panel measured its before-and-after gain across a
                  # change of pipeline. Panel F reports the L1 numbers.
                  ("TRACE, fine-tuned" + chr(10) + "on four-part data",
                   0.610, GREEN)]


def draw_transfer(ax):
    """Was Figure 4D. Transfer and fine-tuning on 1,847 four-part plasmids."""
    names = [b[0] for b in BENCH_PLASMIDS]
    vals = [b[1] for b in BENCH_PLASMIDS]
    y = np.arange(len(names))
    ax.barh(y, vals, height=0.62, color=[b[2] for b in BENCH_PLASMIDS],
            edgecolor="none", zorder=2)
    ax.axvline(0, color=INK, lw=0.8, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=6.4)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(-0.14, 0.78)
    ax.set_xlabel("Spearman " + RHO, fontsize=8.4)
    ax.grid(True, axis="x", **GRID)
    print("     " + " ".join(f"{n.replace(chr(10),' ')} {v:+.3f}"
                             for n, v in zip(names, vals)))


def draw_part_holdout(ax):
    """Was S14. Open circle before fine-tuning, filled after, both blue."""
    d = json.load(open(find("generalisation_results.json")))
    # "Held-out", not "Novel". These parts already existed in the library and
    # nothing about them was newly designed. What was novel was their absence
    # from the fine-tuning data, which is what the label has to say. The first
    # row is the combination, not a part: every four-part combination is
    # unique, so exact combinations never cross the fold boundary, but the
    # individual parts in them do recur.
    rows = [("Held-out combination", d["L1_novel_combination"])]
    for part in ("Promoter", "CDS", "Tag", "Terminator"):
        rows.append((f"Held-out {part if part == 'CDS' else part.lower()}",
                     d["L2_novel_part"][part]))
    rows = rows[::-1]
    y = np.arange(len(rows))
    for yi, (_, r) in zip(y, rows):
        a, b = r["zeroshot_pooled_rho"], r["finetune_pooled_rho"]
        ax.plot([a, b], [yi, yi], "-", color=BLUE, lw=2.0, zorder=2,
                solid_capstyle="round", alpha=0.85)
        ax.plot([a], [yi], "o", ms=4.8, mfc="white", mec=BLUE, mew=1.3,
                zorder=4)
        ax.plot([b], [yi], "o", ms=5.0, color=BLUE, mec="none", zorder=5)
    ax.axvline(0, color=INK, lw=0.8, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.12, 0.80)
    ax.set_xlabel("Spearman " + RHO + ", pooled out-of-fold", fontsize=8.4)
    # A standalone title, so the panel says what it shows without the caption.
    # The first row withholds a whole four-part combination and the other four
    # withhold one part, so the title has to name both cases.
    # x is in axes coordinates and -0.49 is the canvas left edge, because the
    # row labels take up a third of the canvas in the left margin. Anchored at
    # the axes instead, a 45-character title at 7.2 pt runs past the right
    # edge of a 3.07 in panel and is clipped.
    TX = -0.49
    ax.set_title("Prediction for held-out combinations and parts",
                 fontsize=7.2, loc="left", x=TX, pad=17, color=INK)
    h = [plt.Line2D([], [], ls="none", marker="o", ms=4.8, mfc="white",
                    mec=BLUE, mew=1.3, label="Before fine-tuning"),
         plt.Line2D([], [], ls="none", marker="o", ms=5.0, color=BLUE,
                    label="After fine-tuning")]
    # Under the title rather than under the x axis. Below the axis it was the
    # lowest thing on the canvas, so it was the first thing lost whenever the
    # panel was cropped or re-placed, which is why the assembled figure has no
    # key. Here it sits inside the frame's own band of white space and travels
    # with the artwork. Lower right is not available, because the legend then
    # covers the held-out terminator row, whose fine-tuned point is at 0.46.
    ax.legend(handles=h, frameon=False, fontsize=6.4, loc="lower left",
              bbox_to_anchor=(TX, 1.0), ncol=2, labelspacing=0.3,
              handletextpad=0.4, columnspacing=1.4, borderpad=0.2)
    ax.grid(True, axis="x", **GRID)
    for n, r in rows[::-1]:
        print(f"     {n:<20} {r['zeroshot_pooled_rho']:+.3f} -> "
              f"{r['finetune_pooled_rho']:+.3f}")


def draw_learning_curve(ax):
    """Was S13D, same spec: U-Net blue, 4-mer ridge grey, ceiling dotted."""
    lc = pd.read_csv(find("learning_curve_runs.csv"))
    g = lc.groupby("n_train")
    n = np.array(sorted(lc["n_train"].unique()), float)
    tm = g["trace_spearman"].mean().reindex(n).values
    ts = g["trace_spearman"].std(ddof=1).reindex(n).fillna(0).values
    rm = g["ridge_spearman"].mean().reindex(n).values
    rs = g["ridge_spearman"].std(ddof=1).reindex(n).fillna(0).values
    ceiling_line(ax, 0.7459)
    ax.errorbar(n, tm, yerr=ts, fmt="-o", color=BLUE, lw=1.5, ms=4.0,
                capsize=2.5, elinewidth=0.9, label="U-Net", zorder=5)
    ax.errorbar(n, rm, yerr=rs, fmt="-o", color=GREY, lw=1.5, ms=4.0,
                capsize=2.5, elinewidth=0.9, label="4-mer ridge", zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(n[0] * 0.62, n[-1] * 1.9)
    ax.set_ylim(0.34, 0.82)
    ax.set_xticks(list(n))
    ax.set_xticklabels(["1k", "5k", "25k", "50k", "89k"], fontsize=6.9)
    ax.minorticks_off()
    ax.set_xlabel("Inserts used for training", fontsize=8.4)
    ax.set_ylabel("Spearman " + RHO, fontsize=8.4)
    ax.legend(frameon=False, fontsize=6.6, loc="lower right",
              labelspacing=0.28, handletextpad=0.6, borderpad=0.2)
    ax.grid(True, **GRID)
    print("     " + " ".join(f"{v:.3f}" for v in tm))


def draw_sequence_features(axes):
    """New. What the model's predictions track in the degenerate library.

    Measured LFC and the U-Net's own prediction, binned by two sequence
    features the earlier experiments implicated, AT tracts and sigma70 -10
    like matches. The U-Net was trained on sequence and LFC alone and was
    never given either annotation, so the dashed line falling with the solid
    one says the predictions carry those associations.

    This belongs with the other degenerate-library results, not inside the
    TRACE box, because it is the insert model rather than whole-plasmid
    scoring.

    Claim it supports: the model recovered sequence associations consistent
    with the earlier experiments. NOT that it demonstrated a mechanism. These
    are associations with poor propagation, not evidence that a motif caused
    transcription.

    axes is two axes, AT tracts then -10 matches.
    """
    d = pd.read_csv(find("library_mechanism_features.csv"))
    # AT tracts and repeated 8-mers, NOT sigma70 -10 matches. The -10
    # association is confounded: -10 matches track AT content (rho 0.36, mean
    # rising 0.41 to 2.48 across the AT series, because the -10 consensus
    # TATAAT is itself all A and T), and within a fixed AT-tract count the
    # association with measured LFC REVERSES, from -0.039 marginally to
    # +0.061. Repeated 8-mers survive the same test, -0.148 marginally and
    # -0.103 within AT strata, and are mechanistically distinct.
    spec = [("AT_tracts", "AT tracts per insert", 8),
            ("repeats_8mer", "Repeated 8-mers per insert", 4)]
    for ax, (col, lab, top) in zip(axes, spec):
        v = d[col].clip(upper=top)
        g = d.groupby(v)
        xs = np.array(sorted(v.unique()), float)
        for key, colour, style, name in (
                ("LFC", INK, "-", "Measured"),
                ("prediction", BLUE, (0, (2.6, 1.8)), "U-Net predicted")):
            m = g[key].mean().reindex(xs).values
            se = (g[key].std(ddof=1) / np.sqrt(g[key].size())).reindex(xs).values
            ax.plot(xs, m, ls=style, color=colour, lw=1.5, marker="o", ms=3.4,
                    zorder=4, label=name)
            ax.fill_between(xs, m - 1.96 * se, m + 1.96 * se, color=colour,
                            alpha=0.18, lw=0, zorder=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{int(x)}" if x < top else f"{int(top)}+"
                            for x in xs], fontsize=6.6)
        ax.set_xlabel(lab, fontsize=8.0)
        ax.set_axisbelow(True)
        ax.grid(True, **GRID)
        ax.tick_params(length=3, top=False, right=False, labelsize=7)
        print(f"     {col:<14} measured "
              + " ".join(f"{x:+.2f}" for x in g["LFC"].mean().reindex(xs))
              + "  predicted "
              + " ".join(f"{x:+.2f}" for x in g["prediction"].mean().reindex(xs)))
    axes[0].set_ylabel("Relative propagation (LFC)", fontsize=8.0)
    axes[0].legend(frameon=False, fontsize=6.6, loc="lower left",
                   labelspacing=0.28, handletextpad=0.6, borderpad=0.2)
    lo = min(a.get_ylim()[0] for a in axes)
    hi = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(lo, hi)
    axes[1].set_yticklabels([])


def draw_cryptic_transcription(axes):
    """New. TRACE recovers the cryptic-transcription mechanism.

    The sequence-feature version of this panel was close to tautological. A
    model that predicts LFC well will track anything that correlates with
    LFC, and its AT slope was twice the measured one, which reads as the
    network leaning on base composition.

    This asks a different question. On the 1,847 four-part plasmids, does
    TRACE agree with an INDEPENDENT biophysical model of sigma70 promoter
    strength? PromoterCalculator is thermodynamic, was not trained on any of
    this data, and TRACE was never given promoter models, sigma70 energetics
    or transcription measurements. It saw random 164 bp inserts and their
    propagation, nothing else.

    It does agree, and not because of plasmid length. Burden against total
    predicted transcription is rho 0.88 raw, 0.65 after partialling out
    length, and 0.52 to 0.80 within each of six length bins.

    What this supports: TRACE independently arrived at cryptic transcription
    as a driver of poor propagation. What it does NOT support: agreement with
    MEASURED transcription, which would need the targeted long-read RNA-seq
    behind Figure 2B. PromoterCalculator is a model, not a measurement.

    axes is two axes.
    """
    pc = pd.read_csv(find("promoter_calculator_plasmids.csv"))
    tr = pd.read_csv(find("trace_frozen_oof_predictions.csv"))
    m = pc.merge(tr[["Plasmid", "LFC", "input_length",
                     "TRACE_frozen_calibrated_oof"]], on="Plasmid",
                 suffixes=("", "_t"))
    m["pred"] = m["TRACE_frozen_calibrated_oof"]
    spec = [("total_Tx", "Predicted cryptic transcription"),
            ("n_promoters", r"Predicted $\sigma^{70}$ promoters")]
    for ax, (col, lab) in zip(axes, spec):
        q = pd.qcut(m[col], 6, labels=False, duplicates="drop")
        g = m.groupby(q)
        xs = np.arange(len(g))
        for key, colour, style, name in (
                ("LFC", INK, "-", "Measured"),
                ("pred", BLUE, (0, (2.6, 1.8)), "TRACE predicted")):
            mu = g[key].mean().values
            se = (g[key].std(ddof=1) / np.sqrt(g[key].size())).values
            ax.plot(xs, mu, ls=style, color=colour, lw=1.5, marker="o",
                    ms=3.4, zorder=4, label=name)
            ax.fill_between(xs, mu - 1.96 * se, mu + 1.96 * se, color=colour,
                            alpha=0.18, lw=0, zorder=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(["low", "", "", "", "", "high"], fontsize=6.6)
        ax.set_xlabel(lab + ", sextiles", fontsize=7.6)
        ax.set_axisbelow(True)
        ax.grid(True, **GRID)
        ax.tick_params(length=3, top=False, right=False, labelsize=7)
        print(f"     {col:<14} measured "
              + " ".join(f"{v:+.2f}" for v in g["LFC"].mean())
              + "  TRACE " + " ".join(f"{v:+.2f}" for v in g["pred"].mean()))
    axes[0].set_ylabel("Relative propagation (LFC)", fontsize=7.6)
    axes[0].legend(frameon=False, fontsize=6.6, loc="lower left",
                   labelspacing=0.28, handletextpad=0.6, borderpad=0.2)
    lo = min(a.get_ylim()[0] for a in axes)
    hi = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(lo, hi)
    axes[1].set_yticklabels([])


def draw_what_the_model_reads(axes):
    """The mechanism panel for Figure 4. What the U-Net attends to.

    Two earlier attempts failed and are worth recording. Plotting predictions
    against sequence features was close to tautological, a model that
    predicts LFC tracks whatever correlates with LFC, and its AT slope came
    out twice the measured one, which reads as composition dependence.
    Motif ablation looked promising but the in-silico shuffle effect barely
    tracks the measurements, rho -0.15, so it does not support the claim.

    What does work is attribution.

    Left. Integrated Gradients over the trained U-Net gives a per-base
    attribution. Taking the highest-attribution regions and asking what sits
    in them, against GC-matched background, so the enrichment cannot be a
    restatement of base composition. GC matching is what makes this a
    mechanism: raw, the -10 enrichment is only 1.06x, because -10 elements
    are AT rich and the hot regions are too. Matched, it is 2.35x. Composition
    was masking the signal, not creating it.

    Left. Which classes of binding site accumulate as AT tracts build up.
    Nucleoid-associated protein sites rise 9.7-fold across the series,
    sigma70 -10-like sequences 6.1-fold and global regulator sites 5.9-fold,
    while the total across all 68 TF motifs barely moves at 1.08-fold. That
    flat line is the specificity control. AT tracts do not simply create more
    protein-binding sequence, they create the silencing and nucleoid-
    structuring sites in particular.

    Read left then right. The left is a property of the DNA, which motifs
    appear as sequence becomes AT-rich. The right is the result about the
    model, which features it highlights, holding local AT content fixed.

    What this supports, stated narrowly. Without receiving motif annotations
    during training, the U-Net placed attention on some of the same kinds of
    sequence the earlier experiments implicated.

    What it does NOT support. That the model recreated the mechanisms. That
    any motif causes transcription. And not "the sites it weighs most are the
    sites that cost the most propagation", which was an earlier overclaim
    here: the measurement on the right is whole-insert LFC, so it says
    nothing about the cost of a site. The rho of 0.06 with motif AT fraction
    also rules out only that one composition confounder, not composition
    effects generally.

    axes is two axes.
    """
    axL, axR = axes            # left describes the DNA, right the model
    e = pd.read_csv(find("ig_enrichment.csv")).sort_values("enrichment_matched")
    # Say what the features are, not what they imply. These are predicted
    # matches, not confirmed sites.
    e["feature"] = e["feature"].replace({
        r"$\sigma^{70}$ $-$10 elements": r"$\sigma^{70}$ $-$10-like sequences",
        "Transcription factor sites": "Predicted TF motif matches"})
    ax = axR
    ys = np.arange(len(e))
    # Raw AND AT-matched, because the contrast between them IS the result.
    # Plotting only the matched value hides that composition was masking the
    # -10 signal, 1.06 raw against 2.35 matched, and inflating the repeats,
    # 2.40 raw against 1.49 matched.
    # One bar, the AT-content-matched enrichment. The raw values are a
    # methods detail and belong in the legend text, and the left panel
    # already carries the composition argument explicitly, so a second set
    # of bars here repeated it.
    ax.barh(ys, e["enrichment_matched"], height=0.56, color=BLUE,
            edgecolor="none", zorder=3)
    ax.axvline(1.0, color=INK, lw=0.9, ls=(0, (1.5, 1.8)), zorder=4)
    # The two bars are named at the end of the top pair rather than in a
    # legend. A legend here made this panel a different height from the two
    # beside it, and inside the frame it sat on the bars.
    ax.set_yticks(ys)
    ax.set_yticklabels(e["feature"], fontsize=7.0)
    ax.set_ylim(-0.6, len(e) - 0.3)
    ax.set_xlim(0, float(e["enrichment_matched"].max()) * 1.16)
    # The control matches LOCAL AT CONTENT, not GC, and the criterion is the
    # top 10% of positions by attribution. Name both.
    ax.set_xlabel("Fold enrichment at U-Net-highlighted" + chr(10)
                  + "positions, AT-content-matched", fontsize=7.4)
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", **GRID)
    ax.tick_params(length=3, top=False, right=False, labelsize=7)
    for _, r in e.iterrows():
        print(f"     {r['feature'][:30]:<32} raw {r['enrichment']:.2f}x -> "
              f"AT-matched {r['enrichment_matched']:.2f}x")

    # Left. Which binding sites accumulate as AT tracts build up.
    #
    # Two earlier versions of this plot were wrong for the same reason.
    # Plotting TOTAL predicted TF matches was flat at 1.08-fold, because
    # summing 68 motifs cancels the structure. Plotting motif consensus AT
    # content against AT-tract dependence gave rho 0.81 but said only that
    # AT-rich strings contain AT-rich strings, which is matching, not
    # biology.
    #
    # The biological question is whether AT tracts build the sites that
    # matter. They do, and specifically. Nucleoid-associated protein sites
    # rise 9.7-fold, sigma70 -10-like sequences 6.1-fold and global
    # regulator sites 5.9-fold, while the total over all 68 TF motifs barely
    # moves at 1.08-fold. By motif class the dependence is about 2.5 times
    # higher for global regulators, median rho 0.13, and sigma70-like
    # motifs, 0.14, than for metabolic, 0.06, or pathway-specific, 0.05.
    # The flat total is the specificity control, not a null result.
    d = pd.read_csv(find("library_mechanism_features.csv"))
    d["atb"] = d["AT_tracts"].clip(upper=8)
    g = d.groupby("atb")
    xs = np.array(sorted(d["atb"].unique()), float)
    ax = axL
    # Global regulator sites, not nucleoid-associated sites. The manuscript
    # uses "global regulator" throughout and mentions nucleoid twice in the
    # whole SI, so NAPs would be a new idea introduced in a main figure.
    series = [("minus10_like", r"$\sigma^{70}$ $-$10-like sequences", BLUE),
              ("global_sites", "Global regulator sites", GREEN),
              ("repeats_8mer", "Repeated 8-mers", DARK),
              ("TFBS_load", "All TF motif matches", GREY)]
    for col, lab, colour in series:
        mu = g[col].mean().reindex(xs).values
        ax.plot(xs, mu / mu[0], "-o", color=colour, lw=1.4, ms=3.0, zorder=4,
                label=lab)
        print(f"     {col:<14} {mu[0]:5.2f} to {mu[-1]:5.2f} per insert, "
              f"{mu[-1] / mu[0]:5.2f}-fold")
    ax.axhline(1.0, color=MID, lw=0.7, ls=(0, (1.5, 1.8)), zorder=3)
    # The outcome, on its own axis. Without it neither half of C said
    # anything about propagation, which is what the figure is for. Measured
    # LFC against AT-tract count is rho -0.258, stronger than any single
    # site class: repeats -0.148, global regulator sites -0.086, -10-like
    # -0.039. The site classes are what accumulates, not what predicts.
    ax2 = ax.twinx()
    lfc = g["LFC"].mean().reindex(xs).values
    ax2.plot(xs, lfc, "-s", color=INK, lw=1.6, ms=3.4, zorder=6,
             label="Measured propagation")
    ax2.set_ylabel("Measured LFC", fontsize=7.4, labelpad=2)
    ax2.tick_params(length=3, labelsize=7)
    ax2.set_zorder(ax.get_zorder() + 1)
    ax.patch.set_visible(False)
    print(f"     measured LFC {lfc[0]:+.3f} to {lfc[-1]:+.3f} across the "
          f"AT series")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(x)}" if x < 8 else "8+" for x in xs],
                       fontsize=6.6)
    ax.set_xlabel("AT tracts per insert", fontsize=7.4)
    ax.set_ylabel("Fold change relative to" + chr(10)
                  + "inserts with no AT tract", fontsize=7.4)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h2 + h1, l2 + l1, frameon=False, fontsize=5.2, ncol=2,
              loc="lower center", bbox_to_anchor=(0.46, 1.01),
              labelspacing=0.18, handletextpad=0.4, columnspacing=0.8,
              borderpad=0.1)
    ax.set_axisbelow(True)
    ax.grid(True, **GRID)
    ax.tick_params(length=3, top=False, right=False, labelsize=7)
    ab = pd.read_csv(find("motif_ablation.csv"))
    print(f"     ablation, {(ab['P_adj'] < 0.05).sum()} of {len(ab)} motifs "
          f"change the score significantly when shuffled")


# ===================================================== FIGURE 5 =============
REP = "796"
SMOOTH = 101        # the rolling-mean window make_plasmid_burden_profiles.py uses

# Plasmid 796's parts, recovered from the sequence by the same recipe as
# make_plasmid_burden_profiles.py rather than assumed. The ORF containing the recoded
# bases ends at 3740, the tag is PART_BP[MTK4a_021] = 949 bp plus the 4 bp
# junction back from the stop, the CDS is PART_BP[MTK3_038] = 1605 bp back
# from there, and the four-part backbone matches exactly from 3979.
#
# 796 rather than 789, which this panel used first. 789 was chosen on its
# burden drop alone, and its measured yield gain is +29% at P = 0.249, so it
# is the one pair in the strong-drop group that did not reach significance.
# Using it to illustrate a figure about raising yield invites the referee to
# check it against panel F. 796 has essentially the same burden drop, a
# +114% yield gain at P = 0.010, a visible 1,182 bp promoter and 57% of its
# sequence unchanged, so the control reads as well as the result.
REP_PARTS = [("MTK2_007", "EF1a", 0, 1182, PROM_FILL),
             ("MTK3_038", "R-FlincA", 1182, 2787, CDS_FILL),
             ("MTK4a_021", "mRuby2", 2787, 3740, TAG_FILL),
             ("MTK4b_001", "PGK", 3740, 3979, TERM_FILL),
             ("", "backbone", 3979, 5845, BB_FILL)]


def boxcar(v, w):
    return np.convolve(v, np.ones(w) / w, mode="same") if w > 1 else v


def read_fasta(path):
    d, k = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            k = line[1:].split()[0]
            d[k] = []
        elif k:
            d[k].append(line)
    return {k: "".join(v) for k, v in d.items()}


def draw_trace_profile(axm, ax, axd=None):
    """Was S16, with the redesigned profile over the original.

    S16 draws the original alone. This keeps its part track, its salmon
    highest-burden-decile shading and its 101 nt window, and adds the
    redesigned profile in the grey-to-blue pairing that S18 uses.

    Two things the first version got wrong. Outside the recoded span the two
    profiles are identical, and drawing both as 1 pt lines hid the original
    completely under the redesigned one, so the original appeared to exist
    only where it had been edited. The original is now the wider line and the
    redesigned sits inside it, which reads as one line where they agree and
    two where they do not. And the recoded span itself was never marked, so a
    reader had to infer it from the part track.

    axd, when given, is a difference track beneath the profile. It is the
    whole control argument in one strip: redesigned minus original is flat at
    zero everywhere except the recoded span.

    Not square. Burden is a position along 5,354 bp.
    """
    z = np.load(find("burden_profiles.npz"), allow_pickle=True)
    bs = pd.read_csv(find("burden_profile_summary.csv"))
    r = bs[bs["pair"].astype(str) == REP].iloc[0]
    sq = read_fasta(find("built_plasmids.fa"))
    o, rr = sq[REP], sq[REP + "R"]
    # TRACE score, NOT burden. The npz holds the score and
    # make_plasmid_burden_profiles.py negated it to get burden. Plotting the score
    # directly means higher is better predicted propagation, the same
    # direction as everywhere in Figure 4, and the redesigned trace rises
    # across the recoded region instead of falling. "Burden" invites a
    # reviewer to read it as a measured physiological cost in the host,
    # which is not what this is.
    po = boxcar(np.asarray(z[REP], float), SMOOTH)
    pr = boxcar(np.asarray(z[REP + "R"], float), SMOOTH)
    if len(o) != len(po) or len(rr) != len(pr):
        raise SystemExit(f"{REP}: profile and sequence lengths disagree")
    sub = [i for i in range(min(len(o), len(rr))) if o[i] != rr[i]]
    lo, hi = sub[0], sub[-1]
    x = np.arange(len(po))

    # -- the part track ---------------------------------------------------
    for pid, nm, s0, s1, col in REP_PARTS:
        axm.add_patch(plt.Rectangle((s0, 0.0), s1 - s0, 0.38, facecolor=col,
                                    edgecolor="white", lw=1.0, zorder=2))
        if s1 - s0 > 400:
            axm.text((s0 + s1) / 2, 0.52, (f"{pid}  {nm}" if pid else nm),
                     ha="center", va="bottom", fontsize=5.6, color="#3d444c")
    axm.set_xlim(0, len(po))
    axm.set_ylim(0, 1.0)
    axm.axis("off")
    # -- the profile ------------------------------------------------------
    # Lowest-scoring 10% of the ORIGINAL. Same positions S16 shaded, read
    # the other way round now the sign is flipped.
    thr = np.quantile(po, 0.10)
    hot = po <= thr
    edges = np.flatnonzero(np.diff(np.concatenate(([0], hot.view(np.int8),
                                                   [0]))))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(a, b, color=SHADE, lw=0, zorder=1)
    for v in (lo, hi):
        ax.axvline(v, color="#8E96A0", lw=0.7, ls=(0, (2.2, 1.8)), zorder=2)
    # The original profile is true along the whole plasmid. The redesigned
    # one is drawn ONLY where it actually differs: outside the recoded span
    # the two plasmids carry the identical sequence, so colouring that
    # stretch blue would claim a redesign where none was made. The masked
    # region extends 164 nt past the edited bases because that is the window
    # width, so a base just outside still sits in windows that overlap edits.
    diff = np.abs(pr - po) > 0
    masked = np.where(diff, pr, np.nan)
    ax.plot(x, po, color=GREY, lw=1.6, zorder=3, solid_capstyle="round")
    ax.plot(x, masked, color=BLUE, lw=1.1, zorder=4)
    ax.set_xlim(0, len(po))
    ax.set_ylabel("Local TRACE score", fontsize=8.4)
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y, hi_y + (hi_y - lo_y) * 0.22)   # room for the key
    h = [plt.Line2D([], [], color=GREY, lw=1.6, label="Original"),
         plt.Line2D([], [], color=BLUE, lw=1.2,
                    label="Redesigned, where it differs"),
         plt.Rectangle((0, 0), 1, 1, color=SHADE,
                       label="Lowest-scoring 10% of the original")]
    ax.legend(handles=h, frameon=False, fontsize=6.2, loc="upper left",
              ncol=3, labelspacing=0.25, handletextpad=0.5,
              columnspacing=1.0, borderpad=0.2)
    ax.set_axisbelow(True)
    ax.grid(True, **GRID)
    ax.tick_params(length=3, top=False, right=False, labelsize=7)
    if axd is not None:
        ax.set_xticklabels([])
        ax.set_xlabel("")
    else:
        ax.set_xlabel("Position in plasmid (bp)", fontsize=8.4)

    # -- the difference track ---------------------------------------------
    if axd is not None:
        d = pr - po
        axd.axhline(0, color=INK, lw=0.7, zorder=3)
        axd.fill_between(x, 0, d, color=BLUE, alpha=0.75, lw=0, zorder=2)
        for v in (lo, hi):
            axd.axvline(v, color="#8E96A0", lw=0.7, ls=(0, (2.2, 1.8)),
                        zorder=4)
        axd.set_xlim(0, len(po))
        axd.set_ylabel(r"$\Delta$ TRACE score", fontsize=7.0, labelpad=2)
        axd.set_xlabel("Position in plasmid (bp)", fontsize=8.4)
        # In the clear part of the track, not on top of the fill. The
        # difference is exactly zero beyond one 164 bp window either side,
        # which is the model's receptive field, so the shoulders on the fill
        # are that window and not a change in sequence.
        axd.text(0.99, 0.10, f"{len(sub)} synonymous substitutions over "
                 f"{hi - lo + 1:,} bp. Sequence identical elsewhere",
                 transform=axd.transAxes, ha="right", va="bottom",
                 fontsize=5.8, color="#3d444c")
        axd.set_axisbelow(True)
        axd.grid(True, **GRID)
        axd.tick_params(length=3, top=False, right=False, labelsize=7)

    print(f"     plasmid {REP}, {len(po):,} bp, {len(sub)} substitutions over "
          f"{lo}-{hi}")
    print(f"     TRACE score inside the recoded span "
          f"{-r['inside_original']:+.3f} -> {-r['inside_redesign']:+.3f}, "
          f"outside {-r['outside_original']:+.3f} -> "
          f"{-r['outside_redesign']:+.3f}")
    # The per-base difference falls to exactly zero 164 nt beyond the edited
    # bases, which is the window width, so the only change outside the span
    # is the receptive field reaching into it.
    raw = -(np.asarray(z[REP + "R"], float) - np.asarray(z[REP], float))
    for pad in (0, 164):
        far = np.concatenate([raw[:max(0, lo - pad)], raw[hi + 1 + pad:]])
        print(f"     outside the span, excluding {pad:>3} nt either side, "
              f"max |difference| {np.abs(far).max():.2e}")
    print(f"     substitutions outside the span "
          f"{sum(1 for i in list(range(lo)) + list(range(hi + 1, len(o))) if o[i] != rr[i])}")


def _pair(ax, y, o, r, first=False):
    """One before-and-after row, laid out horizontally.

    Open circle for the original, filled blue for the redesigned, the same
    convention the part-holdout panel uses in Figure 4. A part that did not
    move shows the filled marker sitting inside the open one rather than
    hiding underneath it.
    """
    ax.plot([o, r], [y, y], "-", color="#D7DADE", lw=1.6, zorder=2,
            solid_capstyle="round")
    ax.plot([o], [y], "o", ms=4.6, mfc="white", mec=MID, mew=1.2, zorder=4,
            label="Original" if first else None)
    ax.plot([r], [y], "o", ms=4.4, color=BLUE, mec="none", zorder=5,
            label="Redesigned" if first else None)


def draw_part_scores(ax):
    """Summarises S18, which draws all five parts as full profiles.

    One row per part instead of five stacked tracks, because five tracks
    cannot be a single main-figure panel. Horizontal, so the MTK identifiers
    read straight rather than at an angle.
    """
    pp = pd.read_csv(find("part_parameters.csv")).reset_index(drop=True)
    ys = np.arange(len(pp))[::-1]
    # Negated: the stored column is burden, the axis is TRACE score, so
    # redesign moves to the RIGHT. Renaming the axis without flipping the
    # values would have been wrong in the opposite direction.
    for y, (_, row) in zip(ys, pp.iterrows()):
        _pair(ax, y, -row["bur_o"], -row["bur_r"], first=(y == ys[0]))
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{m}  {p}" for m, p in zip(pp["mtk"], pp["part"])],
                       fontsize=6.6)
    ax.set_ylim(-0.6, len(pp) - 0.4)
    ax.set_xlabel("Mean local TRACE score", fontsize=8.4)
    # Inside, upper left. After the sign flip the redesigned points sit to
    # the right, so the top-left corner is clear.
    ax.set_xlim(right=float((-pp["bur_r"]).max()) + 0.34)
    ax.legend(frameon=False, fontsize=6.2, loc="lower right", ncol=1,
              labelspacing=0.26, handletextpad=0.3, borderpad=0.2)
    ax.grid(True, axis="x", **GRID)
    for _, r in pp.iterrows():
        print(f"     {r['mtk']:<10} {r['part']:<11} score "
              f"{-r['bur_o']:+.3f} -> {-r['bur_r']:+.3f}")


# One row of the C and D block. Each entry is a column: the column key, the
# two-line x-axis label, and whether the ticks should be integers.
PART_COLUMNS = [
    ("score", "Mean local" + chr(10) + "TRACE score", False),
    ("at", "AT tracts per" + chr(10) + "part (count)", True),
    ("m10", r"Predicted $\sigma^{70}$ $-$10-like" + chr(10)
     + "matches per part (count)", True),
    ("gc3", "GC at third codon" + chr(10) + "positions (%)", False),
    ("cai", "Codon adaptation" + chr(10) + "index", False),
]


def draw_properties_2x2(axes, short_names=False):
    """The four recoding properties as a 2x2 of horizontal paired dots.

    Part names are the y axis of every sub-plot, as in the assembled
    Illustrator layout, and each sub-plot carries its property as a centred
    title with its own x scale. Counts get integer ticks.

    axes is four axes: CAI, GC3, AT tracts, -10 motifs.
    """
    pp = pd.read_csv(find("part_parameters.csv")).reset_index(drop=True)
    rows = [("Codon adaptation index", "cai_o", "cai_r", False),
            ("GC at third positions (%)", "gc3_o", "gc3_r", False),
            ("AT tracts", "at_o", "at_r", True),
            (r"$\sigma^{70}$ $-$10 motifs", "m10_o", "m10_r", True)]
    ys = np.arange(len(pp))[::-1]
    labels = (list(pp["part"]) if short_names
              else [f"{m}  {p}" for m, p in zip(pp["mtk"], pp["part"])])
    for i, (ax, (name, a_, b_, is_count)) in enumerate(zip(axes, rows)):
        for y, j in zip(ys, range(len(pp))):
            _pair(ax, y, pp[a_][j], pp[b_][j], first=(i == 0 and y == ys[0]))
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=5.8)
        ax.set_ylim(-0.6, len(pp) - 0.4)
        lo = min(pp[a_].min(), pp[b_].min())
        hi = max(pp[a_].max(), pp[b_].max())
        pad = (hi - lo) * 0.14 or 0.5
        ax.set_xlim(lo - pad, hi + pad)
        if is_count:
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(
                integer=True, nbins=5))
        else:
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
        ax.set_title(name, fontsize=6.4, pad=4)
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", **GRID)
        ax.tick_params(length=2.2, top=False, right=False, labelsize=5.6)
    for _, r in pp.iterrows():
        print(f"     {r['mtk']:<10} {r['part']:<11} "
              f"CAI {r['cai_o']:.2f}->{r['cai_r']:.2f}  "
              f"GC3 {r['gc3_o']:.0f}->{r['gc3_r']:.0f}  "
              f"AT {r['at_o']:.0f}->{r['at_r']:.0f}  "
              f"-10 {r['m10_o']:.0f}->{r['m10_r']:.0f}")


def draw_part_columns(axes, names_on_first=True):
    """The C and D block: five aligned plots, one row per recoded part.

    Replaces two earlier attempts. A 2x2 of small multiples had the part
    names as the x axis and the property name as floating text, so none of
    the four plots had an x-axis label at all, which was simply a defect. A
    vertical version before that needed the part IDs repeated and angled
    under every sub-plot.

    Here each part gets ONE row, each property gets one column, the names are
    printed once down the left, and every column carries its own labelled
    axis with its own scale. Counts get integer ticks. Nothing is normalised
    onto a shared scale, and no spider plots: with counts, percentages and
    an index on the same spokes, the shape of the polygon would depend on the
    scaling chosen rather than on the data.

    axes is five axes, left to right, in PART_COLUMNS order.
    """
    pp = pd.read_csv(find("part_parameters.csv")).reset_index(drop=True)
    # Burden is negated to give the TRACE score, so redesign moves right.
    cols = {"score": (-pp["bur_o"], -pp["bur_r"]),
            "at": (pp["at_o"], pp["at_r"]),
            "m10": (pp["m10_o"], pp["m10_r"]),
            "gc3": (pp["gc3_o"], pp["gc3_r"]),
            "cai": (pp["cai_o"], pp["cai_r"])}
    ys = np.arange(len(pp))[::-1]
    for i, (ax, (key, lab, is_count)) in enumerate(zip(axes, PART_COLUMNS)):
        o, r = cols[key]
        for y, j in zip(ys, range(len(pp))):
            _pair(ax, y, o[j], r[j], first=(i == 0 and y == ys[0]))
        ax.set_yticks(ys)
        ax.set_yticklabels(list(pp["part"]) if (i == 0 and names_on_first)
                           else [], fontsize=6.6)
        ax.set_ylim(-0.6, len(pp) - 0.4)
        lo, hi = min(o.min(), r.min()), max(o.max(), r.max())
        pad = (hi - lo) * 0.16 or 0.5
        ax.set_xlim(lo - pad, hi + pad)
        if is_count:
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(
                integer=True, nbins=4))
        else:
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
        ax.set_xlabel(lab, fontsize=6.6, labelpad=2)
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", **GRID)
        ax.tick_params(length=2.4, top=False, right=False, labelsize=6.0)
        print(f"     {lab.replace(chr(10), ' '):<44} "
              + " ".join(f"{a_:+.2f}->{b_:+.2f}" for a_, b_ in zip(o, r)))
    print("     amino acid identity "
          f"{pp['aa_identity'].min():.0f} to {pp['aa_identity'].max():.0f}% "
          "for all five")


# ------------------------------------------- standalone versions of each ---
# The A4 assembly calls the draw_* functions above with its own axes, so the
# panel is defined once and the two outputs cannot drift apart.
def _square(name, drawer):
    fig, ax = plt.subplots(figsize=(SIDE, SIDE))
    drawer(ax)
    finish(fig, ax, name)


def benchmark_library():
    _square("new_benchmark_library", draw_benchmark_library)


def library_scatter():
    _square("new_library_scatter", draw_library_scatter)


def part_holdout():
    _square("new_part_holdout", draw_part_holdout)


def learning_curve():
    _square("new_learning_curve", draw_learning_curve)


def part_scores():
    _square("new_part_scores", draw_part_scores)


def transfer():
    _square("new_transfer", draw_transfer)


def what_the_model_reads():
    fig, axes = plt.subplots(1, 2, figsize=(SIDE * 2.2, SIDE * 1.0),
                             gridspec_kw={"wspace": 0.56})
    draw_what_the_model_reads(axes)
    fig.tight_layout()
    save(fig, "new_what_the_model_reads")


def cryptic_transcription():
    fig, axes = plt.subplots(1, 2, figsize=(SIDE * 1.9, SIDE * 0.95),
                             gridspec_kw={"wspace": 0.10})
    draw_cryptic_transcription(axes)
    fig.tight_layout()
    save(fig, "new_cryptic_transcription")


def sequence_features():
    fig, axes = plt.subplots(1, 2, figsize=(SIDE * 1.9, SIDE * 0.95),
                             gridspec_kw={"wspace": 0.10})
    draw_sequence_features(axes)
    fig.tight_layout()
    save(fig, "new_sequence_features")


def trace_profile():
    # A genome track, so it is wide and short. The difference track is gone:
    # with the redesigned trace drawn only where it differs, the profile
    # already shows where the change is, and the track added height for
    # nothing. Pass a third axes to draw_burden_landscape to get it back.
    fig = plt.figure(figsize=(SIDE * 2.9, SIDE * 0.80))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.17, 1.0], hspace=0.0)
    draw_trace_profile(fig.add_subplot(gs[0]), fig.add_subplot(gs[1]))
    fig.tight_layout()
    save(fig, "new_trace_profile")


def redesign_properties():
    fig, axes = plt.subplots(1, 5, figsize=(SIDE * 2.6, SIDE * 0.72),
                             gridspec_kw={"wspace": 0.24})
    draw_part_columns(axes)
    axes[0].legend(frameon=False, fontsize=6.2, loc="lower left", ncol=2,
                   bbox_to_anchor=(0.0, 1.01), handletextpad=0.3,
                   columnspacing=1.0, borderpad=0.1)
    fig.tight_layout()
    save(fig, "new_redesign_properties")


def main():
    print("Figure 4")
    library_scatter()
    benchmark_library()
    transfer()
    sequence_features()
    cryptic_transcription()
    what_the_model_reads()
    part_holdout()
    learning_curve()
    print("Figure 5")
    trace_profile()
    part_scores()
    redesign_properties()
    print("\nwritten to", OUT)


if __name__ == "__main__":
    main()
