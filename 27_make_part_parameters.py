#!/usr/bin/env python3
"""What the redesign did to each part, parameter by parameter.

One row per recoded part, one column per design parameter, each showing the
original (open) and redesigned (filled) value. The constrained parameters and
the free ones are separated, because that is the point of the figure: amino-
acid identity and codon adaptation were held fixed by the design, and the
sequence features the model targets moved on their own.

  held by design        amino-acid identity, codon adaptation index
  changed by the design GC3, AT tracts, sigma70 -10 elements, burden

This panel supersedes the separate codon-property and design-feature figures:
all three were showing the same redesign from different angles. The
plasmid-level counts behind the AT-tract and -10 columns are in
design_feature_counts.csv.

Everything is recomputed from built_plasmids.fa and the cached whole-plasmid
profiles, so no model and no GPU are needed.
"""

import os
import re
from collections import defaultdict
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
    raise SystemExit(f"could not find {name}")


PAIRS = ["508", "789", "796", "828", "1019", "1052", "1276", "1303", "1337", "1564"]
# MTK part identifiers, from the toolkit the parts were taken from.
MTK = {'R-FlincA': 'MTK3_038', 'ABA': 'MTK3_034', 'PKA-SPARK': 'MTK3_029', 'mRuby2': 'MTK4a_021', 'd4 PEST': 'MTK4a_020'}
INK, GREY, BLUE = "#1f2328", "#B8BEC5", "#5B8DB8"
CDS_EDGE, TAG_EDGE = "#C07F3E", "#6F9465"
GRID = dict(linestyle="-", linewidth=0.7, alpha=1.0, color="#E3E6EA")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": "white"})

BASES = "TCAG"
AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON, _i = {}, 0
for _a in BASES:
    for _b in BASES:
        for _c in BASES:
            CODON[_a + _b + _c] = AAS[_i]; _i += 1
SYN = defaultdict(list)
for c, a in CODON.items():
    SYN[a].append(c)
HUMAN = {'TTT':17.6,'TTC':20.3,'TTA':7.7,'TTG':12.9,'CTT':13.2,'CTC':19.6,
'CTA':7.2,'CTG':39.6,'ATT':16.0,'ATC':20.8,'ATA':7.5,'ATG':22.0,'GTT':11.0,
'GTC':14.5,'GTA':7.1,'GTG':28.1,'TCT':15.2,'TCC':17.7,'TCA':12.2,'TCG':4.4,
'AGT':12.1,'AGC':19.5,'CCT':17.5,'CCC':19.8,'CCA':16.9,'CCG':6.9,'ACT':13.1,
'ACC':18.9,'ACA':15.1,'ACG':6.1,'GCT':18.4,'GCC':27.7,'GCA':15.8,'GCG':7.4,
'TAT':12.2,'TAC':15.3,'CAT':10.9,'CAC':15.1,'CAA':12.3,'CAG':34.2,'AAT':17.0,
'AAC':19.1,'AAA':24.4,'AAG':31.9,'GAT':21.8,'GAC':25.1,'GAA':29.0,'GAG':39.6,
'TGT':10.6,'TGC':12.6,'TGG':13.2,'CGT':4.5,'CGC':10.4,'CGA':6.2,'CGG':11.4,
'AGA':12.2,'AGG':12.0,'GGT':10.8,'GGC':22.2,'GGA':16.5,'GGG':16.5}
W = {}
for a, cods in SYN.items():
    if a == "*" or len(cods) < 2:
        continue
    mx = max(HUMAN[c] for c in cods)
    for c in cods:
        W[c] = HUMAN[c] / mx


def cai(cs):
    v = [W[c] for c in cs if c in W]
    return float(np.exp(np.mean(np.log(v)))) if v else np.nan


def gc3(cs):
    return 100 * sum(1 for c in cs if c[2] in "GC") / len(cs)


def protein(cs):
    return "".join(CODON.get(c, "X") for c in cs)


def read_fasta(p):
    s, n = {}, None
    for line in open(p):
        line = line.strip()
        if line.startswith(">"):
            n = line[1:].split()[0]; s[n] = []
        elif n:
            s[n].append(line.upper())
    return {k: "".join(v) for k, v in s.items()}


def at_tracts(seq, k=6):
    return len(re.findall("[AT]{%d,}" % k, seq))


def motif(seq, m, mm=1):
    return sum(1 for i in range(len(seq) - len(m) + 1)
               if sum(a != b for a, b in zip(seq[i:i + len(m)], m)) <= mm)


def main():
    sq = read_fasta(find("built_plasmids.fa"))
    z = np.load(find("burden_profiles.npz"))

    reg = {}
    for p in PAIRS:
        o, r = sq[p], sq[p + "R"]
        d = [i for i in range(min(len(o), len(r))) if o[i] != r[i]]
        lo, hi = d[0], d[-1] + 1
        for f in range(3):
            st = lo - ((lo - f) % 3)
            ok, co, cr = True, [], []
            for c in range(st, hi + 3, 3):
                a, b = o[c:c + 3], r[c:c + 3]
                if len(a) < 3 or len(b) < 3:
                    break
                if a != b and (CODON.get(a) != CODON.get(b) or CODON.get(a) is None):
                    ok = False; break
                co.append(a); cr.append(b)
            if ok and co:
                reg[p] = dict(start=st, o=co, r=cr); break

    def lcp(a, b):
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n

    def lcs(a, b):
        n = 0
        while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
            n += 1
        return n

    nf = lcp(reg["796"]["o"], reg["789"]["o"])
    nm = min(lcs(reg["796"]["o"], reg["828"]["o"]),
             lcs(reg["796"]["o"], reg["508"]["o"]))
    PARTS = [("R-FlincA", "CDS", "796", slice(0, nf)),
             ("ABA", "CDS", "828", slice(0, len(reg["828"]["o"]) - nm)),
             ("PKA-SPARK", "CDS", "508", slice(0, len(reg["508"]["o"]) - nm)),
             ("mRuby2", "Tag", "796", slice(len(reg["796"]["o"]) - nm, None)),
             ("d4 PEST", "Tag", "789", slice(nf, None))]

    rows = []
    for name, kind, pair, sl in PARTS:
        R = reg[pair]
        co, cr = R["o"][sl], R["r"][sl]
        so, sr = "".join(co), "".join(cr)
        a0 = R["start"] + 3 * (sl.start or 0)
        a1 = a0 + 3 * len(co)
        bo, br = -z[pair][a0:a1], -z[pair + "R"][a0:a1]
        rows.append(dict(
            part=name, mtk=MTK.get(name, ""), kind=kind, codons=len(co),
            edits=sum(1 for a, b in zip(co, cr) if a != b),
            aa_identity=100 * np.mean([x == y for x, y in
                                       zip(protein(co), protein(cr))]),
            cai_o=cai(co), cai_r=cai(cr),
            gc3_o=gc3(co), gc3_r=gc3(cr),
            at_o=at_tracts(so), at_r=at_tracts(sr),
            m10_o=motif(so, "TATAAT"), m10_r=motif(sr, "TATAAT"),
            bur_o=float(bo.mean()), bur_r=float(br.mean())))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "redesign_parameters.csv", index=False)

    COLS = [("aa_identity", None, "Amino-acid\nidentity (%)", True),
            ("cai_o", "cai_r", "Codon adaptation\nindex", True),
            ("gc3_o", "gc3_r", "GC3 (%)", False),
            ("at_o", "at_r", "AT tracts\n($\\geq$6 bp)", False),
            ("m10_o", "m10_r", "$\\sigma^{70}$ $-$10\nelements", False),
            ("bur_o", "bur_r", "Predicted\nburden", False)]

    # Three rows of two. Each panel is close to square, which reads better
    # than one long strip of six and leaves room for the part labels.
    fig, axgrid = plt.subplots(3, 2, figsize=(6.8, 7.6),
                               gridspec_kw={"wspace": 0.30, "hspace": 0.62})
    axes = axgrid.ravel()
    y = np.arange(len(df))[::-1]
    for ax, (co_, cr_, lab, held) in zip(axes, COLS):
        for yi, (_, r) in zip(y, df.iterrows()):
            edge = CDS_EDGE if r["kind"] == "CDS" else TAG_EDGE
            if cr_ is None:                      # single value: a constraint met
                ax.plot([r[co_]], [yi], "o", ms=6, color=edge, mec=edge,
                        mew=1.3, zorder=4)
                continue
            ax.plot([r[co_], r[cr_]], [yi, yi], "-", color=edge, lw=1.5,
                    zorder=3, solid_capstyle="round")
            ax.plot([r[co_]], [yi], "o", ms=5.6, mfc="white", mec=edge,
                    mew=1.3, zorder=4)
            ax.plot([r[cr_]], [yi], "o", ms=5.6, color=edge, mec=edge,
                    mew=1.0, zorder=5)
        ax.set_yticks(y)
        labs = [f"{p}\n{MTK.get(p, '')}" for p in df["part"]]
        left = ax in list(axgrid[:, 0])
        ax.set_yticklabels(labs if left else [], fontsize=7.0)
        ax.set_ylim(-0.6, len(df) - 0.4)
        ax.set_xlabel(lab, fontsize=7.8)
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", **GRID)
        ax.tick_params(length=3, top=False, right=False, labelsize=7)
        if cr_ is None:
            sub = "100% in all five parts"
        else:
            a_, b_ = df[co_].values, df[cr_].values
            pv = stats.ttest_rel(a_, b_).pvalue
            fmt = "{:.0f}" if max(abs(a_).max(), abs(b_).max()) >= 20 else "{:.2f}"
            sub = (fmt.format(a_.mean()) + " → " + fmt.format(b_.mean())
                   + f"   P = {pv:.2g}")
        ax.set_title(("held by design" if held else "changed by the design")
                     + "\n" + sub,
                     loc="center", fontsize=6.8, linespacing=1.6,
                     color="#5c6671" if held else INK,
                     fontweight="normal", pad=5)

    h = [plt.Line2D([], [], marker="o", ls="none", ms=5.6, mfc="white",
                    mec=INK, mew=1.3, label="original"),
         plt.Line2D([], [], marker="o", ls="none", ms=5.6, color=INK,
                    mec=INK, mew=1.0, label="redesigned"),
         plt.Line2D([], [], color=CDS_EDGE, lw=1.5, label="CDS part"),
         plt.Line2D([], [], color=TAG_EDGE, lw=1.5, label="tag part")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False,
               fontsize=7.2, bbox_to_anchor=(0.5, 0.975))
    fig.subplots_adjust(top=0.90)
    for e in ("svg", "png", "pdf"):
        fig.savefig(HERE / f"redesign_parameters.{e}", dpi=400,
                    bbox_inches="tight", facecolor="white")
    print("written:", HERE / "redesign_parameters.svg")
    print(df.round(3).to_string(index=False))
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)


if __name__ == "__main__":
    main()
