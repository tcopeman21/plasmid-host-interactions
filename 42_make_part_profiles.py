#!/usr/bin/env python3
"""Per-part TRACE burden profiles, original versus redesigned.

One row per recoded part - three CDS and two tags - showing the burden profile
across that part only, with the design parameters beside it.

This is the companion to the whole-plasmid figure. There, the question is where
burden sits across a complete construct and whether anything outside the
recoded span moved. Here, the question is what happened inside each part.

Part boundaries are recovered from the sequences rather than assumed: within a
recoded span, the CDS and tag are identified by the stretch shared between
pairs that use the same CDS but a different tag, and vice versa.

Reads the cached whole-plasmid profiles written by make_plasmid_burden_profiles.py
(burden_profiles.npz), so it needs no GPU and no model.
"""

import itertools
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
import pandas as pd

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
SMOOTH = 25       # rolling-mean window, nt. The per-base score is noisy at
                  # single-nucleotide resolution; smoothing shows the envelope
                  # the design actually targeted. Statistics use the raw values.


def smooth(v, w=SMOOTH):
    if w <= 1 or len(v) < w:
        return v
    k = np.ones(w) / w
    return np.convolve(v, k, mode="same")
# MTK part identifiers, from the toolkit the parts were taken from.
MTK = {'R-FlincA': 'MTK3_038', 'ABA': 'MTK3_034', 'PKA-SPARK': 'MTK3_029', 'mRuby2': 'MTK4a_021', 'd4 PEST': 'MTK4a_020'}
INK, GREY, BLUE = "#1f2328", "#B8BEC5", "#5B8DB8"
SHADE = "#F2D4C8"          # the lowest-scoring tenth of the original
ORIG = "#C0563A"           # the original trace, as in Figure 5B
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

HUMAN = {'TTT':17.6,'TTC':20.3,'TTA':7.7,'TTG':12.9,'CTT':13.2,'CTC':19.6,
'CTA':7.2,'CTG':39.6,'ATT':16.0,'ATC':20.8,'ATA':7.5,'ATG':22.0,'GTT':11.0,
'GTC':14.5,'GTA':7.1,'GTG':28.1,'TCT':15.2,'TCC':17.7,'TCA':12.2,'TCG':4.4,
'AGT':12.1,'AGC':19.5,'CCT':17.5,'CCC':19.8,'CCA':16.9,'CCG':6.9,'ACT':13.1,
'ACC':18.9,'ACA':15.1,'ACG':6.1,'GCT':18.4,'GCC':27.7,'GCA':15.8,'GCG':7.4,
'TAT':12.2,'TAC':15.3,'CAT':10.9,'CAC':15.1,'CAA':12.3,'CAG':34.2,'AAT':17.0,
'AAC':19.1,'AAA':24.4,'AAG':31.9,'GAT':21.8,'GAC':25.1,'GAA':29.0,'GAG':39.6,
'TGT':10.6,'TGC':12.6,'TGG':13.2,'CGT':4.5,'CGC':10.4,'CGA':6.2,'CGG':11.4,
'AGA':12.2,'AGG':12.0,'GGT':10.8,'GGC':22.2,'GGA':16.5,'GGG':16.5}
from collections import defaultdict
SYN = defaultdict(list)
for c, a in CODON.items():
    SYN[a].append(c)
W = {}
for a, cods in SYN.items():
    if a == "*" or len(cods) < 2:
        continue
    mx = max(HUMAN[c] for c in cods)
    for c in cods:
        W[c] = HUMAN[c] / mx


def cai(cods):
    v = [W[c] for c in cods if c in W]
    return float(np.exp(np.mean(np.log(v)))) if v else np.nan


def gc3(cods):
    return 100 * sum(1 for c in cods if c[2] in "GC") / len(cods)


def read_fasta(p):
    s, n = {}, None
    for line in open(p):
        line = line.strip()
        if line.startswith(">"):
            n = line[1:].split()[0]; s[n] = []
        elif n:
            s[n].append(line.upper())
    return {k: "".join(v) for k, v in s.items()}


def main():
    sq = read_fasta(find("built_plasmids.fa"))
    comp = pd.read_csv(find("validation_panel_table.csv"))
    comp["Plasmid"] = comp["Plasmid"].astype(str)
    comp = comp.set_index("Plasmid")
    z = np.load(find("burden_profiles.npz"))

    # recoded span and in-frame codon lists for every pair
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
                reg[p] = dict(start=st, cods_o=co, cods_r=cr); break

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

    # R-FlincA is shared by 796 (+mRuby2) and 789 (+d4 PEST): common prefix.
    n_flinc = lcp(reg["796"]["cods_o"], reg["789"]["cods_o"])
    # mRuby2 is shared by 796, 828 and 508: common suffix.
    n_mruby = min(lcs(reg["796"]["cods_o"], reg["828"]["cods_o"]),
                  lcs(reg["796"]["cods_o"], reg["508"]["cods_o"]))
    n_d4 = len(reg["789"]["cods_o"]) - n_flinc
    n_aba = len(reg["828"]["cods_o"]) - n_mruby
    n_pka = len(reg["508"]["cods_o"]) - n_mruby

    # (label, kind, source pair, codon slice within that pair's recoded span)
    PARTS = [("R-FlincA", "CDS", "796", slice(0, n_flinc)),
             ("ABA", "CDS", "828", slice(0, n_aba)),
             ("PKA-SPARK", "CDS", "508", slice(0, n_pka)),
             ("mRuby2", "Tag", "796", slice(len(reg["796"]["cods_o"]) - n_mruby, None)),
             ("d4 PEST", "Tag", "789", slice(n_flinc, None))]

    fig, axes = plt.subplots(len(PARTS), 1, figsize=(7.4, 1.5 * len(PARTS)))
    axes = np.atleast_1d(axes)
    rows = []
    for ax, (name, kind, pair, sl) in zip(axes, PARTS):
        R = reg[pair]
        co, cr = R["cods_o"][sl], R["cods_r"][sl]
        a0 = R["start"] + 3 * (sl.start or 0)
        a1 = a0 + 3 * len(co)
        po, pr = -z[pair], -z[pair + "R"]       # burden = negated model score
        bo, br = po[a0:a1], pr[a0:a1]
        x = np.arange(len(bo))
        nd = sum(1 for a, b in zip(co, cr) if a != b)

        # Plotted as the model SCORE, higher being better predicted
        # propagation, to match Figure 5B, the row of part graphs and S16.
        # bo and br are the burden, which is the negated score, so they are
        # negated back here. part_profile_summary.csv keeps the burden
        # columns under their own names so nothing reading it is affected.
        so, sr = -bo, -br
        # The lowest-scoring tenth of the original, which is the same set of
        # bases the old highest-burden decile marked, and what the design
        # targeted.
        sm = smooth(so)
        thr = np.quantile(sm, 0.10)
        hot = sm <= thr
        edges = np.flatnonzero(np.diff(np.concatenate(([0], hot.view(np.int8), [0]))))
        for s0, s1 in zip(edges[::2], edges[1::2]):
            ax.axvspan(s0, s1, color=SHADE, lw=0, zorder=1)

        # Red original, blue redesign, the same pairing as Figure 5B.
        ax.plot(x, smooth(so), color=ORIG, lw=1.1, zorder=2)
        ax.plot(x, smooth(sr), color=BLUE, lw=1.2, zorder=3)
        ax.set_ylabel("Local TRACE score", fontsize=7.6)
        ax.set_xlim(0, len(bo))
        ax.set_axisbelow(True); ax.grid(True, **GRID)
        ax.tick_params(length=3, top=False, right=False, labelsize=7)
        ax.set_title(
            f"{name}  ·  {MTK.get(name, '')}  ({kind})   "
            f"{nd} synonymous edits   "
            f"CAI {cai(co):.2f} → {cai(cr):.2f}   "
            f"GC3 {gc3(co):.0f}% → {gc3(cr):.0f}%   "
            f"score {so.mean():+.2f} → {sr.mean():+.2f}",
            loc="left", fontsize=7.8, pad=4)
        rows.append(dict(part=name, type=kind, codons=len(co), edits=nd,
                         CAI_original=round(cai(co), 3),
                         CAI_redesign=round(cai(cr), 3),
                         GC3_original=round(gc3(co), 1),
                         GC3_redesign=round(gc3(cr), 1),
                         burden_original=round(float(bo.mean()), 3),
                         burden_redesign=round(float(br.mean()), 3)))
    axes[-1].set_xlabel("position within part (nt)", fontsize=8.2)
    h = [plt.Line2D([], [], color=ORIG, lw=1.2, label="Original"),
         plt.Line2D([], [], color=BLUE, lw=1.2, label="Redesigned"),
         plt.Rectangle((0, 0), 1, 1, color=SHADE,
                       label="lowest-scoring 10% of the original")]
    fig.tight_layout()
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False,
               fontsize=7.4, bbox_to_anchor=(0.5, 1.035))
    for e in ("svg", "png", "pdf"):
        fig.savefig(HERE / f"part_profiles.{e}", dpi=400, bbox_inches="tight",
                    facecolor="white")
    pd.DataFrame(rows).to_csv(HERE / "part_profile_summary.csv", index=False)
    print("written:", HERE / "part_profiles.svg")
    print(pd.DataFrame(rows).to_string(index=False))
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)


if __name__ == "__main__":
    main()
