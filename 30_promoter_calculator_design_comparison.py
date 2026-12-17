"""Would a promoter model have chosen the same regions to recode?

Exploratory. Nothing in the published figures comes from this script. The
reviewer question about promoter models was answered with the ridge baselines
in trace_full_benchmark.py instead.

The benchmark asks which model correlates better with propagation. This asks
the design question instead. Given a plasmid, does the Promoter Calculator
point at the regions that were recoded, and does recoding change what it
predicts?

Three things come out of it.

  coverage     what fraction of predicted sigma70 promoters fall inside the
               recoded span, against what fraction of the plasmid that span
               occupies. An enrichment near 1 means a promoter model would not
               have pointed there
  response     predicted promoter content inside the recoded span, original
               against redesign, paired over the ten pairs. This says whether
               the redesign removed what a promoter model can see or
               something else
  resolution   predicted promoters are a sparse list while TRACE returns a
               score at every base, so the script reports how much of each
               plasmid a promoter model says anything about at all

Writes promoter_calculator_design_comparison.csv and
promoter_calculator_hits_per_plasmid.csv into data/.

Needs the Promoter Calculator package, which is not on PyPI. Runs on CPU,
about 25 minutes over the twenty plasmids.
"""

from pathlib import Path as _P
ROOT    = str(next(a for a in _P(__file__).resolve().parents if (a / "data").is_dir()))
FASTA   = f"{ROOT}/data/built_plasmids.fa"
OUT     = f"{ROOT}/data"
PAIRS   = ["508", "789", "796", "828", "1019",
           "1052", "1276", "1303", "1337", "1564"]

import os, re, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from tqdm.auto import tqdm

import promoter_calculator.wrapper as pcw
from promoter_calculator.promoter_calculator import Promoter_Calculator
_shared = Promoter_Calculator(threads=1, verbosity=0)
pcw.Promoter_Calculator = lambda threads=1, verbosity=1: _shared
CLEAN = re.compile(r"[^ACGT]")


def read_fasta(p):
    s, n = {}, None
    for line in open(p):
        line = line.strip()
        if line.startswith(">"):
            n = line[1:].split()[0]; s[n] = []
        elif n:
            s[n].append(line.upper())
    return {k: "".join(v) for k, v in s.items()}


def hits(seq):
    """Every predicted sigma70 promoter, with its position and rate."""
    seq = CLEAN.sub("A", seq.upper())
    out = pcw.promoter_calculator(seq, threads=1, verbosity=0)
    rows = []
    for h in out:
        # hex35_position / hex10_position are [start, end] pairs; the promoter
        # footprint runs from the -35 box to the discriminator.
        try:
            a = int(min(h.hex35_position))
            b = int(max(h.hex10_position))
        except Exception:
            a = b = int(h.TSS)
        rows.append(dict(TSS=int(h.TSS), strand=str(h.strand),
                         Tx_rate=float(h.Tx_rate),
                         start=min(a, b), end=max(a, b)))
    return rows


sq = read_fasta(FASTA)
rows, per_hit = [], []
for p in tqdm(PAIRS, desc="plasmids", unit="pair"):
    o, r = sq[p], sq[p + "R"]
    d = [i for i in range(min(len(o), len(r))) if o[i] != r[i]]
    lo, hi = d[0], d[-1] + 1
    span, L = hi - lo, len(o)
    for tag, seq, inlo, inhi, LL in ((p, o, lo, hi, len(o)),
                                     (p + "R", r, lo, hi, len(r))):
        H = hits(seq)
        for h in H:
            h2 = dict(h); h2.update(sequence=tag, pair=p,
                                    inside=bool(inlo <= h["TSS"] < inhi))
            per_hit.append(h2)
        ins = [h for h in H if inlo <= h["TSS"] < inhi]
        covered = np.zeros(LL, bool)
        for h in H:
            covered[max(0, h["start"]):min(LL, h["end"] + 1)] = True
        rows.append(dict(
            sequence=tag, pair=p,
            kind="redesign" if tag.endswith("R") else "original",
            plasmid_bp=LL, recoded_bp=span,
            recoded_fraction=span / LL,
            n_promoters=len(H), n_inside=len(ins),
            frac_inside=len(ins) / max(len(H), 1),
            Tx_total=sum(h["Tx_rate"] for h in H),
            Tx_inside=sum(h["Tx_rate"] for h in ins),
            bp_covered=int(covered.sum()),
            frac_bp_covered=covered.mean()))

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/promoter_calculator_design_comparison.csv", index=False)
pd.DataFrame(per_hit).to_csv(f"{OUT}/promoter_calculator_hits_per_plasmid.csv", index=False)

O = df[df.kind == "original"].set_index("pair").loc[PAIRS]
R = df[df.kind == "redesign"].set_index("pair").loc[PAIRS]

print("\n" + "=" * 68)
print("1. DID A PROMOTER MODEL POINT AT THE REGIONS WE RECODED?")
print("=" * 68)
enr = (O["frac_inside"] / O["recoded_fraction"]).values
print(f"{'pair':<7}{'recoded %':>11}{'promoters in span':>20}{'enrichment':>12}")
for p, a, b, e in zip(PAIRS, O["recoded_fraction"], O["frac_inside"], enr):
    print(f"{p:<7}{100*a:>10.1f}%{100*b:>19.1f}%{e:>12.2f}")
print(f"\n  mean enrichment {enr.mean():.2f}  "
      f"(1.0 = promoters fall in the recoded span no more than chance)")
t, pv = stats.ttest_1samp(enr - 1, 0)
print(f"  vs 1.0: t = {t:.2f}, P = {pv:.3f}")

print("\n" + "=" * 68)
print("2. DID RECODING CHANGE WHAT THE PROMOTER MODEL SEES?")
print("=" * 68)
for col, lab in (("n_inside", "promoters in recoded span"),
                 ("Tx_inside", "predicted Tx in recoded span"),
                 ("Tx_total", "predicted Tx, whole plasmid")):
    a, b = O[col].values, R[col].values
    d = b - a
    t, pv = stats.ttest_1samp(d, 0)
    try:
        w = stats.wilcoxon(d).pvalue
    except Exception:
        w = np.nan
    pct = 100 * (b.sum() - a.sum()) / a.sum() if a.sum() else np.nan
    print(f"  {lab:<32}{a.mean():>10.3g} -> {b.mean():<10.3g}"
          f"({pct:+6.1f}%)  down in {int((b < a).sum())}/10  P = {pv:.3g}")

print("\n" + "=" * 68)
print("3. HOW MUCH OF THE PLASMID DOES IT SPEAK TO?")
print("=" * 68)
print(f"  bases inside a predicted promoter footprint: "
      f"{100*O['frac_bp_covered'].mean():.1f}% of the plasmid")
print(f"  TRACE returns a score at 100% of bases.")
print(f"\nwritten: {OUT}/promoter_calculator_design_comparison.csv")
print(f"         {OUT}/promoter_calculator_hits_per_plasmid.csv")
