"""Promoter Calculator over the four-part plasmids, by part.

Exploratory. Nothing in the published figures comes from this script. The
reviewer question about promoter models was answered with the ridge baselines
in trace_full_benchmark.py instead.

Why it is quick. Scanning costs about 0.029 s per base and that cost is
irreducible. Timing shows the per-position scan is the whole of it and
reusing one model instance buys nothing, so scoring all 1,847 plasmids end to
end comes to 9.2 Mbp and roughly 74 hours.

The 1,847 plasmids are combinations of only 28 distinct parts totalling 23 kb.
Score each part once and a plasmid's promoter load is the sum over its four
parts, which takes about 11 minutes.

Part boundaries are handled rather than ignored. Two adjacent parts can
create a promoter across their junction, which a part-wise scan would miss,
so the junction windows are scored as well. One per distinct adjacent pair
rather than one per plasmid, which is 160 short windows.

Writes into data/

    promoter_calculator_parts.csv        per part, promoter count and rates
    promoter_calculator_junctions.csv    per adjacent pair
    promoter_calculator_plasmids.csv     per plasmid, features and measured
                                         log fold change
    promoter_calculator_features.npy     feature matrix

Prints the Spearman correlation against measured log fold change at the end.

Needs the Promoter Calculator package, which is not on PyPI. Runs on CPU.
"""

from pathlib import Path as _P
ROOT     = str(next(a for a in _P(__file__).resolve().parents if (a / "data").is_dir()))
DB_CSV   = f"{ROOT}/data/four_part_library/four_part_assemblies_with_sequences.csv"
OUT_DATA = f"{ROOT}/data"
OUT_BENCH = f"{ROOT}/benchmark"
SEQ_COLS  = [f"Position {i} Sequence" for i in range(1, 5)]
NAME_COLS = [f"Position {i}" for i in range(1, 5)]
LFC_COL   = "Average"
JUNCTION_PAD = 60      # bp either side of each part boundary
SCORE_JUNCTIONS = True
THREADS = 1            # the scan is single-threaded per sequence

import os, sys, subprocess, time, warnings, itertools
warnings.filterwarnings("ignore")

for spec in ("promotercalculator",
             "git+https://github.com/barricklab/promoter-calculator.git"):
    r = subprocess.run([sys.executable, "-m", "pip", "-q", "install", spec],
                       capture_output=True, text=True)
    if r.returncode == 0:
        print("installed from", spec); break
else:
    raise SystemExit("could not install the promoter calculator")

import numpy as np, pandas as pd
from scipy import stats
from tqdm.auto import tqdm
os.makedirs(OUT_DATA, exist_ok=True); os.makedirs(OUT_BENCH, exist_ok=True)

import promoter_calculator.wrapper as pcw
from promoter_calculator.promoter_calculator import Promoter_Calculator

# One instance, reused. Construction is cheap but there is no reason to repeat
# it; the wrapper resolves this name at call time.
_shared = Promoter_Calculator(threads=THREADS, verbosity=0)
pcw.Promoter_Calculator = lambda threads=1, verbosity=1: _shared

import re
CLEAN = re.compile(r"[^ACGT]")


def score(seq):
    """Total and peak sigma70 initiation rate over both strands."""
    seq = CLEAN.sub("A", str(seq).upper())      # _revcomp only maps ACGTU
    if len(seq) < 50:
        return dict(n=0, total=0.0, mx=0.0, bp=len(seq))
    hits = pcw.promoter_calculator(seq, threads=THREADS, verbosity=0)
    rates = [float(h.Tx_rate) for h in hits]
    return dict(n=len(rates), total=float(np.sum(rates)) if rates else 0.0,
                mx=float(np.max(rates)) if rates else 0.0, bp=len(seq))


df = pd.read_csv(DB_CSV)
df = df.dropna(subset=SEQ_COLS + [LFC_COL]).reset_index(drop=True)
print(f"{len(df):,} plasmids")

# ---- distinct parts ---------------------------------------------------------
parts = {}
for pos, (nc, sc) in enumerate(zip(NAME_COLS, SEQ_COLS)):
    for nm, sq in zip(df[nc].astype(str), df[sc].astype(str)):
        parts[(pos, nm)] = sq
print(f"{len(parts)} distinct parts, "
      f"{sum(len(v) for v in parts.values()):,} bp to scan")

t0 = time.time()
rows = []
pscore = {}
for (pos, nm), sq in tqdm(parts.items(), desc="parts", unit="part"):
    r = score(sq)
    pscore[(pos, nm)] = r
    rows.append(dict(position=pos + 1, part=nm, bp=r["bp"],
                     n_promoters=r["n"], total_Tx=r["total"], max_Tx=r["mx"]))
pd.DataFrame(rows).to_csv(f"{OUT_DATA}/promoter_calculator_parts.csv", index=False)
print(f"  parts done in {(time.time()-t0)/60:.1f} min")

# ---- junctions: one per distinct adjacent pair, not per plasmid -------------
jscore = {}
if SCORE_JUNCTIONS:
    pairs = set()
    for _, r in df.iterrows():
        nm = [str(r[c]) for c in NAME_COLS]
        for i in range(3):
            pairs.add((i, nm[i], nm[i + 1]))
        pairs.add((3, nm[3], nm[0]))          # plasmids are circular
    print(f"{len(pairs)} distinct junctions")
    jr = []
    for (i, a, b) in tqdm(sorted(pairs), desc="junctions", unit="junction"):
        left = parts[(i, a)][-JUNCTION_PAD:]
        right = parts[((i + 1) % 4, b)][:JUNCTION_PAD]
        r = score(left + right)
        jscore[(i, a, b)] = r
        jr.append(dict(boundary=f"{i+1}-{(i+1)%4+1}", left=a, right=b,
                       n_promoters=r["n"], total_Tx=r["total"],
                       max_Tx=r["mx"]))
    pd.DataFrame(jr).to_csv(f"{OUT_DATA}/promoter_calculator_junctions.csv", index=False)

# ---- assemble per plasmid ---------------------------------------------------
feat, out = [], []
for _, r in df.iterrows():
    nm = [str(r[c]) for c in NAME_COLS]
    ps = [pscore[(i, nm[i])] for i in range(4)]
    tot = sum(p["total"] for p in ps)
    npr = sum(p["n"] for p in ps)
    mx = max(p["mx"] for p in ps)
    jt = jn = 0.0
    if SCORE_JUNCTIONS:
        js = [jscore[(i, nm[i], nm[(i + 1) % 4])] for i in range(4)]
        jt = sum(j["total"] for j in js); jn = sum(j["n"] for j in js)
    bp = sum(p["bp"] for p in ps)
    feat.append([tot, npr, mx, tot / max(bp, 1), jt, jn,
                 ps[0]["total"], ps[1]["total"], ps[2]["total"], ps[3]["total"]])
    out.append(dict(Plasmid=r["Plasmid"], LFC=float(r[LFC_COL]),
                    total_Tx=tot, n_promoters=npr, max_Tx=mx,
                    Tx_per_bp=tot / max(bp, 1),
                    junction_Tx=jt, junction_promoters=jn))
X = np.array(feat, dtype=np.float32)
np.save(f"{OUT_BENCH}/fp_PromCalc.npy", X)
O = pd.DataFrame(out)
O.to_csv(f"{OUT_DATA}/promoter_calculator_plasmids.csv", index=False)

print(f"\nfeature matrix {X.shape} -> {OUT_BENCH}/fp_PromCalc.npy")
print(f"total wall time {(time.time()-t0)/60:.1f} min\n")
print("Spearman against measured LFC")
for c in ("total_Tx", "n_promoters", "max_Tx", "Tx_per_bp",
          "junction_Tx", "junction_promoters"):
    if O[c].std() == 0:
        print(f"  {c:<20}  constant, skipped"); continue
    rho, p = stats.spearmanr(O[c], O["LFC"])
    print(f"  {c:<20}  rho = {rho:+.3f}   P = {p:.2g}")
print("\nFor Figure 4D, add to trace_full_benchmark.py:")
print('  PRECOMPUTED["Promoter Calculator + ridge"] = (None, "fp_PromCalc.npy")')
