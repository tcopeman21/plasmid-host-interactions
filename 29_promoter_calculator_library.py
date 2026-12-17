"""Promoter Calculator against measured propagation, randomised inserts.

Exploratory. Nothing in the published figures comes from this script. The
reviewer question about promoter models was answered with the ridge baselines
in trace_full_benchmark.py instead.

Why it works on a subsample. Scanning costs about 4.8 s per 164 bp insert and
that cost is irreducible, so all 123,504 inserts would take roughly 165
hours. A random subsample estimates the correlation far more finely than
anything a figure would distinguish.

    n = 1,000    95% interval on the correlation about 0.03
    n = 2,000    about 0.02
    n = 5,000    about 0.014

N_SAMPLE is 2,000 by default. The draw uses a fixed seed and is deliberately
not stratified by log fold change, since stratifying would bias the
correlation. It is a plain random draw, so it estimates the value over the
whole library without bias.

Writes promoter_calculator_library_subset.csv into data/, one row per sampled
insert, and prints the correlation with a bootstrap interval.

Needs the Promoter Calculator package, which is not on PyPI, and a prepared
insert pickle that is not in the deposit. Runs on CPU, about 20 minutes on
eight cores.
"""

# Not deposited. The same inserts and labels are in
# data/degenerate_library/insert_log_fold_change.csv in another form.
PKL_PATH   = "insert_library_prepared.pkl"
from pathlib import Path as _P
ROOT       = str(next(a for a in _P(__file__).resolve().parents if (a / "data").is_dir()))
OUT        = f"{ROOT}/data"
N_SAMPLE   = 2000
SEED       = 42
N_JOBS     = 0          # 0 = every core. Parallel ACROSS sequences, which is
                        # what actually scales: the library's own `threads`
                        # argument splits ONE sequence across cores and barely
                        # helps on a 164 bp insert.
INSERT_LEN, CROP_START, CROP_END = 164, 4, 168

import os, sys, subprocess, time, pickle, warnings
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
os.makedirs(OUT, exist_ok=True)
print("cores available:", os.cpu_count())

from joblib import Parallel, delayed
N_JOBS = N_JOBS or os.cpu_count()
print(f"using {N_JOBS} worker processes")


def score_one(seq):
    """One insert, in a worker process. Imported inside so each worker builds
    its own model once rather than pickling it across."""
    import numpy as _np
    import promoter_calculator.wrapper as _pcw
    hits = _pcw.promoter_calculator(seq, threads=1, verbosity=0)
    rates = [float(h.Tx_rate) for h in hits]
    return (len(rates),
            float(_np.sum(rates)) if rates else 0.0,
            float(_np.max(rates)) if rates else 0.0)

BASES = np.array(list("ACGT"))

print("\nloading library")
with open(PKL_PATH, "rb") as f:
    d = pickle.load(f)
X = np.asarray(d["sequences"])
lfc = np.asarray(d["expressions"], dtype=np.float32).reshape(-1)
if X.shape[1] > INSERT_LEN:
    X = X[:, CROP_START:CROP_END, :]
X = X[:, :INSERT_LEN, :]
N = len(X)
print(f"  {N:,} inserts x {X.shape[1]} bp")

rng = np.random.default_rng(SEED)
idx = rng.choice(N, size=min(N_SAMPLE, N), replace=False)
idx.sort()
print(f"  random subset of {len(idx):,} (seed {SEED})")

# one-hot -> string
def to_seq(row):
    return "".join(BASES[row.argmax(axis=1)])


t0 = time.time()
seqs = [to_seq(X[i]) for i in idx]
out = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(
    delayed(score_one)(s) for s in seqs)
df = pd.DataFrame([dict(index=int(i), LFC=float(lfc[i]),
                        n_promoters=n, total_Tx=t, max_Tx=m)
                   for i, (n, t, m) in zip(idx, out)])
df.to_csv(f"{OUT}/promoter_calculator_library_subset.csv", index=False)
print(f"\ndone in {(time.time()-t0)/60:.1f} min -> "
      f"{OUT}/promoter_calculator_library_subset.csv")

print("\nSpearman against measured LFC")
for c in ("total_Tx", "n_promoters", "max_Tx"):
    if df[c].std() == 0:
        print(f"  {c:<14} constant, skipped"); continue
    rho, p = stats.spearmanr(df[c], df["LFC"])
    # bootstrap CI so the subsample's precision is explicit
    bs = []
    r2 = np.random.default_rng(0)
    for _ in range(2000):
        j = r2.integers(0, len(df), len(df))
        bs.append(stats.spearmanr(df[c].values[j], df["LFC"].values[j]).statistic)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"  {c:<14} rho = {rho:+.3f}   95% CI {lo:+.3f} to {hi:+.3f}   P = {p:.2g}")

print("\nUse |rho| for total_Tx as the Promoter Calculator bar in the "
      "in-domain panel,\nand state the subset size in the legend.")
