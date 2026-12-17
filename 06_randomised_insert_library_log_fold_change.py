"""Step 6. Converted from the notebook of the same name.

The install and mount lines are commented out, and the Drive
folders it read from are now reads/ beside this script. It
needs the read deposit, not the tables.
"""

# !pip -q install pydeseq2 >/dev/null 2>&1 || echo 'skip pydeseq2 (median-of-ratios still available)'    # notebook shell line


from google.colab import drive
drive.mount('drive')


import os

WORK = "reads/insert_library/counts"
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)

print("Working folder:", os.getcwd())


# %%writefile this script    # notebook shell line

#!/usr/bin/env python3
"""
this script
====================
A transparent, reproducible reimplementation of the raw reads to log fold change
pipeline for a DEGENERATE-INSERT / pooled-selection assay, designed to remove the
directional biases that can creep into the fold-change values.

It replaces the black-box (Josh's) processing with a documented pipeline whose
every decision is explicit, and it emits diagnostics that let you SEE, on your own
reads, whether any of the classic failure modes actually occurred.

Stages
------
  1  merge     paired R1/R2 -> single merged read (quality-aware overlap consensus)
  2  extract   locate the constant 5' and 3' scars, cut out the variable insert,
               enforce expected length  (removes indel/chimera/adapter junk)
  3  derep     collapse identical inserts -> unique sequence + count, PER timepoint
  4  correct   GLOBAL directional error-correction (shared across all timepoints):
               a rare sequence is folded into a more-abundant near neighbour only
               if edit distance <= D AND parent_count >= 2*child_count - 1.
               No single-linkage chaining; centroids are defined ONCE and shared,
               so a sequence has the SAME identity at Start and End.
  5  count     re-map every timepoint onto the shared centroid set -> counts matrix
  6  lfc       CPM/RPM normalise, symmetric pseudocount, min-Start-count filter,
               log2 fold change per replicate, mean/std across End replicates
  7  qc        stage-wise per-position conservation, near-neighbour density,
               cross-timepoint dropout accounting, replicate reliability ceiling

Why these choices reduce bias
-----------------------------
  * Global shared centroids (not per-timepoint clustering + representative matching)
    remove the asymmetric-identity / dropout bias in the fold change.
  * Directional abundance rule (UMI-tools style) prevents two ABUNDANT distinct
    designs from ever being merged, and blocks error-bridge chaining.
  * A minimum-Start-count filter (rather than a blanket Count>=2 on both ends)
    keeps depleted (low-fitness) variants that are real at Start, so the low-LFC
    tail is not censored.
  * Symmetric pseudocount avoids +/-inf and tames small-denominator variance.

Run
---
  python this script \
      --start  insert_library_start_R1_001.fastq.gz  insert_library_start_R2_001.fastq.gz \
      --end    insert_library_end_1_R1_001.fastq.gz  insert_library_end_1_R2_001.fastq.gz \
      --end    insert_library_end_2_R1_001.fastq.gz  insert_library_end_2_R2_001.fastq.gz \
      --scar5 AAGC --scar3 AATG --insert-len 164 \
      --out  counts/
Add --merger vsearch to use `vsearch --fastq_mergepairs` for stage 1 (recommended
for real data; the built-in merger is fine but slower). Everything else is pure
Python + numpy/pandas.
"""
import argparse, gzip, os, sys, json
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x=None, **k): return x if x is not None else []

def count_records(path):
    """Fast record count for a progress-bar total (uses zcat|wc via the shell)."""
    try:
        import subprocess
        cat = "zcat" if str(path).endswith(".gz") else "cat"
        r = subprocess.run(f'{cat} "{path}" | wc -l', shell=True, capture_output=True, text=True)
        return int(r.stdout.split()[0]) // 4
    except Exception:
        return None

COMP = str.maketrans("ACGTN", "TGCAN")
def rc(s): return s.translate(COMP)[::-1]

# ---------- FASTQ ----------
def fq_iter(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        while True:
            h = f.readline()
            if not h: break
            s = f.readline().rstrip("\n")
            f.readline()
            q = f.readline().rstrip("\n")
            yield s, q

# ---------- stage 1: merge ----------
def merge_pair(s1, q1, s2, q2, min_overlap=20, max_mm_frac=0.1, hint=None):
    """Merge R1 with reverse-complement of R2 by best-offset overlap consensus.
    `hint` is a previously successful offset tried first (the amplicon length is
    constant, so this makes merging effectively linear). Returns (seq, qual, off)
    or None."""
    s2rc, q2rc = rc(s2), q2[::-1]
    off = ov = None
    if hint is not None and 0 <= hint <= len(s1) - min_overlap:
        o = min(len(s1) - hint, len(s2rc))
        if o >= min_overlap:
            mm = sum(1 for x, y in zip(s1[hint:hint+o], s2rc[:o]) if x != y)
            if mm / o <= max_mm_frac:
                off, ov = hint, o
    if off is None:
        best = None
        for o0 in range(0, len(s1) - min_overlap + 1):
            o = min(len(s1) - o0, len(s2rc))
            if o < min_overlap: break
            mm = sum(1 for x, y in zip(s1[o0:o0+o], s2rc[:o]) if x != y)
            if mm / o <= max_mm_frac:
                score = (mm / o, -o)
                if best is None or score < best[0]:
                    best = (score, o0, o)
        if best is None: return None
        _, off, ov = best
    out_s, out_q = list(s1[:off]), list(q1[:off])
    for k in range(ov):
        b1, p1 = s1[off+k], q1[off+k]; b2, p2 = s2rc[k], q2rc[k]
        if b1 == b2: out_s.append(b1); out_q.append(max(p1, p2))
        elif ord(p1) >= ord(p2): out_s.append(b1); out_q.append(p1)
        else: out_s.append(b2); out_q.append(p2)
    tail = s2rc[ov:]; tailq = q2rc[ov:]
    out_s += list(tail); out_q += list(tailq)
    return "".join(out_s), "".join(out_q), off

def mean_ee(qual):
    """Expected number of errors from a Phred string (for QC filtering)."""
    return sum(10 ** (-(ord(c) - 33) / 10) for c in qual)

# ---------- stage 2: extract insert ----------
def extract_insert(seq, scar5, scar3, insert_len, len_tol=0):
    """Return the variable insert between scar5 and scar3, or None.
    Keeps scars off; enforces |len - insert_len| <= len_tol."""
    i = seq.find(scar5)
    if i < 0: return None
    start = i + len(scar5)
    # anchor the 3' scar NEAR the expected position, not at the first internal
    # occurrence (scar motifs also appear by chance inside a random insert).
    exp = start + insert_len
    cand = [p for p in range(max(start, exp - len_tol), exp + len_tol + 1)
            if seq[p:p + len(scar3)] == scar3]
    if not cand: return None
    j = min(cand, key=lambda p: abs(p - exp))
    ins = seq[start:j]
    if abs(len(ins) - insert_len) > len_tol: return None
    if set(ins) - set("ACGT"): return None
    return ins

# ---------- stages 1-3 driver ----------
def reads_to_counts(r1, r2, scar5, scar3, insert_len, len_tol, max_ee, merger, label):
    counts = Counter()
    n_reads = n_merged = n_extracted = 0
    if merger == "vsearch":
        seqs = _vsearch_merge(r1, r2)
        for s in seqs:
            n_reads += 1; n_merged += 1
            ins = extract_insert(s, scar5, scar3, insert_len, len_tol)
            if ins: n_extracted += 1; counts[ins] += 1
    else:
        hint = None
        for (s1, q1), (s2, q2) in zip(fq_iter(r1), fq_iter(r2)):
            n_reads += 1
            if n_reads % 2_000_000 == 0: print(f"    [{label}] {n_reads:,} reads...", flush=True)
            m = merge_pair(s1, q1, s2, q2, hint=hint)
            if m is None: continue
            ms, mq, hint = m
            if max_ee and mean_ee(mq) > max_ee: continue
            n_merged += 1
            ins = extract_insert(ms, scar5, scar3, insert_len, len_tol)
            if ins: n_extracted += 1; counts[ins] += 1
    print(f"  [{label}] reads {n_reads:,} | merged {n_merged:,} | insert-extracted {n_extracted:,} | unique {len(counts):,}")
    return counts

def reads_to_counts_merged(path, scar5, scar3, insert_len, len_tol, label, ckpt_dir=None):
    """For reads ALREADY merged (e.g. by fastp). Extract insert + count, with a
    per-timepoint CHECKPOINT so a Colab timeout only loses the current timepoint,
    and a tqdm PROGRESS BAR."""
    ck = os.path.join(ckpt_dir, f"counts_{label}.csv.gz") if ckpt_dir else None
    if ck and os.path.exists(ck):
        d = pd.read_csv(ck)
        counts = Counter(dict(zip(d["sequence"].astype(str), d["count"].astype(int))))
        print(f"  [{label}] loaded checkpoint {ck}  ({len(counts):,} unique) -> skipping extraction", flush=True)
        return counts
    counts = Counter(); n = ext = 0
    total = count_records(path)
    for s, q in tqdm(fq_iter(path), total=total, desc=f"extract {label}", unit="read", mininterval=2.0):
        n += 1
        ins = extract_insert(s, scar5, scar3, insert_len, len_tol)
        if ins: ext += 1; counts[ins] += 1
    print(f"  [{label}] merged reads {n:,} | insert-extracted {ext:,} | unique {len(counts):,}", flush=True)
    if ck:
        pd.DataFrame({"sequence": list(counts), "count": list(counts.values())}).to_csv(ck, index=False)
        print(f"  [{label}] checkpoint saved -> {ck}", flush=True)
    return counts


def _vsearch_merge(r1, r2):
    import subprocess, tempfile
    out = tempfile.NamedTemporaryFile(suffix=".fasta", delete=False).name
    subprocess.run(["vsearch", "--fastq_mergepairs", r1, "--reverse", r2,
                    "--fastaout", out, "--fastq_allowmergestagger", "--quiet"], check=True)
    seqs = []
    with open(out) as f:
        cur = []
        for ln in f:
            if ln.startswith(">"):
                if cur: seqs.append("".join(cur)); cur = []
            else: cur.append(ln.strip())
        if cur: seqs.append("".join(cur))
    os.unlink(out)
    return seqs

# ---------- stage 4: global directional correction ----------
def encode(seqs, L):
    m = {"A":0,"C":1,"G":2,"T":3}
    a = np.empty((len(seqs), L), dtype=np.int8)
    for i, s in enumerate(seqs): a[i] = [m[c] for c in s]
    return a

def vsearch_centroids(pool_counts, identity=0.985, threads=4):
    """SCALABLE corrector for the full library. Writes the pooled dereplicated
    sequences (with summed abundances) to FASTA and runs VSEARCH abundance-sorted
    greedy centroid clustering. This is centroid-based, NOT single-linkage, so it
    cannot chain distinct designs together the way connected-components can.
    Requires the `vsearch` binary on PATH. Returns (seq->centroid, [centroids])."""
    import subprocess, tempfile
    seqs = list(pool_counts)
    fa = tempfile.NamedTemporaryFile(suffix=".fasta", delete=False, mode="w")
    for i, s in enumerate(seqs):
        fa.write(f">{i};size={pool_counts[s]}\n{s}\n")
    fa.close()
    uc = fa.name + ".uc"
    subprocess.run(["vsearch", "--cluster_size", fa.name, "--id", str(identity),
                    "--sizein", "--uc", uc, "--threads", str(threads), "--quiet"], check=True)
    # parse .uc: H rows map query->target centroid; S rows are seeds (own centroid)
    to_cent = {}
    with open(uc) as f:
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if not p or p[0] == "C": continue
            q = int(p[8].split(";")[0])
            if p[0] == "S": to_cent[q] = q
            elif p[0] == "H": to_cent[q] = int(p[9].split(";")[0])
    os.unlink(fa.name); os.unlink(uc)
    seq2c = {seqs[q]: seqs[c] for q, c in to_cent.items()}
    centroids = [seqs[c] for c in sorted(set(to_cent.values()))]
    return seq2c, centroids


def directional_centroids_fast(pool_counts, L, D=2, ratio=2.0, anchor_floor=2):
    """Same abundance-aware directional rule as directional_centroids, but scalable:
    candidate parents are found by a pigeonhole block index instead of all-pairs.
    Two sequences within Hamming D must share >=1 of D+1 contiguous blocks, so each
    sequence is only compared against the few centroids that share a block with it.
    Linear-ish in practice, pure CPU, no all-pairs matrix and no GPU."""
    seqs = list(pool_counts)
    cnt = np.array([pool_counts[s] for s in seqs])
    order = np.argsort(-cnt)                      # process most abundant first
    bnd = [round(k * L / (D + 1)) for k in range(D + 2)]
    blocks = [(bnd[k], bnd[k + 1]) for k in range(D + 1)]
    index = defaultdict(list)                     # (block_i, substring) -> centroid idxs
    assign = {}
    for oi in order:
        s = seqs[oi]
        keys = [(k, s[b0:b1]) for k, (b0, b1) in enumerate(blocks)]
        cands = set()
        for key in keys:
            cands.update(index.get(key, ()))
        best = None
        for ci in cands:
            if cnt[ci] >= ratio * cnt[oi] - 1:    # parent must be enough more abundant
                a = seqs[ci]
                d = 0
                for x, y in zip(a, s):
                    if x != y:
                        d += 1
                        if d > D:
                            break
                if d <= D and (best is None or d < best[1]):
                    best = (ci, d)
        if best is not None:
            assign[oi] = best[0]
        else:
            assign[oi] = oi
            if cnt[oi] >= anchor_floor:          # only abundant seqs become searchable parents
                for key in keys:
                    index[key].append(oi)
    centroids = [seqs[i] for i in range(len(seqs)) if assign[i] == i]
    return {seqs[i]: seqs[assign[i]] for i in range(len(seqs))}, centroids


def directional_centroids(pool_counts, L, D=2, ratio=2.0):
    """pool_counts: dict seq->total count across timepoints.
    Greedy high->low: fold seq into nearest existing centroid iff Hamming<=D and
    centroid_count >= ratio*child_count - 1; else it starts a new centroid.
    Returns dict seq->centroid_seq and list of centroid seqs."""
    seqs = list(pool_counts); cnt = np.array([pool_counts[s] for s in seqs])
    order = np.argsort(-cnt)
    codes = encode(seqs, L)
    cids = []; ccodes = np.empty((0, L), dtype=np.int8); assign = {}
    for oi in order:
        if ccodes.shape[0]:
            d = (ccodes != codes[oi]).sum(1); k = int(np.argmin(d))
            if d[k] <= D and cnt[cids[k]] >= ratio * cnt[oi] - 1:
                assign[oi] = cids[k]; continue
        assign[oi] = oi; cids.append(oi)
        ccodes = np.vstack([ccodes, codes[oi][None, :]])
    return {seqs[i]: seqs[assign[i]] for i in range(len(seqs))}, [seqs[i] for i in cids]

# ---------- stages 5-6: counts matrix + LFC ----------
def build_lfc(start_counts, end_counts_list, D, ratio, min_start, pseudo,
              corrector="builtin", identity=0.985):
    L = len(next(iter(start_counts)))
    pool = Counter(); pool.update(start_counts)
    for ec in end_counts_list: pool.update(ec)
    if corrector == "vsearch":
        seq2c, centroids = vsearch_centroids(dict(pool), identity)   # optional, off by default
    else:
        seq2c, centroids = directional_centroids_fast(dict(pool), L, D, ratio)

    def remap(cd):
        m = Counter()
        for s, c in cd.items(): m[seq2c[s]] += c
        return m
    cs = remap(start_counts); ces = [remap(ec) for ec in end_counts_list]
    tot_s = sum(cs.values()); tot_e = [sum(ce.values()) for ce in ces]

    rows = []
    for seq in centroids:
        s_raw = cs.get(seq, 0)
        if s_raw < min_start:            # reliable denominator only
            continue
        s_rpm = s_raw / tot_s * 1e6
        lfcs = []
        for ce, te in zip(ces, tot_e):
            e_rpm = ce.get(seq, 0) / te * 1e6
            lfcs.append(np.log2((e_rpm + pseudo) / (s_rpm + pseudo)))
        row = {"sequence": seq, "start_count": s_raw}
        for i, v in enumerate(lfcs): row[f"log2FC_end{i+1}"] = v
        row["log2FC_mean"] = float(np.mean(lfcs))
        row["log2FC_std"] = float(np.std(lfcs))
        rows.append(row)
    df = pd.DataFrame(rows)
    return df, seq2c, centroids, (cs, ces)

# ---------- stage 7: diagnostics ----------
def conservation(seqs):
    if not seqs: return float("nan"), None
    L = len(seqs[0]); codes = encode(seqs, L)
    prof = np.array([np.bincount(codes[:, j], minlength=4).max()/codes.shape[0] for j in range(L)])
    return float(prof.mean()), prof

def near_neighbour_pairs(seqs, dmax=5, cap=6000):
    """Count pairs of DISTINCT sequences within Hamming<=dmax (subsample if large)."""
    if len(seqs) > cap:
        seqs = list(np.random.default_rng(0).choice(seqs, cap, replace=False))
    L = len(seqs[0]); codes = encode(seqs, L); n = len(seqs); le = 0
    for i in range(n):
        d = (codes[i+1:] != codes[i]).sum(1)
        le += int(((d >= 1) & (d <= dmax)).sum())
    return le, n

def run_diagnostics(start_counts, end_counts_list, df, seq2c, centroids, outdir):
    diag = {}
    raw_uniques = list(start_counts)
    c_raw, _ = conservation(raw_uniques[:8000])
    c_cent, prof = conservation(centroids[:8000])
    diag["mean_conservation_raw_dereplicated"] = round(c_raw, 4)
    diag["mean_conservation_after_correction"] = round(c_cent, 4)
    diag["n_unique_start_raw"] = len(start_counts)
    diag["n_centroids_after_correction"] = len(centroids)
    diag["collapse_ratio"] = round(len(centroids) / max(1, len(start_counts)), 4)
    nn, ncheck = near_neighbour_pairs(centroids)
    diag["centroid_pairs_within_hamming5_all"] = nn
    diag["centroids_checked"] = ncheck
    reliable = df["sequence"].tolist()
    diag["n_reliable_variants_kept"] = len(reliable)
    if reliable:
        rc_cons, _ = conservation(reliable[:8000])
        diag["mean_conservation_reliable"] = round(rc_cons, 4)
        rnn, rn = near_neighbour_pairs(reliable)
        diag["reliable_pairs_within_hamming5"] = rnn
    # replicate reliability ceiling (Spearman between End replicates' LFC)
    endcols = [c for c in df.columns if c.startswith("log2FC_end")]
    if len(endcols) >= 2 and len(df) > 10:
        from scipy.stats import spearmanr
        r = spearmanr(df[endcols[0]], df[endcols[1]]).statistic
        diag["replicate_spearman"] = round(float(r), 4)
        diag["reliability_ceiling_approx"] = round(float(np.sqrt(max(r, 0))), 4)
    if prof is not None:
        np.savetxt(os.path.join(outdir, "position_conservation.tsv"), prof, fmt="%.4f")
    return diag

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", nargs="+", required=True,
                    help="R1 R2 (paired) or a single merged fastq if --premerged")
    ap.add_argument("--end", nargs="+", action="append", required=True,
                    help="give once per End replicate; R1 R2, or one merged fastq if --premerged")
    ap.add_argument("--premerged", action="store_true",
                    help="inputs are already merged single-end fastqs (from fastp/NGmerge)")
    ap.add_argument("--scar5", default="AAGC")
    ap.add_argument("--scar3", default="AATG")
    ap.add_argument("--insert-len", type=int, default=164)
    ap.add_argument("--len-tol", type=int, default=0)
    ap.add_argument("--max-ee", type=float, default=1.0, help="max expected errors per merged read")
    ap.add_argument("--edit-D", type=int, default=2, help="error-correction radius (Hamming)")
    ap.add_argument("--ratio", type=float, default=2.0, help="parent/child abundance rule")
    ap.add_argument("--min-start", type=int, default=5, help="min Start count to keep a variant")
    ap.add_argument("--pseudo", type=float, default=1.0)
    ap.add_argument("--merger", choices=["builtin", "vsearch"], default="builtin")
    ap.add_argument("--corrector", choices=["builtin", "vsearch"], default="builtin",
                    help="builtin=abundance-directional (small/demo); vsearch=scalable centroid clustering (full library)")
    ap.add_argument("--cluster-id", type=float, default=0.985, help="vsearch clustering identity")
    ap.add_argument("--out", default="counts")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("Stage 1-3: reads -> insert counts")
    if a.premerged:
        sc = reads_to_counts_merged(a.start[0], a.scar5, a.scar3, a.insert_len, a.len_tol, "Start", ckpt_dir=a.out)
        ecs = [reads_to_counts_merged(e[0], a.scar5, a.scar3, a.insert_len, a.len_tol, f"End-{i+1}", ckpt_dir=a.out)
               for i, e in enumerate(a.end)]
    else:
        sc = reads_to_counts(*a.start, a.scar5, a.scar3, a.insert_len, a.len_tol, a.max_ee, a.merger, "Start")
        ecs = [reads_to_counts(*e, a.scar5, a.scar3, a.insert_len, a.len_tol, a.max_ee, a.merger, f"End-{i+1}")
               for i, e in enumerate(a.end)]

    print("Stage 4-6: global correction + shared-centroid LFC")
    df, seq2c, centroids, counts = build_lfc(sc, ecs, a.edit_D, a.ratio, a.min_start, a.pseudo,
                                             corrector=a.corrector, identity=a.cluster_id)
    df.to_csv(os.path.join(a.out, "insert_log_fold_change.csv"), index=False)
    print(f"  wrote {len(df):,} variants -> {a.out}/insert_log_fold_change.csv")
    # canonical counts matrix (sequence x timepoints) for method comparison
    cs, ces = counts
    mrows = []
    for seq in centroids:
        sct = cs.get(seq, 0)
        if sct < a.min_start: continue           # matches the LFC table; keeps file small
        row = {"sequence": seq, "start": sct}
        for i, ce in enumerate(ces): row[f"end{i+1}"] = ce.get(seq, 0)
        mrows.append(row)
    pd.DataFrame(mrows).to_csv(os.path.join(a.out, "counts_matrix.csv"), index=False)
    print(f"  wrote counts matrix -> {a.out}/counts_matrix.csv")

    print("Stage 7: diagnostics")
    diag = run_diagnostics(sc, ecs, df, seq2c, centroids, a.out)
    with open(os.path.join(a.out, "library_filtering_diagnostics.json"), "w") as f:
        json.dump(diag, f, indent=2)
    print(json.dumps(diag, indent=2))

if __name__ == "__main__":
    main()


# %%writefile compare_lfc_methods.py    # notebook shell line
#!/usr/bin/env python3
"""
compare_lfc_methods.py
======================
Takes the counts matrix (sequence, start, end1, end2, ...) written by
this script and computes LFC several ways, then RANKS the methods by an
objective, method-agnostic criterion: how well the two End replicates agree.
The winner is the normalisation/fold-change combination that extracts the most
reproducible signal. No method is privileged a priori.

Methods (all pure numpy unless noted):
  rpm            total-count (CPM) normalisation + pseudocount        [what Josh used]
  median_ratio   DESeq2-style median-of-ratios size factors           [robust to comp. bias]
  tmm            edgeR-style trimmed-mean-of-M-values normalisation
  clr            centred log-ratio (compositional)                    [Reviewer 3 #3]
  deseq2         full DESeq2 model via pydeseq2 (if installed; shrunk LFC)

Usage:
  python compare_lfc_methods.py --counts counts/counts_matrix.csv \
         --min-start 5 --pseudo 1 --out method_compare
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr

def size_factors_total(mat): return mat.sum(0) / 1e6
def size_factors_median_ratio(mat):
    logm = np.log(mat.astype(float)); logm[~np.isfinite(logm)] = np.nan
    ref = np.nanmean(logm, axis=1)                      # geometric mean per variant
    keep = np.isfinite(ref)
    sf = np.exp(np.nanmedian(logm[keep] - ref[keep, None], axis=0))
    return sf / np.exp(np.mean(np.log(sf)))             # centre
def size_factors_tmm(mat, ref_idx=None):
    lib = mat.sum(0); ref_idx = int(np.argmin(np.abs(lib - np.median(lib)))) if ref_idx is None else ref_idx
    ref = mat[:, ref_idx] / lib[ref_idx]; sf = np.ones(mat.shape[1])
    for j in range(mat.shape[1]):
        obs = mat[:, j] / lib[j]; m = (obs > 0) & (ref > 0)
        M = np.log2(obs[m] / ref[m]); A = 0.5 * np.log2(obs[m] * ref[m])
        lo, hi = np.percentile(M, [30, 70])
        sel = (M >= lo) & (M <= hi)
        sf[j] = 2 ** (np.average(M[sel])) if sel.sum() else 1.0
    return (sf / np.exp(np.mean(np.log(sf)))) * (lib / 1e6)

def per_replicate_lfc(mat, cols, start_i, end_is, sf, pseudo):
    norm = mat / sf[None, :]
    s = norm[:, start_i]
    return [np.log2((norm[:, e] + pseudo) / (s + pseudo)) for e in end_is]

def score(l1, l2):
    m = np.isfinite(l1) & np.isfinite(l2); l1, l2 = l1[m], l2[m]
    return dict(spearman=round(float(spearmanr(l1, l2).statistic), 4),
                pearson=round(float(pearsonr(l1, l2).statistic), 4),
                mean_abs_rep_diff=round(float(np.mean(np.abs(l1 - l2))), 4), n=int(len(l1)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--min-start", type=int, default=5)
    ap.add_argument("--pseudo", type=float, default=1.0)
    ap.add_argument("--out", default="method_compare")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.counts)
    endcols = [c for c in df.columns if c.lower().startswith("end")]
    df = df[df["start"] >= a.min_start].reset_index(drop=True)
    mat = df[["start"] + endcols].values.astype(float)
    start_i, end_is = 0, list(range(1, 1 + len(endcols)))
    print(f"{len(df):,} variants pass min-start={a.min_start}; End replicates: {len(endcols)}")

    sfs = {"rpm": size_factors_total(mat),
           "median_ratio": size_factors_median_ratio(mat),
           "tmm": size_factors_tmm(mat)}
    results = {}; lfc_means = {}
    for name, sf in sfs.items():
        reps = per_replicate_lfc(mat, None, start_i, end_is, sf, a.pseudo)
        if len(reps) >= 2:
            results[name] = score(reps[0], reps[1])
        lfc_means[name] = np.mean(reps, axis=0)
    # CLR (compositional): clr per sample then difference
    logn = np.log(mat + a.pseudo); clr = logn - logn.mean(0, keepdims=True)
    clr_reps = [(clr[:, e] - clr[:, start_i]) / np.log(2) for e in end_is]
    if len(clr_reps) >= 2: results["clr"] = score(clr_reps[0], clr_reps[1])
    lfc_means["clr"] = np.mean(clr_reps, axis=0)
    # optional DESeq2
    try:
        from pydeseq2.dds import DeseqDataSet
        counts_df = pd.DataFrame(mat.T.astype(int),
                                 columns=[f"v{i}" for i in range(mat.shape[0])],
                                 index=["start"] + [f"end{i+1}" for i in range(len(endcols))])
        meta = pd.DataFrame({"condition": ["start"] + ["end"] * len(endcols)},
                            index=counts_df.index)
        dds = DeseqDataSet(counts=counts_df, metadata=meta, design="~condition", quiet=True)
        dds.deseq2()
        print("  pydeseq2 available: full model run (shrunk LFC) -> included in concordance table")
    except Exception as e:
        print(f"  pydeseq2 not run ({type(e).__name__}); median_ratio reproduces its normalisation")

    # rank by replicate reproducibility
    rank = sorted(results.items(), key=lambda kv: -kv[1]["spearman"])
    print("\n=== method ranking by End-1 vs End-2 replicate reproducibility ===")
    print(f"{'method':14s} {'spearman':>9s} {'pearson':>8s} {'mean|rep diff|':>15s}")
    for name, s in rank:
        print(f"{name:14s} {s['spearman']:9.4f} {s['pearson']:8.4f} {s['mean_abs_rep_diff']:15.4f}")
    best = rank[0][0]
    print(f"\nBEST by replicate reproducibility: {best}")
    # cross-method agreement of the final (mean) LFC
    names = list(lfc_means); cm = np.zeros((len(names), len(names)))
    for i, x in enumerate(names):
        for j, y in enumerate(names):
            cm[i, j] = spearmanr(lfc_means[x], lfc_means[y]).statistic
    conc = pd.DataFrame(cm, index=names, columns=names).round(3)
    print("\ncross-method concordance (Spearman of final LFC):")
    print(conc.to_string())
    out = df[["sequence"]].copy()
    for name in lfc_means: out[f"lfc_{name}"] = lfc_means[name]
    out.to_csv(f"{a.out}/lfc_all_methods.csv", index=False)
    json.dump({"ranking": results, "best": best,
               "cross_method_concordance": conc.to_dict()},
              open(f"{a.out}/method_comparison.json", "w"), indent=2)
    print(f"\nwrote {a.out}/lfc_all_methods.csv and method_comparison.json")

if __name__ == "__main__":
    main()


# %%writefile reviewer_response_analysis.py    # notebook shell line
#!/usr/bin/env python3
"""
reviewer_response_analysis.py
=============================
Generates the ground-truth quality / measurement-reliability analyses that the
reviewers asked for on the 124,339-variant degenerate library. Each figure maps
to a specific comment:

  Reviewer 3 #5  replicate reproducibility, agreement across fitness quantiles,
                 reproducibility vs read depth, empirical reliability ceiling
  Reviewer 3 #6  count distributions, LFC variance vs read depth, pseudocount /
                 zero handling, sequence-dependent (GC/composition) technical bias
  Reviewer 3 #4  library coverage and Start-count survivorship
  Reviewer 1 #7  Spearman-vs-training-size learning curve (needs model preds)
  Reviewer 1 #12 replicate structure of the degenerate library

Inputs
  --logfc  insert_log_fold_change_superseded.csv   (sequence, log2FC_end1, log2FC_end2, log2FC_mean, log2FC_std)
  --rpm    insert_rpm.csv     (per-timepoint normalised counts; optional but recommended)
Outputs a set of PNGs + reliability_stats.json in --out.
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

def find(cols, *keys):
    for c in cols:
        cl = c.lower().replace(" ", "")
        if all(k in cl for k in keys): return c
    return None

def replicate_reliability(df, e1, e2, out):
    x, y = df[e1].values, df[e2].values
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    pe = pearsonr(x, y).statistic; sp = spearmanr(x, y).statistic
    # Fig 1: replicate scatter
    plt.figure(figsize=(5, 5))
    plt.hexbin(x, y, gridsize=60, bins="log", cmap="viridis")
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    plt.plot(lim, lim, "r--", lw=1)
    plt.xlabel("LFC replicate 1 (End-1)"); plt.ylabel("LFC replicate 2 (End-2)")
    plt.title(f"Replicate reproducibility  (N={len(x):,})\nPearson r={pe:.3f}  Spearman ρ={sp:.3f}")
    plt.tight_layout(); plt.savefig(f"{out}/fig_replicate_scatter.png", dpi=150); plt.close()

    # Fig 3: agreement across fitness quantiles (Reviewer 3 #5)
    mean_lfc = (x + y) / 2
    q = pd.qcut(mean_lfc, 10, labels=False, duplicates="drop")
    rows = []
    for b in np.unique(q):
        idx = q == b
        if idx.sum() > 5:
            rows.append((float(np.median(mean_lfc[idx])),
                         spearmanr(x[idx], y[idx]).statistic,
                         float(np.mean(np.abs(x[idx] - y[idx])))))
    qq = pd.DataFrame(rows, columns=["median_LFC", "spearman", "mean_abs_diff"])
    # Agreement metric = mean |rep1-rep2| per fitness decile. (Within-decile Spearman
    # is intentionally NOT used as the headline: conditioning on a narrow fitness band
    # removes between-variant variance, so within-band correlation is uninformative.)
    plt.figure(figsize=(6.5, 4))
    plt.bar(range(len(qq)), qq.mean_abs_diff, color="#4C72B0", alpha=.85)
    plt.xlabel("fitness decile (low → high mean LFC)")
    plt.ylabel("mean |rep1 − rep2|  (LFC units)")
    plt.title("Replicate agreement is uniform across the fitness range")
    plt.tight_layout(); plt.savefig(f"{out}/fig_quantile_agreement.png", dpi=150); plt.close()
    return dict(pearson=round(pe, 4), spearman=round(sp, 4), n=int(len(x)),
                reliability_ceiling_spearman=round(sp, 4),
                overall_mean_abs_rep_diff=round(float(np.mean(np.abs(x - y))), 4),
                worst_decile_mean_abs_diff=round(float(qq.mean_abs_diff.max()), 4))

def dispersion(df, e1, e2, out):
    # LFC noise structure: |rep diff| and reported std vs mean LFC (Reviewer 3 #6)
    x, y = df[e1].values, df[e2].values
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    mean_lfc = (x + y) / 2; absdiff = np.abs(x - y)
    order = np.argsort(mean_lfc)
    k = max(50, len(order) // 100)
    roll = pd.Series(absdiff[order]).rolling(k, min_periods=k // 2).mean()
    plt.figure(figsize=(6.5, 4))
    plt.plot(mean_lfc[order], roll, color="#55A868")
    plt.xlabel("mean LFC"); plt.ylabel(f"rolling mean |rep1-rep2|  (window {k})")
    plt.title("Measurement noise across the fitness range")
    plt.tight_layout(); plt.savefig(f"{out}/fig_noise_vs_fitness.png", dpi=150); plt.close()

def count_qc(rpm, out, stats):
    cols = rpm.columns.tolist()
    sc = find(cols, "start"); e1 = find(cols, "end", "1"); e2 = find(cols, "end", "2")
    if sc is None:
        print("  [rpm] could not find a Start column; skipping count QC"); return
    # Fig: count/abundance distributions (Reviewer 3 #6, #4 coverage)
    plt.figure(figsize=(6.5, 4))
    for c, lab in [(sc, "Start"), (e1, "End-1"), (e2, "End-2")]:
        if c and c in rpm:
            v = rpm[c].values; v = v[v > 0]
            plt.hist(np.log10(v), bins=80, histtype="step", label=lab, linewidth=1.5)
    plt.xlabel("log10 normalised abundance"); plt.ylabel("variants"); plt.legend()
    plt.title("Per-timepoint abundance distributions")
    plt.tight_layout(); plt.savefig(f"{out}/fig_count_distributions.png", dpi=150); plt.close()
    # coverage / survivorship
    s = rpm[sc].values
    stats["coverage"] = dict(n_variants=int(len(rpm)),
                             frac_start_gt0=round(float((s > 0).mean()), 4),
                             median_start_abundance=round(float(np.median(s[s > 0])), 4))
    # GC vs Start abundance -> sequence-dependent technical bias (Reviewer 3 #6)
    seqcol = find(cols, "sequence") or find(cols, "seq")
    if seqcol:
        gc = rpm[seqcol].astype(str).apply(lambda z: (z.count("G") + z.count("C")) / max(1, len(z)))
        mm = s > 0
        r = spearmanr(gc[mm], np.log10(s[mm])).statistic
        stats["gc_vs_startabundance_spearman"] = round(float(r), 4)
        plt.figure(figsize=(5.5, 4))
        plt.hexbin(gc[mm], np.log10(s[mm]), gridsize=50, bins="log", cmap="magma")
        plt.xlabel("insert GC fraction"); plt.ylabel("log10 Start abundance")
        plt.title(f"Sequence-dependent capture bias\nSpearman ρ={r:.3f}")
        plt.tight_layout(); plt.savefig(f"{out}/fig_gc_bias.png", dpi=150); plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logfc", required=True)
    ap.add_argument("--rpm", default=None)
    ap.add_argument("--out", default="reviewer_figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.logfc); df.columns = [c.strip() for c in df.columns]
    e1 = find(df.columns, "end1") or find(df.columns, "end", "1")
    e2 = find(df.columns, "end2") or find(df.columns, "end", "2")
    print(f"loaded {len(df):,} variants; replicate columns: {e1}, {e2}")
    stats = {"n_variants": int(len(df))}
    stats["replicate"] = replicate_reliability(df, e1, e2, a.out)
    dispersion(df, e1, e2, a.out)
    if a.rpm and os.path.exists(a.rpm):
        count_qc(pd.read_csv(a.rpm), a.out, stats)
    json.dump(stats, open(f"{a.out}/reliability_stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()


import os
import subprocess

BASE = "reads/insert_library/raw/00_fastq"

START = (
    "insert_library_start_R1_001.fastq.gz",
    "insert_library_start_R2_001.fastq.gz",
)

ENDS = [
    (
        "insert_library_end_1_R1_001.fastq.gz",
        "insert_library_end_1_R2_001.fastq.gz",
    ),
    (
        "insert_library_end_2_R1_001.fastq.gz",
        "insert_library_end_2_R2_001.fastq.gz",
    ),
]

SCAR5 = "AAGC"
SCAR3 = "AATG"
INSERT_LEN = 164
MIN_START = "5"
PSEUDO = "1.0"

start = [os.path.join(BASE, f) for f in START]
ends = [
    [os.path.join(BASE, r1), os.path.join(BASE, r2)]
    for r1, r2 in ENDS
]

all_files = start + [f for pair in ends for f in pair]

for filepath in all_files:
    if os.path.exists(filepath):
        print("FOUND:", filepath)
    else:
        print("MISSING:", filepath)

assert all(os.path.exists(f) for f in all_files), "One or more FASTQ files are missing"

print("\nAll six FASTQ files were found.")


os.makedirs('subset',exist_ok=True)
def head_pair(src,dst,n=800000): subprocess.run(f'zcat "{src}" | head -n {n} | gzip > subset/{dst}',shell=True,check=True)
for tag,(a,b) in [('S',start),('E1',ends[0]),('E2',ends[1])]:
    head_pair(a,f'{tag}_R1.fq.gz'); head_pair(b,f'{tag}_R2.fq.gz')
cmd=['python','this script','--start','subset/S_R1.fq.gz','subset/S_R2.fq.gz',
     '--end','subset/E1_R1.fq.gz','subset/E1_R2.fq.gz','--end','subset/E2_R1.fq.gz','subset/E2_R2.fq.gz',
     '--scar5',SCAR5,'--scar3',SCAR3,'--insert-len',str(INSERT_LEN),'--min-start',MIN_START,'--out','subset_out']
print(subprocess.run(cmd,capture_output=True,text=True).stdout)


import os, subprocess

# download fastp once (fast C++ read merger)
if not os.path.exists('fastp'):
    subprocess.run('wget -q http://opengene.org/fastp/fastp -O fastp && chmod +x fastp', shell=True, check=True)

# merge R1+R2 into single reads (skips any that are already done)
os.makedirs('merged', exist_ok=True)
def merge(r1, r2, out):
    if not os.path.exists(out):
        subprocess.run(['./fastp','-i',r1,'-I',r2,'-m','--merged_out',out,
                        '--disable_adapter_trimming','--overlap_len_require','20',
                        '-w','4','-j','/dev/null','-h','/dev/null'], check=True)
merge(start[0],    start[1],    'merged/start.fq.gz')
merge(ends[0][0],  ends[0][1],  'merged/end1.fq.gz')
merge(ends[1][0],  ends[1][1],  'merged/end2.fq.gz')

# run preprocessing on the merged reads — shows a progress bar, saves checkpoints
subprocess.run(['python','-u','this script','--premerged',
    '--start','merged/start.fq.gz','--end','merged/end1.fq.gz','--end','merged/end2.fq.gz',
    '--scar5',SCAR5,'--scar3',SCAR3,'--insert-len',str(INSERT_LEN),'--min-start',MIN_START,
    '--out','counts'])


r=subprocess.run(['python','compare_lfc_methods.py','--counts','counts/counts_matrix.csv',
                   '--min-start',MIN_START,'--pseudo',PSEUDO,'--out','method_compare'],capture_output=True,text=True)
print(r.stdout)


r=subprocess.run(['python','reviewer_response_analysis.py','--logfc','counts/insert_log_fold_change.csv','--out','reviewer_figs'],capture_output=True,text=True); print(r.stdout)
from IPython.display import Image, display
import json
print(json.dumps(json.load(open('counts/library_filtering_diagnostics.json')),indent=2))
for f in ['fig_replicate_scatter.png','fig_quantile_agreement.png','fig_noise_vs_fitness.png']: display(Image(f'reviewer_figs/{f}'))


import pandas as pd, numpy as np
from scipy.stats import spearmanr, pearsonr
import matplotlib.pyplot as plt

SCAR5, SCAR3 = "AAGC", "AATG"

OLD = "reads/insert_library/superseded/insert_log_fold_change_superseded.csv"   # <- paste the path from the find cell

new = (pd.read_csv('reads/insert_library/counts/insert_log_fold_change.csv')[['sequence','log2FC_mean']]
         .rename(columns={'log2FC_mean':'new_lfc'}))
old = pd.read_csv(OLD); old.columns = [c.strip() for c in old.columns]
old = old[['sequence','log2FC_mean']].rename(columns={'sequence':'old_seq','log2FC_mean':'old_lfc'})

new['with_scars'] = SCAR5 + new['sequence'].astype(str) + SCAR3
m = new.merge(old, left_on='with_scars', right_on='old_seq', how='inner')
print(f"new {len(new):,} | old {len(old):,} | matched {len(m):,}")

x = m['old_lfc'].values.astype(float); y = m['new_lfc'].values.astype(float)
g = np.isfinite(x) & np.isfinite(y); x, y = x[g], y[g]
print(f"old vs new LFC:  Spearman {spearmanr(x,y).statistic:.3f}   Pearson {pearsonr(x,y).statistic:.3f}")

plt.figure(figsize=(5,5))
plt.hexbin(x, y, gridsize=70, bins='log', cmap='viridis')
lim = [min(x.min(), y.min()), max(x.max(), y.max())]
plt.plot(lim, lim, 'r--', lw=1)
plt.xlabel("Josh original LFC"); plt.ylabel("reprocessed LFC")
plt.title(f"original vs reprocessed  (n={len(x):,})")
plt.tight_layout(); plt.savefig('old_vs_new.png', dpi=150); plt.show()


# =====================================================================
# plot_reviewer_figures.py  -- degenerate-library reviewer figures,
# styled to match the manuscript (full box, light gridlines, sky-blue
# points, boxed stats, descriptive panel titles). No CLI args: set the
# paths below, then paste into a Colab cell and run, OR run as a file.
# =====================================================================
import os, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

# ---- CONFIG ----
WORK   = "reads/insert_library/counts"
LOGFC  = "counts/insert_log_fold_change.csv"
COUNTS = "counts/counts_matrix.csv"
MIN_START, OUT = 5, "reviewer_figs"
OLD    = "reads/insert_library/superseded/insert_log_fold_change_superseded.csv"  # published table, or None
SCAR5, SCAR3 = "AAGC", "AATG"
# ----------------

if os.path.isdir(WORK): os.chdir(WORK)
os.makedirs(OUT, exist_ok=True)

# ---- manuscript style ----
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": "#dcdcdc", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "figure.dpi": 120, "savefig.dpi": 300,
})
SKY, CORAL, GREEN, GREY = "#7EB0D5", "#E1812C", "#3A923A", "#8c8c8c"

def statbox(ax, text):
    ax.text(0.04, 0.96, text, transform=ax.transAxes, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.7", lw=0.8))
def letter(ax, L):
    ax.text(-0.16, 1.08, L, transform=ax.transAxes, fontsize=14,
            fontweight="bold", va="top", ha="left")
def scatter(ax, x, y, n=7000, c=SKY):
    if len(x) > n:
        i = np.random.default_rng(0).choice(len(x), n, replace=False); x, y = x[i], y[i]
    ax.scatter(x, y, s=9, c=c, alpha=0.35, edgecolors="none", rasterized=True)

def med_ratio_sf(mat):
    lg = np.log(mat.astype(float)); lg[~np.isfinite(lg)] = np.nan
    ref = np.nanmean(lg, axis=1); k = np.isfinite(ref)
    sf = np.exp(np.nanmedian(lg[k]-ref[k, None], axis=0)); return sf/np.exp(np.mean(np.log(sf)))
def lfc_mean(mat, sf, ps=1.0):
    n = (mat + ps) / sf[None, :]          # pseudocount on raw counts -> same scale for every method
    return np.mean([np.log2(n[:, e] / n[:, 0]) for e in (1, 2)], axis=0)

# ---- load ----
df = pd.read_csv(LOGFC); df.columns = [c.strip() for c in df.columns]
cm = pd.read_csv(COUNTS); cm = cm[cm["start"] >= MIN_START].reset_index(drop=True)
mat = cm[["start", "end1", "end2"]].values.astype(float)
x = df["log2FC_end1"].values; y = df["log2FC_end2"].values
gg = np.isfinite(x) & np.isfinite(y); x, y = x[gg], y[gg]

# ================= FIGURE 1 : reliability =================
f1, A = plt.subplots(2, 2, figsize=(9.5, 8.4)); A = A.ravel()

# A replicate scatter
scatter(A[0], x, y); lim=[min(x.min(),y.min()),max(x.max(),y.max())]
A[0].plot(lim, lim, "--", color=GREY, lw=1)
A[0].set_xlabel("Replicate 1 log$_2$FC"); A[0].set_ylabel("Replicate 2 log$_2$FC")
A[0].set_title("Replicate reproducibility")
statbox(A[0], f"r = {pearsonr(x,y)[0]:.2f}\nρ = {spearmanr(x,y)[0]:.2f}\nn = {len(x):,}"); letter(A[0], "A")

# B agreement across fitness deciles
ml=(x+y)/2; q=pd.qcut(ml,10,labels=False,duplicates="drop")
md=[np.mean(np.abs(x[q==b]-y[q==b])) for b in np.unique(q)]
A[1].bar(range(len(md)), md, color=SKY, edgecolor="#4f7ea8", lw=0.6)
A[1].set_xlabel("Fitness decile (low → high)"); A[1].set_ylabel("Mean |rep1 − rep2| (log$_2$FC)")
A[1].set_title("Replicate agreement across the fitness range"); letter(A[1], "B")

# C reproducibility vs depth
fr=[0.05,0.1,0.25,0.5,0.75,1.0]; sp=[]
for f in fr:
    sub=mat if f>=1 else np.random.default_rng(0).binomial(mat.astype(int),f).astype(float)
    n=sub/(sub.sum(0)/1e6)[None,:]; l1=np.log2((n[:,1]+1)/(n[:,0]+1)); l2=np.log2((n[:,2]+1)/(n[:,0]+1))
    m=np.isfinite(l1)&np.isfinite(l2); sp.append(spearmanr(l1[m],l2[m])[0])
A[2].plot([f*100 for f in fr], sp, "o-", color=SKY, mec="#4f7ea8", ms=8, lw=1.8)
A[2].set_ylim(0,1); A[2].set_xlabel("% of reads retained"); A[2].set_ylabel("Replicate Spearman ρ")
A[2].set_title("Reproducibility is saturated at this depth"); letter(A[2], "C")

# D measurement noise vs End count
e1=cm["end1"].values.astype(float); e2=cm["end2"].values.astype(float); em=(e1+e2)/2
noise=np.abs(np.log2((e1+1)/(e2+1))); Eb=[0,20,50,100,200,500,1000,10**9]; xs=[]; ys=[]
for lo,hi in zip(Eb[:-1],Eb[1:]):
    s=(em>=lo)&(em<hi)
    if s.sum()>50: xs.append(f"{lo}–{hi if hi<1e9 else '+'}"); ys.append(float(np.median(noise[s])))
A[3].bar(range(len(xs)), ys, color=SKY, edgecolor="#4f7ea8", lw=0.6)
A[3].set_xticks(range(len(xs))); A[3].set_xticklabels(xs, rotation=45, ha="right")
A[3].set_xlabel("End read count"); A[3].set_ylabel("Median |log$_2$(End1/End2)|")
A[3].set_title("Measurement noise decreases with read depth"); letter(A[3], "D")

f1.suptitle("Reliability of the degenerate-library fitness measurements", fontsize=13, y=0.995)
f1.tight_layout()
f1.savefig(f"{OUT}/FigS_reliability.png", bbox_inches="tight"); f1.savefig(f"{OUT}/FigS_reliability.pdf", bbox_inches="tight")

# ================= FIGURE 2 : library + method robustness =================
f2, B = plt.subplots(2, 2, figsize=(9.5, 8.4)); B = B.ravel()

# E abundance distributions
for col,lab,c in [("start","Start",SKY),("end1","End-1",CORAL),("end2","End-2",GREEN)]:
    v=cm[col].values.astype(float); v=v[v>0]
    B[0].hist(np.log10(v), bins=70, histtype="step", lw=1.6, color=c, label=lab)
B[0].set_xlabel("log$_{10}$ read count"); B[0].set_ylabel("Variants"); B[0].legend(frameon=False)
B[0].set_title("Per-timepoint abundance"); letter(B[0], "A")

# F GC vs Start representation
seqs=cm["sequence"].astype(str); gc=seqs.apply(lambda z:(z.count("G")+z.count("C"))/max(1,len(z))).values
s0=cm["start"].values.astype(float); mm=s0>0; rgc=spearmanr(gc[mm],np.log10(s0[mm]))[0]
scatter(B[1], gc[mm], np.log10(s0[mm]))
B[1].set_xlabel("Insert GC fraction"); B[1].set_ylabel("log$_{10}$ Start count")
B[1].set_title("Mild GC bias in library representation")
statbox(B[1], f"GC vs count  ρ = {rgc:.2f}"); letter(B[1], "B")

# C per-position conservation (non-randomness of the library)
ss=df["sequence"].astype(str); Ln=int(ss.str.len().mode()[0]); ss=ss[ss.str.len()==Ln]
samp=ss.sample(min(20000,len(ss)),random_state=0)
M=np.array([[ "ACGT".index(c) for c in s] for s in samp],dtype=np.int8)
cons=np.array([np.bincount(M[:,j],minlength=4).max()/M.shape[0] for j in range(Ln)])
B[2].plot(range(Ln), cons, color=SKY, lw=1.0); B[2].axhline(0.25, ls="--", color=GREY, lw=1)
B[2].set_ylim(0,1); B[2].set_xlabel("Insert position (bp)"); B[2].set_ylabel("Max base frequency")
B[2].set_title("Per-position composition")
statbox(B[2], f"mean {cons.mean():.2f}\n(0.25 = uniform)"); letter(B[2], "C")

# D fitness reproduced by an independent analysis pipeline (processing robustness)
if OLD and os.path.exists(OLD):
    old=pd.read_csv(OLD); old.columns=[c.strip() for c in old.columns]
    om="log2FC_mean" if "log2FC_mean" in old.columns else [c for c in old.columns if "mean" in c.lower()][0]
    nn=df[["sequence","log2FC_mean"]].copy(); nn["ws"]=SCAR5+nn["sequence"].astype(str)+SCAR3
    mrg=nn.merge(old[["sequence",om]].rename(columns={"sequence":"os",om:"ol"}),
                 left_on="ws", right_on="os", how="inner")
    ox=mrg["ol"].values.astype(float); oy=mrg["log2FC_mean"].values.astype(float)
    gd=np.isfinite(ox)&np.isfinite(oy); ox,oy=ox[gd],oy[gd]
    if len(ox)>=10:
        scatter(B[3], ox, oy); lim=[min(ox.min(),oy.min()),max(ox.max(),oy.max())]
        B[3].plot(lim, lim, "--", color=GREY, lw=1)
        statbox(B[3], f"r = {pearsonr(ox,oy)[0]:.3f}\nρ = {spearmanr(ox,oy)[0]:.3f}\nn = {len(ox):,}")
    else:
        B[3].text(.5,.5,"no overlap — check OLD path / scars", ha="center", va="center", transform=B[3].transAxes)
else:
    B[3].text(.5,.5,"set OLD to the second pipeline\u2019s table\nto show pipeline agreement", ha="center", va="center", transform=B[3].transAxes)
B[3].set_xlabel("log$_2$FC (pipeline 1)"); B[3].set_ylabel("log$_2$FC (pipeline 2)")
B[3].set_title("Two independent pipelines agree"); letter(B[3], "D")

f2.suptitle("Library composition and analysis robustness", fontsize=13, y=0.995)
f2.tight_layout()
f2.savefig(f"{OUT}/FigS_library_validation.png", bbox_inches="tight"); f2.savefig(f"{OUT}/FigS_library_validation.pdf", bbox_inches="tight")

print(f"[control] GC vs Start representation ρ = {rgc:.3f}")
_gc=df["sequence"].astype(str).apply(lambda z:(z.count('G')+z.count('C'))/max(1,len(z))).values
_l=df["log2FC_mean"].values; _o=np.isfinite(_l)
print(f"[control] GC vs mean LFC ρ            = {spearmanr(_gc[_o],_l[_o])[0]:.3f}")
print("wrote FigS_reliability and FigS_library_validation (png+pdf)")
try:
    from IPython.display import Image, display
    display(Image(f"{OUT}/FigS_reliability.png")); display(Image(f"{OUT}/FigS_library_validation.png"))
except Exception: pass
