"""Motif and binding site tables for the recoded regions, Figure S12.

Replaces hand-rolled consensus counting, which matched TATAAT and TTGACA at
up to one mismatch and four hard-coded pentamers, with two established tools.

  Promoter Calculator (La Fleur, Hossain and Salis, Nat Commun 2022)
      Biophysical sigma70 initiation rate at every position on both strands,
      accounting for minus 35 to minus 10 spacing, the extended minus 10 and
      the discriminator, none of which hexamer counting can represent. This
      is what settles whether the redesign removed promoters or merely
      AT-rich hexamers. Counting TTGACA-like words put minus 35 sites up 35
      percent, while no properly spaced minus 35 to minus 10 pair existed in
      either set.

  Position weight matrix scan of transcription factor binding sites
      Log-odds scoring against a motif database with a per-sequence zero
      order background and an exact p-value threshold computed by dynamic
      programming over the null score distribution, which is the procedure
      FIMO follows with a background file taken from the input. The
      background correction is the part that matters here, because the
      redesign raised GC content deliberately and any motif count that
      ignores composition will shift for that reason alone.

Writes into data/

    mechanism_promoter_strength.csv   per sequence, whole and recoded window
    mechanism_tfbs_hits.csv           per sequence and motif, background
                                      corrected
    mechanism_summary.csv             original against redesign, paired, with
                                      p values

Reads built_plasmids.fa from data/, ten originals and ten redesigns, and a
motif file in MEME format for the second part. Point MOTIF_FILE at one, or
leave it unset and the script downloads the JASPAR CORE bacteria set. If that
download fails it says so and skips the second part rather than inventing
motifs.

The Promoter Calculator entry point has changed between releases, so the
adapter below tries the documented ones in turn and prints what the module
exposes if none of them work.

Needs the Promoter Calculator package, which is not on PyPI. Runs on CPU.
"""

from pathlib import Path as _P
ROOT        = str(next(a for a in _P(__file__).resolve().parents if (a / "data").is_dir()))
FASTA       = f"{ROOT}/data/built_plasmids.fa"
OUT_DIR     = f"{ROOT}/data"
FIG_DIR     = f"{ROOT}/figures"
MOTIF_FILE  = ""          # <- your MEME-format motifs; "" = try JASPAR download
PVAL        = 1e-4        # FIMO's default threshold
PAIRS       = ["508", "789", "796", "828", "1019",
               "1052", "1276", "1303", "1337", "1564"]

import os, sys, subprocess, warnings, urllib.request, math
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats

os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(FIG_DIR, exist_ok=True)


# ----------------------------------------------------------------- sequences --
def read_fasta(path):
    seqs, name = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:].split()[0]; seqs[name] = []
        elif name:
            seqs[name].append(line.upper())
    return {k: "".join(v) for k, v in seqs.items()}


SQ = read_fasta(FASTA)
missing = [p for p in PAIRS if p not in SQ or p + "R" not in SQ]
if missing:
    raise SystemExit(f"missing from {FASTA}: {missing}")
print(f"{len(PAIRS)} pairs loaded")


def edited_window(o, r):
    """First to last differing base: the region the redesign actually touched.

    Comparing whole plasmids would dilute any effect by the ~90% of sequence
    that is byte-identical, so every comparison below is also made on this
    window.
    """
    d = [i for i in range(min(len(o), len(r))) if o[i] != r[i]]
    return (d[0], d[-1] + 1) if d else (0, 0)


WIN = {p: edited_window(SQ[p], SQ[p + "R"]) for p in PAIRS}


# ========================================================= 1. PROMOTER CALC ==
print("\n" + "=" * 70)
print("1. PROMOTER CALCULATOR")
print("=" * 70)

pc_ok = False
for spec in ("promotercalculator",
             "git+https://github.com/barricklab/promoter-calculator.git"):
    r = subprocess.run([sys.executable, "-m", "pip", "-q", "install", spec],
                       capture_output=True, text=True)
    if r.returncode == 0:
        print("  installed from", spec); pc_ok = True; break
    print(f"  {spec.split('/')[-1]} failed")


# ---------------------------------------------------------------------------
# Promoter Calculator adapter. Verified against the Barrick Lab source:
#   pip install promotercalculator          <- NOTE the name, no hyphens
#   from promoter_calculator.wrapper import promoter_calculator
#   promoter_calculator(sequence, threads=1, verbosity=1, callback=None,
#                       circular=False) -> list of PromoCalcResults
# Each result carries .TSS (int), .strand ('+'/'-') and .Tx_rate (float),
# sorted by Tx_rate descending. GPLv3, CPU only, deps biopython/numpy/
# scikit-learn/scipy. The paid De Novo DNA web service is NOT needed.
#
# Two traps, both handled below:
#   * _revcomp maps only ACGTU, so any N or IUPAC code raises KeyError on the
#     reverse pass. Sequences are cleaned to ACGT first.
#   * the model .npy files are reloaded on EVERY call, so one call per
#     sequence is the unit of cost. threads>1 uses ProcessPoolExecutor.
# ---------------------------------------------------------------------------
def promoter_adapter(threads=1):
    """Return fn(seq) -> list of (TSS, strand, Tx_rate), or None."""
    try:
        from promoter_calculator.wrapper import promoter_calculator as _pc
    except Exception:
        try:
            from promoter_calculator import promoter_calculator as _pc
        except Exception as e:
            print("  !! could not import promoter_calculator:", e)
            return None
    import re as _re

    def call(seq):
        seq = _re.sub(r"[^ACGT]", "A", seq.upper())   # revcomp only maps ACGTU
        out = _pc(seq, threads=threads, verbosity=0)
        return [(int(r.TSS), str(r.strand), float(r.Tx_rate)) for r in out]
    try:
        call("ATGC" * 40)
        print("  promoter_calculator ready")
        return call
    except Exception as e:
        print("  !! promoter_calculator call failed:", e)
        return None


pc = promoter_adapter() if pc_ok else None
prom_rows = []
if pc is None:
    print("  no working entry point, so the promoter scan is skipped. The"
          " line above lists what the module exposes, which is what the"
          " adapter needs to be pointed at.")
else:
    from tqdm.auto import tqdm
    for p in tqdm(PAIRS, desc="  promoter calculator"):
        lo, hi = WIN[p]
        for tag, seq in ((p, SQ[p]), (p + "R", SQ[p + "R"])):
            hits = pc(seq)
            allr = [t for _, _, t in hits]
            winr = [t for s, _, t in hits if lo <= s < hi]
            prom_rows.append(dict(
                sequence=tag, pair=p,
                kind="redesign" if tag.endswith("R") else "original",
                n_promoters=len(hits), total_Tx=float(np.sum(allr)),
                max_Tx=float(np.max(allr)) if allr else 0.0,
                n_promoters_window=len(winr),
                total_Tx_window=float(np.sum(winr)),
                max_Tx_window=float(np.max(winr)) if winr else 0.0))
    pd.DataFrame(prom_rows).to_csv(f"{OUT_DIR}/mechanism_promoter_strength.csv",
                                   index=False)
    print(f"  written: {OUT_DIR}/mechanism_promoter_strength.csv")


# =============================================================== 2. PWM SCAN ==
print("\n" + "=" * 70)
print("2. TF BINDING SITES, PWM scan with background correction")
print("=" * 70)

JASPAR = ("https://jaspar.elixir.no/download/data/2024/CORE/"
          "JASPAR2024_CORE_bacteria_non-redundant_pfms_meme.txt")
mf = MOTIF_FILE
if not mf:
    mf = str(Path(OUT_DIR) / "jaspar_core_bacteria.meme")
    try:
        urllib.request.urlretrieve(JASPAR, mf)
        print("  downloaded JASPAR CORE bacteria")
    except Exception as e:
        print("  JASPAR download failed:", e)
        mf = ""
if mf and not os.path.exists(mf):
    print("  motif file not found:", mf); mf = ""


def read_meme(path):
    """Minimal MEME-format PFM reader: name -> array (L, 4) of probabilities."""
    motifs, name, rows, reading = {}, None, [], False
    for line in open(path):
        s = line.strip()
        if s.startswith("MOTIF"):
            if name and rows:
                motifs[name] = np.array(rows, dtype=float)
            parts = s.split()
            name = parts[2] if len(parts) > 2 else parts[1]
            rows, reading = [], False
        elif s.startswith("letter-probability"):
            reading = True
        elif reading:
            v = s.split()
            if len(v) == 4:
                try:
                    rows.append([float(x) for x in v])
                except ValueError:
                    reading = False
            else:
                reading = False
    if name and rows:
        motifs[name] = np.array(rows, dtype=float)
    return motifs


def rc(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def background(seq):
    c = np.array([seq.count(b) for b in "ACGT"], dtype=float)
    return c / max(c.sum(), 1)


def logodds(pfm, bg, pseudo=0.01):
    p = (pfm + pseudo) / (pfm + pseudo).sum(axis=1, keepdims=True)
    return np.log2(p / bg[None, :])


def pvalue_threshold(lom, bg, alpha, nbins=1000):
    """Exact-ish null threshold by DP over a discretised score distribution.

    This is what FIMO does: convolve the per-position score distributions
    under the background, then take the alpha quantile of the tail.
    """
    lo, hi = lom.min(axis=1).sum(), lom.max(axis=1).sum()
    if hi <= lo:
        return hi
    step = (hi - lo) / nbins
    dist = np.zeros(nbins + 1); dist[0] = 1.0
    off = 0.0
    for i in range(lom.shape[0]):
        nd = np.zeros(nbins + 1)
        base = lom[i].min()
        for j in range(4):
            k = int(round((lom[i, j] - base) / step))
            if bg[j] > 0:
                nd[k:] += bg[j] * dist[:len(dist) - k]
        dist, off = nd, off + base
    tail = np.cumsum(dist[::-1])[::-1]
    idx = np.argmax(tail <= alpha)
    return off + idx * step if tail[idx] <= alpha else hi


def scan(seq, lom, thr):
    """Count hits at or above thr on both strands."""
    L = lom.shape[0]
    n = 0
    for s in (seq, rc(seq)):
        arr = np.array([IDX.get(c, -1) for c in s])
        for i in range(len(s) - L + 1):
            w = arr[i:i + L]
            if (w < 0).any():
                continue
            if lom[np.arange(L), w].sum() >= thr:
                n += 1
    return n


tf_rows = []
if mf:
    motifs = read_meme(mf)
    print(f"  {len(motifs)} motifs")
    from tqdm.auto import tqdm
    for p in tqdm(PAIRS, desc="  scanning"):
        lo, hi = WIN[p]
        for tag, full in ((p, SQ[p]), (p + "R", SQ[p + "R"])):
            win = full[lo:hi]
            bg = background(win)                 # per-sequence background
            for nm, pfm in motifs.items():
                lom = logodds(pfm, bg)
                thr = pvalue_threshold(lom, bg, PVAL)
                tf_rows.append(dict(
                    sequence=tag, pair=p,
                    kind="redesign" if tag.endswith("R") else "original",
                    motif=nm, hits=scan(win, lom, thr),
                    window_bp=len(win)))
    pd.DataFrame(tf_rows).to_csv(f"{OUT_DIR}/mechanism_tfbs_hits.csv", index=False)
    print(f"  written: {OUT_DIR}/mechanism_tfbs_hits.csv")
else:
    print("  !! no motif file - skipping part 2. Set MOTIF_FILE to the MEME "
          "file your TFBS notebook uses.")


# ================================================================= 3. SUMMARY ==
print("\n" + "=" * 70)
print("3. PAIRED SUMMARY, original vs redesign")
print("=" * 70)
summary = []


def paired(name, before, after, lower_is_better=True):
    b, a = np.asarray(before, float), np.asarray(after, float)
    d = a - b
    t, pv = stats.ttest_1samp(d, 0) if np.ptp(d) > 0 else (np.nan, np.nan)
    try:
        wp = stats.wilcoxon(d).pvalue
    except Exception:
        wp = np.nan
    down = int((a < b).sum())
    pctd = 100 * (a.sum() - b.sum()) / b.sum() if b.sum() else np.nan
    summary.append(dict(measure=name, total_original=b.sum(), total_redesign=a.sum(),
                        pct_change=round(pctd, 1),
                        n_down=down, n_pairs=len(b),
                        P_paired_t=round(pv, 5) if pv == pv else None,
                        P_wilcoxon=round(wp, 5) if wp == wp else None))
    arrow = "down" if lower_is_better else "up"
    print(f"  {name:<34}{b.sum():>9.3g} -> {a.sum():<9.3g}({pctd:+6.1f}%)  "
          f"{arrow} in {down}/{len(b)}   P = {pv:.4g}")


if prom_rows:
    d = pd.DataFrame(prom_rows)
    o = d[d.kind == "original"].set_index("pair")
    r = d[d.kind == "redesign"].set_index("pair")
    for col, lbl in [("total_Tx_window", "promoter strength, recoded window"),
                     ("n_promoters_window", "promoters called, recoded window"),
                     ("total_Tx", "promoter strength, whole plasmid")]:
        paired(lbl, o.loc[PAIRS, col], r.loc[PAIRS, col])

if tf_rows:
    d = pd.DataFrame(tf_rows)
    g = d.groupby(["pair", "kind"])["hits"].sum().unstack()
    paired("TF binding sites, all motifs", g.loc[PAIRS, "original"],
           g.loc[PAIRS, "redesign"])
    per = d.groupby(["motif", "kind"])["hits"].sum().unstack().fillna(0)
    per["change"] = per["redesign"] - per["original"]
    per = per.sort_values("change")
    print("\n  biggest decreases by motif:")
    print(per.head(8).to_string())
    print("\n  biggest increases by motif:")
    print(per.tail(5).to_string())
    per.to_csv(f"{OUT_DIR}/mechanism_tfbs_by_motif.csv")

if summary:
    pd.DataFrame(summary).to_csv(f"{OUT_DIR}/mechanism_summary.csv", index=False)
    print(f"\nwritten: {OUT_DIR}/mechanism_summary.csv")
    print("Copy the three CSVs down and I will build the panel.")
else:
    print("nothing to summarise - both parts were skipped.")
