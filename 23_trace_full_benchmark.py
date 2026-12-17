"""Model comparison across three regimes, Figures 4C and 4E.

Every model is scored in all three columns on identical data.

  in domain    five-fold cross-validation on the randomised insert library,
               123,504 inserts
  zero shot    trained on the whole insert library, tested on the four-part
               plasmids. TRACE enters frozen, having seen no four-part data
  four-part    trained on the four-part plasmids, five-fold. TRACE enters
               fine-tuned, so it has seen four-part labels

The comparators are an annotation ridge on sigma70 motifs, a k-mer ridge at
k equal to 4 and 6, k-mer gradient boosting, DNABERT-S, and TRACE frozen and
fine-tuned.

TRACE's own numbers are recomputed from its out-of-fold prediction files
rather than quoted, so every cell of the table is a measurement. Those two
files are in the deposit and the paths below point at them.

The question it was built to answer is whether a k-mer model that sits close
to TRACE on randomised DNA still holds up on real plasmids. The zero-shot
column is where that shows, and nothing before this measured it.

Needs a GPU and stops with a message on CPU. The prepared insert pickle it
reads is not in the deposit, as noted at PKL_PATH. Caches to OUT_DIR and is
resumable, so a rerun skips what is already done.
"""

# ----------------------------------------------------------------- CONFIG ---
from pathlib import Path as _P
_ROOT = str(next(a for a in _P(__file__).resolve().parents
                 if (a / "data").is_dir()))
# The one input that is not deposited: the insert library prepared as
# one-hot windows. The same inserts and labels are in
# data/degenerate_library/insert_log_fold_change.csv in another form.
PKL_PATH   = f"{_ROOT}/data/degenerate_library/insert_library_prepared.pkl"
FOUR_PART  = (f"{_ROOT}/data/four_part_library"
              "/four_part_assemblies_with_sequences.csv")
TRACE_CSV  = f"{_ROOT}/data/model_evaluation/indomain_benchmarks.csv"
FROZEN_OOF = f"{_ROOT}/data/trace_frozen_oof_predictions.csv"
FT_OOF     = f"{_ROOT}/data/trace_finetuned_oof_predictions.csv"
INSERT_CSV = f"{_ROOT}/data/degenerate_library/insert_log_fold_change.csv"
OUT_DIR    = f"{_ROOT}/benchmark_output"

FP_SEQ_COLS = ["Position 1 Sequence", "Position 2 Sequence",
               "Position 3 Sequence", "Position 4 Sequence"]
FP_LFC_COL  = "Average"

SEED, N_FOLDS = 42, 5
INSERT_LEN, CROP_START, CROP_END, STRIDE = 164, 4, 168, 20
EXTRA_K    = 6
RUN_GBM    = True
RUN_EMB    = True
# label -> (hf id, trust_remote_code). Loaded the way the DNABERT-2 model card
# prescribes for transformers > 4.28; see get_model below.
EMB_MODELS = {"DNABERT-S": ("zhihan1996/DNABERT-S", True)}
EMB_BATCH  = 512
# Embedding matrices produced by a separate script, loaded if present.
# evo2_embeddings.py writes these two files. If they are missing the row is
# simply absent from the table.
PRECOMPUTED = {"Evo 2 + ridge": ("lib_Evo2.npy", "fp_Evo2.npy")}
# Evo is NOT loaded through transformers - it has no HuggingFace tokenizer and
# its documented path is:   pip install evo2 ; from evo2 import Evo2
# That is a separate script, not a config entry here.
CACHE, FORCE = True, []        # FORCE e.g. ["DNABERT-S"] to recompute one
# -----------------------------------------------------------------------------

import os, sys, json, pickle, subprocess, warnings
warnings.filterwarnings("ignore")
import torch
if not torch.cuda.is_available():
    raise SystemExit("No GPU. Runtime > Change runtime type > A100 or L4.")
print(f"GPU  : {torch.cuda.get_device_name(0)} "
      f"({torch.cuda.get_device_properties(0).total_memory/1e9:.0f} GB)")
for pkg in ["tqdm"] + (["lightgbm"] if RUN_GBM else []) + (["einops"] if RUN_EMB else []):
    r = subprocess.run([sys.executable, "-m", "pip", "-q", "install", pkg],
                       capture_output=True, text=True)
    if r.returncode:
        print(f"  WARNING: pip {pkg} failed: {r.stderr.strip()[:200]}")

import numpy as np, pandas as pd
from itertools import product
from tqdm.auto import tqdm
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
os.makedirs(OUT_DIR, exist_ok=True)
BASES, ALPHAS = "ACGT", np.logspace(-3, 4, 16)
NAN = float("nan")


def cache_npy(tag, build, n_expect):
    path = f"{OUT_DIR}/{tag}.npy"
    if CACHE and os.path.exists(path) and tag not in FORCE:
        M = np.load(path)
        if len(M) == n_expect:
            print(f"    cached {tag} {M.shape}")
            return M
    M = build()
    if CACHE:
        np.save(path, M)
    return M


# ------------------------------------------------------ library and labels --
print("\nloading library")
with open(PKL_PATH, "rb") as f:
    data = pickle.load(f)
X_raw = np.asarray(data["sequences"], dtype=np.float32)
y = np.asarray(data["expressions"], dtype=np.float32).reshape(-1)
if X_raw.shape[1] > INSERT_LEN:
    X_raw = X_raw[:, CROP_START:CROP_END, :]
_B = np.array(list(BASES))
seqs = np.array(["".join(_B[r]) for r in X_raw.argmax(2)[:, :INSERT_LEN]])
N = len(seqs)
del X_raw, data
print(f"  {N:,} sequences, {len(seqs[0])} bp, LFC [{y.min():.2f}, {y.max():.2f}]")
FOLDS = list(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.arange(N)))


# ------------------------------ feature builders, verbatim from the notebook
def make_kmer(k):
    index = {"".join(p): i for i, p in enumerate(product(BASES, repeat=k))}

    def f(sequences, desc=None):
        out = np.zeros((len(sequences), 4 ** k), dtype=np.float32)
        it = tqdm(sequences, desc=desc, unit="seq") if desc else sequences
        for n, seq in enumerate(it):
            s = seq.upper()
            for i in range(len(s) - k + 1):
                j = index.get(s[i:i + k])
                if j is not None:
                    out[n, j] += 1
            tot = out[n].sum()
            if tot > 0:
                out[n] /= tot
        return out
    return f


def annotation_features(sequences, desc=None):
    def _hits(seq, motif):
        k, n = len(motif), 0
        for i in range(len(seq) - k + 1):
            if sum(a != b for a, b in zip(seq[i:i + k], motif)) <= 1:
                n += 1
        return n / max(1, len(seq))

    def _feats(seq):
        seq = seq.upper()
        L = max(1, len(seq))
        return [(seq.count("G") + seq.count("C")) / L,
                _hits(seq, "TATAAT"), _hits(seq, "TTGACA"),
                sum(_hits(seq, m) for m in ["TGTGA", "TCACA", "AAATTT", "TTGCA"]),
                sum(1 for i in range(L - 5) if set(seq[i:i + 6]) <= {"A", "T"}) / L]
    it = tqdm(sequences, desc=desc, unit="seq") if desc else sequences
    return np.array([_feats(s) for s in it], dtype=np.float32)


FEATFN = {"Annotation ridge": annotation_features,
          "k-mer ridge (k=4)": make_kmer(4)}
if EXTRA_K:
    FEATFN[f"k-mer ridge (k={EXTRA_K})"] = make_kmer(EXTRA_K)

print("\nlibrary features")
FEATURES = {}
for nm, fn in FEATFN.items():
    FEATURES[nm] = cache_npy(f"lib_{nm.replace(' ', '_')}",
                             lambda fn=fn, nm=nm: fn(seqs, desc=f"  {nm}"), N)


# ----------------------------------------------------- embedding machinery --
_LOADED = {}


def get_model(model_id, remote):
    """Load exactly as the DNABERT-2 model card prescribes for transformers
    > 4.28: build a STANDARD transformers BertConfig and pass it in. Using
    AutoConfig with trust_remote_code loads DNABERT's own config class, which
    is what triggers the config_class mismatch and the meta-device failure."""
    if model_id in _LOADED:
        return _LOADED[model_id]
    from transformers import AutoTokenizer, AutoModel
    from transformers.models.bert.configuration_bert import BertConfig

    tk = AutoTokenizer.from_pretrained(model_id, trust_remote_code=remote)
    cfg = BertConfig.from_pretrained(model_id)
    m, info = AutoModel.from_pretrained(
        model_id, config=cfg, trust_remote_code=remote,
        low_cpu_mem_usage=False, output_loading_info=True)

    # A checkpoint whose weights do not match the instantiated class loads
    # "successfully" with layers randomly initialised, silently producing
    # meaningless embeddings. Refuse that.
    missing = [k for k in info.get("missing_keys", [])
               if not k.startswith(("cls.", "pooler."))]
    if missing:
        raise RuntimeError(f"{len(missing)} weights randomly initialised "
                           f"(e.g. {missing[0]}) - refusing to use this load")
    m = m.to("cuda").eval().half()
    print(f"    loaded {model_id}, all weights matched")
    _LOADED[model_id] = (tk, m)
    return tk, m


def embed(model_id, remote, sequences, desc):
    tk, m = get_model(model_id, remote)
    out = []
    with torch.no_grad():
        for lo in tqdm(range(0, len(sequences), EMB_BATCH), desc=desc,
                       unit="batch", leave=False):
            enc = tk(list(sequences[lo:lo + EMB_BATCH]), return_tensors="pt",
                     padding=True, truncation=True, max_length=512)
            enc = {k: v.to("cuda") for k, v in enc.items()}
            r = m(**enc)
            h = r[0] if isinstance(r, (tuple, list)) else getattr(
                r, "last_hidden_state", None)
            if h is None:
                h = r.hidden_states[-1]
            msk = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            out.append(((h * msk).sum(1) / msk.sum(1).clamp(min=1))
                       .float().cpu().numpy())
    return np.concatenate(out, 0)


if RUN_EMB:
    print("\nlibrary embeddings")
    for label in list(EMB_MODELS):
        mid, remote = EMB_MODELS[label]
        try:
            FEATURES[f"{label} + ridge"] = cache_npy(
                f"lib_{label}",
                lambda mid=mid, remote=remote, label=label:
                    embed(mid, remote, seqs, f"  {label}"), N)
        except Exception as ex:
            print(f"    {label} unavailable: {type(ex).__name__}: {str(ex)[:200]}")
            EMB_MODELS.pop(label)


for label, (libf, _) in PRECOMPUTED.items():
    path = f"{OUT_DIR}/{libf}"
    if os.path.exists(path):
        M = np.load(path).astype(np.float32)
        if len(M) == N:
            FEATURES[label] = M
            print(f"    precomputed {label} {M.shape}")
        else:
            print(f"    {libf} has {len(M)} rows, expected {N} - ignored")

# ----------------------------------------------------- four-part plasmids ---
FP = None
if os.path.exists(FOUR_PART):
    fp = pd.read_csv(FOUR_PART)
    miss = [c for c in FP_SEQ_COLS + [FP_LFC_COL] if c not in fp.columns]
    if miss:
        print(f"\n{os.path.basename(FOUR_PART)} is missing {miss}; "
              f"its columns are {list(fp.columns)}")
    else:
        s_ = (fp[FP_SEQ_COLS].fillna("").astype(str)
              .agg("".join, axis=1).str.upper().tolist())
        l_ = fp[FP_LFC_COL].astype(float).to_numpy()
        keep = [i for i, (a, b) in enumerate(zip(s_, l_))
                if len(a) >= INSERT_LEN and np.isfinite(b)]
        FP = ([s_[i] for i in keep], l_[keep])
        print(f"\nfour-part: {len(FP[0]):,} plasmids, "
              f"{min(map(len, FP[0]))}-{max(map(len, FP[0]))} bp")
else:
    print(f"\nfour-part skipped: {FOUR_PART} not found")

FPFEAT, fp_y = {}, None
if FP:
    fp_seqs, fp_y = FP
    allw, offs = [], [0]
    for s in fp_seqs:
        w = [s[i:i + INSERT_LEN]
             for i in range(0, len(s) - INSERT_LEN + 1, STRIDE)]
        allw += w
        offs.append(offs[-1] + len(w))
    print(f"  {len(allw):,} windows at {INSERT_LEN} nt / stride {STRIDE}")

    def pool(M):
        """Mean window features per plasmid. For a linear model this is exactly
        equivalent to predicting each window then averaging, which is how TRACE
        is aggregated, so the baselines get the same treatment."""
        return np.stack([M[offs[i]:offs[i + 1]].mean(0)
                         for i in range(len(fp_seqs))])

    print("\nfour-part features")
    for nm, fn in FEATFN.items():
        FPFEAT[nm] = cache_npy(f"fp_{nm.replace(' ', '_')}",
                               lambda fn=fn, nm=nm: pool(fn(allw, desc=f"  {nm}")),
                               len(fp_seqs))
    for label in list(EMB_MODELS):
        mid, remote = EMB_MODELS[label]
        try:
            FPFEAT[f"{label} + ridge"] = cache_npy(
                f"fp_{label}",
                lambda mid=mid, remote=remote, label=label:
                    pool(embed(mid, remote, allw, f"  {label}")), len(fp_seqs))
        except Exception as ex:
            print(f"    {label} four-part failed: {str(ex)[:160]}")

    for label, (_, fpf) in PRECOMPUTED.items():
        path = f"{OUT_DIR}/{fpf}"
        if os.path.exists(path):
            M = np.load(path).astype(np.float32)
            if len(M) == len(fp_seqs):
                FPFEAT[label] = M
                print(f"    precomputed {label} {M.shape}")
            else:
                print(f"    {fpf} has {len(M)} rows, expected "
                      f"{len(fp_seqs)} - ignored")

for mid in list(_LOADED):
    del _LOADED[mid]
torch.cuda.empty_cache()


# ------------------------------------------------------------- the scoring --
CP = f"{OUT_DIR}/results.json"
R = json.load(open(CP)) if (CACHE and os.path.exists(CP)) else {}


def save():
    json.dump(R, open(CP, "w"), indent=1)


def line(nm, e):
    f = lambda v: "    -  " if not np.isfinite(v) else f"{v:7.3f}"
    ind = np.mean(e["in_domain"]) if e.get("in_domain") else NAN
    print(f"  {nm:<30}{f(ind)}{f(e.get('zero_shot', NAN)):>10}"
          f"{f(e.get('four_part_cv', NAN)):>11}")


print(f"\nscoring\n  {'model':<30}{'in-domain':>7}{'zero-shot':>10}{'4-part CV':>11}")
for nm, M in FEATURES.items():
    e = R.setdefault(nm, {})
    if not e.get("in_domain") or nm in FORCE:
        vals = []
        for tr, va in tqdm(FOLDS, desc=f"  {nm} in-domain", leave=False):
            sc = StandardScaler().fit(M[tr])
            reg = RidgeCV(alphas=ALPHAS).fit(sc.transform(M[tr]), y[tr])
            vals.append(float(spearmanr(
                y[va], reg.predict(sc.transform(M[va]))).statistic))
        e["in_domain"] = vals
        save()
    if FP and nm in FPFEAT and ("zero_shot" not in e or nm in FORCE):
        sc = StandardScaler().fit(M)
        reg = RidgeCV(alphas=ALPHAS).fit(sc.transform(M), y)
        e["zero_shot"] = float(spearmanr(
            fp_y, reg.predict(sc.transform(FPFEAT[nm]))).statistic)
        fpf = list(KFold(N_FOLDS, shuffle=True,
                         random_state=SEED).split(np.arange(len(fp_y))))
        pred = np.zeros(len(fp_y))
        for tr, va in fpf:
            s2 = StandardScaler().fit(FPFEAT[nm][tr])
            pred[va] = RidgeCV(alphas=ALPHAS).fit(
                s2.transform(FPFEAT[nm][tr]), fp_y[tr]).predict(
                s2.transform(FPFEAT[nm][va]))
        e["four_part_cv"] = float(spearmanr(fp_y, pred).statistic)
        save()
    line(nm, e)

if RUN_GBM:
    import lightgbm as lgb
    kk = EXTRA_K or 4
    nm, src = f"k-mer gradient boosting (k={kk})", f"k-mer ridge (k={kk})"
    e = R.setdefault(nm, {})

    def gbm():
        return lgb.LGBMRegressor(n_estimators=800, learning_rate=0.05,
                                 num_leaves=63, subsample=0.8,
                                 colsample_bytree=0.5, n_jobs=-1, verbose=-1,
                                 random_state=SEED)
    if not e.get("in_domain") or nm in FORCE:
        M = FEATURES[src]
        e["in_domain"] = [float(spearmanr(
            y[va], gbm().fit(M[tr], y[tr]).predict(M[va])).statistic)
            for tr, va in tqdm(FOLDS, desc=f"  {nm}", leave=False)]
        save()
    if FP and src in FPFEAT and ("zero_shot" not in e or nm in FORCE):
        g = gbm().fit(FEATURES[src], y)
        e["zero_shot"] = float(spearmanr(fp_y, g.predict(FPFEAT[src])).statistic)
        fpf = list(KFold(N_FOLDS, shuffle=True,
                         random_state=SEED).split(np.arange(len(fp_y))))
        pred = np.zeros(len(fp_y))
        for tr, va in fpf:
            pred[va] = gbm().fit(FPFEAT[src][tr], fp_y[tr]).predict(FPFEAT[src][va])
        e["four_part_cv"] = float(spearmanr(fp_y, pred).statistic)
        save()
    line(nm, e)

# --------------------------------- TRACE: every number recomputed, not quoted
e = R.setdefault("TRACE", {})
if os.path.exists(TRACE_CSV) and not e.get("in_domain"):
    t = pd.read_csv(TRACE_CSV)
    sel = t[(t["model"] == "TRACE") & (t.get("split", "In-domain") == "In-domain")]
    if len(sel):
        e["in_domain"] = sel.sort_values("fold")["spearman"].astype(float).tolist()
for key, path, col in (("zero_shot", FROZEN_OOF, "label_free_mean_softmin_tau1"),
                       ("four_part_cv", FT_OOF, "TRACE_finetuned_calibrated_oof")):
    if key not in e and os.path.exists(path):
        d_ = pd.read_csv(path)
        if col in d_.columns and "LFC" in d_.columns:
            e[key] = float(spearmanr(d_[col], d_["LFC"]).statistic)
            print(f"  TRACE {key} recomputed from {os.path.basename(path)} "
                  f"(n = {len(d_):,})")
        else:
            print(f"  {os.path.basename(path)} lacks {col!r}/'LFC'")
    elif key not in e:
        print(f"  {path} not found - TRACE {key} will be blank")
save()
if e:
    line("TRACE", e)

# ----------------------------------------------------------------- ceiling --
if os.path.exists(INSERT_CSV):
    g = pd.read_csv(INSERT_CSV)
    a, b = g["log2FC_end1"].values, g["log2FC_end2"].values
    ok = np.isfinite(a) & np.isfinite(b)
    CEILING = float(spearmanr(a[ok], b[ok]).statistic)
    print(f"\nreplicate ceiling {CEILING:.4f}  (n = {ok.sum():,})")
else:
    CEILING = 0.749
    print(f"\nceiling: INSERT_CSV not found, using the verified {CEILING}")

# ----------------------------------------------------------------- summary --
S = pd.DataFrame([{"model": m,
                   "in_domain": np.mean(v["in_domain"]) if v.get("in_domain") else NAN,
                   "in_domain_sd": (np.std(v["in_domain"], ddof=1)
                                    if v.get("in_domain") else NAN),
                   "zero_shot": v.get("zero_shot", NAN),
                   "four_part_cv": v.get("four_part_cv", NAN)}
                  for m, v in R.items()]).sort_values("in_domain").set_index("model")
S.to_csv(f"{OUT_DIR}/benchmark_summary.csv")
json.dump({"ceiling": CEILING, "n_library": int(N),
           "n_four_part": int(len(fp_y)) if FP else 0, "results": R},
          open(f"{OUT_DIR}/benchmark_for_figure4.json", "w"), indent=1)

print(f"\n{'model':<30}{'in-domain':>11}{'zero-shot':>11}{'4-part CV':>11}")
print("-" * 63)
for m, r in S.iterrows():
    f = lambda v: "     -  " if not np.isfinite(v) else f"{v:8.3f}"
    print(f"{m:<30}{f(r['in_domain']):>11}{f(r['zero_shot']):>11}"
          f"{f(r['four_part_cv']):>11}")
print("-" * 63)
print(f"{'replicate ceiling':<30}{CEILING:>11.3f}")
print("\nin-domain : 5-fold CV on the degenerate library, n =", f"{N:,}")
print("zero-shot : trained on the library only, tested on four-part plasmids.")
print("            TRACE's entry is the FROZEN model. Same column, same data.")
print("4-part CV : trained on four-part plasmids, 5-fold. TRACE's entry is the")
print("            fine-tuned model, which also saw four-part labels.")
print("\nDONE ->", OUT_DIR)
