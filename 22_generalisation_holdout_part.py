#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Held-out part and part family evaluation, Figure 4F.

Splitting the four-part library by exact part combination lets a part appear
in both training and test, in different combinations, so a correlation
measured that way describes a novel arrangement of familiar parts. This
script splits so that a part is absent from training altogether.

Three splits, each by cassette position.

  L1  novel combination   grouped by the exact four-part combination. This is
                          the split the main text reports, kept here as the
                          reference the others are read against
  L2  novel part          leave one part out, so the part is never seen
  L3  novel part family   leave one cluster out, grouping near duplicates, so
                          a close relative is never seen either

On the same splits it also runs the frozen and the fine-tuned model, a
shuffled label control whose pooled correlation should sit at zero, an
annotation baseline of GC content with sigma70 motif and binding site load, a
k-mer ridge baseline, and a learning curve of correlation against the number
of training plasmids under both the strict and the lenient split, logging
part coverage so that an early plateau cannot be mistaken for one.

Everything else matches the published model so the numbers line up. The same
architecture, the same fold checkpoints, a 164 bp window padded to the 168 bp
the network was trained at, stride 20, softmin and mean pooling, and the same
calibration on an inner validation split.

Needs a GPU. Writes generalisation_results.json and its figures to OUTPUT_DIR.
Set the CONFIG block below, then run it.
"""

import os, csv, gc, json, random, itertools
from collections import Counter, defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import LinearRegression, RidgeCV

# =============================================================================
# CONFIG. These match the published run, so the numbers line up.
# =============================================================================
# Resolved against the deposited tree. The assembly table, the base
# checkpoints and the output folder all sit inside it.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = _HERE
for _ in range(6):
    if os.path.isdir(os.path.join(_ROOT, "data")):
        break
    _ROOT = os.path.dirname(_ROOT)
else:
    raise SystemExit("run this from inside the deposited tree")
DB_CSV        = os.path.join(_ROOT, "data", "four_part_library",
                             "four_part_assemblies_with_sequences.csv")
BASE_MODEL_DIR= os.path.join(_ROOT, "models")
OUTPUT_DIR    = os.path.join(_HERE, "generalisation_output")
BASE_MODEL_TEMPLATE = "unet_fold{f}.pt"
STABLE_FOLD_NUMBERS = [1, 4]          # base folds to ensemble (fold 2 had NaNs in your run)

PLASMID_ID_COL = "Plasmid"
LFC_COL        = "Average"
# part-NAME columns in this CSV are literally "Position 1".."Position 4" (e.g. MTK2_004),
# NOT "Position N Part Name". The sequence columns are "Position N Sequence".
PART_NAME_KEYS = ["Position 1", "Position 2", "Position 3", "Position 4"]
SEQ_KEYS       = ["Position 1 Sequence", "Position 2 Sequence",
                  "Position 3 Sequence", "Position 4 Sequence"]
POS_LABELS     = ["Promoter", "CDS", "Tag", "Terminator"]   # for reporting only

# sliding window / aggregation.  The reprocessed insert length is 164 bp.
# The U-Net downsamples x2 three times, so the fed length must be divisible by 8:
# 164 is not (164/8=20.5), so we keep all 164 bp and zero-pad each window to MODEL_LEN=168
# (next multiple of 8). A zero one-hot column == 'N', which the model already tolerates.
INSERT_LEN  = 164          # reprocessed insert length
WINDOW_SIZE = INSERT_LEN   # sliding-window length over the four-part plasmids
MODEL_LEN   = 168          # padded length actually fed to the U-Net (divisible by 8)
STRIDE      = 20
BATCH_SW    = 512
SOFTMIN_TAU_GRID = [0.5, 1.0, 2.0, 4.0, 8.0]
E1_WEIGHTS  = (0.5, 0.5)

# finetune hyperparameters (manuscript values)
FT_EPOCHS = 10
FT_BATCH  = 512
FT_LR     = 5e-4
FT_WDECAY = 3e-4
FT_AUG_SHIFT   = 3
FT_AUG_MUTRATE = 0.02
FT_PATIENCE    = 4
INNER_VAL_FRAC = 0.10                  # inner VAL carved from TRAIN for early stop + calibration

# what to run (finetuning is expensive; zero-shot is free)
RUN_ZEROSHOT   = True
RUN_FINETUNE   = True                  # set False for a fast dry run (zero-shot + baselines only)
RUN_BASELINES  = True
RUN_NEG_CONTROL= False
RUN_LEARNING_CURVE = False
N_REPEATS      = 3                     # repeated draws where a split has randomness
PART_SIM_THRESHOLD = 0.90             # L3: parts >= this fractional identity share a cluster
SEED = 42
# First pass: fine-tune L1 only. L1 is 5 fine-tuning runs; adding L2 and L3
# makes it 45. L1 is the number that replaces the random-split 0.61 in Fig 4D.
RUN_L1 = False   # already done: zero-shot 0.255, finetune 0.616
RUN_L2 = True
RUN_L3 = False
OUT_SUFFIX = '_L2'   # do not overwrite the earlier zero-shot results file

# similarity cluster threshold used for L2 hardening too (drop near-duplicate leakage even in L2)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = (device.type == "cuda")


# =============================================================================
# MODEL. The published architecture, unchanged.
# =============================================================================
class Encoder(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding="same"); self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 5, padding="same"); self.bn2 = nn.BatchNorm1d(out_ch)
        self.conv3 = nn.Conv1d(out_ch, out_ch, 7, stride=2, padding=3)
    def forward(self, x, Condensing=True):
        x = F.relu(self.conv1(x)); res = x
        x = self.bn1(x); x = F.relu(self.conv2(x)); x = self.bn2(x); x = x + res
        if Condensing: x = F.relu(self.conv3(x))
        return x, res

class Decoder(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.de = nn.ConvTranspose1d(in_ch, out_ch, 2, stride=2)
        self.c2 = nn.Conv1d(in_ch + out_ch, out_ch, 5, padding="same"); self.bn1 = nn.BatchNorm1d(out_ch)
        self.c3 = nn.Conv1d(out_ch, out_ch, 5, padding="same"); self.bn2 = nn.BatchNorm1d(out_ch)
    def forward(self, x, skip):
        x = F.relu(self.de(x)); x = torch.cat([x, skip], 1)
        x = F.relu(self.c2(x)); x = self.bn1(x); x = F.relu(self.c3(x)); x = self.bn2(x)
        return x

class GCN_UNet(nn.Module):
    def __init__(self, hidden=128, out_ch=256):
        super().__init__()
        self.enc1 = Encoder(4, hidden); self.enc2 = Encoder(hidden, hidden)
        self.enc3 = Encoder(hidden, out_ch); self.enc4 = Encoder(out_ch, out_ch)
        self.cb1 = Encoder(out_ch, out_ch); self.cb2 = Encoder(out_ch, out_ch)
        self.dec1 = Decoder(out_ch, hidden); self.dec2 = Decoder(hidden, hidden)
        self.dec3 = Decoder(hidden, hidden); self.prediction_head = nn.Conv1d(hidden, 1, 1)
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x, s1 = self.enc1(x); x, s2 = self.enc2(x); x, s3 = self.enc3(x)
        x, _ = self.enc4(x, 0); x, _ = self.cb1(x, 0); x, _ = self.cb2(x, 0)
        x = self.dec1(x, s3); x = self.dec2(x, s2); x = self.dec3(x, s1)
        return self.prediction_head(x).squeeze(1)


# =============================================================================
# DNA utils  -- verbatim from manuscript
# =============================================================================
def clean_dna(s): return "".join(c for c in (s or "").upper().replace("U", "T") if c in "ACGTN")
def onehot_encode(s):
    x = np.zeros((len(s), 4), np.float32)
    for i, c in enumerate(s):
        if c in "ACGT": x[i, "ACGT".index(c)] = 1.0
    return x
def onehot_window(seq):
    """One-hot a WINDOW_SIZE (164 bp) window, zero-padded to MODEL_LEN (168) for the U-Net.
    Trailing all-zero columns are treated as 'N' by the model."""
    x = onehot_encode(seq[:WINDOW_SIZE])
    if x.shape[0] < MODEL_LEN:
        x = np.pad(x, ((0, MODEL_LEN - x.shape[0]), (0, 0)))
    return x.astype(np.float32)
def build_sequence(row): return "".join(clean_dna(row.get(k, "")) for k in SEQ_KEYS)
def safe_float(x):
    try: return float(x)
    except Exception: return np.nan
def rc_onehot(X):
    idx = torch.tensor([3, 2, 1, 0], device=X.device)
    return torch.flip(X, dims=[1]).index_select(2, idx)
def augment_batch(X, shift_max=3, mut_rate=0.02):
    Xa = X.clone(); B, L, _ = Xa.shape
    for i in range(B):
        Xa[i] = torch.roll(Xa[i], shifts=random.randint(-shift_max, shift_max), dims=0)
    m = torch.rand(B, L, device=Xa.device) < mut_rate
    nb = F.one_hot(torch.randint(0, 4, (B, L), device=Xa.device), 4).float()
    return torch.where(m.unsqueeze(-1), nb, Xa)


# =============================================================================
# prediction + aggregation + finetune  -- verbatim from manuscript
# =============================================================================
def predict_window_scores(model, seq):
    seq = clean_dna(seq)
    if len(seq) < WINDOW_SIZE: return np.array([], np.float32)
    wins = [seq[j:j+WINDOW_SIZE] for j in range(0, len(seq)-WINDOW_SIZE+1, STRIDE)]
    if not wins: return np.array([], np.float32)
    X = torch.from_numpy(np.stack([onehot_window(w) for w in wins])).to(device)
    outs = []; model.eval()
    with torch.no_grad():
        for j in range(0, len(X), BATCH_SW):
            outs.append(model(X[j:j+BATCH_SW]).mean(dim=1))
    return torch.cat(outs).cpu().numpy()

def agg_softmin(x, tau):
    x = np.asarray(x, float)
    if x.size == 0: return 0.0
    m = x.min(); return float(-np.log(np.exp(-tau*(x-m)).sum())/tau + m)
def agg_mean(x):
    x = np.asarray(x, float); return float(x.mean()) if x.size else 0.0
def agg_weighted_softmin(x, tau, w_soft=0.5, w_mean=0.5):
    return w_soft*agg_softmin(x, tau) + w_mean*agg_mean(x)

def ensemble_preds_from_models(models, rows, agg_fn):
    preds = []
    for m in models:
        m.eval(); yp = []
        with torch.no_grad():
            for r in rows:
                yp.append(float(agg_fn(predict_window_scores(m, build_sequence(r)))))
        preds.append(np.array(yp, np.float32))
    return np.mean(preds, axis=0)

def load_base_models():
    ms = []
    for f in STABLE_FOLD_NUMBERS:
        p = os.path.join(BASE_MODEL_DIR, BASE_MODEL_TEMPLATE.format(f=f))
        m = GCN_UNet().to(device); m.load_state_dict(torch.load(p, map_location=device)); m.eval()
        ms.append(m); print(f"  loaded base model {p}")
    return ms

def make_window_dataset(rows):
    Xs, ys = [], []
    for r in rows:
        y = safe_float(r.get(LFC_COL)); seq = clean_dna(build_sequence(r))
        if np.isnan(y) or len(seq) < WINDOW_SIZE: continue
        for j in range(0, len(seq)-WINDOW_SIZE+1, STRIDE):
            Xs.append(onehot_window(seq[j:j+WINDOW_SIZE])); ys.append(y)
    if not Xs: return None, None
    return torch.from_numpy(np.stack(Xs)), torch.from_numpy(np.array(ys, np.float32))

def finetune_model(base_model_path, train_rows, val_rows):
    """Finetune ONE base checkpoint on train_rows (manuscript FT settings). Returns model."""
    model = GCN_UNet().to(device); model.load_state_dict(torch.load(base_model_path, map_location=device))
    tX, tY = make_window_dataset(train_rows); vX, vY = make_window_dataset(val_rows)
    if tX is None or vX is None:
        print("    [ft] not enough windows -> returning base model"); return model
    tl = DataLoader(TensorDataset(tX, tY), batch_size=FT_BATCH, shuffle=True)
    vl = DataLoader(TensorDataset(vX, vY), batch_size=FT_BATCH, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=FT_LR, weight_decay=FT_WDECAY)
    huber = nn.HuberLoss(); mse = nn.MSELoss()
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    best, best_state, stale = float("inf"), {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
    for ep in range(1, FT_EPOCHS+1):
        model.train()
        for xb, yb in tl:
            xb, yb = xb.to(device), yb.to(device).float()
            xa = augment_batch(xb, FT_AUG_SHIFT, FT_AUG_MUTRATE)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                pred = model(xa).mean(dim=1); ls = huber(pred, yb)
                prc = model(rc_onehot(xa)).mean(dim=1); lrc = mse(pred, prc)
                loss = ls + 0.3*lrc
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            scaler.step(opt); scaler.update()
        model.eval(); vt, vn = 0.0, 0
        with torch.no_grad():
            for xb, yb in vl:
                xb, yb = xb.to(device), yb.to(device).float()
                with torch.amp.autocast('cuda', enabled=USE_AMP):
                    vt += float(huber(model(xb).mean(dim=1), yb).item())*len(yb); vn += len(yb)
        vloss = vt/max(1, vn)
        if vloss < best - 1e-4:
            best, stale = vloss, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= FT_PATIENCE: break
    model.load_state_dict(best_state); model.to(device)
    return model


# =============================================================================
# tau tuning + calibration on an INNER VAL (no leakage), then predict TEST
# The published transform, with validation carved from training, never from test.
# =============================================================================
def predict_calibrated(models, val_rows, test_rows):
    """Tune tau + quantile/linear calibration on val_rows, apply to test_rows.
    Returns (pred_test_calibrated, y_test, tau_star)."""
    y_val = np.array([safe_float(r.get(LFC_COL)) for r in val_rows], np.float32)
    mval = ~np.isnan(y_val)
    best_tau, best_sr = SOFTMIN_TAU_GRID[0], -2
    for tau in SOFTMIN_TAU_GRID:
        pv = ensemble_preds_from_models(models, val_rows, lambda pw: agg_weighted_softmin(pw, tau, *E1_WEIGHTS))
        if mval.sum() >= 3:
            sr = spearmanr(pv[mval], y_val[mval])[0]
            if sr > best_sr: best_sr, best_tau = sr, tau
    pv = ensemble_preds_from_models(models, val_rows, lambda pw: agg_weighted_softmin(pw, best_tau, *E1_WEIGHTS))
    q = np.linspace(0, 1, 200); p_q = np.quantile(pv[mval], q); y_q = np.quantile(y_val[mval], q)
    lin = LinearRegression().fit(np.interp(pv[mval], p_q, y_q).reshape(-1, 1), y_val[mval])
    a, b = lin.intercept_, lin.coef_[0]
    y_test = np.array([safe_float(r.get(LFC_COL)) for r in test_rows], np.float32)
    pt_raw = ensemble_preds_from_models(models, test_rows, lambda pw: agg_weighted_softmin(pw, best_tau, *E1_WEIGHTS))
    pt = a + b*np.interp(pt_raw, p_q, y_q)
    return pt, y_test, best_tau


# =============================================================================
# PART-AWARE data layer + sequence-similarity clustering
# =============================================================================
def load_rows():
    with open(DB_CSV) as f:
        rows = [dict(r) for r in csv.DictReader(f)]
    rows = [r for r in rows if build_sequence(r) and not np.isnan(safe_float(r.get(LFC_COL)))]
    for r in rows:
        r["_parts"]  = tuple(r.get(k, "") for k in PART_NAME_KEYS)      # part NAMES per position
        r["_pseqs"]  = tuple(clean_dna(r.get(k, "")) for k in SEQ_KEYS) # part SEQUENCES per position
    print(f"  {len(rows)} valid assemblies loaded")
    return rows

def frac_identity(a, b):
    """Ungapped fractional identity over the overlap (parts within a position are same length)."""
    if not a or not b: return 0.0
    n = min(len(a), len(b))
    if n == 0: return 0.0
    same = sum(1 for i in range(n) if a[i] == b[i])
    return same / max(len(a), len(b))

def cluster_parts_by_position(rows, thr=PART_SIM_THRESHOLD):
    """For each position, single-linkage cluster the distinct part sequences at >= thr identity.
    Returns pos -> {part_name: cluster_id}. Near-duplicate parts get the same cluster so they
    cannot leak across a strict split under a different name."""
    pos_map = {}
    for pos in range(4):
        # distinct (name, seq) at this position
        name2seq = {}
        for r in rows:
            name2seq[r["_parts"][pos]] = r["_pseqs"][pos]
        names = list(name2seq); seqs = [name2seq[n] for n in names]
        parent = list(range(len(names)))
        def find(i):
            while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
            return i
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                if frac_identity(seqs[i], seqs[j]) >= thr:
                    parent[find(i)] = find(j)
        pos_map[pos] = {names[i]: f"p{pos}_c{find(i)}" for i in range(len(names))}
    return pos_map


# =============================================================================
# SPLIT SCHEMES (all pool OOF over the whole library so every plasmid is scored once)
# =============================================================================
def inner_val_split(train_rows, seed):
    rng = random.Random(seed); tr = list(train_rows); rng.shuffle(tr)
    k = max(1, int(len(tr)*INNER_VAL_FRAC))
    return tr[k:], tr[:k]   # (train, val)

def folds_level1_combo(rows, n_folds=5, seed=SEED):
    """L1 novel COMBINATION: group by exact 4-part combo, GroupKFold-style.
    Reference level, matching the published test. Parts still recur across folds."""
    combos = sorted({r["_parts"] for r in rows})
    rng = random.Random(seed); rng.shuffle(combos)
    assign = {c: i % n_folds for i, c in enumerate(combos)}
    for fi in range(n_folds):
        test = [r for r in rows if assign[r["_parts"]] == fi]
        train = [r for r in rows if assign[r["_parts"]] != fi]
        if test and train: yield fi, train, test

def folds_leave_part_out(rows, pos, cluster_map=None):
    """L2/L3 novel PART (or part family) at a given position.
    Leave-one-(part|cluster)-out: test = all plasmids whose position-`pos` part is the held-out
    group; train = plasmids that NEVER contain that group at that position. Guarantees the model
    (finetune) and calibrator never see the held-out part. Full OOF coverage of the library."""
    def grp(r):
        name = r["_parts"][pos]
        return cluster_map[pos][name] if cluster_map else name
    groups = sorted({grp(r) for r in rows})
    for gi, g in enumerate(groups):
        test  = [r for r in rows if grp(r) == g]
        train = [r for r in rows if grp(r) != g]
        if test and train: yield g, train, test


# =============================================================================
# EVALUATORS (return pooled OOF prediction vectors keyed by plasmid index)
# =============================================================================
def eval_scheme_trace(rows, fold_iter, base_models, do_finetune, seed=SEED, shuffle_labels=False):
    """Run TRACE (zero-shot and/or finetune) over a fold iterator, pooling OOF preds.
    shuffle_labels=True -> NEGATIVE CONTROL: permute LFC within TRAIN before finetuning."""
    N = len(rows); idx_of = {id(r): i for i, r in enumerate(rows)}
    pool_zs = np.full(N, np.nan); pool_ft = np.full(N, np.nan); y = np.full(N, np.nan)
    for r in rows: y[idx_of[id(r)]] = safe_float(r.get(LFC_COL))
    for tag, train, test in fold_iter:
        tr, va = inner_val_split(train, seed)
        # zero-shot: frozen base ensemble, calibrated on inner VAL only
        if RUN_ZEROSHOT:
            pt, _, _ = predict_calibrated(base_models, va, test)
            for r, p in zip(test, pt): pool_zs[idx_of[id(r)]] = p
        # finetune: from each base checkpoint on TRAIN only, then calibrate + predict TEST
        if do_finetune:
            ft_train = tr
            if shuffle_labels:  # negative control: destroy the sequence->LFC link in TRAIN
                ys = [safe_float(r.get(LFC_COL)) for r in ft_train]
                random.Random(seed).shuffle(ys)
                ft_train = [dict(r, **{LFC_COL: ys[i]}) for i, r in enumerate(ft_train)]
            ft_models = []
            for f in STABLE_FOLD_NUMBERS:
                bp = os.path.join(BASE_MODEL_DIR, BASE_MODEL_TEMPLATE.format(f=f))
                ft_models.append(finetune_model(bp, ft_train, va))
            pt, _, _ = predict_calibrated(ft_models, va, test)
            for r, p in zip(test, pt): pool_ft[idx_of[id(r)]] = p
            for m in ft_models: del m
            gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None
        print(f"    fold[{tag}] train={len(train)} test={len(test)} done")
    def rho(p):
        m = ~np.isnan(p) & ~np.isnan(y)
        return float(spearmanr(p[m], y[m])[0]) if m.sum() >= 3 else float("nan")
    return {"zeroshot_pooled_rho": rho(pool_zs), "finetune_pooled_rho": rho(pool_ft),
            "n_scored": int((~np.isnan(pool_zs)).sum())}


# =============================================================================
# BASELINES through the IDENTICAL splits (R1.10)
# =============================================================================
def annotation_features(seq):
    """Transparent annotation features: GC, sigma70 -10/-35 motif hits, TFBS-like load,
    AT-tract load. Swap in your RegulonDB PWM scores if you want a stronger annotation model."""
    seq = clean_dna(seq); L = max(1, len(seq))
    gc = (seq.count("G") + seq.count("C")) / L
    def motif_hits(consensus, max_mm):
        k = len(consensus); h = 0
        for i in range(L - k + 1):
            mm = sum(1 for a, b in zip(seq[i:i+k], consensus) if a != b)
            if mm <= max_mm: h += 1
        return h / L
    sig10 = motif_hits("TATAAT", 1)     # -10 box
    sig35 = motif_hits("TTGACA", 1)     # -35 box
    # crude TFBS-like load: palindromic/AT-rich seeds common in E. coli operator sites
    tfbs = sum(motif_hits(s, 1) for s in ["TGTGA", "TCACA", "AAATTT", "TTGCA"])
    at_tract = sum(1 for i in range(L-5) if set(seq[i:i+6]) <= set("AT")) / L
    return [gc, sig10, sig35, tfbs, at_tract]

def kmer_features(seq, k=4):
    seq = clean_dna(seq)
    from itertools import product
    keys = ["".join(p) for p in product("ACGT", repeat=k)]
    idx = {km: i for i, km in enumerate(keys)}
    v = np.zeros(len(keys), np.float32)
    for i in range(len(seq)-k+1):
        j = idx.get(seq[i:i+k])
        if j is not None: v[j] += 1
    return v / max(1, v.sum())

def eval_scheme_baseline(rows, fold_iter, featurizer):
    N = len(rows); idx_of = {id(r): i for i, r in enumerate(rows)}
    pool = np.full(N, np.nan); y = np.array([safe_float(r.get(LFC_COL)) for r in rows], np.float32)
    for tag, train, test in fold_iter:
        Xtr = np.array([featurizer(build_sequence(r)) for r in train])
        ytr = np.array([safe_float(r.get(LFC_COL)) for r in train], np.float32)
        Xte = np.array([featurizer(build_sequence(r)) for r in test])
        model = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Xtr, ytr)
        for r, p in zip(test, model.predict(Xte)): pool[idx_of[id(r)]] = p
    m = ~np.isnan(pool) & ~np.isnan(y)
    return float(spearmanr(pool[m], y[m])[0]) if m.sum() >= 3 else float("nan")


# =============================================================================
# LEARNING CURVE (R1.7): rho vs #plasmids, strict vs lenient split, coverage logged
# =============================================================================
def learning_curve(rows, base_models, cluster_map, pos=0, sizes=(50, 100, 200, 400, 800),
                   seed=SEED):
    """Fix a strict held-out test = one leave-part-out fold at `pos`; subsample the TRAIN
    plasmids (respecting groups) at increasing sizes; finetune; record rho on the fixed test.
    Also run the same sizes with a LENIENT (random) train subsample for comparison, and log
    how many distinct part categories each subsample covers."""
    # pick the held-out group with the most balanced train/test as the fixed test
    folds = list(folds_leave_part_out(rows, pos, cluster_map))
    tag, train_full, test_fixed = max(folds, key=lambda t: min(len(t[1]), len(t[2])))
    print(f"  [curve] fixed strict test = pos{pos} group '{tag}'  (test={len(test_fixed)}, pool train={len(train_full)})")
    y_test = np.array([safe_float(r.get(LFC_COL)) for r in test_fixed], np.float32)

    def coverage(sub):
        return {POS_LABELS[p]: len({r["_parts"][p] for r in sub}) for p in range(4)}

    def run_once(sub_rows):
        tr, va = inner_val_split(sub_rows, seed)
        ft = [finetune_model(os.path.join(BASE_MODEL_DIR, BASE_MODEL_TEMPLATE.format(f=f)), tr, va)
              for f in STABLE_FOLD_NUMBERS]
        pt, _, _ = predict_calibrated(ft, va, test_fixed)
        for m in ft: del m
        gc.collect()
        mm = ~np.isnan(pt) & ~np.isnan(y_test)
        return float(spearmanr(pt[mm], y_test[mm])[0]) if mm.sum() >= 3 else float("nan")

    out = {"pos": POS_LABELS[pos], "held_out": str(tag), "sizes": list(sizes),
           "strict": {}, "lenient": {}, "coverage_strict": {}, "coverage_lenient": {}}
    rng = random.Random(seed)
    for n in sizes:
        if n > len(train_full): continue
        # STRICT already (train_full excludes the held-out part); random subsample within it
        s_rhos, l_rhos = [], []
        for rep in range(N_REPEATS):
            sub = rng.sample(train_full, n)
            s_rhos.append(run_once(sub))
            out["coverage_strict"].setdefault(n, coverage(sub))
        # LENIENT: subsample from the WHOLE library (held-out part may appear in train -> leakage)
        for rep in range(N_REPEATS):
            sub = rng.sample(rows, min(n, len(rows)))
            l_rhos.append(run_once(sub))
            out["coverage_lenient"].setdefault(n, coverage(sub))
        out["strict"][n]  = [float(np.nanmean(s_rhos)), float(np.nanstd(s_rhos))]
        out["lenient"][n] = [float(np.nanmean(l_rhos)), float(np.nanstd(l_rhos))]
        print(f"    n={n:4d}  strict rho={out['strict'][n][0]:.3f}±{out['strict'][n][1]:.3f}"
              f"   lenient rho={out['lenient'][n][0]:.3f}±{out['lenient'][n][1]:.3f}")
    return out


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Loading data / clustering parts ..."); rows = load_rows()
    cluster_map = cluster_parts_by_position(rows, PART_SIM_THRESHOLD)
    for pos in range(4):
        nparts = len({r["_parts"][pos] for r in rows}); nclu = len(set(cluster_map[pos].values()))
        print(f"  {POS_LABELS[pos]}: {nparts} parts -> {nclu} similarity clusters (thr={PART_SIM_THRESHOLD})")
    print("Loading manuscript base checkpoints ..."); base_models = load_base_models()

    results = {"config": {"folds": STABLE_FOLD_NUMBERS, "window": WINDOW_SIZE, "stride": STRIDE,
                          "sim_threshold": PART_SIM_THRESHOLD}}

    # ---- L1 reference (novel combination) ----
    print("\n[L1] Novel COMBINATION (reference, ~ manuscript split)")
    if RUN_L1:
        results["L1_novel_combination"] = eval_scheme_trace(
            rows, folds_level1_combo(rows, 5), base_models, RUN_FINETUNE)

    # ---- L2 novel part, per position ----
    print("\n[L2] Novel PART (leave-one-part-out, per position)")
    results["L2_novel_part"] = {}
    for pos in (range(4) if RUN_L2 else []):
        print(f"  position {pos} ({POS_LABELS[pos]})")
        results["L2_novel_part"][POS_LABELS[pos]] = eval_scheme_trace(
            rows, folds_leave_part_out(rows, pos, cluster_map=None), base_models, RUN_FINETUNE)

    # ---- L3 novel part family, per position ----
    print("\n[L3] Novel PART FAMILY (leave-one-cluster-out, per position)")
    results["L3_novel_family"] = {}
    for pos in (range(4) if RUN_L3 else []):
        print(f"  position {pos} ({POS_LABELS[pos]})")
        results["L3_novel_family"][POS_LABELS[pos]] = eval_scheme_trace(
            rows, folds_leave_part_out(rows, pos, cluster_map=cluster_map), base_models, RUN_FINETUNE)

    # ---- NEGATIVE CONTROL (labels shuffled in TRAIN) on L2 position 0 ----
    if RUN_NEG_CONTROL and RUN_FINETUNE:
        print("\n[NEG] Negative control: shuffled TRAIN labels on L2 Promoter (expect pooled rho ~ 0)")
        results["negative_control_L2_promoter"] = eval_scheme_trace(
            rows, folds_leave_part_out(rows, 0, cluster_map=None), base_models,
            do_finetune=True, shuffle_labels=True)

    # ---- BASELINES on identical L2 (per position) splits ----
    if RUN_BASELINES:
        print("\n[BASE] Annotation + k-mer baselines through identical L2 splits")
        results["baselines_L2"] = {}
        for pos in range(4):
            ann = eval_scheme_baseline(rows, folds_leave_part_out(rows, pos, None), annotation_features)
            kmr = eval_scheme_baseline(rows, folds_leave_part_out(rows, pos, None), lambda s: kmer_features(s, 4))
            results["baselines_L2"][POS_LABELS[pos]] = {"annotation_rho": ann, "kmer_rho": kmr}
            print(f"    {POS_LABELS[pos]}: annotation rho={ann:.3f}  kmer rho={kmr:.3f}")

    # ---- LEARNING CURVE ----
    if RUN_LEARNING_CURVE and RUN_FINETUNE:
        print("\n[CURVE] Training-size learning curve (strict vs lenient) at Promoter position")
        results["learning_curve_promoter"] = learning_curve(rows, base_models, cluster_map, pos=0)
        _plot_learning_curve(results["learning_curve_promoter"])

    with open(os.path.join(OUTPUT_DIR, f"strict_generalisation_results{OUT_SUFFIX}.json"), "w") as f:
        json.dump(results, f, indent=2)
    _print_summary(results)
    print(f"\nSaved -> {os.path.join(OUTPUT_DIR, 'strict_generalisation_results.json')}")
    return results


def _plot_learning_curve(lc):
    ns = [n for n in lc["sizes"] if n in lc["strict"]]
    if not ns: return
    sm = [lc["strict"][n][0] for n in ns]; ss = [lc["strict"][n][1] for n in ns]
    lm = [lc["lenient"][n][0] for n in ns]; ls = [lc["lenient"][n][1] for n in ns]
    plt.figure(figsize=(6, 4.2), dpi=200)
    plt.errorbar(ns, sm, yerr=ss, fmt="o-", capsize=3, label="strict (novel part held out)")
    plt.errorbar(ns, lm, yerr=ls, fmt="s--", capsize=3, label="lenient (random subsample)")
    plt.xscale("log"); plt.xlabel("# finetuning plasmids"); plt.ylabel("Spearman ρ on fixed strict test")
    plt.title(f"Learning curve — {lc['pos']} held-out ({lc['held_out']})")
    plt.legend(fontsize=9); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "learning_curve.png")); plt.close()

def _print_summary(R):
    print("\n" + "="*68 + "\nSUMMARY (pooled OOF Spearman rho)\n" + "="*68)
    l1 = R["L1_novel_combination"]
    print(f"L1 novel combination : zero-shot {l1['zeroshot_pooled_rho']:.3f} | finetune {l1['finetune_pooled_rho']:.3f}")
    for lvl, key in [("L2 novel part      ", "L2_novel_part"), ("L3 novel family    ", "L3_novel_family")]:
        for pos, v in R[key].items():
            print(f"{lvl} [{pos:10s}]: zero-shot {v['zeroshot_pooled_rho']:.3f} | finetune {v['finetune_pooled_rho']:.3f}")
    if "negative_control_L2_promoter" in R:
        print(f"NEG control (shuffled): finetune {R['negative_control_L2_promoter']['finetune_pooled_rho']:.3f}  (want ~0)")
    if "baselines_L2" in R:
        for pos, v in R["baselines_L2"].items():
            print(f"baseline [{pos:10s}]: annotation {v['annotation_rho']:.3f} | kmer {v['kmer_rho']:.3f}")


if __name__ == "__main__":
    main()