#!/usr/bin/env python3
"""Integrated Gradients on the U-Net itself, over the degenerate library.

The attribution in the existing supplementary TFBS figure comes from the
DNABERT pairwise ranking model, not from the U-Net. This script recomputes the
same kind of analysis using the U-Net that TRACE is built on, so the mechanism
figure describes the model the section is about.

  1  load the five fold checkpoints from the models folder
  2  integrated gradients per base, each insert attributed by the fold that
     held it out, so attribution never comes from a model that trained on it
  3  scan every insert with the 68 E. coli motifs in dpinteract_motifs.meme
  4  per motif, mean attribution inside its sites and mean measured LFC

Writes unet_ig_motifs.csv (one row per motif) and unet_ig_sites.csv.
Nothing is retrained. The checkpoints are read only.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REAL, MODEL_LEN = 164, 168
N_SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
IG_STEPS = 16
BATCH = 256

# the deposited tree holds every input below
_ROOT = next(a for a in Path(__file__).resolve().parents
             if (a / "data").is_dir())
CKPT = next(a / "models" for a in Path(__file__).resolve().parents if (a / "models").is_dir())
LFC = _ROOT / "data/degenerate_library/insert_log_fold_change.csv"
OOF = _ROOT / "data/library_oof_predictions.csv"
MEME = (_ROOT / "data/single_part_library/mechanisms"
        / "dpinteract_motifs.meme")
OUT = Path(__file__).resolve().parent if "__file__" in dir() else Path.cwd()

dev = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------ the model ---
class Encoder(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.conv1 = nn.Conv1d(i, o, 3, padding="same"); s.bn1 = nn.BatchNorm1d(o)
        s.conv2 = nn.Conv1d(o, o, 5, padding="same"); s.bn2 = nn.BatchNorm1d(o)
        s.conv3 = nn.Conv1d(o, o, 7, stride=2, padding=3)

    def forward(s, x, C=True):
        x = F.relu(s.conv1(x)); r = x; x = s.bn1(x)
        x = F.relu(s.conv2(x)); x = s.bn2(x); x = x + r
        return (F.relu(s.conv3(x)) if C else x), r


class Decoder(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.de = nn.ConvTranspose1d(i, o, 2, stride=2)
        s.c2 = nn.Conv1d(i + o, o, 5, padding="same"); s.bn1 = nn.BatchNorm1d(o)
        s.c3 = nn.Conv1d(o, o, 5, padding="same"); s.bn2 = nn.BatchNorm1d(o)

    def forward(s, x, sk):
        x = F.relu(s.de(x)); x = torch.cat([x, sk], 1)
        x = F.relu(s.c2(x)); x = s.bn1(x)
        x = F.relu(s.c3(x)); x = s.bn2(x)
        return x


class GCN_UNet(nn.Module):
    def __init__(s, hidden=128, out_ch=256):
        super().__init__()
        s.enc1 = Encoder(4, hidden); s.enc2 = Encoder(hidden, hidden)
        s.enc3 = Encoder(hidden, out_ch); s.enc4 = Encoder(out_ch, out_ch)
        s.cb1 = Encoder(out_ch, out_ch); s.cb2 = Encoder(out_ch, out_ch)
        s.dec1 = Decoder(out_ch, hidden); s.dec2 = Decoder(hidden, hidden)
        s.dec3 = Decoder(hidden, hidden)
        s.prediction_head = nn.Conv1d(hidden, 1, 1)

    def forward(s, x):
        x = x.permute(0, 2, 1)
        x, a = s.enc1(x); x, b = s.enc2(x); x, c = s.enc3(x)
        x, _ = s.enc4(x, 0); x, _ = s.cb1(x, 0); x, _ = s.cb2(x, 0)
        x = s.dec1(x, c); x = s.dec2(x, b); x = s.dec3(x, a)
        return s.prediction_head(x).squeeze(1)


_EYE = np.eye(4, dtype=np.float32)
_B = np.full(256, -1, np.int64)
for _i, _c in enumerate(b"ACGT"):
    _B[_c] = _i


def onehot168(w):
    idx = _B[np.frombuffer(w.encode("ascii", "ignore"), np.uint8)]
    x = np.zeros((MODEL_LEN, 4), np.float32)
    v = idx >= 0
    x[:len(idx)][v] = _EYE[idx[v]]
    return x


# ------------------------------------------------- integrated gradients ---
def integrated_gradients(model, X, steps=IG_STEPS):
    """IG of the mean window score, against an all-zero (uninformative) baseline.

    Returns one signed value per base, the attribution summed over the four
    channels, which for a one-hot input is the attribution of the base present.
    """
    x = torch.from_numpy(X).to(dev)
    total = torch.zeros_like(x)
    for k in range(1, steps + 1):
        xi = (x * (float(k) / steps)).clone().requires_grad_(True)
        out = model(xi).mean()
        g, = torch.autograd.grad(out, xi)
        total += g
    ig = (x * total / steps)
    return ig.sum(-1).detach().cpu().numpy()


# ------------------------------------------------------ motif scanning ----
def read_meme(path):
    """Minimal MEME parser. Returns {motif_id: log-odds matrix (w, 4)}."""
    mots, name, rows, w, reading = {}, None, [], 0, False
    bg = np.array([0.25, 0.25, 0.25, 0.25])
    for line in open(path):
        t = line.strip()
        if t.startswith("MOTIF"):
            if name and rows:
                mots[name] = np.log((np.array(rows) + 1e-3) / bg)
            parts = t.split()
            name = parts[2] if len(parts) > 2 else parts[1]
            rows, reading = [], False
        elif t.startswith("letter-probability"):
            reading = True
            try:
                w = int(t.split("w=")[1].split()[0])
            except Exception:
                w = 0
        elif reading and t and t[0].isdigit() or (reading and t.startswith(".")):
            v = [float(z) for z in t.split()]
            if len(v) == 4:
                rows.append(v)
                if w and len(rows) >= w:
                    reading = False
        elif reading and not t:
            reading = False
    if name and rows:
        mots[name] = np.log((np.array(rows) + 1e-3) / bg)
    return mots


def scan(seq_idx, pwm, thresh_q=0.9995, bg_scores=None):
    """Score every position of every sequence, both strands. seq_idx is (n, L)."""
    w = pwm.shape[0]
    n, L = seq_idx.shape
    if L < w:
        return np.zeros((0, 3), int)
    rcp = pwm[::-1, ::-1]
    hits = []
    for mat, strand in ((pwm, 1), (rcp, -1)):
        sc = np.zeros((n, L - w + 1), np.float32)
        for j in range(w):
            sc += mat[j][seq_idx[:, j:j + L - w + 1]]
        if bg_scores is None:
            cut = np.quantile(sc, thresh_q)
        else:
            cut = bg_scores
        r, c = np.where(sc >= cut)
        if len(r):
            hits.append(np.stack([r, c, np.full(len(r), strand)], 1))
    return np.concatenate(hits) if hits else np.zeros((0, 3), int)


def main():
    print("device", dev)
    seqs = pd.read_csv(LFC)
    oof = pd.read_csv(OOF)
    assert len(seqs) == len(oof), "row counts differ"
    assert abs(seqs["log2FC_mean"].iloc[0] - oof["LFC"].iloc[0]) < 1e-5, \
        "row order differs between the sequence table and the predictions"
    d = pd.DataFrame({"sequence": seqs["sequence"].values,
                      "LFC": seqs["log2FC_mean"].values,
                      "fold": oof["fold"].values})
    rng = np.random.default_rng(0)
    if N_SEQ < len(d):
        d = d.iloc[rng.choice(len(d), N_SEQ, replace=False)].reset_index(drop=True)
    print(f"{len(d):,} inserts")

    models = {}
    for f in sorted(d["fold"].unique()):
        p = CKPT / f"unet_fold{int(f) + 1}.pt"
        m = GCN_UNet().to(dev)
        m.load_state_dict(torch.load(p, map_location=dev))
        m.eval()
        models[f] = m
        print("  loaded", p.name)

    # IG per insert, from the fold that held it out
    IG = np.zeros((len(d), REAL), np.float32)
    for f, g in d.groupby("fold"):
        idx = g.index.values
        m = models[f]
        for b in range(0, len(idx), BATCH):
            sel = idx[b:b + BATCH]
            X = np.stack([onehot168(s) for s in d["sequence"].values[sel]])
            IG[sel] = integrated_gradients(m, X)[:, :REAL]
            if b % (BATCH * 10) == 0:
                print(f"   fold {f}  {b:,}/{len(idx):,}", flush=True)
    np.save(OUT / "unet_ig_perbase.npy", IG)
    print("saved per-base IG")

    # motif scan
    mots = read_meme(MEME)
    print(f"{len(mots)} motifs")
    seq_idx = np.stack([_B[np.frombuffer(s.encode(), np.uint8)]
                        for s in d["sequence"].values])
    lfc = d["LFC"].values

    rows, site_rows = [], []
    for name, pwm in mots.items():
        h = scan(seq_idx, pwm)
        if len(h) < 50:
            continue
        w = pwm.shape[0]
        ig_site = np.array([IG[r, c:c + w].mean() for r, c, _ in h])
        rows.append(dict(motif_id=name, n_sites=len(h), width=w,
                         mean_IG=float(ig_site.mean()),
                         sem_IG=float(ig_site.std(ddof=1) / np.sqrt(len(h))),
                         mean_LFC=float(lfc[h[:, 0]].mean()),
                         sem_LFC=float(lfc[h[:, 0]].std(ddof=1)
                                       / np.sqrt(len(h)))))
        for (r, c, st), v in zip(h, ig_site):
            site_rows.append((name, int(r), int(c), int(st), float(v),
                              float(lfc[r])))

    mt = pd.DataFrame(rows).sort_values("mean_IG")
    mt.to_csv(OUT / "unet_ig_motifs.csv", index=False)
    pd.DataFrame(site_rows, columns=["motif_id", "seq", "start", "strand",
                                     "mean_IG_in_site", "LFC"]).to_csv(
        OUT / "unet_ig_sites.csv", index=False)
    print("\nwrote unet_ig_motifs.csv", len(mt), "motifs")
    print(mt.head(10).to_string(index=False))

    from scipy import stats
    r = stats.spearmanr(mt["mean_IG"], mt["mean_LFC"])
    print(f"\nper-motif IG vs LFC  rho = {r.statistic:.3f}  P = {r.pvalue:.4g}")


if __name__ == "__main__":
    main()
