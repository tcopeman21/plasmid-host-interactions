#!/usr/bin/env python3
"""Does the U-Net read TF motifs, or only base composition?

Correlational attribution cannot separate the two, because an AT-rich motif
sits in AT-rich sequence, which the model scores low and which measures low.
This is the causal test.

For every occurrence of a motif in a library insert we build three versions of
the same insert and score all three with the fold that held that insert out.

  intact      the real sequence
  shuffled    the motif window replaced by a dinucleotide shuffle of itself,
              so base and dinucleotide composition are preserved exactly and
              only the motif is destroyed
  recomposed  the motif window replaced by a random sequence drawn to the same
              base composition, which destroys dinucleotide structure too

If the model has learned the motif, destroying it at constant composition
moves the prediction. If the model only ever saw composition, the shuffled
score matches the intact score and every motif result in the attribution
analysis is downstream of composition.

The dinucleotide shuffle is the strict control. Altschul-Erikson shuffling
preserves the exact dinucleotide count, so any change in prediction cannot be
a composition artefact.

Writes motif_ablation.csv, one row per motif.
Nothing is retrained. The checkpoints are read only.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_unet_ig import (GCN_UNet, onehot168, read_meme, scan, _B,
                         CKPT, LFC, OOF, MEME, REAL)

N_SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
MAX_SITES = 1200           # per motif, keeps the job bounded
BATCH = 512
SEED = 0

HERE = Path(__file__).resolve().parent
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(SEED)

BASES = np.array(list("ACGT"))


def _verify_dinuc(a, b):
    """True when two strings have identical dinucleotide counts."""
    from collections import Counter
    return (Counter(zip(a[:-1], a[1:])) == Counter(zip(b[:-1], b[1:]))
            and a[0] == b[0] and a[-1] == b[-1])


def dinuc_shuffle(s, rng, tries=40):
    """Altschul-Erikson dinucleotide shuffle, exact dinucleotide counts kept.

    Build the multigraph of observed dinucleotides, draw a random arborescence
    into the final vertex so the Euler walk cannot strand itself, shuffle the
    remaining out-edges, then walk. The result is verified before it is
    returned and the input is returned unchanged if verification ever fails,
    which keeps the control conservative rather than silently wrong.
    """
    if len(s) < 4:
        return s
    first, last = s[0], s[-1]
    verts = sorted(set(s))
    for _ in range(tries):
        edges = {v: [] for v in verts}
        for a, b in zip(s[:-1], s[1:]):
            edges[a].append(b)

        # random arborescence into `last`: each other vertex keeps one edge
        # that leads toward `last`, held back to be used last.
        held = {}
        ok = True
        for v in verts:
            if v == last:
                continue
            cand = [i for i, t in enumerate(edges[v])]
            if not cand:
                ok = False
                break
            held[v] = edges[v].pop(rng.integers(len(cand)))
        if not ok:
            continue
        for v in verts:
            rng.shuffle(edges[v])
        for v, t in held.items():
            edges[v].append(t)

        out, cur = [first], first
        good = True
        for _ in range(len(s) - 1):
            if not edges[cur]:
                good = False
                break
            cur = edges[cur].pop(0)
            out.append(cur)
        if not good:
            continue
        r = "".join(out)
        if len(r) == len(s) and _verify_dinuc(s, r):
            return r
    return s


def recompose(s, rng):
    """Random sequence with the same base composition, structure destroyed."""
    a = np.array(list(s))
    rng.shuffle(a)
    return "".join(a)


RC_W = 0.5          # as in the Trace scoring core: forward/reverse average


def score(models, fold_of, seqs, folds):
    """Score as TRACE scores: mean per-base output, forward and reverse
    complement averaged at rc_w = 0.5, using only the held-out fold."""
    out = np.zeros(len(seqs), np.float32)
    for f in np.unique(folds):
        idx = np.where(folds == f)[0]
        m = models[f]
        for b in range(0, len(idx), BATCH):
            sel = idx[b:b + BATCH]
            X = np.stack([onehot168(seqs[i]) for i in sel])
            Xr = X[:, ::-1, ::-1].copy()
            with torch.no_grad():
                of_ = m(torch.from_numpy(X).to(dev)).mean(1).cpu().numpy()
                or_ = m(torch.from_numpy(Xr).to(dev)).mean(1).cpu().numpy()
            out[sel] = RC_W * of_ + (1 - RC_W) * or_
    return out


def main():
    print("device", dev)
    sq = pd.read_csv(LFC)
    oof = pd.read_csv(OOF)
    d = pd.DataFrame({"sequence": sq["sequence"].values,
                      "LFC": sq["log2FC_mean"].values,
                      "fold": oof["fold"].values})
    if N_SEQ < len(d):
        d = d.iloc[rng.choice(len(d), N_SEQ, replace=False)].reset_index(drop=True)
    print(f"{len(d):,} inserts")

    models = {}
    for f in sorted(d["fold"].unique()):
        m = GCN_UNet().to(dev)
        m.load_state_dict(torch.load(
            CKPT / f"unet_fold{int(f) + 1}.pt", map_location=dev))
        m.eval()
        models[f] = m
    print(f"  {len(models)} folds loaded")

    seqs = d["sequence"].values
    folds = d["fold"].values
    seq_idx = np.stack([_B[np.frombuffer(s.encode(), np.uint8)] for s in seqs])

    mots = read_meme(MEME)
    rows = []
    for mi, (name, pwm) in enumerate(mots.items(), 1):
        h = scan(seq_idx, pwm)
        if len(h) < 100:
            continue
        if len(h) > MAX_SITES:
            h = h[rng.choice(len(h), MAX_SITES, replace=False)]
        w = pwm.shape[0]

        base, shuf, reco, fl = [], [], [], []
        for r, c, _ in h:
            s = seqs[r]
            if c + w > REAL:
                continue
            win = s[c:c + w]
            base.append(s)
            shuf.append(s[:c] + dinuc_shuffle(win, rng) + s[c + w:])
            reco.append(s[:c] + recompose(win, rng) + s[c + w:])
            fl.append(folds[r])
        if len(base) < 100:
            continue
        fl = np.array(fl)

        b0 = score(models, folds, base, fl)
        b1 = score(models, folds, shuf, fl)
        b2 = score(models, folds, reco, fl)

        d_shuf = b1 - b0            # change when the motif alone is destroyed
        d_reco = b2 - b0            # change when structure is destroyed too
        t = stats.wilcoxon(d_shuf)
        rows.append(dict(
            motif_id=name, n=len(base), width=w,
            delta_shuffle=float(d_shuf.mean()),
            sem_shuffle=float(d_shuf.std(ddof=1) / np.sqrt(len(d_shuf))),
            P_shuffle=float(t.pvalue),
            delta_recompose=float(d_reco.mean()),
            mean_score_intact=float(b0.mean())))
        print(f"  [{mi:>2}/{len(mots)}] {name:<10} n={len(base):<5} "
              f"d_shuffle={d_shuf.mean():+.5f}  P={t.pvalue:.2g}", flush=True)

    out = pd.DataFrame(rows)
    # Holm-Bonferroni across motifs
    out = out.sort_values("P_shuffle").reset_index(drop=True)
    k = len(out)
    out["P_adj"] = np.minimum.accumulate(
        (out["P_shuffle"].values * (k - np.arange(k)))[::-1])[::-1]
    out["P_adj"] = np.clip(out["P_adj"], 0, 1)
    out.to_csv(HERE / "motif_ablation.csv", index=False)

    print("\n" + "=" * 68)
    print(f"  {k} motifs tested, {len(d):,} inserts")
    sig = out[out["P_adj"] < 0.05]
    print(f"  {len(sig)} motifs change the prediction when destroyed at "
          f"constant dinucleotide composition (Holm P < 0.05)")
    if len(sig):
        print(sig.head(12)[["motif_id", "n", "delta_shuffle", "P_adj"]]
              .to_string(index=False))
    print(f"\n  median |delta| shuffle   {out['delta_shuffle'].abs().median():.5f}")
    print(f"  median |delta| recompose {out['delta_recompose'].abs().median():.5f}")
    print("  wrote motif_ablation.csv")


if __name__ == "__main__":
    main()
