#!/usr/bin/env python3
"""TRACE burden profiles across the built plasmids, original vs redesign.

Scores each of the 20 built plasmids with the five-fold U-Net ensemble in
164 bp windows at 20 bp stride, averages the overlapping window scores to a
per-base profile, and plots each distinct recoding with its redesigned
counterpart. The recoded span is shaded, so what the model changed and where it
changed it are visible in one picture.

Runs on CPU in a few minutes. Statistics printed and annotated:
  - mean burden inside the recoded span, original vs redesign, paired over the
    ten pairs, with a two-sided t test and a Wilcoxon signed-rank test
  - the same outside the recoded span, which should NOT move: those bases are
    byte-identical, so any shift there is a windowing artefact at the boundary
"""

import os
import glob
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
SEARCH = [HERE, HERE / "data"]


# The five fold checkpoints, from the models folder in the tree.
def _models_in_tree():
    for _a in Path(__file__).resolve().parents:
        _m = _a / "models"
        if _m.is_dir() and any(_m.glob("*.pt")):
            return _m
    raise SystemExit("run this from inside the deposited tree, "
                     "no model checkpoints found")


MODEL_DIR = _models_in_tree()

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
INSERT_LEN, MODEL_LEN, STRIDE, BATCH = 164, 168, 20, 256
K = 31

INK, BLUE, RED, GREY = "#1f2328", "#1f77b4", "#c0392b", "#9aa0a6"
SHADE = "#f3c9c0"
GRID = dict(linestyle="-", linewidth=0.7, alpha=1.0, color="#E3E6EA")
SHADE = "#F2D4C8"
# Part colours match the expression-cassette schematic in Figure 1:
# promoter purple, CDS orange, tag green, polyA light pink.
PROM_FILL, CDS_FILL, TAG_FILL = "#D9B8D8", "#F5C9A3", "#D5E3D0"
TERM_FILL, BB_FILL = "#F5D3D8", "#ECEEF1"
SMOOTH = 101       # rolling-mean window, nt. The per-base score is noisy at
                  # single-nucleotide resolution; smoothing shows the envelope.


def smooth(v, w=SMOOTH):
    if w <= 1 or len(v) < w:
        return v
    return np.convolve(v, np.ones(w) / w, mode="same")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.8, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": "white"})


# ---- architecture, verbatim from the revisions notebook ---------------------
class Encoder(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv1 = nn.Conv1d(i, o, 3, padding="same")
        self.bn1 = nn.BatchNorm1d(o)
        self.conv2 = nn.Conv1d(o, o, 5, padding="same")
        self.bn2 = nn.BatchNorm1d(o)
        self.conv3 = nn.Conv1d(o, o, 7, stride=2, padding=3)

    def forward(self, x, compress=True):
        x = F.relu(self.conv1(x)); skip = x
        x = self.bn1(x)
        x = F.relu(self.conv2(x))
        x = self.bn2(x) + skip
        return (F.relu(self.conv3(x)) if compress else x), skip


class Decoder(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.de = nn.ConvTranspose1d(i, o, 2, stride=2)
        self.c2 = nn.Conv1d(i + o, o, 5, padding="same")
        self.bn1 = nn.BatchNorm1d(o)
        self.c3 = nn.Conv1d(o, o, 5, padding="same")
        self.bn2 = nn.BatchNorm1d(o)

    def forward(self, x, skip):
        x = F.relu(self.de(x))
        x = torch.cat([x, skip], dim=1)
        x = self.bn1(F.relu(self.c2(x)))
        x = self.bn2(F.relu(self.c3(x)))
        return x


class GCN_UNet(nn.Module):
    def __init__(self, hidden=128, out_ch=256):
        super().__init__()
        self.enc1 = Encoder(4, hidden);      self.enc2 = Encoder(hidden, hidden)
        self.enc3 = Encoder(hidden, out_ch); self.enc4 = Encoder(out_ch, out_ch)
        self.cb1 = Encoder(out_ch, out_ch);  self.cb2 = Encoder(out_ch, out_ch)
        self.dec1 = Decoder(out_ch, hidden); self.dec2 = Decoder(hidden, hidden)
        self.dec3 = Decoder(hidden, hidden)
        self.prediction_head = nn.Conv1d(hidden, 1, 1)

    def forward(self, x):
        x, s1 = self.enc1(x); x, s2 = self.enc2(x)
        x, s3 = self.enc3(x); x, _ = self.enc4(x, compress=False)
        x, _ = self.cb1(x, compress=False); x, _ = self.cb2(x, compress=False)
        x = self.dec1(x, s3); x = self.dec2(x, s2); x = self.dec3(x, s1)
        return self.prediction_head(x).squeeze(1)


IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


_B = "TCAG"
_A = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON, _i = {}, 0
for _a in _B:
    for _b in _B:
        for _c in _B:
            CODON[_a + _b + _c] = _A[_i]; _i += 1


def onehot(windows):
    X = np.zeros((len(windows), MODEL_LEN, 4), dtype=np.float32)
    for i, w in enumerate(windows):
        for j, c in enumerate(w[:MODEL_LEN]):
            k = IDX.get(c)
            if k is not None:
                X[i, j, k] = 1.0
    return X.transpose(0, 2, 1)


def read_fasta(path):
    seqs, name = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:].split()[0]; seqs[name] = []
        elif name:
            seqs[name].append(line.upper())
    return {k: "".join(v) for k, v in seqs.items()}


RC_W = 0.5         # forward / reverse-complement weight, as the redesign used


@torch.no_grad()
def profile(models, seq):
    """Per-base burden across a circular plasmid, averaged over the ensemble
    and over every window covering that base.

    Both strands are scored and averaged at RC_W, which is what the redesign
    itself used when it chose the substitutions. Scoring the profile on the
    forward strand alone would picture a different quantity from the one the
    design optimised.

    The reverse-complement input is the full padded window reversed along both
    the base and the position axis, and its output is flipped back before the
    real bases are taken, so position j of the returned profile is position j
    of the forward sequence on either strand.
    """
    L = len(seq)
    ext = seq + seq[:INSERT_LEN]            # plasmids are circular
    starts = list(range(0, L, STRIDE))
    wins = [ext[s:s + INSERT_LEN] for s in starts]
    Xf = torch.tensor(onehot(wins))
    Xr = torch.tensor(onehot(wins)[:, ::-1, ::-1].copy())
    out = []
    for m in models:
        m.eval()
        preds = []
        for i in range(0, len(Xf), BATCH):
            f = m(Xf[i:i + BATCH]).numpy()
            r = m(Xr[i:i + BATCH]).numpy()[:, ::-1]
            preds.append((RC_W * f + (1 - RC_W) * r)[:, :INSERT_LEN])
        out.append(np.concatenate(preds, 0))
    W = np.mean(out, axis=0)                 # (n_windows, 164)
    acc = np.zeros(L); cnt = np.zeros(L)
    for wi, s in enumerate(starts):
        pos = (np.arange(s, s + INSERT_LEN)) % L
        acc[pos] += W[wi]; cnt[pos] += 1
    return acc / np.maximum(cnt, 1)


def main():
    pts = sorted(glob.glob(str(MODEL_DIR / "*.pt")))
    if not pts:
        raise SystemExit(f"no checkpoints in {MODEL_DIR}")
    print(f"loading {len(pts)} checkpoints")
    models = []
    for p in pts:
        m = GCN_UNet()
        m.load_state_dict(torch.load(p, map_location="cpu"))
        models.append(m)

    sq = read_fasta(find("built_plasmids.fa"))
    # Burden is the NEGATED model score: the U-Net predicts log2 fold change,
    # so a higher score means better propagation and therefore lower burden.
    # This matches the convention in the paper's existing burden figures.
    cache = HERE / "burden_profiles.npz"
    rows, prof = [], {}
    if cache.exists():
        z = np.load(cache)
        print("using cached profiles:", cache)
    for p in PAIRS:
        o, r = sq[p], sq[p + "R"]
        d = [i for i in range(min(len(o), len(r))) if o[i] != r[i]]
        lo, hi = d[0], d[-1] + 1
        if cache.exists():
            po, pr = -z[p], -z[p + "R"]
        else:
            po, pr = -profile(models, o), -profile(models, r)
        prof[p] = (po, pr, lo, hi)
        inside_o, inside_r = po[lo:hi].mean(), pr[lo:hi].mean()
        mask = np.ones(len(po), bool); mask[lo:hi] = False
        out_o = po[mask].mean()
        mask2 = np.ones(len(pr), bool); mask2[lo:hi] = False
        out_r = pr[mask2].mean()
        rows.append(dict(pair=p, inside_original=inside_o, inside_redesign=inside_r,
                         outside_original=out_o, outside_redesign=out_r,
                         span_bp=hi - lo, plasmid_bp=len(o)))
        print(f"  {p:<6} recoded span {hi-lo:>5} bp   burden inside "
              f"{inside_o:+.3f} -> {inside_r:+.3f}  ({inside_r-inside_o:+.3f})")
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "burden_profile_summary.csv", index=False)
    if not cache.exists():
        np.savez_compressed(cache, **{p: -prof[p][0] for p in PAIRS},
                            **{p + "R": -prof[p][1] for p in PAIRS})
        print("cached profiles ->", cache)

    def paired(a, b, name):
        d = np.asarray(b) - np.asarray(a)
        t, pt = stats.ttest_1samp(d, 0)
        w = stats.wilcoxon(d).pvalue
        print(f"  {name:<34}{np.mean(a):+.3f} -> {np.mean(b):+.3f}   "
              f"change {np.mean(d):+.3f}   t = {t:.2f} (df {len(d)-1}), "
              f"P = {pt:.2g}, Wilcoxon P = {w:.2g}")
        return np.mean(d), pt

    print("\nmean TRACE burden, paired across the ten pairs")
    din, pin = paired(df["inside_original"], df["inside_redesign"],
                      "inside the recoded span")
    dout, pout = paired(df["outside_original"], df["outside_redesign"],
                        "outside it (should not move)")

    # ---- figure: one row per distinct recoding ------------------------------
    # Group pairs sharing a recoded sequence; show the first member of each.
    import itertools
    diag = {}
    for p in PAIRS:
        o, r = sq[p], sq[p + "R"]
        ko = {o[i:i + K] for i in range(len(o) - K + 1)}
        kr = {r[i:i + K] for i in range(len(r) - K + 1)}
        diag[p] = kr - ko
    parent = {p: p for p in PAIRS}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in itertools.combinations(PAIRS, 2):
        u = len(diag[a] | diag[b])
        if u and len(diag[a] & diag[b]) / u >= 0.90:
            parent[root(a)] = root(b)
    groups = {}
    for p in PAIRS:
        groups.setdefault(root(p), []).append(p)
    reps = [sorted(v, key=int)[0] for v in groups.values()]

    comp = pd.read_csv(find("validation_panel_table.csv"))
    comp["Plasmid"] = comp["Plasmid"].astype(str)
    comp = comp.set_index("Plasmid")

    # ---- part map -----------------------------------------------------
    # Boundaries are recovered from the sequence, not assumed. The four-part
    # backbone is located by exact match; the coding region is the ORF that
    # contains the recoded span, read from its ATG to its stop; the tag is the
    # 3' stretch that is shared between plasmids carrying different CDSs
    # (945 bp for mRuby2, 126 bp for d4 PEST). Everything upstream of the ATG
    # is the promoter part, everything between the stop and the backbone is
    # the terminator part.
    bbone = list(read_fasta(find("plasmid_backbone.fa")).values())[0]

    def orf_bounds(seq, lo, hi):
        for fr in range(3):
            st = lo - ((lo - fr) % 3)
            if all(CODON.get(seq[c:c + 3]) != "*" for c in range(st, hi - 3, 3)):
                break
        a = st
        while a - 3 >= 0 and CODON.get(seq[a - 3:a]) != "*":
            a -= 3
        while a + 3 <= st and seq[a:a + 3] != "ATG":
            a += 3
        e = hi - (hi - st) % 3
        while e + 3 <= len(seq) and CODON.get(seq[e:e + 3]) != "*":
            e += 3
        return a, e + 3

    orfs, bbs = {}, {}
    for p in PAIRS:
        o = sq[p]
        lo, hi = prof[p][2], prof[p][3]
        orfs[p] = orf_bounds(o, lo, hi)
        bbs[p] = o.find(bbone[:300])

    def lcs(x, y):
        n = 0
        while n < min(len(x), len(y)) and x[-1 - n] == y[-1 - n]:
            n += 1
        return n

    coding = {p: sq[p][orfs[p][0]:orfs[p][1]] for p in PAIRS}
    taglen = {}
    for p in PAIRS:
        shared = [lcs(coding[p], coding[q]) for q in PAIRS
                  if q != p and len(coding[q]) != len(coding[p])]
        taglen[p] = max(shared) if shared else 0

    names = pd.read_csv(find("validation_panel_table.csv"))
    names["Plasmid"] = names["Plasmid"].astype(str)
    names = names.set_index("Plasmid")

    # Promoter and polyA MTK identifiers are not in the panel table, so they
    # are recovered by length. The CDS and tag part lengths are known
    # (promoter_calculator_parts.csv), which fixes the ATG exactly: CDS start = stop
    # codon - tag length - CDS length. What is left upstream of that ATG is
    # the promoter part, and what lies between the stop and the backbone is
    # the polyA part. Both then match a part in the toolkit to within the
    # 8-12 bp of fusion-site sequence that the assembly adds at each end.
    PART_BP = {"MTK2_004": 532, "MTK2_005": 1678, "MTK2_006": 434,
               "MTK2_007": 1185, "MTK2_017": 81, "MTK2_018": 96,
               "pTC_11": 579, "pTC_12": 245,
               "MTK3_038": 1605, "MTK3_034": 2145, "MTK3_030": 2250,
               "MTK3_033": 2631, "MTK3_019": 1596, "MTK3_018": 1875,
               "MTK3_017": 1056, "MTK3_029": 1698,
               "MTK4a_020": 130, "MTK4a_021": 949,
               "MTK4b_003": 561, "MTK4b_001": 240, "MTK4b_002": 134,
               "pTC_13": 233}
    PROMS = ["MTK2_004", "MTK2_005", "MTK2_006", "MTK2_007", "MTK2_017",
             "MTK2_018", "pTC_11", "pTC_12"]
    POLYA = ["MTK4b_003", "MTK4b_001", "MTK4b_002", "pTC_13"]

    def nearest(span, pool):
        best = min(pool, key=lambda k: abs(span - PART_BP[k]))
        return best if abs(span - PART_BP[best]) <= 20 else "?"

    def partmap(p):
        r = names.loc[p]
        cds_id, tag_id = str(r["CDS part ID"]), str(r["Tag part ID"])
        stop = orfs[p][1]
        tag0 = stop - PART_BP[tag_id] - 4
        atg = tag0 - PART_BP[cds_id]
        bb = bbs[p] if bbs[p] >= 0 else len(sq[p])
        return [(nearest(atg, PROMS), str(r["Promoter"]), 0, atg, PROM_FILL),
                (cds_id, str(r["CDS"]).replace("-associated system", ""),
                 atg, tag0, CDS_FILL),
                (tag_id, str(r["Tag"]), tag0, stop, TAG_FILL),
                (nearest(bb - stop, POLYA), str(r["polyA"]), stop, bb,
                 TERM_FILL),
                ("", "backbone", bb, len(sq[p]), BB_FILL)]

    shown = sorted(PAIRS, key=int)
    # Nested gridspec: real space BETWEEN plasmid blocks, none between a
    # block's part track and its profile. One flat gridspec with hspace=0 put
    # every two-line caption straight on top of the panel above it.
    fig = plt.figure(figsize=(7.5, 1.06 * len(shown)))
    outer = fig.add_gridspec(len(shown), 1, hspace=0.52)
    axes, tracks = [], []
    for i, p in enumerate(shown):
        inner = outer[i].subgridspec(2, 1, height_ratios=[0.26, 1.0],
                                     hspace=0.0)
        axm = fig.add_subplot(inner[0])
        ax = fig.add_subplot(inner[1])
        axes.append(ax)
        po = prof[p][0]
        n = len(po)
        x = np.arange(n)
        pm = partmap(p)

        # Part track, each block labelled over its own span: MTK identifier
        # on top, part name beneath. Label anchors start at the block centre
        # and are then pushed apart so that a short promoter next to a long
        # CDS still gets a readable label, with a leader back to its block.
        pm = [b for b in pm if b[3] > b[2]]
        for pid, nm, s0, s1, col in pm:
            axm.add_patch(plt.Rectangle((s0, 0.0), s1 - s0, 0.38,
                                        facecolor=col, edgecolor="white",
                                        lw=1.0, zorder=2))
        mids = [(b[2] + b[3]) / 2 for b in pm]
        labs = [(f"{b[0]}  {b[1]}" if b[0] else b[1]) for b in pm]
        # Each label starts at the centre of its own part. Their real widths
        # are measured with the renderer further down, once the layout has
        # settled: a character count is never right for a proportional font,
        # which is what left them slightly overlapping.
        txts = [axm.text(m, 0.72, t, ha="center", va="center", fontsize=6.2,
                         color="#3d444c", clip_on=False)
                for t, m in zip(labs, mids)]
        tracks.append((axm, txts, mids, n))
        axm.set_xlim(0, n); axm.set_ylim(0, 1)
        axm.set_xticks([]); axm.set_yticks([])
        for sp in axm.spines.values():
            sp.set_visible(False)
        axm.set_title(f"Plasmid {p}      {len(sq[p]):,} bp      "
                      f"mean score {-po.mean():+.2f}",
                      loc="left", fontsize=7.8, pad=3)

        # Plotted as the model SCORE, higher being better predicted
        # propagation, to match Figure 5B and the row of part graphs. po is
        # the burden, which is the negated score, so it is negated back
        # here. The stored summary csv keeps the burden convention because
        # make_profile_pair_796.py negates it again on the way into Figure 5B.
        so = smooth(-po)
        # The LOWEST-scoring tenth, which is the same set of bases the old
        # highest-burden decile marked. Note the caption said "upper
        # quartile" while this line has always been a decile.
        hot = so <= np.quantile(so, 0.10)
        ed = np.flatnonzero(np.diff(np.concatenate(
            ([0], hot.view(np.int8), [0]))))
        for s0, s1 in zip(ed[::2], ed[1::2]):
            ax.axvspan(s0, s1, color=SHADE, lw=0, zorder=1)
        ax.plot(x, so, color=BLUE, lw=1.1, zorder=3)
        # Just "Score". Ten panels are stacked here and each is about
        # 0.75 in tall, while "Local TRACE score" set sideways at 7.2 pt
        # is 1.1 in, so the full name ran into the label of the panel
        # above. The legend carries the full name once.
        ax.set_ylabel("Score", fontsize=7.2, labelpad=2)
        ax.set_xlim(0, n)
        ax.set_axisbelow(True); ax.grid(True, **GRID)
        ax.tick_params(length=3, top=False, right=False, labelsize=6.8)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))

    # One draw so every label has a real bounding box, then push only the
    # RIGHT-hand label of any overlapping pair, so each stays over its part.
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for axm, txts, mids, nn in tracks:
        inv = axm.transData.inverted()
        half = []
        for t in txts:
            bb = t.get_window_extent(renderer=rend)
            half.append(abs(inv.transform((bb.x1, 0))[0]
                            - inv.transform((bb.x0, 0))[0]) / 2)
        # The first label is also held inside the frame: a 90 bp promoter
        # centred on its own block would otherwise run off the left edge and
        # collide with the y-axis label.
        pos = [max(mids[0], half[0])]
        for j in range(1, len(mids)):
            pos.append(max(mids[j],
                           pos[j - 1] + half[j - 1] + half[j] + 0.015 * nn))
        for t, xl in zip(txts, pos):
            t.set_x(xl)

    axes[-1].set_xlabel("position in plasmid (bp)", fontsize=8.4)
    h = [plt.Line2D([], [], color=BLUE, lw=1.2,
                    label=f"Local TRACE score, {SMOOTH} nt rolling mean"),
         plt.Rectangle((0, 0), 1, 1, color=SHADE,
                       label="lowest-scoring 10% of the plasmid")]
    h += [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for l, c in
          (("promoter", PROM_FILL), ("CDS", CDS_FILL), ("tag", TAG_FILL),
           ("polyA", TERM_FILL), ("backbone", BB_FILL))]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False,
               fontsize=7.2, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=0.955)
    for ext in ("svg", "png", "pdf"):
        fig.savefig(HERE / f"burden_profiles.{ext}", dpi=400,
                    bbox_inches="tight", facecolor="white")
    print("\nwritten:", HERE / "burden_profiles.png")
    if _display is not None:
        try:
            _display(fig)
        except Exception:
            pass
    plt.close(fig)


if __name__ == "__main__":
    main()
