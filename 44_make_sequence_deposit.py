#!/usr/bin/env python3
"""The sequence deposit for the ten redesigned plasmid pairs.

Writes everything a reader needs to rebuild or check the constructs, into
sequence_deposit/.

    Supplementary_Data_1_sequences.fasta   all 20 sequences, one file
    genbank/<id>.gb, genbank/<id>R.gb      20 annotated maps
    Supplementary_Table_S2_constructs.csv  the table that goes in the SI
    README.txt                             what each file is

Why GenBank and not a picture
-----------------------------
"Plasmid maps" in a supplement are usually renderings, which a reader cannot
check, cannot re-annotate and cannot open in a cloner. Annotated GenBank is
the thing the rendering is made from. It opens in SnapGene, Benchling and
ApE, carries the part boundaries as real features, and is what a repository
expects on deposition. A reader who wants a picture can make one in a click.
A reader who wants to verify a boundary cannot do that from a picture.

Why the full sequences are not a table
--------------------------------------
Twenty plasmids of about 5 kb is roughly 105 kb of sequence. As a Word table
that is some 40 pages of unwrappable text that no referee will read and no
production editor will thank anyone for. It goes in the FASTA, which is a
Supplementary Data file. The TABLE carries what a reader actually wants to
look up, which is what each pair is made of, what was recoded, where, and by
how much.

Where the part boundaries come from
-----------------------------------
The same derivation make_plasmid_burden_profiles.py uses to draw its part tracks,
reimplemented here so this script stands alone.

The recoded span is read straight off the two sequences, as the first and
last position where the original and the redesign differ. The open reading
frame is found by walking out from that span to the flanking stop codons,
then back in to the ATG. The tag length and the coding length are known from
the toolkit, which fixes the CDS start exactly, so the promoter is what lies
upstream of the ATG and the polyadenylation signal is what lies between the
stop codon and the start of the backbone. The backbone is located by finding
the first 300 bp of plasmid_backbone.fa.

Promoter and polyA identifiers are not in validation_panel_table.csv, so they
are recovered by matching the measured span to the known part length, within
the 8 to 12 bp of fusion site that assembly adds at each end. A span that
matches nothing within 20 bp is written as a feature without an identifier
rather than guessed at.
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
from Bio.Seq import Seq
from Bio.SeqFeature import FeatureLocation, SeqFeature
from Bio.SeqRecord import SeqRecord

_HERE = Path(__file__).resolve().parent
# This script imports make_plasmid_burden_profiles.py, which lives beside it in the
# working folder but in a different folder once the scripts are grouped for
# deposit. Rather than hard-code one layout, search this folder and then every
# sibling folder, so any grouping works.
_cands = [_HERE] + sorted(d for d in _HERE.parent.iterdir()
                          if d.is_dir() and d != _HERE)
for _p in _cands:
    if (_p / "make_plasmid_burden_profiles.py").exists():
        sys.path.insert(0, str(_p))
        break
else:
    raise SystemExit("make_plasmid_burden_profiles.py not found beside this script "
                     f"or in any sibling of {_HERE.parent}")

from make_plasmid_burden_profiles import CODON, PAIRS, find, read_fasta

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
OUT = HERE / "sequence_deposit"
GB = OUT / "genbank"
GB.mkdir(parents=True, exist_ok=True)

# Toolkit part lengths, as in make_plasmid_burden_profiles.py.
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


def orf_bounds(seq, lo, hi):
    """The reading frame containing the recoded span, as full codons."""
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


def nearest(span, pool):
    best = min(pool, key=lambda k: abs(span - PART_BP[k]))
    return best if abs(span - PART_BP[best]) <= 20 else ""


def feature(start, end, kind, label, **q):
    f = SeqFeature(FeatureLocation(int(start), int(end), strand=1), type=kind)
    f.qualifiers["label"] = [label]
    for k, v in q.items():
        f.qualifiers[k] = [v]
    return f


def gc(s):
    return 100.0 * sum(c in "GC" for c in s) / len(s) if s else 0.0


def main():
    sq = read_fasta(find("built_plasmids.fa"))
    bbone = next(iter(read_fasta(find("plasmid_backbone.fa")).values()))
    names = pd.read_csv(find("validation_panel_table.csv"))
    names["Plasmid"] = names["Plasmid"].astype(str)
    names = names.set_index("Plasmid")

    rows, records = [], []
    print(f"Sequence deposit, {len(PAIRS)} pairs")

    for p in sorted(PAIRS, key=int):
        o, r = sq[p], sq[p + "R"]
        if len(o) != len(r):
            raise SystemExit(f"{p}: original and redesign differ in length")
        diff = [i for i in range(len(o)) if o[i] != r[i]]
        lo, hi = diff[0], diff[-1]
        atg, stop = orf_bounds(o, lo, hi)
        bb = o.find(bbone[:300])
        bb = bb if bb >= 0 else len(o)

        meta = names.loc[p]
        cds_id, tag_id = str(meta["CDS part ID"]), str(meta["Tag part ID"])
        tag0 = stop - PART_BP[tag_id] - 4
        cds0 = tag0 - PART_BP[cds_id]
        prom_id = nearest(cds0, PROMS)
        polya_id = nearest(bb - stop, POLYA)

        # Which part the recoded span falls in. The span never straddles the
        # CDS/tag boundary in these ten, but the test is written out rather
        # than assumed, so a future pair that does straddle it is caught.
        if lo >= tag0:
            recoded, recoded_id = str(meta["Tag"]), tag_id
        elif hi < tag0:
            recoded, recoded_id = str(meta["CDS"]), cds_id
        else:
            recoded, recoded_id = "CDS and tag", f"{cds_id} + {tag_id}"

        prot_o = str(Seq(o[atg:stop]).translate())
        prot_r = str(Seq(r[atg:stop]).translate())
        if prot_o != prot_r:
            raise SystemExit(f"{p}: redesign changes the protein sequence")

        rows.append(dict(
            pair=p, length_bp=len(o),
            promoter=str(meta["Promoter"]), promoter_id=prom_id,
            cds=str(meta["CDS"]), cds_id=cds_id,
            tag=str(meta["Tag"]), tag_id=tag_id,
            polyA=str(meta["polyA"]), polyA_id=polya_id,
            recoded_part=recoded, recoded_part_id=recoded_id,
            recoded_first_bp=lo + 1, recoded_last_bp=hi + 1,
            recoded_span_bp=hi - lo + 1,
            substitutions=len(diff),
            pct_of_plasmid_changed=round(100 * len(diff) / len(o), 2),
            aa_identity_pct=100.0,
            gc_original_pct=round(gc(o), 2), gc_redesign_pct=round(gc(r), 2),
            gc_recoded_span_original_pct=round(gc(o[lo:hi + 1]), 2),
            gc_recoded_span_redesign_pct=round(gc(r[lo:hi + 1]), 2)))

        for sid, seq, arm in ((p, o, "original"), (p + "R", r, "redesigned")):
            rec = SeqRecord(Seq(seq), id=sid,
                            name=f"pTRACE_{sid}"[:16],
                            description=f"{meta['Promoter']} "
                                        f"{meta['CDS']} {meta['Tag']} "
                                        f"{meta['polyA']}, {arm}")
            rec.annotations.update(molecule_type="ds-DNA", topology="circular",
                                   data_file_division="SYN",
                                   date=date.today().strftime("%d-%b-%Y")
                                            .upper(),
                                   organism="synthetic construct",
                                   source="synthetic construct")
            rec.features = [
                feature(0, cds0, "promoter", str(meta["Promoter"]),
                        note=prom_id or "identifier not assigned"),
                # ONE CDS feature over the whole reading frame, because the
                # coding part and the tag are translated as a single in-frame
                # fusion protein. Annotating them as two CDS features would
                # claim two proteins and give each a truncated translation.
                # The two parts are then marked inside it, as the toolkit
                # components they are.
                feature(cds0, stop, "CDS",
                        f"{meta['CDS']}-{meta['Tag']} fusion",
                        note=f"{cds_id} + {tag_id}",
                        translation=prot_o.rstrip("*")),
                feature(cds0, tag0, "misc_feature", str(meta["CDS"]),
                        note=cds_id),
                feature(tag0, stop, "misc_feature", str(meta["Tag"]),
                        note=tag_id),
                feature(stop, bb, "polyA_signal", str(meta["polyA"]),
                        note=polya_id or "identifier not assigned"),
                feature(bb, len(seq), "misc_feature", "backbone",
                        note="four-part backbone"),
                feature(lo, hi + 1, "misc_feature",
                        "synonymously recoded region",
                        note=f"{len(diff)} synonymous substitutions over "
                             f"{hi - lo + 1} bp, protein unchanged"),
            ]
            records.append(rec)
            with open(GB / f"{sid}.gb", "w") as fh:
                from Bio import SeqIO
                SeqIO.write(rec, fh, "genbank")

        print(f"   {p:<5} {len(o):>5} bp   recoded {recoded_id:<22} "
              f"{len(diff):>3} subs over {hi - lo + 1:>5} bp "
              f"({lo + 1}-{hi + 1})   protein identical")

    from Bio import SeqIO
    with open(OUT / "Supplementary_Data_1_sequences.fasta", "w") as fh:
        SeqIO.write(records, fh, "fasta")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "Supplementary_Table_S2_constructs.csv", index=False)

    (OUT / "README.txt").write_text(
        "Sequence deposit for the ten TRACE-redesigned plasmid pairs\n"
        "===========================================================\n\n"
        "Supplementary_Data_1_sequences.fasta\n"
        "    All 20 sequences. An identifier ending in R is the redesigned\n"
        "    member of the pair, otherwise it is the original.\n\n"
        "genbank/\n"
        "    The same 20 sequences as annotated GenBank, one file each,\n"
        "    circular. Features give the promoter, coding sequence, tag,\n"
        "    polyadenylation signal and backbone, plus the synonymously\n"
        "    recoded region. Opens in SnapGene, Benchling and ApE.\n\n"
        "Supplementary_Table_S2_constructs.csv\n"
        "    One row per pair: composition, which part was recoded, the\n"
        "    coordinates of the recoded span, the number of synonymous\n"
        "    substitutions and GC content before and after.\n\n"
        "Every pair differs only by synonymous substitutions within a single\n"
        "part. The translated protein sequence is identical within every\n"
        "pair, which this script checks and refuses to write if it fails.\n",
        encoding="utf-8")

    print(f"\n   {len(records)} sequences, {len(df)} pairs")
    print(f"   {df['substitutions'].sum():,} synonymous substitutions in all")
    print("written to", OUT)


if __name__ == "__main__":
    main()
