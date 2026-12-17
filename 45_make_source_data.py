#!/usr/bin/env python3
"""
Write one tidy source-data file for the Figure 4 validation panels, so the
figure can be rebuilt anywhere without the raw Tecan exports or the Qubit
workbook.

One row per construct per biological replicate:

  construct        e.g. 508 or 508R
  pair             the plasmid number the two arms share
  arm              Original or Redesign
  replicate        REP1..REP3, the three biological replicates
  harvest_date     the day that replicate was harvested and measured
  qubit_ng_per_ul  measured, Qubit dsDNA BR on neat eluate
  harvest_od600    1:10 plate reading minus that plate's blank, times 10
  yield_ug_per_ml  qubit x 50 ul elution / 1000 / 1 ml harvest
  yield_per_od     yield_ug_per_ml / harvest_od600
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# This script reads the raw plate readings, which are instrument exports and
# are not part of the deposited tree. Both locations can be given on the
# command line or in the environment, so the script runs wherever they are
# kept. The defaults are where they sat when the manuscript was prepared.
#
#   python make_source_data.py <raw_OD folder> <qubit xlsx>
#   set TRACE_RAW_OD=... and set TRACE_QUBIT=...

HERE = Path(__file__).resolve().parent
_DEF_RAW = ""
_DEF_QUBIT = ""

def _intree(*names):
    """The raw readings, wherever this script sits relative to data/."""
    for a in Path(__file__).resolve().parents:
        for n in names:
            q = a / "data" / "redesign_validation" / "raw" / n
            if q.exists():
                return q
    return None


_r = _intree("OD_plates")
_q = _intree("Qubit/Qubit TRACE VAL pDNA Measurements.xlsx")
if _q is None:
    _hit = _intree("Qubit")
    _x = sorted(_hit.glob("*.xlsx")) if _hit else []
    _q = _x[0] if _x else None

RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    os.environ.get("TRACE_RAW_OD") or _r or _DEF_RAW)
QUBIT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(
    os.environ.get("TRACE_QUBIT") or _q or _DEF_QUBIT)
for _lab, _p in (("raw OD folder", RAW), ("Qubit workbook", QUBIT)):
    if not _p.exists():
        raise SystemExit(
            f"{_lab} not found at {_p}\n"
            "These are raw instrument exports and are not in the deposited"
            " tree.\nPass the folder and the workbook as the first two"
            " arguments,\nor set TRACE_RAW_OD and TRACE_QUBIT.")

ELUTION_UL, HARVEST_ML, DILUTION = 50.0, 1.0, 10.0
# The Qubit workbook and the plate folder both still hold a fourth column
# for the 27.10.26 run, so the reader has to know all four names. That run is
# not a biological replicate of this experiment, so only REPS is written out.
WORKBOOK_COLS = ["REP1", "REP2", "REP3", "REP4"]
REPS = ["REP1", "REP3", "REP4"]
LABEL = {"REP1": "REP1", "REP3": "REP2", "REP4": "REP3"}
DATE = {"REP1": "2026-10-23", "REP3": "2026-10-28", "REP4": "2026-10-29"}
PAIRS = ["508", "789", "796", "828", "1019", "1052", "1276", "1303", "1337", "1564"]
ORDER = PAIRS + [p + "R" for p in PAIRS]
OD_PLATES = {"REP1": "23.10.26 - yield OD.xlsx", "REP2": "27.10.26 - yield OD.xlsx",
             "REP3": "28.10.26 - yield OD.xlsx", "REP4": "29.10.26 - yield OD.xlsx"}


def read_plate(path):
    t = pd.ExcelFile(path).parse(0, header=None)
    hdr = next(i for i in range(len(t)) if str(t.iloc[i, 0]) == "<>")
    rows = {}
    for i in range(hdr + 1, len(t)):
        lab = t.iloc[i, 0]
        if pd.isna(lab) or not str(lab).strip() or str(lab).startswith("End"):
            continue
        v = [x for x in t.iloc[i, 1:].tolist() if pd.notna(x)]
        if len(v) == 10:
            rows[str(lab).strip()] = np.array(v, float)
    return rows


def main():
    q = pd.read_excel(QUBIT, header=0)
    q.columns = ["construct", "n", *WORKBOOK_COLS]
    q["construct"] = q["construct"].astype(str).str.strip()
    conc = q.set_index("construct").loc[ORDER, REPS].astype(float)

    od = pd.DataFrame(index=ORDER, columns=REPS, dtype=float)
    for rep, fn in ((r, OD_PLATES[r]) for r in REPS):
        rows = read_plate(RAW / fn)
        labels = list(rows)
        means = {k: v.mean() for k, v in rows.items()}
        ranked = sorted(means, key=means.get, reverse=True)
        neat = sorted(ranked[:2], key=labels.index)     # originals then redesigns
        blank = means[ranked[-1]]
        tens = [labels[labels.index(n) + 1] for n in neat]   # the 1:10 row below each
        od[rep] = np.concatenate([(rows[tens[0]] - blank) * DILUTION,
                                  (rows[tens[1]] - blank) * DILUTION])

    out = []
    for c in ORDER:
        for rep in REPS:
            y = conc.loc[c, rep] * ELUTION_UL / 1000.0 / HARVEST_ML
            out.append({
                "construct": c,
                "pair": c[:-1] if c.endswith("R") else c,
                "arm": "Redesign" if c.endswith("R") else "Original",
                "replicate": LABEL[rep],
                "harvest_date": DATE[rep],
                "qubit_ng_per_ul": round(float(conc.loc[c, rep]), 2),
                "harvest_od600": round(float(od.loc[c, rep]), 4),
                "yield_ug_per_ml": round(float(y), 4),
                "yield_per_od": round(float(y / od.loc[c, rep]), 4)})
    df = pd.DataFrame(out)
    df.to_csv(HERE / "validation_yield_replicates.csv", index=False)
    print(df.head(8).to_string(index=False))
    print(f"\n{len(df)} rows  ({len(ORDER)} constructs x {len(REPS)} replicates)")
    print("written:", HERE / "validation_yield_replicates.csv")


if __name__ == "__main__":
    main()
