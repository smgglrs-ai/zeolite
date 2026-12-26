#!/usr/bin/env python3
"""LFM round-32 — THE REFERENCE'S SPILL-COST TABLE EXTRACTOR (v2).

The reference's After-FeasibleAllocation section carries the FA-inserted
spill execs WITH their schedule attrs (cycleBegin/cycleEnd on the exec
line). The spilledOperationCycleCost — getDMACost through the closed
VPUNN library — is observable as (end - begin) per spill exec, keyed by
the transferred byte count. Two exec families carry the cost:

  1. the spillId NNDMAs (the write/read pairs) — the shape from the
     body NNDMA's inputs();
  2. the re-staging re-reads (no spillId — the const-staging clones) —
     the execs whose body NNDMA reads the [32x16x1x1] const window.

usage: lfm-r32-spill-costs.py <ref-after-fa.ir>
"""
import re
import sys

REF = sys.argv[1]

REF_EXEC = re.compile(r"=\s*async\.execute")
REF_BEGIN = re.compile(r"cycleBegin\s*=\s*(\d+)")
REF_END = re.compile(r"cycleEnd\s*=\s*(\d+)")
REF_IDX = re.compile(r'"async-deps-index"\s*=\s*(\d+)')
REF_SPILL = re.compile(r"spillId\s*=\s*(\d+)")
REF_DMA_LINE = re.compile(r"VPUIP\.NNDMA")
REF_INPUT_MEMREF = re.compile(r"inputs\(%(\S+)\s*:\s*memref<([0-9x]+)(f16|ui8|si32|f32|si64|i8|i64|i32|bf16)")
ELEM_SIZE = {"f16": 2, "ui8": 1, "si32": 4, "f32": 4, "si64": 8, "i8": 1,
             "i64": 8, "i32": 4, "bf16": 2}


def main():
    rows = []
    begin = end = idx = None
    cur = None
    state = 0
    for line in open(REF, errors="replace"):
        if REF_EXEC.search(line):
            mb = REF_BEGIN.search(line)
            me = REF_END.search(line)
            mi = REF_IDX.search(line)
            if mb and me:
                if cur is not None:
                    rows.append(cur)
                begin, end = int(mb.group(1)), int(me.group(1))
                idx = int(mi.group(1)) if mi else None
                cur = None
                state = 1
            continue
        if state == 0:
            continue
        # inside an exec body: the FIRST NNDMA line carries the identity
        if cur is None and REF_DMA_LINE.search(line):
            ms = REF_SPILL.search(line)
            mi2 = REF_INPUT_MEMREF.search(line)
            if mi2:
                dims = [int(d) for d in mi2.group(2).rstrip("x").split("x") if d]
                n = 1
                for d in dims:
                    n *= d
                nbytes = n * ELEM_SIZE.get(mi2.group(3), 1)
                direction = "CMX2DDR" if "@CMX_NN" in line else "DDR2CMX"
                cur = {"idx": idx, "spillId": int(ms.group(1)) if ms else None,
                       "bytes": nbytes, "direction": direction,
                       "shape": mi2.group(2), "elem": mi2.group(3),
                       "src": mi2.group(1), "begin": begin, "end": end}
            continue
    if cur is not None:
        rows.append(cur)

    # THE FA-INSERTED EXEC FAMILY: async-deps-index >= 9090 (the pre-FA
    # universe is exactly 9,090 rows — the pin's own barrier/table form)
    spills = [r for r in rows if r["idx"] is not None and r["idx"] >= 9090]
    print(f"FA-inserted execs: {len(spills)}")
    table = {}
    for r in spills:
        cost = r["end"] - r["begin"]
        key = (r["bytes"], r["direction"])
        if key in table and table[key][0] != cost:
            print(f"  CONFLICT {key}: {table[key][0]} vs {cost} (src {r['src'][:60]})")
            continue
        table[key] = (cost, r["shape"], r["elem"])
    for r in spills:
        cost = r["end"] - r["begin"]
        sid = f" spillId={r['spillId']}" if r["spillId"] is not None else " (re-read)"
        print(f"  idx={r['idx']} {r['shape']} {r['elem']} ({r['bytes']} B {r['direction']})"
              f"{sid}  {r['begin']}..{r['end']}  cost={cost}")
    print("\nTHE SPILL-COST PIN TABLE (bytes, direction) -> cost:")
    for key in sorted(table):
        cost, shape, elem = table[key]
        print(f"  {key[0]:>8} B  {key[1]}  ->  {cost:>6}   ({shape} {elem})")


if __name__ == "__main__":
    main()
