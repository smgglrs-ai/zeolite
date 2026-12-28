#!/usr/bin/env python3
"""LFM round-32 — THE SHAPE-CLASS DMA CENSUS (the loc-free -3 isolator).

The loc FORMS differ between the sides (ours carries the marshalling chain
suffixes `.as_convolution.*`, `.input-N-CMX`, `spill_write_<N>` where the
reference keeps bare model locs + printer-uniquing `_N`) — so the identity
here is LOC-FREE: (kind, port, input-mem, shape). The multiset delta
isolates the -3 as shape classes; the stem census digs into them.

usage: lfm-r32-shape-census.py <ref-section.ir> <ours-bt.ir>
"""
import re
import sys
from collections import Counter

REF = sys.argv[1]
OURS = sys.argv[2]

REF_TASK = re.compile(r"^\s*VPURT\.Task\s")
REF_INNER = re.compile(
    r"^\s*%(\S+)\s*=\s*VPUIP\.(NNDMA|GatherDMA|PerAxisTileDMA|PermuteDMA|"
    r"ExpandDMA|ConvertDMA|SyncDMA|FetchDMA)\s*(?:<\{([^}]*)\}>)?\s*"
    r"inputs\((.*?\))\s+outputs\("
)
REF_END = re.compile(r"^\s*\}\s*$")
OURS_INNER = re.compile(r"^  VPUIP\.(NNDMA|GatherDMA|PerAxisTileDMA|PermuteDMA|"
                        r"ExpandDMA|ConvertDMA|SyncDMA|FetchDMA)\s+loc=\[(.*?)\]")
OURS_RES = re.compile(r"^  VPUIP\.\S+ loc=\[.*?\] res=\[\[([0-9, ]*)\]")
OURS_OP0 = re.compile(r"^    op0: <- \S+#\d+@\S*\s*(\[.*\|(\w+)\s*)?$")
OURS_PORT = re.compile(r"^    port=(\d+)")
OURS_SPILL = re.compile(r"^    spillId=(\d+)")
OURS_TOPLINE = re.compile(r"^\S")
KINDS_ALL = {"NNDMA", "GatherDMA", "PerAxisTileDMA", "PermuteDMA",
             "ExpandDMA", "ConvertDMA", "SyncDMA", "FetchDMA"}


def norm_shape(s):
    # ours: "[1, 2048, 3, 1]" (bracketed, comma-space) -> 1x2048x3x1;
    # the ref: "1x2048x3x1" via [0-9x]+ (eats the separator before the elem
    # type -> strip the trailing 'x')
    s = s.strip("[]").replace(" ", "")
    if "," in s:
        s = s.replace(",", "x")
    return s.rstrip("x")


def parse_ref(path):
    out = []
    cur = False
    for line in open(path, errors="replace"):
        if REF_TASK.match(line):
            cur = True
            continue
        if not cur:
            continue
        if REF_END.match(line):
            cur = False
            continue
        m = REF_INNER.match(line)
        if not m:
            continue
        stem, kind, attrs, inputs = m.groups()
        attrs = attrs or ""
        pm = re.search(r"port\s*=\s*(\d+)", attrs)
        sm = re.search(r"spillId\s*=\s*(\d+)", attrs)
        port = int(pm.group(1)) if pm else -1
        spill = sm.group(1) if sm else None
        mm = re.search(r"(@CMX_NN|@DDR)", inputs)
        # NOTE: no `[^>]*` bound — the memref type can carry `{order =
        # affine_map<...>}` whose '>' must be crossed to reach the @mem token
        mem = "CMX" if (mm and "CMX" in mm.group(1)) else "DDR"
        sm2 = re.match(r"\s*%\S+\s*:\s*memref<([0-9x]+)", inputs)
        shape = norm_shape(sm2.group(1)) if sm2 else "?"
        out.append((kind, port, mem, shape, "spill" if spill else ""))
    return out


def parse_ours(path):
    out = []
    state = 0
    kind = mem = None
    port = -1
    spill = ""
    shape = "?"
    loc = ""
    for line in open(path, errors="replace"):
        if state == 0:
            m = OURS_INNER.match(line)
            if m:
                kind, loc = m.group(1), m.group(2)
                mem, port, spill, shape = None, -1, "", "?"
                rm = OURS_RES.match(line)
                if rm:
                    shape = norm_shape(rm.group(1))
                state = 1
                continue
            continue
        if OURS_TOPLINE.match(line):
            if kind in KINDS_ALL:
                out.append((kind, port, mem or "?", shape, spill))
            state = 0
            continue
        m = OURS_OP0.match(line)
        if m and mem is None:
            mm = m.group(2) or "?"
            mem = "CMX" if "CMX" in mm else "DDR"
            continue
        m = OURS_PORT.match(line)
        if m:
            port = int(m.group(1))
            continue
        m = OURS_SPILL.match(line)
        if m:
            spill = "spill"
            continue
    return out


def main():
    ref = parse_ref(REF)
    ours = parse_ours(OURS)
    print(f"REF  DMA tasks: {len(ref)}   OURS: {len(ours)}")
    rc = Counter(tuple(t) for t in ref)
    oc = Counter(tuple(t) for t in ours)
    print("REF  spills :", sum(v for k, v in rc.items() if k[4]))
    print("OURS spills :", sum(v for k, v in oc.items() if k[4]))
    deltas = []
    for key in set(rc) | set(oc):
        r, o = rc.get(key, 0), oc.get(key, 0)
        if r != o:
            deltas.append((r - o, r, o, key))
    deltas.sort(key=lambda d: (d[0], d[3][3], d[3][2]))
    print(f"\nshape-class delta rows: {len(deltas)}  (sum {sum(d[0] for d in deltas):+d})")
    for d, r, o, key in deltas:
        kind, port, mem, shape, sp = key
        print(f"  {d:+d}  ref={r} ours={o}  {kind} port={port} mem={mem} shape={shape} {sp}")


if __name__ == "__main__":
    main()
