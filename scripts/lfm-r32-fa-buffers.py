#!/usr/bin/env python3
"""LFM round-32 — THE FA-EXIT BUFFER-TABLE DIFF (the allocation divergence's
first name).

Both grammars at the FeasibleAllocation EXIT (our BT42 dump vs the
reference's After-FeasibleAllocation section of r24-ref-async.ir): the
per-buffer (byte_offset, shape, elem) census. The FA's linear scan assigns
the offsets; the first offset where the two sides disagree (in the
allocation SEQUENCE) names the input-wiring residue that moved the scan.

The reference grammar: `%stem = VPURT.DeclareBuffer <CMX_NN> [0] <OFFSET>
-> memref<SHAPE...>`. Ours: `VPURT.DeclareBuffer loc=[...] res=[[SHAPE]|...
|ELEM|CMX_NN|-]` + `  byte_offset=N` + `  section="CMX_NN"`.

usage: lfm-r32-fa-buffers.py <ref-section.ir> <ours-bt42.ir>
"""
import re
import sys
from collections import Counter

REF = sys.argv[1]
OURS = sys.argv[2]

REF_BUF = re.compile(r"^\s*%(\S+)\s*=\s*VPURT\.DeclareBuffer\s*<CMX_NN>\s*\[0\]\s*<(\d+)>\s*->\s*memref<([^,>]+)")
OURS_BUF = re.compile(r"^VPURT\.DeclareBuffer loc=\[(.*?)\] res=\[(.*)\]")
OURS_OFF = re.compile(r"^  byte_offset=(\d+)")
OURS_SEC = re.compile(r'^  section="CMX_NN"')
OURS_TOPLINE = re.compile(r"^\S")


def norm_shape(s):
    s = s.strip().strip("[]").replace(" ", "")
    if "," in s:
        s = s.replace(",", "x")
    return s.rstrip("x")


def split_elem(s):
    # ref form "1x16x1x384xf16" -> ("1x16x1x384", "f16")
    for e in ("xf16", "xui8", "xsi32", "xf32", "xi8", "xi64", "xi32", "xsi8", "xbf16"):
        if s.endswith(e):
            return s[: -len(e)], e[1:]
    return s, ""


ELEM_MAP = {"f16": "f16", "u8": "ui8", "i32": "si32", "i64": "si64",
            "f32": "f32", "i8": "si8", "f64": "f64", "u4": "u4", "i4": "si4"}


def parse_ref(path):
    out = []
    for line in open(path, errors="replace"):
        m = REF_BUF.match(line)
        if m:
            stem, off, ty = m.groups()
            shape, elem = split_elem(norm_shape(ty))
            out.append((int(off), shape, elem, stem))
    return out


def parse_ours(path):
    out = []
    cur = None
    off = None
    for line in open(path, errors="replace"):
        m = OURS_BUF.match(line)
        if m:
            # a new record flushes the previous (back-to-back decls)
            if cur is not None and off is not None:
                out.append((off, cur[1], cur[2], cur[0]))
            loc, res = m.groups()
            fields = res.split("|")
            shape = norm_shape(fields[0]) if fields else "?"
            elem = (fields[2] or "").lower() if len(fields) > 2 else ""
            elem = ELEM_MAP.get(elem, elem)
            cur = (loc, shape, elem)
            off = None
            continue
        if cur is not None:
            if OURS_TOPLINE.match(line):
                if off is not None:
                    out.append((off, cur[1], cur[2], cur[0]))
                cur = None
                continue
            mo = OURS_OFF.match(line)
            if mo and off is None:
                off = int(mo.group(1))
    return out


def main():
    ref = parse_ref(REF)
    ours = parse_ours(OURS)
    print(f"REF  CMX DeclareBuffers: {len(ref)}")
    print(f"OURS CMX DeclareBuffers: {len(ours)}")
    # the multiset over (offset, shape, elem): the FA's allocation fingerprint
    rc = Counter((o, s, e) for o, s, e, _ in ref)
    oc = Counter((o, s, e) for o, s, e, _ in ours)
    deltas = []
    for key in set(rc) | set(oc):
        r, o = rc.get(key, 0), oc.get(key, 0)
        if r != o:
            deltas.append((r - o, r, o, key))
    deltas.sort(key=lambda d: d[3][0])
    print(f"(offset, shape, elem) delta rows: {len(deltas)}")
    for d, r, o, key in deltas[:60]:
        print(f"  {d:+d}  ref={r} ours={o}  offset={key[0]:>7}  shape={key[1]} {key[2]}")
    if len(deltas) > 60:
        print(f"  ... {len(deltas) - 60} more")


if __name__ == "__main__":
    main()
