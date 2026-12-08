#!/usr/bin/env python3
"""scripts/ds50-ce-replay.py — replay the reference's control-edge generation
over its own catb dump: per-op CMX ranges in schedule order, the overlap
partners of the BitwiseAnd mask DMA, and the generated edges."""
import re
import sys
from collections import defaultdict

PATH = __import__("os").path.expanduser(
    "~/.cache/zeolite/refdump/ds-ie/ds50-catb-BEFORE.ir")

ELEM = {"i8": 1, "i1": 1, "ui8": 1, "si8": 1, "f16": 2, "bf16": 2,
        "si32": 4, "i32": 4, "ui32": 4, "f32": 4, "si64": 8, "i64": 8,
        "ui64": 8, "f64": 8}


def memref_size(ty):
    m = re.match(r"memref<([0-9x]*)x?([a-z][a-z0-9]*)", ty)
    if not m:
        return None
    dims = [int(x) for x in m.group(1).split("x") if x] or [1]
    et = m.group(2)
    if et not in ELEM:
        return None
    n = 1
    for d in dims:
        n *= d
    return n * ELEM[et]


def parse(path):
    bufs = {}
    execs = []
    lines = open(path, errors="replace").readlines()
    i = 0
    cur = None
    for i, line in enumerate(lines):
        m = re.match(r"\s*%([A-Za-z0-9_.]+) = VPURT\.DeclareBuffer <(CMX_NN|DDR)> \[\d+\] <(\d+)> -> (memref<[^>]+>)", line)
        if m:
            bufs[m.group(1)] = (m.group(2), int(m.group(3)), m.group(4))
            continue
        m = re.match(r"\s*%([A-Za-z0-9_.]+?)_\d+(?::\d+)?(?:, %[A-Za-z0-9_.]+?_\d+(?::\d+)?)? = async\.execute", line)
        if m:
            idx = re.search(r'"async-deps-index" = (\d+)', line)
            cb = re.search(r"cycleBegin = (\d+)", line)
            cur = {"name": m.group(1), "idx": int(idx.group(1)) if idx else -1,
                   "cb": int(cb.group(1)) if cb else -1, "ins": set(), "outs": set()}
            execs.append(cur)
            continue
        if cur is not None:
            # inner op operands: inputs(...) outputs(...)
            for mm in re.finditer(r"inputs\((%[A-Za-z0-9_.]+)", line):
                cur["ins"].add(mm.group(1)[1:])
            for mm in re.finditer(r"outputs\((%[A-Za-z0-9_.]+)", line):
                cur["outs"].add(mm.group(1)[1:])
            if line.startswith("  }"):
                cur = None
    return bufs, execs


def main():
    lo = int(sys.argv[1]) if len(sys.argv) > 1 else 175
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    bufs, execs = parse(PATH)
    print(f"{len(bufs)} buffers, {len(execs)} execs")
    # resolve each exec's io to CMX ranges
    def ranges(op):
        rr = []
        for kind, vals in (("in", op["ins"]), ("out", op["outs"])):
            for v in vals:
                if v in bufs:
                    mem, off, ty = bufs[v]
                    sz = memref_size(ty)
                    if mem == "CMX_NN" and sz:
                        rr.append((kind, v, off, off + sz - 1))
        return rr
    for k, op in enumerate(execs):
        if not (lo <= k <= hi):
            continue
        rr = ranges(op)
        mark = " <<<<" if "BitwiseAnd" in op["name"] and op["idx"] == 188 else ""
        print(f"[{k}] idx={op['idx']} cb={op['cb']} {op['name'][:60]}{mark}")
        for kind, v, b, e in rr:
            hit = "  ***OVERLAP-101376***" if b <= 102527 and e >= 101376 and not (b >= 1418000) else ""
            print(f"      {kind} {v[:70]:<70} [{b}, {e}]{hit}")


if __name__ == "__main__":
    main()
