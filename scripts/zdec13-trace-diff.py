#!/usr/bin/env python3
"""zdec13: normalize + diff our scheduler trace (ZDEC13_SCHED_TRACE)
against the reference's LOG_TRACE (feasible-memory-scheduler-allocator
lines). Ref alloc SSA names are mapped to alloc#ordinals by first
appearance; both sides' buffer labels reduced to dims; leading
indentation stripped; consecutive "N. Mark as alive" runs sorted (the
ref's DenseSet iteration order is not reproducible).
Usage: zdec13-trace-diff.py <ref.log> <ours.log> [context-lines]"""
import re
import sys

REF_ALLOC = re.compile(r"'%alloc(?:_\d+)? = memref\.alloc\(\) : memref<([0-9x]+x(?:si32|f16|si64|i64|f32|si8|i8))[^']*'")


def norm_ref(path):
    out = []
    for line in open(path):
        if "feasible-memory-scheduler-allocator]" not in line:
            continue
        m = re.search(r"\[feasible-memory-scheduler-allocator\]\s*(.*)$", line.rstrip("\n"))
        out.append(m.group(1).lstrip())
    return out


def ref_alloc_map(before_ir):
    """name → declaration-order ordinal, from the BEFORE dump's
    memref.alloc sequence."""
    src = open(before_ir).read()
    names = re.findall(r"(%alloc(?:_\d+)?) = memref\.alloc\(\)", src)
    seen = {}
    for n in names:
        if n not in seen:
            seen[n] = len(seen)
    return seen


def norm_ours(path):
    out = []
    for line in open(path):
        msg = line.rstrip("\n").lstrip()
        if msg.startswith("==="):
            out.append(msg)
            continue
        out.append(msg)
    return out


def sort_runs(lines):
    """sort consecutive Mark-as-alive runs (order-insensitive sets)."""
    res = []
    i = 0
    while i < len(lines):
        j = i
        while j < len(lines) and re.match(r"(\d+\. )?Mark as alive", lines[j]):
            j += 1
        if j > i:
            res.extend(sorted(lines[i:j]))
            i = j
        else:
            res.append(lines[i])
            i += 1
    return res


import os
_raw_ref = sort_runs(norm_ref(sys.argv[1]))
ref = [REF_ALLOC.sub(lambda m: "'buf<%s>'" % m.group(1), m) for m in _raw_ref]
ours = sort_runs(norm_ours(sys.argv[2]))

# split ours at the === markers: run1 = before "run 2" marker
runs = {}
cur = "run1"
seg = {cur: []}
for l in ours:
    if l.startswith("=== ZDEC13: run 2"):
        cur = "run2"
        seg[cur] = []
        continue
    seg.setdefault(cur, []).append(l)

# split ref at the second "Feasible Memory Scheduler init()"
idx = [i for i, l in enumerate(ref) if l == "Feasible Memory Scheduler init()"]
ref_run1 = ref[: idx[1]] if len(idx) > 1 else ref
ref_run2 = ref[idx[1]:] if len(idx) > 1 else []

import difflib
ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 3
print(f"ref run1: {len(ref_run1)} lines, ours run1: {len(seg['run1'])} lines")
d1 = list(difflib.unified_diff(ref_run1, seg["run1"], "ref-run1", "ours-run1", n=ctx, lineterm=""))
print("\n".join(d1[:200]))
print("==== run1 diff line count:", len(d1))
if "run2" in seg:
    print(f"ref run2: {len(ref_run2)} lines, ours run2: {len(seg['run2'])} lines")
    d2 = list(difflib.unified_diff(ref_run2, seg["run2"], "ref-run2", "ours-run2", n=ctx, lineterm=""))
    print("\n".join(d2[:400]))
    print("==== run2 diff line count:", len(d2))
