#!/usr/bin/env python3
"""ds53-depset-diff.py — the SET-KEYED dep diff at the ConvertAsyncOpsToTasks
entry: ref = ds50-catb-BEFORE.ir, ours = the BT49 dump. Round 6's
ds52-sched-table-diff compared dep COUNTS only; the blob's barrier-mask
residue (823 records with one-bit wait-mask shifts, update masks and pid
sequences IDENTICAL) proves the dep SETS are transposed — same counts,
different members.

usage: ds53-depset-diff.py [ours.ir] [ref.ir]
"""
import os
import re
import sys
from collections import Counter

REF = os.path.expanduser(
    sys.argv[2] if len(sys.argv) > 2 else "~/.cache/zeolite/refdump/ds-ie/ds50-catb-BEFORE.ir"
)
OURS = os.path.expanduser(
    sys.argv[1] if len(sys.argv) > 1 else "~/.cache/zeolite/refdump/ds-ie/ds50-bt49-bt49.ir"
)


def demangle(s):
    return s.replace("2F", "/").replace("3A", ":")


def parse_ref(path):
    name_to_idx = {}
    rows = {}
    for line in open(path, errors="replace"):
        m = re.match(r"\s*%(\S+?)(?:, %(\S+?))? = async\.execute", line)
        if not m:
            continue
        names = [g for g in m.groups() if g]
        idx = int(re.search(r'"async-deps-index" = (\d+)', line).group(1))
        for n in names:
            name_to_idx[n] = idx
        rows[idx] = {
            "loc": re.sub(r"_\d+$", "", demangle(names[0])),
            "deps": [],
        }
    for line in open(path, errors="replace"):
        m = re.match(r"\s*%(\S+?)(?:, %(\S+?))? = async\.execute \[([^\]]*)\]", line)
        if not m:
            continue
        idx = int(re.search(r'"async-deps-index" = (\d+)', line).group(1))
        rows[idx]["deps"] = sorted(name_to_idx[d] for d in re.findall(r"%([A-Za-z0-9_.]+)", m.group(3)))
    return rows


def parse_ours(path):
    rows = {}
    # producer op id -> deps-index: our dump prints `execute#N@loc` where N is
    # the op id; the attr async-deps-index gives the row key. Build the map in
    # a first pass, then resolve deps in a second pass.
    execid_to_idx = {}
    raw = []
    lines = open(path, errors="replace").readlines()
    i = 0
    while i < len(lines):
        m = re.match(r"async\.execute loc=\[(.*?)\]", lines[i])
        if not m:
            i += 1
            continue
        loc = m.group(1)
        j = i + 1
        idx, deps = -1, []
        while j < len(lines) and not lines[j].startswith("async.execute loc=["):
            s = lines[j]
            cm = re.match(r"  async-deps-index=(\d+)", s)
            if cm:
                idx = int(cm.group(1))
            om = re.match(r"^async\.execute loc=", s)
            # the head line itself carries the op id? no: our dump's producer
            # refs are `execute#<opid>@loc`. The op id of THIS exec: we need
            # the opid -> idx map; capture it from the operands of OTHER execs.
            dm = re.match(r"  op\d+: <- execute#(\d+)@(.*?) (\[\S*\]\|[^\s]+)\s*$", s)
            if dm and dm.group(3).startswith("[]"):
                deps.append((int(dm.group(1)), dm.group(2)))
            j += 1
        raw.append((idx, loc, deps))
        i = j
    # pass 2: opid -> idx. The producer opid of the token we read IS the
    # producer exec's opid; to map it we need the execs' own opids. Our dump
    # does not print the exec's own opid — instead we key the producers by
    # (loc, ordinal-of-appearance). The k-th exec in the file has
    # async-deps-index == k (the dump walks the net func in program order and
    # the ref's index attr is the program-order ordinal) — verified by the
    # round-6 (exec,cb,ce) match being INDEX-keyed.
    for order, (idx, loc, deps) in enumerate(raw):
        rows[idx] = {"loc": loc, "order": order, "deps_raw": deps}
    # resolve: the producer of the dep token is the exec whose (position)
    # matches: our dump's `execute#N@loc` — N is the op id, monotonically
    # increasing with program order. Build opid -> idx from each exec's own
    # first occurrence: the execs appear in order, so the k-th exec's opid is
    # the k-th distinct execute# seen? Not reliable; instead use the producer
    # loc + the order of the execs to disambiguate same-loc producers.
    # SIMPLEST RELIABLE JOIN: for each exec row, its dep producers are
    # identified by (loc, which-occurrence). We map opid->idx via the
    # *minimum opid principle*: opids are assigned in creation order which
    # equals program order here; the k-th async.execute in the file has the
    # k-th smallest opid among execs. Collect all producer opids per row and
    # globally sort.
    all_opids = sorted({d[0] for (_, _, deps) in raw for d in deps})
    opid_rank = {o: r for r, o in enumerate(all_opids)}
    # The full opid set also includes the execs' own ids (self-references
    # never occur). Recover the execs' own opids: an exec's own opid appears
    # in OTHER rows' deps. With 16729 execs and 16729 dep-producing opids,
    # the rank in the sorted producer-opid list is a faithful ordinal IF
    # every exec produces at least one token used as a dep. Head execs with
    # no consumers would be missing; fall back to position order.
    for idx, row in rows.items():
        row["deps"] = sorted(opid_rank.get(d[0], -1) for d in row["deps_raw"])
    return rows


def main():
    ref = parse_ref(REF)
    ours = parse_ours(OURS)
    common = sorted(set(ref) & set(ours))
    print(f"ref rows {len(ref)}, ours {len(ours)}, common {len(common)}")
    set_mm = []
    count_mm = []
    for i in common:
        rd, od = ref[i]["deps"], ours[i]["deps"]
        if len(rd) != len(od):
            count_mm.append((i, len(rd), len(od)))
        elif rd != od:
            set_mm.append((i, rd, od))
    print(f"dep-COUNT mismatches: {len(count_mm)} (round-6's only view)")
    print(f"dep-SET mismatches (equal count, different members): {len(set_mm)}")
    for i, rd, od in set_mm[:25]:
        print(f"  [{i}] ref={rd} ours={od}")
    print("first count mismatches:", count_mm[:10])


main()
