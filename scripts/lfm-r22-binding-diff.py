#!/usr/bin/env python3
"""LFM round-22 — THE BARRIER-BAND BINDING-TABLE DIFF (the r10 method).

Extracts the per-task barrier binding tables from BOTH grammars at a
backend boundary and diffs them:

  the reference's own section (scripts/lfm-bracket.sh product, the
  pretty print): barrier defs `%N = VPURT.DeclareVirtualBarrier`, tasks
  `VPURT.Task waits(%A, %B : !VPURT.Barrier) updates(%C : ...) {` with
  the inner op on the following line(s) — barrier identity = the
  DeclareVirtualBarrier IR order (the BarrierInfo index, the
  simulator's virtual barrier id).

  OUR walk's BT dump (scripts/lfm-ours-bracket.sh product, the compact
  form): `VPURT.Task loc=[..]` + `op{k}: <- DeclareVirtualBarrier#<dump
  ordinal>@..` operand lines + `operandSegmentSizes=[w, u, x]` (waits,
  updates, extra) — the producer dump ordinals map back through the
  DeclareVirtualBarrier walk to the BarrierInfo index.

Per task (matched by task INDEX in IR order, with the kind as the
identity check): the wait-barrier index list, the update-barrier index
list, and — for DMA tasks — the input memory kind (the DDR/CMX queue
classification, task.cpp:122-125 + ops_interfaces.cpp:534-551). Output:
the population histograms, the per-task mismatches, the class rollups.

usage: lfm-r22-binding-diff.py <ref-section.ir> <ours-bt.ir> [max-diff]
"""
import re
import sys
from collections import Counter

REF = sys.argv[1]
OURS = sys.argv[2]
MAXDIFF = int(sys.argv[3]) if len(sys.argv) > 3 else 40

REF_BAR = re.compile(r"^\s*%(\S+)\s*=\s*VPURT\.DeclareVirtualBarrier")
REF_TASK = re.compile(r"^\s*VPURT\.Task\s*(?:waits\(([^)]*)\))?\s*(?:updates\(([^)]*)\))?\s*(?:enqueueTarget\([^)]*\))?\s*\{")
REF_INNER = re.compile(r"VPUIP\.(NCEClusterTask|SW\.Kernel|NNDMA|FetchDMA|PermuteDMA|SyncDMA|ExpandDMA|ConvertDMA|Copy)\b")
REF_INPUTS = re.compile(r"inputs\((.*?)\) outputs\(")
REF_NAME = re.compile(r"%(\S+)\s*=")

OURS_TASK = re.compile(r"^VPURT\.Task loc=\[(.*?)\]")
OURS_SEG = re.compile(r"^  operandSegmentSizes=\[(\d+), (\d+)(?:, (\d+))?\]")
OURS_OPBAR = re.compile(r"^  op(\d+): <- DeclareVirtualBarrier#(\d+)@")
OURS_INNER = re.compile(r"^  VPUIP\.(\S+) loc=\[")
OURS_INNER_OP = re.compile(r"^    op0: <- \S+#\d+@(.*?) (.*)$")
# EVERY op record (any depth — ir_dump_block prints `pad<name> loc=[] res=[]`
# for every op; the dump's own ordinal counter walks them all)
OURS_OPREC = re.compile(r"^\s*(\S+) loc=\[.*\] res=\[.*\]")

KINDS = {
    "NCEClusterTask": "DPU", "SW.Kernel": "SHAVE_ACT", "NNDMA": "DMA_NN",
    "FetchDMA": "DMA_NN", "PermuteDMA": "DMA_NN", "SyncDMA": "DMA_NN",
    "ExpandDMA": "DMA_NN", "ConvertDMA": "DMA_NN", "Copy": "DMA_NN",
}


def ref_names(s):
    if not s:
        return []
    return [p.strip().lstrip("%").split(" : ")[0] for p in s.split(",") if p.strip()]


def parse_ref(path):
    bar_idx = {}
    tasks = []
    pending = None
    for line in open(path, errors="replace"):
        m = REF_BAR.match(line)
        if m:
            bar_idx[m.group(1)] = len(bar_idx)
            if pending is not None:
                # barrier defs are top-level; a pending task with its kind
                # already found but unterminated body would be malformed —
                # tasks never contain barrier defs
                pass
            continue
        m = REF_TASK.match(line)
        if m:
            if pending is not None and pending["kind"] != "?":
                tasks.append(pending)
            waits = [bar_idx[n] for n in ref_names(m.group(1)) if n in bar_idx]
            updates = [bar_idx[n] for n in ref_names(m.group(2)) if n in bar_idx]
            pending = {"waits": waits, "updates": updates, "kind": "?", "name": "", "mem": ""}
            continue
        if pending is None:
            continue
        if pending["kind"] == "?":
            k = REF_INNER.search(line)
            if k:
                pending["kind"] = KINDS.get(k.group(1), k.group(1))
                nm = REF_NAME.search(line)
                pending["name"] = demangle(nm.group(1)) if nm else ""
                ins = REF_INPUTS.search(line)
                if ins and "DMA" in pending["kind"]:
                    g = ins.group(1)
                    pending["mem"] = "CMX" if "@CMX_NN" in g else ("DDR" if "@DDR" in g else "")
        if line.rstrip() == "  }" and pending["kind"] != "?":
            tasks.append(pending)
            pending = None
    if pending is not None and pending["kind"] != "?":
        tasks.append(pending)
    return bar_idx, tasks


def demangle(s):
    return s.replace("2F", "/").replace("3A", ":")


def parse_ours(path):
    # pass 1: dump-ordinal -> barrier-index over the FULL op-record walk
    # (the dump's #N producer ordinals count every op at every depth)
    bar_ord = {}
    task_ords = []
    ord_n = 0
    with open(path, errors="replace") as f:
        for line in f:
            m = OURS_OPREC.match(line)
            if m:
                name = m.group(1)
                if name == "VPURT.DeclareVirtualBarrier":
                    bar_ord[ord_n] = len(bar_ord)
                elif name == "VPURT.Task":
                    task_ords.append(ord_n)
                ord_n += 1
    # pass 2: the task bodies
    tasks_by_ord = {}
    cur = None
    cur_ord = 0
    inner_mem = ""
    ord_n = 0
    with open(path, errors="replace") as f:
        for line in f:
            m = OURS_OPREC.match(line)
            if m is not None:
                if not line[0].isspace():  # a top-level op record
                    if cur is not None:
                        if cur["seg"] is None:
                            raise SystemExit(f"task @{cur_ord} has no operandSegmentSizes")
                        w, u = cur["seg"][0], cur["seg"][1]
                        for i in range(w + u):
                            prod_ord = cur["ops"].get(i)
                            b = bar_ord.get(prod_ord) if prod_ord is not None else None
                            if i < w:
                                if b is not None:
                                    cur["waits"].append(b)
                            elif b is not None:
                                cur["updates"].append(b)
                        if cur["kind"] == "DMA_NN":
                            cur["mem"] = inner_mem
                        tasks_by_ord[cur_ord] = cur
                        cur = None
                    tm = OURS_TASK.match(line)
                    if tm:
                        cur = {"loc": tm.group(1), "waits": [], "updates": [], "kind": "?",
                               "mem": "", "seg": None, "ops": {}}
                        cur_ord = ord_n
                        inner_mem = ""
                elif cur is not None and cur["kind"] == "?":
                    # the FIRST nested op record is the task's inner op
                    im = OURS_INNER.match(line)
                    if im:
                        cur["kind"] = KINDS.get(im.group(1), im.group(1))
                ord_n += 1
                continue
            if cur is None:
                continue
            m = OURS_INNER.match(line)
            if m and cur["kind"] == "?":
                cur["kind"] = KINDS.get(m.group(1), m.group(1))
                continue
            m = OURS_INNER_OP.match(line)
            if m and cur["kind"] == "DMA_NN" and inner_mem == "":
                # the type tail `[shape]|[order]|[elem]|[mem]` — the mem is
                # the last pipe field
                inner_mem = m.group(2).split("|")[-1].strip()
                continue
            m = OURS_OPBAR.match(line)
            if m:
                cur["ops"][int(m.group(1))] = int(m.group(2))
                continue
            m = OURS_SEG.match(line)
            if m and cur["seg"] is None:
                cur["seg"] = (int(m.group(1)), int(m.group(2)))
                continue
    tasks = [tasks_by_ord[o] for o in task_ords if o in tasks_by_ord]
    return bar_ord, tasks


def main():
    ref_bars, ref_tasks = parse_ref(REF)
    our_bars, our_tasks = parse_ours(OURS)
    print(f"REF : {len(ref_bars)} barriers, {len(ref_tasks)} tasks")
    print(f"OURS: {len(our_bars)} barriers, {len(our_tasks)} tasks")
    def norm_mem(m):
        # both grammars' DMA-input mem kinds, normalized: the reference's
        # `[@CMX_NN, 0]` -> CMX, `@DDR` -> DDR; OURS' type field `CMX_NN` ->
        # CMX, `DDR` -> DDR; the reference's BARE memref (the const reads)
        # classifies DDR (the default memory kind — the sim trace's own
        # queue arithmetic proves it: 4,045-4,047 DDR = 793 explicit +
        # ~3,252 bare)
        if "CMX" in m:
            return "CMX"
        return "DDR"

    rh = Counter((t["kind"], norm_mem(t["mem"])) for t in ref_tasks)
    oh = Counter((t["kind"], norm_mem(t["mem"])) for t in our_tasks)
    print("REF  kind/mem histogram:", dict(sorted(rh.items(), key=str)))
    print("OURS kind/mem histogram:", dict(sorted(oh.items(), key=str)))

    n = min(len(ref_tasks), len(our_tasks))
    mismatch = []
    kind_mismatch = 0
    for i in range(n):
        r, o = ref_tasks[i], our_tasks[i]
        if r["kind"] != o["kind"]:
            kind_mismatch += 1
        if r["kind"] != o["kind"] or sorted(r["waits"]) != sorted(o["waits"]) or \
                sorted(r["updates"]) != sorted(o["updates"]) or \
                norm_mem(r["mem"]) != norm_mem(o["mem"]):
            mismatch.append(i)
    print(f"kind mismatches: {kind_mismatch}; binding/mem mismatches over the first {n} tasks: {len(mismatch)}")
    print("NOTE: the positional tables assume the task ORDER matches — on a")
    print("      divergent order use the kind/mem histograms (order-free).")
    for i in mismatch[:MAXDIFF]:
        r, o = ref_tasks[i], our_tasks[i]
        print(f"  task[{i}]: REF kind={r['kind']} name={r['name'][:70]!r} mem={norm_mem(r['mem'])} "
              f"waits={sorted(r['waits'])} updates={sorted(r['updates'])}")
        print(f"          OURS kind={o['kind']} loc={o['loc'][:70]!r} mem={norm_mem(o['mem'])} "
              f"waits={sorted(o['waits'])} updates={sorted(o['updates'])}")
    if len(mismatch) > MAXDIFF:
        print(f"  ... {len(mismatch) - MAXDIFF} more")


if __name__ == "__main__":
    main()
