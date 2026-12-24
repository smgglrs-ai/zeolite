#!/usr/bin/env python3
"""scripts/lfm-r17-final-diff.py — the LFM final-state task-population diff
(round 17, the convergence rounds' standing instrument).

Extracts the emitter-input task tables from BOTH final-state IR dumps —
the reference's own AFTER-only capture (r17-ref-final.ir, the pretty
print: one compile via scripts/lfm-bracket.sh with
LFM_BRACKET_ORDER=AFTER, LFM_BRACKET_FILTER=FindWlmEnqueueBarrier-
WithPages) and OUR walk's BT-99 dump (r17-ours-final, the compact
ZEOLITE_DSIE_BACKEND_IR_BT=99 form) — and diffs them per class:

  nce       (loc-base, task_type) -> count        (the invariant list)
  dpu       (loc-base) -> count                    (the variant list)
  dma       (loc-base, kind) -> count              (the DMA lists)
  barrier   count + the id histogram               (the managedBarrier band)

The reference's value names are DEMANGLED (2F->/ 3A->:) and the SSA-id
suffix (_NNNN) is stripped; our loc=[...] strings are used as-is (the
raw / :: spelling). Run via scripts/mem-gate.sh (both dumps are
multi-hundred-MB streams).
"""
import re
import sys
from collections import Counter

REF = sys.argv[1] if len(sys.argv) > 1 else None
OURS = sys.argv[2] if len(sys.argv) > 2 else None

# our nce_task_type ints -> the reference's nce_task_type enum spelling
TASK_TYPES = {0: "CONV", 1: "DWCONV", 2: "MAXPOOL", 3: "AVEPOOL", 4: "ELTWISE"}


def demangle(s):
    return s.replace("2F", "/").replace("3A", ":")


def base_name(s):
    """Strip the SSA-id suffix: ..._25693 -> ..._2569x (group by op site)."""
    return re.sub(r"_\d+$", "", s)


def parse_ref(path):
    nce = Counter()
    dpu = Counter()
    dma = Counter()
    barriers = 0
    task_type = None
    cur_nce_name = None
    in_nce = False
    for line in open(path, errors="replace"):
        # the NCE task head: %name_NNNN = VPUIP.NCEClusterTask ...
        m = re.search(r"%(\S+) = VPUIP\.NCEClusterTask", line)
        if m:
            cur_nce_name = base_name(demangle(m.group(1)))
            tm = re.search(r"task_type = #VPUIP\.nce_task_type<(\w+)>", line)
            task_type = tm.group(1) if tm else "?"
            nce[(cur_nce_name, task_type)] += 1
            in_nce = True
            continue
        if in_nce:
            dm = re.search(r"DPUTask \{", line)
            if dm:
                dpu[cur_nce_name] += 1
                continue
            if "PPE : {" in line or line.startswith("  }"):
                in_nce = False
            continue
        m = re.search(r"%(\S+) = VPUIP\.(NNDMA|ConvertDMA|PermuteDMA|GatherDMA|SyncDMA|ExpandDMA|PerAxisTileDMA|SpaceToDepthDMA|DepthToSpaceDMA|FetchDMA)", line)
        if m:
            dma[(base_name(demangle(m.group(1))), m.group(2))] += 1
            continue
        if "= VPURT.ConfigureBarrier" in line:
            barriers += 1
    return {"nce": nce, "dpu": dpu, "dma": dma, "barriers": barriers}


def parse_ours(path):
    nce = Counter()
    dpu = Counter()
    dma = Counter()
    barriers = 0
    cur_nce_name = None
    task_type = None
    in_nce = False
    for line in open(path, errors="replace"):
        m = re.match(r"\s*VPUIP\.NCEClusterTask loc=\[([^\]]*)\]", line)
        if m:
            cur_nce_name = m.group(1)
            in_nce = True
            task_type = None
            continue
        if in_nce:
            tm = re.match(r"\s*nce_task_type=(\d+)", line)
            if tm:
                task_type = TASK_TYPES.get(int(tm.group(1)), "?")
                nce[(cur_nce_name, task_type)] += 1
                continue
            dm = re.match(r"\s*VPUIP\.DPUTask loc=\[([^\]]*)\]", line)
            if dm:
                dpu[cur_nce_name] += 1
                continue
            if re.match(r"VPURT\.Task ", line) or re.match(r"\s*VPUIP\.(NNDMA|SW\.Kernel|FetchDMA)", line):
                in_nce = False
            continue
        m = re.match(r"\s*VPUIP\.(NNDMA|ConvertDMA|PermuteDMA|GatherDMA|SyncDMA|ExpandDMA|PerAxisTileDMA|SpaceToDepthDMA|DepthToSpaceDMA|FetchDMA) loc=\[([^\]]*)\]", line)
        if m:
            dma[(m.group(2), m.group(1))] += 1
            continue
        if re.match(r"VPURT\.ConfigureBarrier loc=", line):
            barriers += 1
    return {"nce": nce, "dpu": dpu, "dma": dma, "barriers": barriers}


def diff_class(name, a, b):
    keys = sorted(set(a) | set(b))
    rows = [(k, a.get(k, 0), b.get(k, 0)) for k in keys if a.get(k, 0) != b.get(k, 0)]
    if not rows:
        print(f"== {name}: IDENTICAL ({sum(a.values())} rows both sides)")
        return
    print(f"== {name}: {len(rows)} differing keys (ours {sum(a.values())} vs ref {sum(b.values())})")
    for k, x, y in rows[:60]:
        print(f"   {k!r:<90} ours {x:>4}  ref {y:>4}  delta {y - x:+d}")
    if len(rows) > 60:
        print(f"   ... {len(rows) - 60} more")


ref = parse_ref(REF)
ours = parse_ours(OURS)
print(f"barriers: ours {ours['barriers']}  ref {ref['barriers']}  delta {ref['barriers'] - ours['barries'] if False else ref['barriers'] - ours['barriers']:+d}")
print(f"nce tasks: ours {sum(ours['nce'].values())}  ref {sum(ref['nce'].values())}")
print(f"dpu variants: ours {sum(ours['dpu'].values())}  ref {sum(ref['dpu'].values())}")
print(f"dma tasks: ours {sum(ours['dma'].values())}  ref {sum(ref['dma'].values())}")
print()
diff_class("NCE invariants (loc, type)", ours["nce"], ref["nce"])
print()
diff_class("DPU variants (loc)", ours["dpu"], ref["dpu"])
print()
diff_class("DMA (loc, kind)", ours["dma"], ref["dma"])
