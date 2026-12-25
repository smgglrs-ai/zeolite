#!/usr/bin/env python3
"""lfm-cost-vector.py — extract the reference's pinned LFM VPUNN
cycle-cost vector from the reference's OWN FeasibleAllocation-entry IR
dump (the r24-ref-async.ir Before FeasibleAllocation section, the
scripts/lfm-oracle.sh capture family): every async.execute in net-func
block order with (index, VPUIP.executor, cycleCost, first-result SSA
base = the loc-derived signature).

The libvpu_cost_model HONEST BOUNDARY (calculate_async_region_cycle_
cost.rs): the reference links a prebuilt closed cost-model library; the
LLM's per-exec costs are pinned from the reference's own dump exactly
as zdec13 pinned the zdec2 vector and q5/ds36 pinned the two LLM
vectors. The apply-guard surface: our FA-entry exec table must match
position-for-position on (count, kind sequence) — the LFM ROUND-30
root: ours carried NO cost arm at all (9,090 execs matched nothing),
so the scheduler ran under unit costs where the reference ran VPUNN —
the FA spill populations (ours 76 vs ref 53), the barrier band's +23
tasks, the CMX-address-coupled table merge sets and the armed-declined
pin all sit downstream of this vector.

usage: lfm-cost-vector.py <ref-fa-before.ir> <out.tsv>
"""
import re
import sys

SEC_RE = re.compile(r"^// -----// IR Dump Before FeasibleAllocation")
EXEC_RE = re.compile(r"^\s*%([A-Za-z0-9_.]+?)(?:_\d+)?\s*,")
KIND_RE = re.compile(r"VPUIP\.executor = @(\w+)")
COST_RE = re.compile(r"cycleCost = (\d+)")


def main(dump, out_tsv):
    rows = []
    in_sec = False
    with open(dump, errors="replace") as f:
        for line in f:
            m = SEC_RE.match(line)
            if m:
                in_sec = True
                continue
            if in_sec and line.startswith("// -----"):
                break
            if not in_sec:
                continue
            if "= async.execute" not in line or "cycleCost" not in line:
                continue
            mk, mc = KIND_RE.search(line), COST_RE.search(line)
            mres = EXEC_RE.match(line)
            assert mk and mc and mres, line[:150]
            base = re.sub(r"_\d+$", "", mres.group(1))
            rows.append((base, mk.group(1), int(mc.group(1))))
    with open(out_tsv, "w") as f:
        for i, (base, kind, cost) in enumerate(rows):
            f.write(f"{i}\t{kind}\t{cost}\t{base}\n")
    print(f"{len(rows)} execs -> {out_tsv}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
