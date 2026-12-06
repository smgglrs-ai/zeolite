#!/usr/bin/env python3
"""ds36-cost-vector.py — extract the reference's pinned LLM VPUNN
cycle-cost vector from the reference's OWN FeasibleAllocation-entry IR
dump (scripts/ds-ie-probe.sh ORDER=BEFORE FeasibleAllocation): every
async.execute in net-func block order with (index, VPUIP.executor,
cycleCost, first-result SSA base = the loc-derived signature).

The libvpu_cost_model HONEST BOUNDARY (calculate_async_region_
cycle_cost.rs): the reference links a prebuilt closed cost-model
library; the LLM's per-exec costs are pinned from the reference's own
dump exactly as zdec13 pinned the zdec2 vector (704 execs). The
apply-guard surface: our FA-entry exec table
(ZEOLITE_DSIE_BACKEND_DUMP_BT=41, scripts/ds36-ours-fa-entry.sh) must
match position-for-position on (count, kind sequence) — the recorded
blocker is the Concat-branch exec-order rotation (737 kind-sequence
mismatches, see (j.41)).

usage: ds36-cost-vector.py <ref-fa-before.ir> <out.tsv>
"""
import re
import sys

EXEC_RE = re.compile(r'^\s*%([A-Za-z0-9_.]+?)(?:_\d+)?\s*,')
KIND_RE = re.compile(r'VPUIP\.executor = @(\w+)')
COST_RE = re.compile(r'cycleCost = (\d+)')


def main(dump, out_tsv):
    rows = []
    with open(dump, errors="replace") as f:
        for line in f:
            if "= async.execute" not in line or "cycleCost" not in line:
                continue
            mk, mc = KIND_RE.search(line), COST_RE.search(line)
            mres = EXEC_RE.match(line)
            assert mk and mc and mres, line[:150]
            base = re.sub(r'_\d+$', '', mres.group(1))
            rows.append((base, mk.group(1), int(mc.group(1))))
    with open(out_tsv, "w") as f:
        for i, (base, kind, cost) in enumerate(rows):
            f.write(f"{i}\t{kind}\t{cost}\t{base}\n")
    print(f"{len(rows)} execs -> {out_tsv}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
