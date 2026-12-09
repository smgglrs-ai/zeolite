#!/usr/bin/env python3
"""q3-seq-diff.py — the op-TYPE-SEQUENCE diff of our DHW-exit dump vs the
reference's OutlineEntireMainContent.AFTER dump (round 3, the -3 VPU.Copy
attribution instrument).

Round-3 finding: the (name,loc) multiset census at the DHW exit is
loc-skew-noisy (our loc spellings vs the ref SSA value names differ on
the as_convolution Copy population — the recorded lcast/reorder
loc-naming-skew class), but the CENSUS is exact except -3 VPU.Copy.
This script aligns the two op streams BY TYPE SEQUENCE (our walk#
order vs the ref dump's top-level op lines, 4-space indent, ops with
results via `= dialect.Op`), so pure insertions/deletions surface at
exact positions with ref context — dump-first attribution without the
loc key.

usage: q3-seq-diff.py OURS_DHW_EXIT_DUMP REF_OEMC_AFTER_IR [--context N]
"""
import re
import sys
from difflib import SequenceMatcher

OP_RE = re.compile(r"=\s+([A-Za-z_][\w.]*\.[A-Za-z_]\w*)[\s(<]")
BARE_RE = re.compile(r"^([A-Za-z_][\w.]*\.[A-Za-z_]\w*)[\s({<]")


def ours_sequence(path: str):
    seq = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            if not line.startswith("walk#"):
                continue
            m = re.match(r"walk# *\d+ (\S+) ", line)
            if m:
                seq.append(m.group(1))
    return seq


def ref_sequence(path: str):
    # top-level ops only: the module body is indented 4 spaces; nested
    # region ops indent deeper. Op lines either assign (`%x = OP ...`)
    # or start bare (`OP {`). Continuations indent deeper than 4.
    seq = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            if not line.startswith("    ") or line[4] == " ":
                continue
            s = line[4:]
            if s.startswith("//") or s.startswith("loc("):
                continue
            m = OP_RE.search(s)
            if m:
                seq.append(m.group(1))
                continue
            m = BARE_RE.match(s)
            if m and not s.startswith("%"):
                seq.append(m.group(1))
    return seq


def main() -> None:
    ours_path, ref_path = sys.argv[1], sys.argv[2]
    ctx = 3
    if "--context" in sys.argv:
        ctx = int(sys.argv[sys.argv.index("--context") + 1])
    a = ours_sequence(ours_path)
    b = ref_sequence(ref_path)
    print(f"ours {len(a)} ops, ref {len(b)} ops")
    sm = SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        print(f"\n== {tag}: ours[{i1}:{i2}] ref[{j1}:{j2}]")
        print(f"   ours: {a[max(0, i1 - ctx):i2 + ctx]}")
        print(f"   ref:  {b[max(0, j1 - ctx):j2 + ctx]}")


if __name__ == "__main__":
    main()
