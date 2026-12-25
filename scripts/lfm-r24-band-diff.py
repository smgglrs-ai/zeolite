#!/usr/bin/env python3
"""LFM round-24 — THE NCE→BT38 ORDER-BAND DIFF (the flip's entry-member
bracket).

Round 23 pinned the flip to the band between the IE-exit (op orders MATCH)
and BT38-entry (exec order diverges: ours [emb-read, conv.0-state-read,
emb-convert] vs the reference's [emb-read, emb-convert, conv.0-state-read],
3,888 non-monotonic pairings). This tool walks the band's BOUNDARY LADDER —
one (reference section, our dump) pair per boundary:

  1. NCE-exit        ref: <nce-bracket>.ir 'After ConvertIEToVPUNCE'
                     ours: ZEOLITE_DSIE_NCE_DUMP (ir_dump_block form)
  2. SHAVE-exit      ref: <shave-bracket>.ir 'After ConvertLayers2VPU'
                     ours: ZEOLITE_DSIE_SHAVE_DUMP (walk# form)
  3. DHW-exit        ref: r24-ref-band.ir 'Before OneShotBufferizeVPU2VPUIP'
                     ours: ZEOLITE_DSIE_DHW_EXIT_DUMP (walk# form)
  4. Bufferize-exit  ref: r24-ref-band.ir 'After OneShotBufferizeVPU2VPUIP'
                     ours: ZEOLITE_DSIE_BUFFERIZE_DUMP (ir_dump_block form)
  5. Tail-entry      ref: r24-ref-band.ir 'Before TileActShaveKernelTask'
                     ours: the bt0 dump
  6. BT38-entry      ref: r24-ref-band.ir 'Before WrapIntoAsyncRegions'
                     ours: the bt37 dump
  7. BT38-exit       ref: r24-ref-band.ir 'After WrapIntoAsyncRegions'
                     ours: the bt38 dump (the exec order)

Each side reduces to a (op_name, loc_stem) sequence in body order;
difflib aligns them. The FIRST boundary whose alignment is not fully
equal is the flip's entry bracket; the non-equal blocks name the class.

usage: lfm-r24-band-diff.py <ref.ir> <section> <ours.dump> [max-diff]
  <section> matches a substring of 'IR Dump <Before|After> <Name>' (the
  FIRST matching section wins; e.g. 'After ConvertIEToVPUNCE').
  <ours.dump> auto-detected: the ir_dump_block form ('<name> loc=[..]') or
  the walk# form ('walk#<i> <name> loc=<loc>').
"""
import re
import sys
from difflib import SequenceMatcher
from collections import Counter

REF_PATH = sys.argv[1]
SECTION = sys.argv[2]
OURS_PATH = sys.argv[3]
MAXDIFF = int(sys.argv[4]) if len(sys.argv) > 4 else 12

# the reference pretty-print: `%<stem> = <Dialect>.<Op>(...)` (result ops)
# — the section's body indent is derived from its 'func.func @main' header
# (see parse_ref).
REF_OP = re.compile(r"^ {2}%(\S+) = ((?:[A-Za-z][\w]*\.)+[A-Za-z]\w*)[\s({<]")
# our ir_dump_block form (top level only — depth>=1 lines carry indent)
OURS_IR = re.compile(r"^(\S+) loc=\[(.*?)\] res=\[")
# our walk# form (the loc can be EMPTY — `loc= res=[`)
OURS_WALK = re.compile(r"^walk#\s*\d+ (\S+) loc=(.*?) res=\[")
OUR_SKIP = {"func.func", "module"}


def stem(name):
    name = name.split(":")[0]
    return re.sub(r"_\d+$", "", name)


def stem_ours(name):
    # our locs are RAW (the '::' of ov_ext::linear is literal); only the
    # reference's %stems mangle ':'->3A and carry ':NNN' numbering — so the
    # ':'-split applies ONLY on the reference side.
    return re.sub(r"_\d+$", "", name)


def demangle(s):
    return s.replace("2F", "/").replace("3A", ":")


def parse_ref(path, section):
    """Parse ONE 'IR Dump <Before|After> <Name>' section's op sequence.

    Two dump shapes: the FUNC-pass sections (r19-bracket form and the
    r24 TileActShaveKernelTask/WrapIntoAsyncRegions captures: 'func.func
    @main' at column 0, body ops at 2-space) and the MODULE-pass sections
    (r24 OneShotBufferizeVPU2VPUIP captures: config.*/net.* ops at 2-space,
    '  func.func @main' at 2-space, body at 4-space). The parser anchors on
    the section's 'func.func @main' line (body indent = header indent + 2),
    collects until the next line at <= header indent, and never re-anchors.
    """
    ops = []
    want = False
    found = False
    anchored = False
    done = False
    body_re = None
    header_indent = 0
    sec_re = re.compile(r"^// -----// IR Dump (Before|After) (.*?) //-----")
    func_re = re.compile(r"^(\s*)func\.func @main")
    with open(path, errors="replace") as f:
        for line in f:
            m = sec_re.match(line)
            if m:
                header = f"{m.group(1)} {m.group(2)}"
                want = section in header
                if want:
                    found = True
                anchored = False
                done = False
                body_re = None
                continue
            if not want or done:
                continue
            if not anchored:
                fm = func_re.match(line)
                if fm:
                    header_indent = len(fm.group(1))
                    body_re = re.compile(
                        rf"^ {{{header_indent + 2}}}"
                        rf"(?:%(\S+) = )?((?:[A-Za-z][\w]*\.)+[A-Za-z]\w*)[\s({{<]"
                    )
                    anchored = True
                    continue
                continue
            # anchored: stop at the next top-level op (another func or a
            # module-level op at <= the header's indent)
            stripped = line.rstrip("\n")
            ind = len(stripped) - len(stripped.lstrip())
            if stripped.strip() and ind <= header_indent:
                if func_re.match(stripped):
                    done = True
                    continue
                if not body_re.match(stripped):
                    done = True
                    continue
            m = body_re.match(stripped)
            if m:
                if m.group(1):
                    ops.append((m.group(2), demangle(stem(m.group(1)))))
                else:
                    ops.append((m.group(2), ""))
    if not found:
        raise SystemExit(f"section '{section}' not found in {path}")
    return ops


def parse_ours(path):
    ops = []
    with open(path, errors="replace") as f:
        for line in f:
            m = OURS_IR.match(line)
            if m:
                if m.group(1) in OUR_SKIP:
                    continue
                ops.append((m.group(1), stem_ours(m.group(2))))
                continue
            m = OURS_WALK.match(line)
            if m:
                if m.group(1) in OUR_SKIP:
                    continue
                ops.append((m.group(1), stem_ours(m.group(2))))
    return ops


def main():
    ref = parse_ref(REF_PATH, SECTION)
    ours = parse_ours(OURS_PATH)
    print(f"REF  [{SECTION}]: {len(ref)} ops")
    print(f"OURS [{OURS_PATH.split('/')[-1]}]: {len(ours)} ops")
    rh = Counter(o[0] for o in ref)
    oh = Counter(o[0] for o in ours)
    hist_diff = {k for k in set(rh) | set(oh) if rh.get(k, 0) != oh.get(k, 0)}
    print(f"op-name histogram rows differing: {len(hist_diff)}"
          + (f" ({', '.join(sorted(hist_diff)[:8])})" if hist_diff else " — EXACT"))

    sm = SequenceMatcher(None, ref, ours, autojunk=False)
    blocks = sm.get_opcodes()
    neq = [b for b in blocks if b[0] != "equal"]
    eq_mass = sum(b[2] - b[1] for b in blocks if b[0] == "equal")
    print(f"alignment: {len(blocks)} blocks, {len(neq)} non-equal, "
          f"equal-mass {eq_mass}/{max(len(ref), len(ours))}")

    # THE ORDER-ONLY LENS (the loc-spelling noise removed): the op-NAME
    # sequences aligned. A real reorder = insert/delete blocks or
    # same-index replaces with DIFFERENT names; the loc-suffix noise
    # (the .target/.source/materializer chains) vanishes.
    sm2 = SequenceMatcher(None, [n for n, _ in ref], [n for n, _ in ours],
                          autojunk=False)
    blocks2 = sm2.get_opcodes()
    neq2 = [b for b in blocks2 if b[0] != "equal"]
    # position-aligned same-index replaces with different names
    idx_mismatch = 0
    for tag, i1, i2, j1, j2 in neq2:
        if tag == "replace" and (i2 - i1) == (j2 - j1):
            for k in range(i2 - i1):
                if ref[i1 + k][0] != ours[j1 + k][0]:
                    idx_mismatch += 1
    print(f"NAME-ONLY alignment: {len(blocks2)} blocks, {len(neq2)} non-equal; "
          f"same-index name mismatches: {idx_mismatch}")
    if not neq2 or all(
        b[0] == "replace" and (b[2] - b[1]) == (b[4] - b[3]) for b in neq2
    ) and idx_mismatch == 0:
        print("NAME ORDER MATCHES (position-for-position) — the flip is NOT "
              "yet present at this boundary")

    if not neq:
        print("ORDER MATCHES — the flip is NOT yet present at this boundary")
        return

    print("\n=== THE FIRST NON-EQUAL BLOCKS ===")
    shown = 0
    for tag, i1, i2, j1, j2 in neq:
        if shown >= MAXDIFF:
            break
        shown += 1
        print(f"\n--[{tag}] ref[{i1}:{i2}] ours[{j1}:{j2}]--")
        for k in range(i1, min(i2, i1 + 6)):
            print(f"  REF [{k}] {ref[k]}")
        for k in range(j1, min(j2, j1 + 6)):
            print(f"  OUR [{k}] {ours[k]}")

    print("\n=== THE DIVERGENCE CLASS ROLLUP ===")
    refmiss = Counter()
    ourextra = Counter()
    for tag, i1, i2, j1, j2 in neq:
        for k in range(i1, i2):
            refmiss[ref[k]] += 1
        for k in range(j1, j2):
            ourextra[ours[k]] += 1
    print(f"ref-only op instances: {sum(refmiss.values())}; "
          f"ours-only: {sum(ourextra.values())}")
    for (name, loc), n in refmiss.most_common(MAXDIFF):
        print(f"  REF-ONLY {n:4d} x {name} {loc[:90]}")
    for (name, loc), n in ourextra.most_common(MAXDIFF):
        print(f"  OUR-ONLY {n:4d} x {name} {loc[:90]}")


if __name__ == "__main__":
    main()
