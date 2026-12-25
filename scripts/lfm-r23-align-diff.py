#!/usr/bin/env python3
"""LFM round-23 — THE STRUCTURAL EXEC ALIGNMENT + THE DEPS-WIRING DIFF.

The first exec-diff (lfm-r23-exec-diff.py) exposed the matching problem:
the two grammars' exec identity fields do NOT bridge — the reference's
exec names derive from the LAYER-op locs (the vpux name assignment), OURS
carry the marshalling-chain locs (converted_to_i32.input-0-CMX, .fused_dma,
.reorder_0.memperm_NNNN) — the same op, different loc stamping. This tool
aligns the two exec sequences STRUCTURALLY and diffs the deps wiring
through the alignment:

  per-exec signature = (executor, inner-op kind sequence, the result type,
                        the body-operand type multiset) with the types
                        normalized (shape, permutation, elem, mem).

Outputs:
  1. the alignment blocks: the matched pairs, the replaced (order-swap)
     windows, the ref-only execs (the -2 class) and the ours-only execs;
  2. for the matched pairs: the DEPS-WIRING diff mapped through the
     alignment — the one-fewer-dep classes and WHAT the missing
     producers are (the ~550 class's ground truth);
  3. the histogram of dep counts (the deps-map input) each side.

usage: lfm-r23-align-diff.py <ref.ir> <before|after> <ours-bt.ir> [max-diff]
"""
import re
import sys
from collections import Counter
from difflib import SequenceMatcher

REF_PATH = sys.argv[1]
REF_SECTION = sys.argv[2]  # before | after
OURS_PATH = sys.argv[3]
MAXDIFF = int(sys.argv[4]) if len(sys.argv) > 4 else 25

REF_EXEC_TAIL = re.compile(r"^  (?:%\S+(?:, %\S+)*) = async\.execute")
REF_INDEX = re.compile(r'"async-deps-index" = (\d+) : i64')
REF_EXECUTOR = re.compile(r"VPUIP\.executor = @(\S+?),")
REF_INNER = re.compile(r"^    %\S+ = VPUIP\.(\S+?)[ <]")
REF_CLOSE = re.compile(r"^  \}$")
REF_MEMREF = re.compile(
    r"memref<([\dx\-]+)x(s?i\d+|f\d+|ui\d+)(?:, \{order = affine_map<"
    r"\(([^)]*)\) -> \(([^)]*)\>\}>)?(?:, \[(@\w+), \d+\])?>"
)
REF_VALUE = re.compile(r"!async\.value<(memref<.*?>>)")

OURS_OPREC = re.compile(r"^\s*(\S+) loc=\[.*\] res=\[")
OURS_TOPREC = re.compile(r"^(\S+) loc=\[(.*?)\] res=\[(.*)\]$")
OURS_OPERAND = re.compile(r"^  op(\d+): <- (\S+)#(\d+)@(\S*) (.*)$")
OURS_SEG = re.compile(r"^  async-deps-count=(\d+)")
OURS_INDEX = re.compile(r"^  async-deps-index=(\d+)")
OURS_EXECUTOR = re.compile(r'^  VPUIP\.executor="([^"]*)"')
OURS_TYPE = re.compile(
    r"\[([^\]]*)\]\|\[([^\]]*)\]\|(\w+)\|(\w+)(?:\|(.*))?$"
)

ARG_SHAPES = {
    # the func args (the shape+elem uniquely identify them on this graph)
    ("1x1", "si64"): "input_ids",
    ("1x1152", "si64"): "attention_mask",
}


def demangle(s):
    return s.replace("2F", "/").replace("3A", ":")


def stem_of(name):
    name = name.split(":")[0]
    return re.sub(r"_\d+$", "", name)


def bare(name):
    return name.split("#")[0]


def _canon_elem(elem):
    # mlir's bare i64 IS si64; ours u8 == ref ui8 — normalize to the ref
    if elem.startswith("s") and elem[1:].startswith(("i", "f")):
        elem = elem[1:]
    m = re.match(r"u(\d+)$", elem)
    if m:
        elem = "ui" + m.group(1)
    return elem


def _canon_mem(mem):
    return mem.lstrip("@")


def ref_type(t):
    """memref<...> -> (shape, perm, elem, mem); permissive: the order map,
    strides, and the bracketed cluster forms all reduce to the same tuple
    (strides dropped — OUR res types never carry them)."""
    m = re.match(r"memref<([\dx\-]+)x(s?i\d+|f\d+|ui\d+)", t)
    if not m:
        return t
    shape = tuple(int(x) for x in m.group(1).split("x"))
    elem = _canon_elem(m.group(2))
    pm = re.search(r"-> \(([^)]*)\)", t)
    perm = tuple(int(d.strip()[1:]) for d in pm.group(1).split(",")) if pm else None
    mems = re.findall(r"@\w+", t)
    mem = _canon_mem(mems[-1]) if mems else "DDR"
    if perm == tuple(range(len(shape))):
        perm = None  # the identity = the no-order spelling
    return (shape, perm, elem, mem)


def our_type(t):
    """[1, 1, 2048, 3]|[Dim(0), Dim(1), Dim(2), Dim(3)]|F16|CMX_NN|- -> a tuple."""
    m = OURS_TYPE.match(t.strip())
    if not m:
        return t
    shape = tuple(int(x) for x in m.group(1).replace(" ", "").split(",") if x)
    dims = re.findall(r"Dim\((\d+)\)", m.group(2))
    perm = tuple(int(d) for d in dims) if dims else None
    elem = _canon_elem(m.group(3).lower())
    mem = _canon_mem(m.group(4))
    if perm == tuple(range(len(shape))):
        perm = None  # the identity = the ref's no-order spelling
    return (shape, perm, elem, mem)


def parse_ref_section(path, section):
    want_before = section == "before"
    in_section = False
    execs = []
    value_to_exec = {}
    hdr = []
    with open(path, errors="replace") as f:
        lines = f.readlines()
    start = 0
    for i, line in enumerate(lines):
        if line.startswith("// -----// IR Dump "):
            if (" Before " in line) == want_before:
                start = i + 1
                break
    end = len(lines)
    for i in range(start, len(lines)):
        if lines[i].startswith("// -----// IR Dump"):
            end = i
            break
    cur = None
    buf_loc = {}
    for i in range(start, end):
        line = lines[i]
        bm = re.match(r"^  (%\S+) = VPURT\.DeclareBuffer", line)
        if bm is not None:
            # key by the demangled STEM: mlir's name assignment gives the
            # FIRST value the bare form and later ones _NNNN — both forms
            # refer to the same buffer layer
            buf_loc[demangle(stem_of(bm.group(1))).lstrip("%")] = \
                demangle(stem_of(bm.group(1))).lstrip("%")
        sm = re.match(r"^  (%\S+) = VPUIP\.StaticAlloc", line)
        if sm is not None:
            buf_loc[demangle(stem_of(sm.group(1))).lstrip("%")] = \
                demangle(stem_of(sm.group(1))).lstrip("%")
        m = REF_EXEC_TAIL.match(line)
        if m is not None:
            results = [r.strip().split(":")[0]
                       for r in m.group(0).split(" = ")[0].split(", ")]
            idx_m = REF_INDEX.search(line)
            ex_m = REF_EXECUTOR.search(line)
            locs = [demangle(stem_of(r.lstrip("%"))) for r in results]
            cur = {
                "results": results,
                "index": int(idx_m.group(1)) if idx_m else None,
                "executor": ex_m.group(1) if ex_m else "?",
                "loc": locs[0] if locs else "",
                "pos": len(execs),
                "inner": [],
                "write": [],
                "line": line.rstrip("\n"),
            }
            for r in results:
                value_to_exec[r.split(":")[0]] = cur
            hdr.append(cur)
            execs.append(cur)
            continue
        if cur is None:
            continue
        im = REF_INNER.match(line)
        if im is not None:
            cur["inner"].append(im.group(1))
            # the inner op's output operands = the write targets
            om = re.search(r"outputs\(([^)]*)\)", line)
            if om:
                cur["write"] = re.findall(r"%\S+", om.group(1))
            continue
        if REF_CLOSE.match(line):
            cur = None
    # resolve the write refs to the buffer stems
    for e in execs:
        e["write_stems"] = sorted(
            buf_loc.get(demangle(stem_of(bare(w))).lstrip("%"),
                        demangle(stem_of(w)).lstrip("%"))
            for w in e["write"]
        )
    # the operand refs + the result/body types from each header
    for e in execs:
        line = e["line"]
        # strip the body-operand group (balanced parens) so the arrow types
        # are isolated (the body operand list ALSO carries !async.value<...>
        # types — the earlier all-matches form conflated them)
        exec_at = line.find("async.execute ")
        after = line[exec_at + len("async.execute "):]
        if after.startswith("["):
            depth = 0
            for i, ch in enumerate(after):
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        after = after[i + 1:]
                        break
        after = after.lstrip()
        if after.startswith("("):
            depth = 0
            for i, ch in enumerate(after):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        after = after[i + 1:]
                        break
        after = after.lstrip()
        # `after` now starts with " -> TYPES..." or " TYPES..." (no-op
        # operands form) — up to " attributes {"
        after = after.split(" attributes {", 1)[0]
        arrow = after
        if arrow.startswith(" -> "):
            arrow = arrow[4:]
        dm = None
        if after.startswith(" -> "):
            dm = re.search(
                r"^ -> ((?:!async\.value<memref<.*?>>)(?:, !async\.value<memref<.*?>>)*)",
                after)
        body = []
        deps = []
        bm = re.search(r"async\.execute(?: \[([^\]]*)\])?(?: \((.*?)\) -> )?", line)
        if bm.group(1):
            deps = [d.strip() for d in bm.group(1).split(",") if d.strip()]
        if bm.group(2):
            for part in re.finditer(
                    r"(%\S+) as %\S+: !async\.value<(memref<.*?>>)", bm.group(2)):
                body.append((part.group(1), ref_type(part.group(2))))
        e["res_types"] = [
            ref_type(t) for t in re.findall(r"!async\.value<(memref<.*?>>)", arrow)]
        e["dep_refs"] = deps
        e["body_refs"] = [b[0] for b in body]
        e["body_types"] = [b[1] for b in body]
        e["deps"] = [value_to_exec[bare(d)]["pos"] for d in deps]
        e["body_deps"] = [value_to_exec[bare(b)]["pos"] for b in e["body_refs"]]
        e.pop("line", None)
        e.pop("results", None)
    return execs


def parse_ours(path):
    execs = []
    ord_to_exec = {}
    cur = None
    ord_n = 0
    with open(path, errors="replace") as f:
        for line in f:
            m = OURS_OPREC.match(line)
            if m is None:
                if cur is not None:
                    mi = OURS_INDEX.match(line)
                    if mi:
                        cur["index"] = int(mi.group(1))
                        continue
                    me = OURS_EXECUTOR.match(line)
                    if me:
                        cur["executor"] = me.group(1)
                        continue
                    ms = OURS_SEG.match(line)
                    if ms:
                        cur["seg"] = int(ms.group(1))
                        continue
                    mo = OURS_OPERAND.match(line)
                    if mo:
                        cur["ops"][int(mo.group(1))] = (
                            mo.group(2), int(mo.group(3)), mo.group(5))
                        continue
                    # the BODY ops' operand lines (pad-4): the LAST operand
                    # of the LAST body op = the write target (any producer
                    # kind — the loc carries the layer identity)
                    bo = re.match(r"^    op\d+: <- (\S+)#\d+@(\S*)", line)
                    if bo and cur["body_writes"]:
                        cur["body_writes"][-1].append(bo.group(2))
                continue
            if not line[0].isspace():
                if cur is not None:
                    execs.append(cur)
                    cur = None
                tm = OURS_TOPREC.match(line)
                if tm and tm.group(1) == "async.execute":
                    cur = {
                        "loc": tm.group(2),
                        "executor": "?",
                        "index": None,
                        "ops": {},
                        "seg": None,
                        "pos": len(execs),
                        "ord": ord_n,
                        "inner": [],
                        "res_types": [],
                        "write_stems": [],
                        "body_writes": [],
                    }
                    ord_to_exec[ord_n] = cur
            else:
                if cur is not None and line.startswith("  ") and \
                        not line.startswith("   "):
                    # the exec's direct body ops (depth-1 records)
                    nm = re.match(r"^  (\S+) loc=", line)
                    if nm and nm.group(1).startswith("VPUIP."):
                        cur["inner"].append(nm.group(1)[6:])
                        cur["body_writes"].append([])
            ord_n += 1
    if cur is not None:
        execs.append(cur)

    for e in execs:
        # the res types from the op record line (parse from the raw dump is
        # done above? no — capture at the TOPREC match). Re-read: the res
        # list is on the op line itself; OURS_TOPREC group(3) is the res.
        pass

    # second pass for the res types (the op line's res=[...] list)
    ord_n = 0
    cur = None
    with open(path, errors="replace") as f:
        for line in f:
            m = OURS_OPREC.match(line)
            if m is None:
                continue
            if not line[0].isspace():
                tm = OURS_TOPREC.match(line)
                if tm and tm.group(1) == "async.execute":
                    cur = ord_to_exec.get(ord_n)
                    # group(3) is already the res-list CONTENT (the list
                    # brackets are consumed by the regex itself)
                    inner = tm.group(3)
                    parts = []
                    depth = 0
                    buf = ""
                    for ch in inner:
                        if ch == "[":
                            depth += 1
                        elif ch == "]":
                            depth -= 1
                        if ch == "," and depth == 0:
                            parts.append(buf)
                            buf = ""
                        else:
                            buf += ch
                    if buf:
                        parts.append(buf)
                    types = [our_type(p) for p in parts if p.strip()]
                    # drop the TOKEN result (the first; the ref's
                    # printOptionalArrowTypeList drops it too)
                    if types and types[0] == ((), (0,), "i32", "DDR"):
                        types = types[1:]
                    cur["res_types"] = types
            ord_n += 1

    for e in execs:
        # our substrate's async-deps-count = the LEADING token-dep operand
        # count (feasible_memory_scheduler_spilling.rs:67 — the ExecuteOp
        # getBodyOperands convention); the rest are body operands
        w = e["seg"] if e["seg"] is not None else 0
        # the write target: the LAST operand of the LAST body op (the
        # output side for DMA/NCE/SW ops — one write key)
        last_writes = e["body_writes"][-1] if e["body_writes"] else []
        e["write_stems"] = sorted(
            [last_writes[-1]] if last_writes else [])
        e.pop("body_writes", None)
        deps, body, body_types = [], [], []
        for i, (pname, pord, ptype) in sorted(e["ops"].items()):
            prod = ord_to_exec.get(pord)
            ty = our_type(ptype)
            if i < w:
                deps.append(prod["pos"] if prod else -1)
            else:
                body.append(prod["pos"] if prod else -1)
                body_types.append(ty)
        e["deps"] = deps
        e["body_deps"] = body
        e["body_types"] = body_types
        e.pop("ops", None)
    return execs


def signature(e, side):
    # the dep/body operand SPLIT is a print-form difference (the ref's DPU
    # execs capture outer values directly; ours materialize them as body
    # operands — the operand COUNT then differs legitimately) — the
    # signature carries the INNER-op multiSET (sorted — the body-op
    # order differs) + the res types + the executor (+ the WRITE TARGETS
    # under --writes: the output-buffer identity — the layer discriminator;
    # OFF by default: our buffer locs carry the chain suffixes and do not
    # bridge the reference's plain layer locs). 'ViewOp'/'View' are the
    # same op under two print names.
    inner = tuple(sorted(k.replace("ViewOp", "View") for k in e["inner"]))
    res = e.get("res_types") or []
    base = (
        e["executor"],
        inner,
        tuple(sorted(str(r) for r in res)),
    )
    if "--writes" in sys.argv:
        return base + (tuple(sorted(e.get("write_stems") or [])),)
    return base


def main():
    ref = parse_ref_section(REF_PATH, REF_SECTION)
    ours = parse_ours(OURS_PATH)
    print(f"REF [{REF_SECTION}] : {len(ref)} execs")
    print(f"OURS               : {len(ours)} execs")

    rsig = [signature(e, "ref") for e in ref]
    osig = [signature(e, "ours") for e in ours]
    rgroups = {}
    for i, s in enumerate(rsig):
        rgroups.setdefault(s, []).append(i)
    ogroups = {}
    for j, s in enumerate(osig):
        ogroups.setdefault(s, []).append(j)

    print(f"signature classes: {len(rgroups)} ref / {len(ogroups)} ours")
    common = set(rgroups) & set(ogroups)
    print(f"common classes: {len(common)}; "
          f"ref-only classes: {len(set(rgroups) - set(ogroups))}; "
          f"ours-only classes: {len(set(ogroups) - set(rgroups))}")

    # ---- the class-count mismatches (the structural divergences) ----
    print("\n=== THE CLASS-COUNT MISMATCHES (the -2 class's home) ===")
    mism = []
    for s in common:
        if len(rgroups[s]) != len(ogroups[s]):
            mism.append((s, len(rgroups[s]), len(ogroups[s])))
    mism.sort(key=lambda x: -abs(x[1] - x[2]))
    for s, rn, on in mism[:MAXDIFF]:
        print(f"  ref {rn} vs ours {on}: {s[0]} inner={s[1]}")
        print(f"     res={[r[:60] for r in s[2]]}")
        if len(s) > 3:
            print(f"     writes={[w[:60] for w in s[3]]}")
    total_rd = sum(rn for _, rn, on in mism)
    total_od = sum(on for _, rn, on in mism)
    print(f"mismatched classes cover ref {total_rd} / ours {total_od} execs")

    # ---- the unbridged classes (ref-only / ours-only signatures) ----
    print("\n=== THE UNBRIDGED CLASSES (ref-only signatures) ===")
    ro = [(s, len(rgroups[s])) for s in set(rgroups) - set(ogroups)]
    ro.sort(key=lambda x: -x[1])
    for s, n in ro[:MAXDIFF]:
        print(f"  ref x{n}: {s[0]} inner={s[1]}")
        print(f"     res={[r[:70] for r in s[2]]}")
        if len(s) > 3:
            print(f"     writes={[w[:70] for w in s[3]]}")
    print("\n=== THE UNBRIDGED CLASSES (ours-only signatures) ===")
    oo = [(s, len(ogroups[s])) for s in set(ogroups) - set(rgroups)]
    oo.sort(key=lambda x: -x[1])
    for s, n in oo[:MAXDIFF]:
        print(f"  ours x{n}: {s[0]} inner={s[1]}")
        print(f"     res={[r[:70] for r in s[2]]}")
        if len(s) > 3:
            print(f"     writes={[w[:70] for w in s[3]]}")

    # ---- the positional pairing over the count-matched classes ----
    pairs = {}
    for s in common:
        if len(rgroups[s]) == len(ogroups[s]):
            for i, j in zip(rgroups[s], ogroups[s]):
                pairs[i] = j
    print(f"\npositional pairs over count-matched classes: {len(pairs)}")
    o2r = {j: i for i, j in pairs.items()}
    r2o = dict(pairs)

    # ---- THE ORDER ROOT: monotonicity of the pairing ----
    # if the two exec ORDERS agreed, the i->j map would be monotonic.
    # Report the inversion structure.
    items = sorted(pairs.items())
    nonmono = []
    prev_j = -1
    for i, j in items:
        if j < prev_j:
            nonmono.append((i, j, prev_j))
        prev_j = max(prev_j, j)
    print(f"non-monotonic pairings (ORDER divergences): {len(nonmono)}")
    for i, j, pj in nonmono[:MAXDIFF]:
        print(f"  ref[{i}] -> our[{j}] (previous our-index {pj}):")
        print(f"      REF  {ref[i]['loc'][:80]}")
        print(f"      OURS {ours[j]['loc'][:80]}")

    # ---- the head comparison: the first 24 execs each side ----
    print("\n=== THE HEAD (program order) ===")
    for k in range(24):
        rl = ref[k]['loc'][:64] if k < len(ref) else '—'
        ol = ours[k]['loc'][:64] if k < len(ours) else '—'
        pj = pairs.get(k)
        tag = f"-> our[{pj}]" if pj is not None else "-> ??"
        print(f"  [{k:2d}] REF {rl}")
        print(f"       OURS {tag}")

    # ---- the wiring diff over the pairs (the UNION of producer edges —
    # the dep/body split is a print-form difference) ----
    print("\n=== THE DEPS-WIRING DIFF (through the pairing) ===")
    dep_delta = Counter()
    wiring_diff = []
    for i, j in sorted(pairs.items()):
        r, o = ref[i], ours[j]
        rall = set(r["deps"]) | set(r["body_deps"])
        oall = {o2r[d] for d in o["deps"] + o["body_deps"] if d in o2r}
        if rall != oall:
            wiring_diff.append((i, j, rall - oall, oall - rall))
            dep_delta[len(rall) - len(oall)] += 1
    print(f"pairs with DIFFERENT wiring: {len(wiring_diff)} of {len(pairs)}")
    print("producer-set size delta (ref-ours):", dict(sorted(dep_delta.items())))

    # the missing/extra producers by loc
    miss = Counter()
    miss_ex = {}
    for i, j, rmiss, oextra in wiring_diff:
        for d in rmiss:
            miss[ref[d]["loc"]] += 1
            miss_ex.setdefault(ref[d]["loc"], ref[i]["loc"])
    print(f"\nMISSING producers (ours lacks): {sum(miss.values())} edges "
          f"over {len(miss)} producer locs")
    for loc, cnt in miss.most_common(MAXDIFF):
        print(f"  {cnt:5d} x {loc[:100]}")
        print(f"         e.g. consumer {miss_ex[loc][:90]}")

    extra = Counter()
    extra_ex = {}
    for i, j, rmiss, oextra in wiring_diff:
        for d in oextra:
            extra[ref[d]["loc"]] += 1
            extra_ex.setdefault(ref[d]["loc"], ref[i]["loc"])
    print(f"\nEXTRA producers (ours carries): {sum(extra.values())} edges "
          f"over {len(extra)} producer locs")
    for loc, cnt in extra.most_common(MAXDIFF):
        print(f"  {cnt:5d} x {loc[:100]}")
        print(f"         e.g. consumer {extra_ex[loc][:90]}")

    print(f"\nfirst {min(MAXDIFF, len(wiring_diff))} wiring diffs:")
    for i, j, rmiss, oextra in wiring_diff[:MAXDIFF]:
        r, o = ref[i], ours[j]
        print(f"  ref[{i}] {r['loc'][:70]} ({r['executor']})")
        print(f"  our[{j}] {o['loc'][:70]} ({o['executor']})")
        for d in sorted(rmiss)[:4]:
            print(f"      MISSING -> ref[{d}] {ref[d]['loc'][:80]}")
        for d in sorted(oextra)[:4]:
            print(f"      EXTRA   -> ref[{d}] {ref[d]['loc'][:80]}")


if __name__ == "__main__":
    main()
