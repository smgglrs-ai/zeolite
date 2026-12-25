#!/usr/bin/env python3
"""LFM round-23 — THE EXEC-WIRING DIFF (the OptimizeAsyncDeps bracket read).

The round-22 refutation left two named classes: the FRONT-CHAIN TASK-ORDER
ROOT (the net func's async.execute order diverges from position 0) and the
~550 ONE-FEWER-WAIT class (the AsyncDepsInfo DEPS-MAP INPUT — the exec
entry-operand wiring upstream of BT45). Both are readable at the
OptimizeAsyncDeps boundary, now bracketed on the reference
(r23-ref-adeps.ir — scripts/lfm-ref-adeps-trace.sh; both sides UNDER the
10,000-op closure threshold: ref 9,143 execs) and dumpable on ours
(scripts/lfm-ours-bracket.sh r23-ours-adeps 44,45 — the bt44/bt45 dumps).

The two grammars:

  the reference (mlir pretty print): one line per exec —
    %tok, %res... = async.execute [%dep, ...] (%v as %a: !async.value<T>, ...)
        -> !async.value<T> attributes {VPUIP.executor = @DMA_NN, ...,
        "async-deps-index" = N : i64, ...} {
    The value NAMES carry the loc (2F/3A demangled); the FIRST result is
    the token, the rest body results. async-deps-index = the deps-map row.

  OURS (ir_dump_block, src/main.rs:11816): the op record + operand lines —
    async.execute loc=[<loc>] res=[...]
      op0: <- async.execute#<dump-ordinal>@<loc> !async.token|...
      op1: <- ...
      operandSegmentSizes=[w, b]   (w = token deps, b = body operands)
      async-deps-index=N           (when the index pass has run)
      <the nested exec body>

Per exec: the index, the loc, the token-dep producer set, the body-operand
producer set. The producers resolve to THEIR exec rows (the value->exec map
on the reference; the producer-ordinal->exec-ordinal map on ours). Matched
by (loc, occurrence-within-loc). Output:

  1. the counts + the closure-threshold branch each side takes;
  2. the ORDER diff (the loc sequence, first divergence, the moved window);
  3. the per-exec operand-class diff (one-fewer-* classes, what the
     missing producers are — the ~550 class's ground truth).

usage: lfm-r23-exec-diff.py <ref.ir> <before|after> <ours-bt.ir> [max-diff]
"""
import re
import sys
from collections import Counter

REF_PATH = sys.argv[1]
REF_SECTION = sys.argv[2]  # before | after
OURS_PATH = sys.argv[3]
MAXDIFF = int(sys.argv[4]) if len(sys.argv) > 4 else 25

REF_EXEC = re.compile(
    r"^  (%\S+(?:, %\S+)*) = async\.execute"
    r"(?: \[([^\]]*)\])?"
    r"(?: \((.*?)\) -> )?"
    r"(?: -> )?"
    r"!async\.value"
)
REF_EXEC_TAIL = re.compile(r"^  (?:%\S+(?:, %\S+)*) = async\.execute")
REF_INDEX = re.compile(r'"async-deps-index" = (\d+) : i64')
REF_EXECUTOR = re.compile(r"VPUIP\.executor = @(\S+?),")

# EVERY op record at ANY depth consumes a dump ordinal (ir_dump_block's
# own counter walks them all — the r22 binding-diff's own pitfall note)
OURS_OPREC = re.compile(r"^\s*(\S+) loc=\[.*\] res=\[")
OURS_TOPREC = re.compile(r"^(\S+) loc=\[(.*?)\] res=\[")
OURS_OPERAND = re.compile(r"^  op(\d+): <- (\S+)#(\d+)@")
OURS_SEG = re.compile(r"^  operandSegmentSizes=\[(\d+), (\d+)\]")
OURS_INDEX = re.compile(r"^  async-deps-index=(\d+)")
OURS_EXECUTOR = re.compile(r'^  VPUIP\.executor="([^"]*)"')


def demangle(s):
    # the reference's value-name stems: 2F -> '/', 3A -> ':'
    return s.replace("2F", "/").replace("3A", ":")


def stem_of(name):
    # %__module..._8783 -> the loc stem (strip the _<resultIdx> suffix and
    # the value-range cardinality `:N`)
    name = name.split(":")[0]
    return re.sub(r"_\d+$", "", name)


def bare(name):
    # the value-range ELEMENT form `%name#0` -> the range name `%name`
    return name.split("#")[0]


def parse_ref_section(path, section):
    """-> list of exec dicts in program order:
    {index, loc, executor, dep_producers:[(stem,occ)], body_producers:[...],
     dep_refs:[raw], body_refs:[raw], name_stem, occ}"""
    want_before = section == "before"
    in_section = False
    section_seen = False
    execs = []
    # pass 1: value-name -> exec row (results defined by execs)
    value_to_exec = {}
    loc_occ = Counter()

    lines = open(path, errors="replace")
    all_exec_spans = []  # (lineno, header) for the two passes
    # We do TWO passes over the section: first collect exec header lines +
    # build value->exec, then parse operand refs.
    hdr_rows = []
    cur = None
    for line in lines:
        if line.startswith("// -----// IR Dump "):
            is_before = " Before " in line
            if is_before == want_before:
                in_section = True
                section_seen = True
            else:
                in_section = False
            continue
        if not in_section:
            continue
        m = REF_EXEC_TAIL.match(line)
        if m is None:
            continue
        results = [r.strip() for r in m.group(0).split(" = ")[0].split(", ")]
        idx_m = REF_INDEX.search(line)
        ex_m = REF_EXECUTOR.search(line)
        locs = [demangle(stem_of(r.lstrip("%"))) for r in results]
        loc = locs[0] if locs else ""
        occ = loc_occ[loc]
        loc_occ[loc] += 1
        row = {
            "results": results,
            "index": int(idx_m.group(1)) if idx_m else None,
            "executor": ex_m.group(1) if ex_m else "?",
            "loc": loc,
            "occ": occ,
            "line": line.rstrip("\n"),
        }
        for r in results:
            # the value-range form `%name:2` keys by `%name`; element refs
            # `%name#0` resolve through bare() at lookup
            value_to_exec[r.split(":")[0]] = row
        hdr_rows.append(row)
    lines.close()

    # pass 2: the operand refs on each header (single-line op form)
    for row in hdr_rows:
        line = row["line"]
        dm = re.search(r"async\.execute(?: \[([^\]]*)\])?(?: \((.*?)\) -> )?", line)
        deps = []
        body = []
        if dm.group(1):
            deps = [d.strip() for d in dm.group(1).split(",") if d.strip()]
        if dm.group(2):
            # (%v as %a: !async.value<T>, %v2 as %a2: !async.value<T2>)
            for part in re.finditer(r"(%\S+) as %\S+: !async\.value", dm.group(2)):
                body.append(part.group(1))
        row["dep_refs"] = deps
        row["body_refs"] = body
        row["dep_producers"] = [
            (value_to_exec[bare(d)]["loc"], value_to_exec[bare(d)]["occ"]) for d in deps
        ]
        row["body_producers"] = [
            (value_to_exec[bare(b)]["loc"], value_to_exec[bare(b)]["occ"]) for b in body
        ]
        # drop the heavy line
        row.pop("line", None)
        row.pop("results", None)
    return hdr_rows


def parse_ours(path):
    """-> list of exec dicts in dump order:
    {index, loc, executor, dep_producers, body_producers, seg, occ}"""
    execs = []
    loc_occ = Counter()
    ord_to_exec = {}
    cur = None
    ord_n = 0
    with open(path, errors="replace") as f:
        for line in f:
            m = OURS_OPREC.match(line)
            if m is None:
                # the exec's own attribute/operand lines (pad 2) attach to
                # the active top-level exec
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
                        cur["seg"] = (int(ms.group(1)), int(ms.group(2)))
                        continue
                    mo = OURS_OPERAND.match(line)
                    if mo:
                        cur["ops"][int(mo.group(1))] = (mo.group(2), int(mo.group(3)))
                        continue
                continue
            # an op record at some depth: it consumes an ordinal
            if not line[0].isspace():
                # top level: finish the previous exec
                if cur is not None:
                    execs.append(cur)
                    cur = None
                tm = OURS_TOPREC.match(line)
                if tm and tm.group(1) == "async.execute":
                    loc = tm.group(2)
                    occ = loc_occ[loc]
                    loc_occ[loc] += 1
                    cur = {
                        "loc": loc,
                        "occ": occ,
                        "executor": "?",
                        "index": None,
                        "ops": {},
                        "seg": None,
                        "ord": ord_n,
                    }
                    ord_to_exec[ord_n] = cur
            ord_n += 1
    if cur is not None:
        execs.append(cur)

    # resolve the operand producers (exec->exec edges)
    for e in execs:
        w, b = e["seg"] if e["seg"] else (0, 0)
        deps, body = [], []
        for i, (pname, pord) in sorted(e["ops"].items()):
            prod = ord_to_exec.get(pord)
            key = (prod["loc"], prod["occ"]) if prod else (f"NON-EXEC:{pname}", pord)
            if i < w:
                deps.append(key)
            else:
                body.append(key)
        e["dep_producers"] = deps
        e["body_producers"] = body
        e.pop("ops", None)
    return execs


def main():
    ref = parse_ref_section(REF_PATH, REF_SECTION)
    ours = parse_ours(OURS_PATH)
    print(f"REF [{REF_SECTION}] : {len(ref)} execs")
    print(f"OURS               : {len(ours)} execs")
    thr = 10_000
    print(f"closure branch: ref {'PARTIAL' if len(ref) > thr else 'FULL'} / "
          f"ours {'PARTIAL' if len(ours) > thr else 'FULL'} (threshold {thr})")

    # executor histograms
    rh = Counter(e["executor"] for e in ref)
    oh = Counter(e["executor"] for e in ours)
    print("REF  executors:", dict(sorted(rh.items(), key=str)))
    print("OURS executors:", dict(sorted(oh.items(), key=str)))

    # ---- 1. THE ORDER DIFF (program-order loc sequence) ----
    print("\n=== THE ORDER DIFF (first 30 execs each side, program order) ===")
    rseq = [(e["loc"], e["occ"]) for e in ref]
    oseq = [(e["loc"], e["occ"]) for e in ours]
    first_div = None
    n = min(len(rseq), len(oseq))
    for i in range(n):
        if rseq[i] != oseq[i]:
            first_div = i
            break
    print(f"first ORDER divergence at exec[{first_div}]")
    print(f"  REF [{first_div}:{first_div + 10}]:")
    for i in range(first_div, min(first_div + 10, len(rseq))):
        print(f"    [{i}] {rseq[i]}")
    print(f"  OURS [{first_div}:{first_div + 10}]:")
    for i in range(first_div, min(first_div + 10, len(oseq))):
        print(f"    [{i}] {oseq[i]}")

    # ---- 2. THE PER-EXEC WIRING DIFF (matched by (loc, occ)) ----
    print("\n=== THE WIRING DIFF (matched by loc) ===")
    omap = {}
    for e in ours:
        omap.setdefault((e["loc"], e["occ"]), []).append(e)
    rmap = {}
    for e in ref:
        rmap.setdefault((e["loc"], e["occ"]), []).append(e)

    ref_keys = set(rmap)
    our_keys = set(omap)
    only_ref = ref_keys - our_keys
    only_ours = our_keys - ref_keys
    print(f"loc keys: {len(ref_keys)} ref / {len(our_keys)} ours; "
          f"only-ref {len(only_ref)}, only-ours {len(only_ours)}")
    for k in sorted(only_ref)[:MAXDIFF]:
        print(f"  ONLY-REF: {k}")
    for k in sorted(only_ours)[:MAXDIFF]:
        print(f"  ONLY-OURS: {k}")

    # the operand-count classes over the shared keys
    shared = ref_keys & our_keys
    fewer = []  # (key, ref_total, our_total, missing producers)
    more = []
    differ = []
    dep_class = Counter()
    body_class = Counter()
    for k in shared:
        r = rmap[k][0]
        o = omap[k][0]
        rt = len(r["dep_producers"]) + len(r["body_producers"])
        ot = len(o["dep_producers"]) + len(o["body_producers"])
        rdp = Counter(r["dep_producers"])
        odp = Counter(o["dep_producers"])
        rbp = Counter(r["body_producers"])
        obp = Counter(o["body_producers"])
        if rdp != odp or rbp != obp:
            differ.append(k)
            dep_class[(len(rdp) - len(odp))] += 1
            body_class[(len(rbp) - len(obp))] += 1
            if rt != ot:
                missing = list((rdp + rbp) - (odp + obp))
                extra = list((odp + obp) - (rdp + rbp))
                (fewer if rt > ot else more).append((k, rt, ot, missing, extra))
    print(f"\nshared keys with DIFFERENT wiring: {len(differ)} of {len(shared)}")
    print("dep-count delta histogram (ref-ours):",
          dict(sorted(dep_class.items())))
    print("body-count delta histogram (ref-ours):",
          dict(sorted(body_class.items())))
    print(f"total-operand FEWER on ours: {len(fewer)}; MORE on ours: {len(more)}")

    # what are the missing producers (the ~550 class's own roots)?
    miss_hist = Counter()
    miss_examples = {}
    for k, rt, ot, missing, extra in fewer:
        for mp in missing:
            miss_hist[mp[0]] += 1
            miss_examples.setdefault(mp[0], (k, mp))
    print(f"\nMISSING-PRODUCER loc histogram (ours lacks the edge): {len(miss_hist)} locs")
    for loc, cnt in miss_hist.most_common(MAXDIFF):
        ex_k, ex_mp = miss_examples[loc]
        print(f"  {cnt:5d} x {loc[:110]}")
        print(f"         e.g. consumer {ex_k[0][:100]}")

    print(f"\nfirst {min(MAXDIFF, len(fewer))} one-fewer consumers:")
    for k, rt, ot, missing, extra in fewer[:MAXDIFF]:
        print(f"  {k[0][:100]}: ref {rt} ops, ours {ot} ops")
        for mp in missing[:4]:
            print(f"      MISSING dep -> {mp[0][:100]}")

    # the execs whose ORDER position differs (the moved window) with the
    # wiring equal — the pure-order class
    order_only = 0
    for k in shared:
        r = rmap[k][0]
        o = omap[k][0]
        if r["dep_producers"] == o["dep_producers"] and \
                r["body_producers"] == o["body_producers"]:
            order_only += 1
    print(f"\nwiring-EQUAL shared keys: {len(shared) - len(differ)} "
          f"(the pure-ORDER class rides on {first_div} — position)")


if __name__ == "__main__":
    main()
