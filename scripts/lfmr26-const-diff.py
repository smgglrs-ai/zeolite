#!/usr/bin/env python3
"""lfmr26-const-diff.py — the two-blob const-pool census + content diff.

Enumerates every constant in two VPUX ELF blobs' const section
(buffer.Constant.0.constant) the way the blobs' own loaders see it: via the
task relocation addends (rela.*.symtab against
elfsym.buffer.Constant.0.constant), never by content search. Each const's
byte extent is derived from its DMA record's transaction words (the 224-B
VpuDMATask: dma_width @+24 = src innermost bytes, the minus-one-encoded
dim_size_src_1/2/3 @+96/+112/+128; src address @+40, dst @+48), the bytes
are hashed in chunks (the section is ~1 GB — never materialized whole), and
consts are matched across the blobs as a multiset of (size, sha256).
Unmatched-by-hash consts are paired by size class (head-256 hash first,
then pool rank) and byte-diffed (first divergence, population, magnitude).

With --rows, adds the pairing-free decomposition: every const is split
into 4,096-B rows (the NCE weight-span unit), the rows are multiset-matched
across the blobs, and the leftover-bearing spans are paired by row-hash
Jaccard to verify the payload rows are DIRECTLY byte-identical — isolating
the divergent span-head descriptor tables from the weight payload.

Answers the pool-delta question: pure packing (all const contents
byte-identical, only slot offsets/layout differ) vs content difference,
and whether any WEIGHT VALUE differs at all.

usage: lfmr26-const-diff.py <ref.blob> <org.blob> [--json PATH]
       [--max-table N] [--rows]
"""
import hashlib
import json
import mmap
import struct
import sys
from collections import Counter, defaultdict

# the 224-B VpuDMATask record words (elf_out/task_sections.rs
# compose_dma_task; vpu_dma_hw_40xx.h DmaDescriptor)
DMA_REC = 224
W_CFG = 16          # u64 transaction cfg (num_dim @0, memset @30,
                    # src_list_cfg @35, conversion_cfg @39)
W_WIDTH = 24        # u32 srcDimSizes[0] — src innermost contiguous BYTES
W_WIDTH_DST = 28    # u32 dstDimSizes[0]
W_SRC_ADDR = 40     # u64 src address (relocated)
W_DIM1_SRC, W_DIM1_DST = 96, 100
W_DIM2_SRC, W_DIM2_DST = 112, 116
W_DIM3_SRC, W_DIM3_DST = 128, 132

CHUNK = 1 << 20
ROW = 4096           # the NCE weight-span row: [table rows | payload rows],
                     # every weight span a whole multiple of ROW

# The LFM2-1.2B const classes, as the blobs marshal them (repro-b
# openvino_model.xml arithmetic; the NCE weight-span form is one 16-B
# descriptor per 64-B payload block — [address | 0x00ffffff | scale | 0] —
# so a span is [table rows | payload rows] and the table is 1/4 of the
# payload in bytes). Payload totals identify the tensor families:
#   245,760 B x 320: 32 spans/layer x 10 conv layers, payload
#     320 x 48 ROW = 62,914,560 = 10 x conv in_proj (i4 [6144,16,128])
#   98,304 B x 10:  payload 10 x 16 ROW = 655,360 = the 10 depthwise-conv
#     marshals (u8 [2048,1,1,3] + f16 scale + u8 zero_point, per-channel
#     padded)
#   40,960 B x 192: payload 192 x 8 ROW = 16 x 393,216 = the mlp
#     down-proj scales (f16 g128)
#   528,384 B x 256: payload 256 x 128 ROW = 134,217,728 = embed_tokens
#     (int8 [65536,2048])
#   327,680/163,840: the remaining int4 weight families (gate/up,
#     qkv, o_proj/out_proj), payload rows all multiset-shared
#   36,864 B and below (2,048/1,024/768/256): pure descriptor tables
#     (36,864 = 2,304 x 16 B), no payload
CLASSES = [
    (528384, 256, "embed_tokens int8 spans (1 table + 128 payload rows)"),
    (327680, 1024, "int4 weight spans (16 table + 64 payload rows)"),
    (245760, 320, "conv in_proj i4 spans (12 table + 48 payload rows)"),
    (163840, 1376, "int4 weight spans (8 table + 32 payload rows)"),
    (98304, 10, "conv depthwise spans (8 table + 16 payload rows)"),
    (40960, 192, "mlp down-proj scale spans (2 table + 8 payload rows)"),
    (36864, None, "descriptor tables (2,304 x 16-B entries)"),
]


def load(blob):
    """ELF section table -> {name: (index, file_offset, size, sh_link)}."""
    f = open(blob, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", m, 0x3E)[0]
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        (sh_name,) = struct.unpack_from("<I", m, off)
        sh_offset = struct.unpack_from("<Q", m, off + 0x18)[0]
        sh_size = struct.unpack_from("<Q", m, off + 0x20)[0]
        sh_link = struct.unpack_from("<I", m, off + 0x28)[0]
        secs.append((sh_name, sh_offset, sh_size, sh_link))
    shstr_off = secs[e_shstrndx][1]
    named = {}
    for i, (n, o, s, l) in enumerate(secs):
        end = m.find(b"\0", shstr_off + n)
        named[m[shstr_off + n:end].decode()] = (i, o, s, l)
    return m, named


def sym_names(m, named, symtab_idx):
    key = [k for k, v in named.items() if v[0] == symtab_idx][0]
    _, o, s, _ = named[key]
    strtab_off = named[".symstrtab"][1]
    out = []
    for k in range(s // 24):
        (st_name,) = struct.unpack_from("<I", m, o + k * 24)
        end = m.find(b"\0", strtab_off + st_name)
        out.append(m[strtab_off + st_name:end].decode())
    return out


def u32(m, base, off):
    return struct.unpack_from("<I", m, base + off)[0]


def dma_transfer_bytes(m, sec_off, rec_idx, side):
    """Total bytes one DMA record moves on one side ('src'|'dst'):
    innermost width * the minus-one-encoded outer dim counts. For the
    gather form (src_list_cfg != 0) the +96/+112 words are the list
    count and the indices-buffer address, not transaction dims — the
    gather source's size is NOT in the record (caller uses layout)."""
    base = sec_off + rec_idx * DMA_REC
    cfg = struct.unpack_from("<Q", m, base + W_CFG)[0]
    if (cfg >> 35) & 3:
        return None
    width = u32(m, base, W_WIDTH if side == "src" else W_WIDTH_DST)
    total = width
    d_offs = [W_DIM1_SRC, W_DIM2_SRC, W_DIM3_SRC] if side == "src" \
        else [W_DIM1_DST, W_DIM2_DST, W_DIM3_DST]
    for d in d_offs:
        cnt = u32(m, base, d)
        if cnt:
            total *= cnt + 1
    return total


def const_anchors(m, named):
    """Every const-section offset the tasks reference, grouped by addend,
    with each referencing record. Const references from EVERY rela.*
    section are scanned; ones outside the DMA lists land in `elsewhere`
    (fail-closed: recorded, not silently skipped)."""
    hits = defaultdict(lambda: defaultdict(list))  # addend -> section -> [(rec, word)]
    elsewhere = defaultdict(list)
    for rel_name in sorted(n for n in named if n.startswith("rela.")):
        i, o, s, link = named[rel_name]
        names = sym_names(m, named, link)
        for j in range(s // 24):
            r_offset, r_info, r_addend = struct.unpack_from("<QQq", m, o + j * 24)
            sym = names[r_info >> 32] if (r_info >> 32) < len(names) else "?"
            if sym != "elfsym.buffer.Constant.0.constant":
                continue
            if rel_name.startswith("rela.task.dma.") and ".symtab.io." not in rel_name:
                hits[r_addend][rel_name].append((r_offset // DMA_REC,
                                                 r_offset % DMA_REC))
            else:
                elsewhere[rel_name].append((r_offset, r_addend))
    return hits, elsewhere


def sha_region(m, off, size):
    h = hashlib.sha256()
    pos, end = off, off + size
    while pos < end:
        n = min(CHUNK, end - pos)
        h.update(m[pos:pos + n])
        pos += n
    return h.hexdigest()


def census(blob):
    """The per-const census of one blob: anchors, sizes from the DMA
    transaction words, maximal-slot layout, chunked hashes, anomalies."""
    m, named = load(blob)
    const_off, const_size = named["buffer.Constant.0.constant"][1:3]
    hits, elsewhere = const_anchors(m, named)
    dma_secs = {}
    for n in named:
        if n.startswith("task.dma.") and ".symtab" not in n:
            dma_secs[n] = named[n][1]
    entries = {}
    anomalies = []
    for addend, per_sec in hits.items():
        sizes = []
        gather = False
        records = []
        for rel_name, refs in sorted(per_sec.items()):
            target = rel_name[len("rela."):-len(".symtab")]
            if target not in dma_secs:
                anomalies.append(f"addend {addend:#x}: rela target {target} "
                                 f"is not a DMA task section")
                continue
            sec_off = dma_secs[target]
            for rec_idx, word in refs:
                if word != W_SRC_ADDR:
                    anomalies.append(f"addend {addend:#x}: const at word {word} "
                                     f"of {rel_name}[{rec_idx}] "
                                     f"(expected the src word {W_SRC_ADDR})")
                    continue
                n_src = dma_transfer_bytes(m, sec_off, rec_idx, "src")
                n_dst = dma_transfer_bytes(m, sec_off, rec_idx, "dst")
                if n_src is None:
                    gather = True
                    continue
                sizes.append(n_src)
                records.append((target, rec_idx, n_src, n_dst))
        if gather and len(set(sizes)) > 1:
            anomalies.append(f"addend {addend:#x}: gather record mixed with "
                             f"plain sizes {sorted(set(sizes))}")
        if not sizes and not gather:
            anomalies.append(f"addend {addend:#x}: no size-bearing record")
            continue
        if len(set(sizes)) != 1:
            anomalies.append(f"addend {addend:#x}: inconsistent transfer sizes "
                             f"{sorted(set(sizes))} over {len(records)} records")
        entries[addend] = {
            "addend": addend,
            "size": max(sizes) if sizes else None,
            "sizes": sorted(set(sizes)),
            "n_records": len(records),
            "gather_anchored": gather,
            "align64": addend % 64 == 0,
        }
        if sizes and addend + max(sizes) > const_size:
            anomalies.append(f"addend {addend:#x}: extent +{max(sizes)} "
                             f"overflows the const section ({const_size})")
    # the gather-anchored const's size is not in its record: take the layout
    # cell (the next anchor bounds the slot; the pool writer zero-pads
    # between slots, so the cell carries <=63 B of possible tail padding)
    addends = sorted(entries)
    for i, addend in enumerate(addends):
        e = entries[addend]
        if e["size"] is None:
            e["size"] = (addends[i + 1] - addend) if i + 1 < len(addends) \
                else const_size - addend
            e["size_source"] = "layout-cell"
        else:
            e["size_source"] = "dma-record"
    # maximal extents: an anchor nested inside a bigger anchor's extent is a
    # view (chunked/windowed read), not a slot
    slots, views = {}, {}
    addends = sorted(entries)
    for i, addend in enumerate(addends):
        e = entries[addend]
        host = None
        for other in reversed(addends[:i]):
            o = entries[other]
            if other + o["size"] >= addend + e["size"]:
                host = other
                break
        if host is None:
            slots[addend] = e
        else:
            views[addend] = host
    # hashing (chunked)
    for addend, e in slots.items():
        e["file_off"] = const_off + addend
        e["sha256"] = sha_region(m, e["file_off"], e["size"])
    order = sorted(slots)
    pad_total = 0
    overlap = []
    for a, b in zip(order, order[1:]):
        gap = b - (a + slots[a]["size"])
        if gap < 0:
            overlap.append((a, b, -gap))
        else:
            pad_total += gap
    tail_pad = const_size - (order[-1] + slots[order[-1]]["size"]) if order else 0
    return {
        "blob": blob,
        "m": m,
        "const_section_off": const_off,
        "const_section_size": const_size,
        "n_anchors": len(entries),
        "n_slots": len(slots),
        "n_views": len(views),
        "slots": slots,
        "views": {a: views[a] for a in sorted(views)},
        "elsewhere": {k: v for k, v in elsewhere.items()},
        "anomalies": anomalies,
        "layout": {
            "pad_between_slots": pad_total,
            "tail_pad": tail_pad,
            "overlaps": overlap,
            "sum_sizes": sum(e["size"] for e in slots.values()),
            "n_unaligned": sum(1 for e in slots.values() if not e["align64"]),
        },
    }


def pair_diff(ma, ea, mb, eb, sample_window=4096):
    """Chunked byte-compare of two const regions: first divergence and
    differing-byte population via big-int XOR (C-speed); the abs-delta
    magnitude is sampled per-byte over the first divergent window."""
    size = ea["size"]
    first = None
    pop = 0
    dmin, dmax = None, None
    for pos in range(0, size, CHUNK):
        n = min(CHUNK, size - pos)
        a = ma[ea["file_off"] + pos:ea["file_off"] + pos + n]
        b = mb[eb["file_off"] + pos:eb["file_off"] + pos + n]
        x = int.from_bytes(a, "little") ^ int.from_bytes(b, "little")
        if not x:
            continue
        if first is None:
            first = pos + ((x & -x).bit_length() - 1) // 8
        xor = x.to_bytes(n, "little")
        pop += n - xor.count(0)
        if dmax is None:
            # the magnitude sample: the window around the first divergence
            w0 = max(0, (first - pos) - sample_window // 2)
            for i in range(w0, min(n, w0 + sample_window)):
                if xor[i]:
                    d = abs(a[i] - b[i])
                    dmin = d if dmin is None else min(dmin, d)
                    dmax = d if dmax is None else max(dmax, d)
    return {
        "first_div": first,
        "n_diff_bytes": pop,
        "pct_diff": 100.0 * pop / size if size else 0.0,
        "abs_delta_min": dmin if dmin is not None else 0,
        "abs_delta_max": dmax if dmax is not None else 0,
    }


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    max_table = 25
    if "--max-table" in sys.argv:
        max_table = int(sys.argv[sys.argv.index("--max-table") + 1])
    json_path = None
    if "--json" in sys.argv:
        json_path = sys.argv[sys.argv.index("--json") + 1]
    ref_blob, org_blob = args[0], args[1]

    ref = census(ref_blob)
    org = census(org_blob)
    ma, mb = ref["m"], org["m"]

    # --- the match: multiset of (size, sha256) over maximal slots ----------
    def key(e):
        return (e["size"], e["sha256"])
    cnt_ref = Counter(key(e) for e in ref["slots"].values())
    cnt_org = Counter(key(e) for e in org["slots"].values())
    identical = {k: min(cnt_ref[k], cnt_org[k]) for k in cnt_ref if k in cnt_org}
    n_identical = sum(identical.values())
    identical_bytes = sum(k[0] * v for k, v in identical.items())

    # subtract the matched multiset properly
    rest_ref, rest_org = [], []
    used_ref = Counter()
    used_org = Counter()
    for a, e in sorted(ref["slots"].items()):
        k = key(e)
        if used_ref[k] < identical.get(k, 0):
            used_ref[k] += 1
        else:
            rest_ref.append(a)
    for a, e in sorted(org["slots"].items()):
        k = key(e)
        if used_org[k] < identical.get(k, 0):
            used_org[k] += 1
        else:
            rest_org.append(a)

    # secondary key: same size + same first-256B hash (head-identical)
    def head256(m, e):
        return hashlib.sha256(m[e["file_off"]:e["file_off"] + 256]).hexdigest()
    for a in rest_ref:
        ref["slots"][a]["head256"] = head256(ma, ref["slots"][a])
    for a in rest_org:
        org["slots"][a]["head256"] = head256(mb, org["slots"][a])

    classes = defaultdict(lambda: ([], []))
    for a in rest_ref:
        classes[ref["slots"][a]["size"]][0].append(a)
    for a in rest_org:
        classes[org["slots"][a]["size"]][1].append(a)

    differing = []
    unmatched_ref = []
    unmatched_org = []
    for size in sorted(classes):
        ra, oa = classes[size]
        head_org = defaultdict(list)
        for b in sorted(oa):
            head_org[org["slots"][b]["head256"]].append(b)
        used = set()
        paired = []
        for a in sorted(ra):
            hh = ref["slots"][a]["head256"]
            if head_org.get(hh):
                b = head_org[hh].pop(0)
                paired.append((a, b))
                used.add(b)
        rest_r = [a for a in sorted(ra) if a not in {p[0] for p in paired}]
        rest_o = [b for b in sorted(oa) if b not in used]
        for a, b in zip(rest_r, rest_o):
            paired.append((a, b))
        unmatched_ref += rest_r[len(rest_o):]
        unmatched_org += rest_o[len(rest_r):]
        for a, b in paired:
            d = pair_diff(ma, ref["slots"][a], mb, org["slots"][b])
            differing.append({
                "size": size, "ref_addend": a, "org_addend": b,
                "head256_match": ref["slots"][a]["head256"] == org["slots"][b]["head256"],
                **d,
            })
    differing.sort(key=lambda d: (-d["size"], d["ref_addend"]))
    unmatched_ref.sort(key=lambda a: (-ref["slots"][a]["size"], a))
    unmatched_org.sort(key=lambda a: (-org["slots"][a]["size"], a))

    # --- the pool-size reconciliation ---------------------------------------
    delta_pool = org["const_section_size"] - ref["const_section_size"]
    delta_content = org["layout"]["sum_sizes"] - ref["layout"]["sum_sizes"]
    delta_pad = (org["layout"]["pad_between_slots"] + org["layout"]["tail_pad"]) - \
        (ref["layout"]["pad_between_slots"] + ref["layout"]["tail_pad"])

    match = {
        "n_identical": n_identical,
        "identical_bytes": identical_bytes,
        "n_differing": len(differing),
        "differing": differing,
        "n_unmatched_ref_only": len(unmatched_ref),
        "unmatched_ref_only": [
            {"addend": a, "size": ref["slots"][a]["size"],
             "sha256": ref["slots"][a]["sha256"]} for a in unmatched_ref],
        "n_unmatched_org_only": len(unmatched_org),
        "unmatched_org_only": [
            {"addend": a, "size": org["slots"][a]["size"],
             "sha256": org["slots"][a]["sha256"]} for a in unmatched_org],
        "ref_only_bytes": sum(ref["slots"][a]["size"] for a in unmatched_ref),
        "org_only_bytes": sum(org["slots"][a]["size"] for a in unmatched_org),
    }
    pool_rec = {
        "delta_section_bytes": delta_pool,
        "delta_slot_content_bytes": delta_content,
        "delta_padding_bytes": delta_pad,
        "check": delta_pool == delta_content + delta_pad,
    }

    # --- report ---------------------------------------------------------------
    print("=" * 78)
    for tag, c in (("ref", ref), ("org", org)):
        s = c["layout"]
        print(f"[{tag}] {c['blob']}")
        print(f"  const section: {c['const_section_size']:,} B at file off "
              f"{c['const_section_off']:#x}")
        print(f"  anchors: {c['n_anchors']}  maximal slots: {c['n_slots']}  "
              f"nested views: {c['n_views']}")
        print(f"  slot content: {s['sum_sizes']:,} B  pad-between: "
              f"{s['pad_between_slots']:,} B  tail: {s['tail_pad']:,} B  "
              f"(sum {s['sum_sizes'] + s['pad_between_slots'] + s['tail_pad']:,})")
        print(f"  unaligned slot starts: {s['n_unaligned']}  "
              f"overlapping slot extents: {len(s['overlaps'])}")
        if c["anomalies"]:
            print(f"  ANOMALIES ({len(c['anomalies'])}):")
            for a in c["anomalies"][:10]:
                print(f"    - {a}")
        if c["elsewhere"]:
            print(f"  const relas OUTSIDE the DMA lists: "
                  f"{ {k: len(v) for k, v in c['elsewhere'].items()} }")
    print("=" * 78)
    print(f"IDENTICAL (size+sha256 multiset): {n_identical} consts, "
          f"{identical_bytes:,} B")
    print(f"DIFFERING (paired, same size class): {match['n_differing']}")
    print(f"UNMATCHED ref-only: {match['n_unmatched_ref_only']} "
          f"({match['ref_only_bytes']:,} B)")
    print(f"UNMATCHED org-only: {match['n_unmatched_org_only']} "
          f"({match['org_only_bytes']:,} B)")
    print()
    print(f"pool-size reconciliation: section delta {delta_pool:+,} B = "
          f"content {delta_content:+,} + padding {delta_pad:+,} "
          f"({'OK' if pool_rec['check'] else 'MISMATCH'})")
    print()
    if match["n_differing"]:
        print(f"-- DIFFERING consts ({min(max_table, len(differing))} of "
              f"{len(differing)} shown, largest first) --")
        for d in differing[:max_table]:
            print(f"  size {d['size']:,} B  ref@{d['ref_addend']:#x} "
                  f"org@{d['org_addend']:#x}  head256_match={d['head256_match']}  "
                  f"first_div={d['first_div']}  n_diff={d['n_diff_bytes']:,} "
                  f"({d['pct_diff']:.2f}%)  |delta| "
                  f"{d['abs_delta_min']}..{d['abs_delta_max']}")
    if match["n_unmatched_ref_only"]:
        print(f"-- REF-ONLY consts ({min(max_table, len(unmatched_ref))} of "
              f"{len(unmatched_ref)} shown) --")
        for u in match["unmatched_ref_only"][:max_table]:
            print(f"  ref@{u['addend']:#x}  size {u['size']:,} B  {u['sha256'][:16]}…")
    if match["n_unmatched_org_only"]:
        print(f"-- ORG-ONLY consts ({min(max_table, len(unmatched_org))} of "
              f"{len(unmatched_org)} shown) --")
        for u in match["unmatched_org_only"][:max_table]:
            print(f"  org@{u['addend']:#x}  size {u['size']:,} B  {u['sha256'][:16]}…")

    verdict = "PURE PACKING" if (match["n_differing"] == 0 and
                                 match["n_unmatched_ref_only"] == 0 and
                                 match["n_unmatched_org_only"] == 0) \
        else "CONTENT DIFFERENCE"
    print()
    print(f"VERDICT: {verdict}")

    # --- the class table --------------------------------------------------------
    class_sizes = {size: (exp, name) for size, exp, name in CLASSES}
    cls_cnt = defaultdict(lambda: {"ref": 0, "org": 0, "ident": 0,
                                   "diff": 0, "ref_only": 0, "org_only": 0})
    for e in ref["slots"].values():
        if e["size"] in class_sizes:
            cls_cnt[e["size"]]["ref"] += 1
    for e in org["slots"].values():
        if e["size"] in class_sizes:
            cls_cnt[e["size"]]["org"] += 1
    for k in identical:
        if k[0] in class_sizes:
            cls_cnt[k[0]]["ident"] += identical[k]
    for d in differing:
        if d["size"] in class_sizes:
            cls_cnt[d["size"]]["diff"] += 1
    for u in match["unmatched_ref_only"]:
        if u["size"] in class_sizes:
            cls_cnt[u["size"]]["ref_only"] += 1
    for u in match["unmatched_org_only"]:
        if u["size"] in class_sizes:
            cls_cnt[u["size"]]["org_only"] += 1
    print()
    print("-- CONST CLASSES (expected, ref, org, identical, differing, "
          "ref-only, org-only) --")
    for size in sorted(cls_cnt):
        exp, name = class_sizes[size]
        c = cls_cnt[size]
        exp_s = f"{exp:>4}" if exp else "   -"
        print(f"  {size:>11,} B  exp {exp_s}  ref {c['ref']:>4}  org {c['org']:>4}  "
              f"ident {c['ident']:>4}  diff {c['diff']:>4}  "
              f"ref-only {c['ref_only']:>2}  org-only {c['org_only']:>2}  {name}")
    # consts outside every class (the value-bearing machinery consts)
    n_in_class_ref = sum(c["ref"] for c in cls_cnt.values())
    n_in_class_org = sum(c["org"] for c in cls_cnt.values())
    print(f"  (slots in these classes: ref {n_in_class_ref}/{ref['n_slots']}, "
          f"org {n_in_class_org}/{org['n_slots']}; the rest are the "
          f"value-bearing machinery consts — causality template, gather "
          f"index, rope tables — and further descriptor tables)")

    # --- the row census (--rows): the pairing-free payload decomposition ----
    if "--rows" in sys.argv:
        def rows_of(c):
            m = c["m"]
            out = {}
            for a, e in c["slots"].items():
                rs = [sha_region(m, e["file_off"] + i * ROW, ROW)
                      for i in range(e["size"] // ROW)]
                if e["size"] % ROW:
                    rs.append("tail:" + sha_region(
                        m, e["file_off"] + (e["size"] // ROW) * ROW,
                        e["size"] % ROW))
                out[a] = rs
            return out

        pr, po = rows_of(ref), rows_of(org)
        hr = Counter(h for rs in pr.values() for h in rs)
        ho = Counter(h for rs in po.values() for h in rs)
        matched_rows = {h: min(hr[h], ho[h]) for h in hr if h in ho}
        n_mr = sum(matched_rows.values())
        left_r = Counter(hr)
        left_o = Counter(ho)
        for h, n in matched_rows.items():
            left_r[h] -= n
            left_o[h] -= n
        left_r, left_o = +left_r, +left_o
        print()
        print("-- ROW CENSUS (4,096-B rows, multiset) --")
        print(f"  rows: ref {sum(hr.values()):,}  org {sum(ho.values()):,}  "
              f"matched {n_mr:,} ({100*n_mr/sum(hr.values()):.2f}% of ref)")
        print(f"  unmatched: ref {sum(left_r.values()):,} "
              f"({sum(left_r.values())*ROW:,} B)  org {sum(left_o.values()):,} "
              f"({sum(left_o.values())*ROW:,} B)")

        # pair the leftover-bearing spans by row-hash Jaccard within the size
        # class; the payload rows (after the divergent table-row prefix) must
        # be directly equal for every weight span
        r_left = [a for a in pr if any(left_r.get(h, 0) > 0 for h in pr[a])]
        o_by_size = defaultdict(list)
        for b in po:
            if any(left_o.get(h, 0) > 0 for h in po[b]):
                o_by_size[org["slots"][b]["size"]].append(b)
        res = Counter()
        payload_bad = []
        for a in r_left:
            sz = ref["slots"][a]["size"]
            sa = set(pr[a])
            best = (0.0, None)
            for b in o_by_size.get(sz, []):
                sb = set(po[b])
                j = len(sa & sb) / max(1, len(sa | sb))
                if j > best[0]:
                    best = (j, b)
            if best[1] is None:
                res[(sz, "no-candidate")] += 1
                continue
            ra, rb = pr[a], po[best[1]]
            diffs = [i for i, (x, y) in enumerate(zip(ra, rb)) if x != y]
            # the divergent region is the span-head table; the payload is the
            # remainder — directly compared, no multiset slack
            head = len(diffs)
            payload_ok = diffs == list(range(head)) and \
                all(x == y for x, y in zip(ra[head:], rb[head:]))
            res[(sz, "payload-identical" if payload_ok else "PAYLOAD-DIFFERS")] += 1
            if not payload_ok:
                payload_bad.append((a, best[1], sz, best[0], diffs[:8], len(ra)))
        print(f"  leftover-bearing spans: ref {len(r_left):,}")
        for (sz, tag), n in sorted(res.items()):
            print(f"    {sz:>9,} B  {tag}: {n}")
        if payload_bad:
            print("  PAYLOAD DIFFERS (ref@, org@, size, jaccard, rows, n):")
            for a, b, sz, j, d, n in payload_bad[:20]:
                print(f"    ref@{a:#x} org@{b:#x} {sz:,} B j={j:.3f} "
                      f"diff rows {d} of {n}")
        else:
            print("  -> EVERY weight span's payload rows are directly "
                  "byte-identical; the divergence is confined to the "
                  "span-head descriptor tables")

    if json_path:
        def slots_json(c):
            return {hex(a): {"size": e["size"], "sha256": e["sha256"],
                             "n_records": e["n_records"], "sizes": e["sizes"]}
                    for a, e in sorted(c["slots"].items())}
        slim = {
            "ref": {k: v for k, v in ref.items() if k not in ("m", "slots")},
            "org": {k: v for k, v in org.items() if k not in ("m", "slots")},
            "ref_slots": slots_json(ref),
            "org_slots": slots_json(org),
            "match": match,
            "pool_reconciliation": pool_rec,
        }
        with open(json_path, "w") as f:
            json.dump(slim, f, indent=1)
        print(f"[json census -> {json_path}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
