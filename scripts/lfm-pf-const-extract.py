#!/usr/bin/env python3
"""lfm-pf-const-extract.py — the prefill-blob packed-const reader (rung 1.5's
ranked item 1, the extraction instrument).

The frozen prefill oracle (lfm-pf.r1.blob, sha256 711d117f…) const-folds the
plugin's dynamic mask-gather chain into three packed constants. This reader
locates and extracts them from the blob's packed constant section
(buffer.Constant.0.constant) the way the blob's own loader does: by the
DMA-task relocation addends (rela.task.dma.*.symtab against
elfsym.buffer.Constant.0.constant), not by content search.

THE CONSTANTS (the IE-exit dump's dense_resource names -> the blob's reality):

  INTERNAL_CONSTANT_140  the BitwiseAnd scalar-1 splat  (1 B, tensor<i8>)
  INTERNAL_CONSTANT_141  the causality template        (18,432 B, [1,1,16,1152] i8)
  INTERNAL_CONSTANT_146  the folded gather index       (9,216 B, arange(1152) si64)

141 and 146 sit 0x100fb380->0x100fb3c0 apart — the 64-byte const-pool
alignment of the 1-byte 140. Reading the 18,432-B region from the RUN's start
(instead of the DMA addend) shifts every row by 64 columns and paints the
template's causality band at tile-local [48..63] — the misread that motivated
the rung-1.5 "+4-shift" hypothesis. The template is the EXACT IR LessEqual:
  le[r][j] = (j <= 1136 + r)   — zeros exactly at [1137+r, 1151]
146 is the Range op's i64 output — arange(0, 1152) — whose IE-level si32 view
(the declared [1,1,1,1152] si32) is its low words. The gather it feeds is a
runtime IDENTITY: padded = [mask | zeros(1136)] (pad-after, per the xml's
pads_begin=[0,0] pads_end=[0,1136]), gathered[j] = padded[arange[j]] = mask[j].
The whole pad+gather chain is a no-op; the mask input passes through.

usage: lfm-pf-const-extract.py <blob> [--json]
"""
import json
import mmap
import struct
import sys

ELEM = {"i8": 1, "si32": 4, "si64": 8}


def load(blob):
    f = open(blob, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", m, 0x3E)[0]
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        secs.append(struct.unpack_from("<IIQQQI", m, off)[:1] +
                    struct.unpack_from("<QQQI", m, off + 0x08))
    # (name_off, flags, addr, offset, size, link) — keep it simple:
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
    _, o, s, _ = named[[k for k, v in named.items() if v[0] == symtab_idx][0]]
    strtab_off = named[".symstrtab"][1]
    out = []
    for k in range(s // 24):
        (st_name,) = struct.unpack_from("<I", m, o + k * 24)
        end = m.find(b"\0", strtab_off + st_name)
        out.append(m[strtab_off + st_name:end].decode())
    return out


def const_addends(m, named):
    """Every const-section offset the DMA tasks copy, with the section's
    file offset — the blob's own const-pool map."""
    const_off = named["buffer.Constant.0.constant"][1]
    hits = {}
    for rel_name in [n for n in named if n.startswith("rela.task.dma.")]:
        i, o, s, link = named[rel_name]
        if "symtab.io" in rel_name:
            continue
        names = sym_names(m, named, link)
        for j in range(s // 24):
            r_offset, r_info, r_addend = struct.unpack_from("<QQq", m, o + j * 24)
            if names[r_info >> 32] == "elfsym.buffer.Constant.0.constant":
                hits.setdefault(r_addend, []).append((rel_name, r_offset // 224))
    return const_off, hits


def main():
    blob = sys.argv[1] if len(sys.argv) > 1 else \
        "/home/fdupont/.cache/zeolite/refdump/lfm/lfm-pf.r1.blob"
    m, named = load(blob)
    const_off, addends = const_addends(m, named)

    # the three mask-machinery consts, located by content signature at the
    # DMA-relocation addends (the blob's own const-pool map)
    import numpy as np
    sec_size = named["buffer.Constant.0.constant"][2]
    arr = np.frombuffer(m, dtype=np.uint8, count=sec_size, offset=const_off)

    out = {"blob": blob, "const_section_off": const_off}
    # 146: the si64 arange — a run of si32 pairs (k, 0)
    for a in addends:
        if a + 9216 <= sec_size:
            w = arr[a:a + 9216].reshape(-1, 8).view(np.int64).ravel()
            if len(w) == 1152 and (w == np.arange(1152, dtype=np.int64)).all():
                out["INTERNAL_CONSTANT_146"] = {
                    "const_rel": hex(a), "file_off": hex(const_off + a),
                    "size": 9216, "dtype": "si64", "value": "arange(0,1152)",
                    "dma_records": sorted(set(r for _, r in addends[a])),
                    "semantics": "the identity gather index (the Range op's "
                                 "i64 output; its IE-level si32 view is the "
                                 "low words)",
                }
    # 141: the [16,1152] i8 LessEqual — verified against the exact form
    for a in addends:
        if a + 18432 <= sec_size:
            t = arr[a:a + 18432].reshape(16, 1152)
            expect = np.ones((16, 1152), dtype=np.uint8)
            for r in range(16):
                expect[r, 1137 + r:] = 0
            if (t == expect).all():
                out["INTERNAL_CONSTANT_141"] = {
                    "const_rel": hex(a), "file_off": hex(const_off + a),
                    "size": 18432, "dtype": "i8",
                    "value": "le[r][j] = (j <= 1136+r)",
                    "dma_records": sorted(set(r for _, r in addends[a])),
                    "semantics": "the exact IR LessEqual causality template "
                                 "(zeros exactly [1137+r, 1151])",
                }
                # 140 = the preceding 64-B-aligned byte
                if arr[a - 64] == 1 and arr[a - 63:a].max() == 0:
                    out["INTERNAL_CONSTANT_140"] = {
                        "const_rel": hex(a - 64), "file_off": hex(const_off + a - 64),
                        "size": 1, "dtype": "i8", "value": "1 (splat)",
                        "dma_records": sorted(set(r for _, r in
                                                  addends.get(a - 64, []))),
                        "semantics": "the BitwiseAnd scalar-1 splat (its "
                                     "64-B pool alignment is the misread "
                                     "that painted 141's band at [48..63])",
                    }
    if "--json" in sys.argv:
        print(json.dumps(out, indent=1))
    else:
        for k, v in out.items():
            if isinstance(v, dict):
                print(f"{k}:")
                for kk, vv in v.items():
                    print(f"    {kk}: {vv}")
            else:
                print(f"{k}: {v}")
    ok146 = "INTERNAL_CONSTANT_146" in out
    ok141 = "INTERNAL_CONSTANT_141" in out
    print("\nEXTRACTION VERDICT:",
          "BOTH CONSTANTS EXACT" if (ok146 and ok141) else "MISSING/SIGMA MISMATCH")
    return 0 if (ok146 and ok141) else 1


if __name__ == "__main__":
    sys.exit(main())
