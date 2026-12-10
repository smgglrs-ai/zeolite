#!/usr/bin/env python3
"""q14-down-addr-map.py — the FULL per-part CMX staging-base map at the
ORDER-FIXED state: for every mlp.down_proj fused part (70/layer x 27 +
the layer-27 band), our word0 vs the golden word0 (masked 0x0FFFFFFF),
with the per-layer address sequence printed for BOTH — the allocator
composition ground truth (mission part 2).

usage: q14-down-addr-map.py OURS.blob GOLDEN.blob OURS-CMX-log
"""
import mmap
import re
import struct
import sys
from collections import Counter


def section(path, name):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    e_shoff = struct.unpack_from("<Q", m, 0x28)[0]
    e_shent = struct.unpack_from("<H", m, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", m, 0x3C)[0]
    e_shstr = struct.unpack_from("<H", m, 0x3E)[0]
    hdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shent
        hdrs.append((struct.unpack_from("<I", m, off)[0],
                     struct.unpack_from("<Q", m, off + 0x18)[0],
                     struct.unpack_from("<Q", m, off + 0x20)[0]))
    st = hdrs[e_shstr][1]
    for n, off, size in hdrs:
        b = st + n
        e = m.find(b"\x00", b)
        if m[b:e].decode() == name:
            return m, off, size
    raise SystemExit(f"no section {name}")


PAT = re.compile(
    r"const-slot: off=(\d+) size=(\d+) (.*) head=([0-9a-f]*) attrs=\[([^\]]*)\] loc=Some\(\"([^\"]*)\"\)"
)


def main(ours_path, gold_path, manifest):
    ma, oa, sa = section(ours_path, "buffer.Constant.0.constant")
    mg, og, sg = section(gold_path, "buffer.Constant.0.constant")
    parts = []
    for line in open(manifest, errors="replace"):
        m = PAT.search(line)
        if not m:
            continue
        loc = m.group(6)
        if "mlp.down_proj" not in loc or "as_convolution_fused_constant" not in loc:
            continue
        mm = re.search(r"layers\.(\d+)\..*MatMulmatmul_(\d+)\.", loc)
        parts.append((int(mm.group(1)), int(mm.group(2)), int(m.group(1)), loc))
    parts.sort(key=lambda p: (p[0], p[1]))
    print(f"{len(parts)} down parts")
    ours_seq = {}
    gold_seq = {}
    for L, k, off, loc in parts:
        w0o = struct.unpack_from("<I", ma, oa + off)[0] & 0x0FFFFFFF
        w0g = struct.unpack_from("<I", mg, og + off)[0] & 0x0FFFFFFF
        ours_seq[(L, k)] = w0o
        gold_seq[(L, k)] = w0g
    for L in (0, 1, 27):
        seq_o = [ours_seq[(L, k)] for k in range(70)]
        seq_g = [gold_seq[(L, k)] for k in range(70)]
        print(f"\n== layer {L} ==")
        print("ours:", " ".join(hex(x) for x in seq_o))
        print("gold:", " ".join(hex(x) for x in seq_g))
    # global census of distinct bases
    print("\nours distinct bases:", sorted(Counter(ours_seq.values()).items())[:16])
    print("gold distinct bases:", sorted(Counter(gold_seq.values()).items())[:40])
    # by position within the band, gold deltas between consecutive parts
    for L in (0,):
        seq_g = [gold_seq[(L, k)] for k in range(70)]
        ds = [seq_g[i+1] - seq_g[i] for i in range(69)]
        print(f"layer {L} gold consecutive deltas:", Counter(hex(d) for d in ds).most_common(8))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
