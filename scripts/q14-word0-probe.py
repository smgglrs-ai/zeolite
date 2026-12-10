#!/usr/bin/env python3
"""q14-word0-probe.py — at the ORDER-FIXED state, byte-compare each
not-found const (the mlp.down fused parts) at ITS OWN slot against the
golden: which bytes differ, what the word0 (the embedded CMX base) is
in both, and the per-member delta census.

usage: q14-word0-probe.py OURS.blob GOLDEN.blob OURS-CMX-log
"""
import mmap
import re
import struct
import sys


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
    consts = []
    for line in open(manifest, errors="replace"):
        m = PAT.search(line)
        if m:
            consts.append((int(m.group(1)), int(m.group(2)), m.group(6)))
    from collections import Counter
    diffs = Counter()
    samples = []
    for off, size, loc in consts:
        if "mlp.down_proj" not in loc or "as_convolution_fused_constant" not in loc:
            continue
        ours = ma[oa + off:oa + off + size]
        gold = mg[og + off:og + off + size]
        if ours == gold:
            continue
        idx = [k for k in range(size) if ours[k] != gold[k]]
        # word0 = the relocation-embedded CMX base (masked 0x0FFFFFFF)
        w0o = struct.unpack_from("<I", ours, 0)[0] & 0x0FFFFFFF
        w0g = struct.unpack_from("<I", gold, 0)[0] & 0x0FFFFFFF
        diffs[(Tuple0 := idx[0], idx[-1], len(idx))] += 1
        if len(samples) < 8:
            samples.append((loc, off, idx, w0o, w0g, len(idx), size))
    print(f"down fused parts differing: {sum(diffs.values())}")
    print("diff-extent census (first, last, count):")
    for k, c in diffs.most_common(10):
        print(f"  {k}: {c}")
    for loc, off, idx, w0o, w0g, n, size in samples:
        print(f"  {loc[:80]}")
        print(f"    off={off:#x} size={size} ndiff={n} first={idx[0]} last={idx[-1]}"
              f"  word0 ours={w0o:#x} gold={w0g:#x} delta={w0o-w0g:+#x}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
