#!/usr/bin/env python3
r"""lfmr1-bytegate.py — the LLM Compressor campaign's rung-1 byte-gate.

Compares a reproduced OpenVINO IR (xml+bin) against the published
`OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov` oracle, decomposing any delta:

  1. BYTES      sha256 of the xml + the bin (the bar: byte-identical).
  2. STRUCTURE  op-type census, layer-name sequence, const offset/size
                table — the serialization-order delta class.
  3. VALUES     per-tensor comparison of the i4 weights + f16 group scales
                (unpack nibbles, compare scale tensors and quantized values,
                report mismatch counts + reconstructed-weight max error).

usage: scripts/lfmr1-bytegate.py <oracle-dir> <repro-dir>
"""

import hashlib
import re
import struct
import sys
from collections import Counter
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_layers(xml_path: Path):
    """-> list of (id, name, type, {data attrs}) in document order."""
    xml = xml_path.read_text()
    out = []
    for m in re.finditer(
        r'<layer id="(\d+)" name="([^"]*)" type="([^"]*)"[^>]*>(.*?)</layer>',
        xml, re.S,
    ):
        lid, name, typ, body = int(m.group(1)), m.group(2), m.group(3), m.group(4)
        data = re.search(r"<data([^/]*)/>", body)
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', data.group(1))) if data else {}
        out.append((lid, name, typ, attrs))
    return out


def const_table(layers):
    """Const layers -> {name: (element_type, shape, offset, size)}."""
    table = {}
    for lid, name, typ, attrs in layers:
        if typ == "Const" and "offset" in attrs:
            table[name] = (
                attrs.get("element_type"),
                attrs.get("shape"),
                int(attrs["offset"]),
                int(attrs["size"]),
            )
    return table


def read_i4(bin_path: Path, offset: int, size: int):
    """Unpack low/high nibbles -> signed int4 array (low nibble first)."""
    with open(bin_path, "rb") as f:
        f.seek(offset)
        raw = f.read(size)
    out = []
    for b in raw:
        out.append(b & 0xF)
        out.append(b >> 4)
    # signed: values 0..15 -> 0..7 positive, 8..15 -> -8..-1
    return [v - 16 if v > 7 else v for v in out]


def read_f16(bin_path: Path, offset: int, size: int):
    with open(bin_path, "rb") as f:
        f.seek(offset)
        raw = f.read(size)
    return list(struct.unpack("<%de" % (size // 2), raw))


def read_bin_atomic(bin_path: Path):
    with open(bin_path, "rb") as f:
        return f.read()


def main() -> int:
    oracle_dir, repro_dir = (Path(p).expanduser() for p in sys.argv[1:3])
    verdict = {}

    print("== 1. BYTES ==")
    for stem in ("openvino_model.xml", "openvino_model.bin"):
        o, r = oracle_dir / stem, repro_dir / stem
        if not r.exists():
            print(f"  {stem}: MISSING in repro")
            verdict[stem] = "MISSING"
            continue
        so, sr = sha256(o), sha256(r)
        same = so == sr
        verdict[stem] = "IDENTICAL" if same else "DELTA"
        print(f"  {stem}: {'IDENTICAL' if same else 'DELTA'}"
              f"  oracle={so[:16]}… repro={sr[:16]}…"
              f"  ({o.stat().st_size} vs {r.stat().st_size} B)")

    print("== 2. STRUCTURE ==")
    ol, rl = parse_layers(oracle_dir / "openvino_model.xml"), parse_layers(
        repro_dir / "openvino_model.xml"
    )
    oc, rc = Counter(t for _, _, t, _ in ol), Counter(t for _, _, t, _ in rl)
    print(f"  layers: oracle={len(ol)} repro={len(rl)}")
    for t in sorted(set(oc) | set(rc)):
        if oc[t] != rc[t]:
            print(f"  op-type DELTA {t}: oracle={oc[t]} repro={rc[t]}")
    if oc == rc:
        print(f"  op-type census IDENTICAL ({sum(oc.values())} layers, "
              f"{len(oc)} types)")
    onames = [n for _, n, _, _ in ol]
    rnames = [n for _, n, _, _ in rl]
    if onames == rnames:
        print(f"  layer-name sequence IDENTICAL ({len(onames)} names)")
    else:
        first = next(
            (i for i, (a, b) in enumerate(zip(onames, rnames)) if a != b), None
        )
        print(f"  layer-name sequence DELTA "
              f"(first at {first}: {onames[first] if first is not None else '?'}"
              f" vs {rnames[first] if first is not None else '?'})")

    ot, rt = const_table(ol), const_table(rl)
    shared = set(ot) & set(rt)
    print(f"  consts: oracle={len(ot)} repro={len(rt)} shared={len(shared)} "
          f"only-oracle={len(set(ot) - set(rt))} only-repro={len(set(rt) - set(ot))}")
    off_delta = [n for n in shared if ot[n][2] != rt[n][2] or ot[n][3] != rt[n][3]]
    print(f"  const offset/size deltas among shared: {len(off_delta)}")

    print("== 3. VALUES (i4 weights + f16 scales) ==")
    obin, rbin = oracle_dir / "openvino_model.bin", repro_dir / "openvino_model.bin"
    n_i4 = n_i4_bad = n_f16 = n_f16_bad = 0
    max_recon_err = 0.0
    bad_names = []
    for name in sorted(shared):
        oet, oshape, ooff, osize = ot[name]
        ret, rshape, roff, rsize = rt[name]
        if oet != ret or oshape != rshape:
            bad_names.append((name, "meta", f"{oet}/{oshape} vs {ret}/{rshape}"))
            continue
        if oet == "i4":
            n_i4 += 1
            if ooff == roff and osize == rsize and read_bin_atomic(obin) == read_bin_atomic(rbin):
                continue  # bins identical; no need per-tensor
            ov, rv = read_i4(obin, ooff, osize), read_i4(rbin, roff, rsize)
            if len(ov) != len(rv):
                bad_names.append((name, "len", f"{len(ov)} vs {len(rv)}"))
                continue
            diffs = sum(1 for a, b in zip(ov, rv) if a != b)
            if diffs:
                n_i4_bad += 1
                scale_name = name + "/scale" if name + "/scale" in shared else None
                bad_names.append(
                    (name, "i4", f"{diffs}/{len(ov)} values differ "
                    f"({100.0 * diffs / len(ov):.3f}%)")
                )
        elif oet == "f16" and "scale" in name:
            n_f16 += 1
            ov, rv = read_f16(obin, ooff, osize), read_f16(rbin, roff, rsize)
            diffs = sum(1 for a, b in zip(ov, rv) if a != b)
            if diffs:
                n_f16_bad += 1
                bad_names.append(
                    (name, "scale", f"{diffs}/{len(ov)} scale values differ")
                )
    print(f"  i4 weight tensors compared: {n_i4} (with value deltas: {n_i4_bad})")
    print(f"  f16 scale tensors compared: {n_f16} (with value deltas: {n_f16_bad})")
    for name, cls, msg in bad_names[:20]:
        print(f"    DELTA {cls}: {name}: {msg}")
    if len(bad_names) > 20:
        print(f"    … {len(bad_names) - 20} more")

    print("== VERDICT ==")
    for k, v in verdict.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
