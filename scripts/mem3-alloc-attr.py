#!/usr/bin/env python3
# scripts/mem3-alloc-attr.py — STAGE51-MEM3 (phase 1): the allocation
# profile's post-processor. Parses a walk log's alloc-profile FULL DUMP
# sections (src/alloc_profile.rs), resolves every site's frame addresses
# to file:line via addr2line (PIE: vaddr = runtime - image_base), filters
# the allocator-shim frames, and prints the ALLOCATION TABLE — the top
# sites by peak-live (the transient mass), live, and total flow.
#
# Usage: mem3-alloc-attr.py <walk.log> [<binary>] [--section N]
#   <binary>  defaults to the image_base line's path
#   --section N  parse the Nth FULL DUMP (default: the last)
import re
import subprocess
import sys


def parse_sections(log):
    sections = []
    cur = None
    base = None
    for line in log.splitlines():
        m = re.match(r"alloc-profile: === FULL DUMP \[(\S+)\] live (.+?) peak (.+?) allocs (\d+) \((\d+) B\)", line)
        if m:
            cur = {
                "tag": m.group(1), "live": m.group(2), "peak": m.group(3),
                "allocs": m.group(4), "bytes": m.group(5),
                "classes": [], "sites": {}, "order": [], "base": None,
            }
            sections.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"alloc-profile: image_base (0x[0-9a-f]+)", line)
        if m:
            cur["base"] = int(m.group(1), 16)
            continue
        m = re.match(r"alloc-profile: class \[\d+,\d+\) live (.+?) in (\d+) blocks \(total flow (.+?)\)", line)
        if m:
            cur["classes"].append((m.group(1), m.group(2), m.group(3)))
            continue
        m = re.match(r"alloc-profile: site#(\d+) live (.+?) peak (.+?) total (.+?) n=(\d+)", line)
        if m:
            idx = int(m.group(1))
            cur["sites"][idx] = {
                "live": m.group(2), "peak": m.group(3), "total": m.group(4),
                "n": int(m.group(5)), "addrs": [],
            }
            cur["order"].append(idx)
            continue
        m = re.match(r"alloc-profile:   addrs ((?:[0-9a-f]+ ?)+)", line)
        if m and cur["order"]:
            cur["sites"][cur["order"][-1]]["addrs"] = [int(a, 16) for a in m.group(1).split()]
    return sections


# allocator-shim + runtime frames to skip (everything above the interesting
# caller). addr2line resolves them by name; these patterns are the shim.
SHIM = (
    "alloc_profile", "System::alloc", "System::dealloc", "System::realloc",
    "rust_alloc", "rust_dealloc", "rust_realloc", "__rust_alloc",
    "alloc::alloc::", "llvm", "malloc", "free", "realloc",
    "lang_start", "main", "core::ops::function",
)


def resolve(addrs, base, binary):
    if not addrs or base is None:
        return []
    # PIE: the runtime address = load base + ELF vaddr
    vaddrs = [hex(a - base) for a in addrs]
    try:
        out = subprocess.run(
            ["addr2line", "-f", "-C", "-e", binary] + vaddrs,
            capture_output=True, text=True, check=True,
        ).stdout.splitlines()
    except Exception as e:
        return [f"addr2line failed: {e}"]
    # out: pairs of (function, location)
    frames = []
    for i in range(0, len(out) - 1, 2):
        fn, loc = out[i], out[i + 1]
        frames.append((fn, loc))
    # skip the shim prefix (the hook itself + inlined allocator machinery)
    kept = [(fn, loc) for fn, loc in frames
            if not any(s in fn for s in SHIM) and "alloc_profile.rs" not in loc]
    if not kept:
        kept = frames
    return kept


def mb(s):
    try:
        return float(s.split()[0])
    except Exception:
        return 0.0


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    log = open(sys.argv[1]).read()
    sections = parse_sections(log)
    if not sections:
        print("no alloc-profile FULL DUMP sections found in the log")
        sys.exit(1)
    binary = None
    sec_n = -1
    args = sys.argv[2:]
    if "--section" in args:
        i = args.index("--section")
        sec_n = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    if args:
        binary = args[0]
    sec = sections[sec_n]
    if binary is None:
        # derive from the image_base line if present in the log
        m = re.findall(r"alloc-profile: image_base 0x[0-9a-f]+ \((.+)\)", log)
        if m:
            binary = m[-1]
    print(f"section [{sec['tag']}] live {sec['live']} peak {sec['peak']} "
          f"allocs {sec['allocs']} ({sec['bytes']} B)")
    if binary:
        print(f"binary: {binary}")
    print("\nsize classes (live / blocks / total flow):")
    for live, blocks, flow in sec["classes"]:
        if float(live.split()[0]) > 0 or float(flow.split()[0]) > 0.5:
            print(f"  live {live:>10}  {blocks:>9} blocks  flow {flow}")
    for mode in ("peak", "live", "total"):
        print(f"\n=== TOP SITES BY {mode.upper()} ===")
        sites = sorted(sec["sites"].values(), key=lambda s: -mb(s[mode]))
        for s in sites[:12]:
            if mb(s[mode]) == 0:
                break
            print(f"\n  {mode} {s[mode]:>10}  live {s['live']:>9} peak {s['peak']:>9} "
                  f"total {s['total']:>9}  n={s['n']}")
            for fn, loc in resolve(s["addrs"], sec["base"], binary)[:6]:
                loc_short = loc.replace("/home/fdupont/Code/github.com/smgglrs-ai/zeolite-mem3/", "")
                print(f"    {fn[:110]:<110} {loc_short}")


if __name__ == "__main__":
    main()
