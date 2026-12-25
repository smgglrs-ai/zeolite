#!/usr/bin/env python3
"""scripts/r25-gqa-band-locdiff.py <on-dump> <off-dump> — the loc-reader
bisect (LFM round 25, item 1).

Both inputs are gqa18_loc_bisect dumps: `===== AFTER <boundary> =====`
sections of `pad+name<TAB>loc` lines. The lens: the NAME sequence
(the loc column stripped) must be identical for every boundary up to
the loc-reader; the FIRST diverging boundary brackets the reader, the
first mismatching index names the swapped ops.

With --verbose also reports boundaries where only the LOC column moved
(the stamp's own footprint vs a real order change).
"""

import sys


def load(path):
    """Parse by OCCURRENCE (duplicate member names — three canonicalizers,
    two MoveDeclarationsToTop — must not collapse)."""
    labels = []
    sections = []
    cur = None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("===== AFTER "):
                cur = []
                labels.append(line[len("===== AFTER ") : -len(" =====")])
                sections.append(cur)
            elif cur is not None:
                cur.append(line)
    return labels, sections


def names(lines):
    return [ln.split("\t")[0] for ln in lines]


def main():
    on_labels, on = load(sys.argv[1])
    off_labels, off = load(sys.argv[2])
    if on_labels != off_labels:
        print(f"BOUNDARY LIST DIVERGED: {len(on_labels)} vs {len(off_labels)}")
        for i, (a, b) in enumerate(zip(on_labels, off_labels)):
            if a != b:
                print(f"  first differing boundary #{i}: {a!r} vs {b!r}")
                break
        sys.exit(1)
    verbose = "--verbose" in sys.argv
    first = True
    loc_only = []
    for i, label in enumerate(on_labels):
        n_on, n_off = names(on[i]), names(off[i])
        if n_on != n_off:
            if first:
                print(f"FIRST ORDER DIVERGENCE AT BOUNDARY #{i}: {label}")
                for j, (x, y) in enumerate(zip(n_on, n_off)):
                    if x != y:
                        lo = max(0, j - 4)
                        hi = min(len(n_on), j + 4, len(n_off))
                        print(f"  first mismatching op index {j}:")
                        for k in range(lo, hi):
                            print(f"    on [{k}] {n_on[k]!r}")
                            print(f"    off[{k}] {n_off[k]!r}")
                        break
                print(f"  lengths: on={len(n_on)} off={len(n_off)}")
                first = False
            elif verbose:
                print(f"  (more divergences at #{i}: {label})")
        elif verbose:
            moved = sum(
                1
                for ln_on, ln_off in zip(on[i], off[i])
                if ln_on.split("\t")[-1] != ln_off.split("\t")[-1]
            )
            if moved:
                loc_only.append((i, label, moved))
    if first:
        print("NO ORDER DIVERGENCE — the name sequence is identical at every boundary")
    if verbose:
        for i, b, m in loc_only:
            print(f"  loc-only movement at #{i} {b}: {m} ops")


if __name__ == "__main__":
    main()
