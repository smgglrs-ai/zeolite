#!/usr/bin/env python3
"""r27 — per-section op-NAME census over a reference capture (the MLIR
print form), and the section-pair delta: which members fire which op
classes. Anchoring per scripts/lfm-r26-hist-diff.py (func.func @main,
the 2/4-space module-pass forms)."""
import re
import sys
from collections import Counter

sec_re = re.compile(r"^// -----// IR Dump (Before|After) (.*?) //-----")
func_re = re.compile(r"^(\s*)func\.func @main")


def sections(path):
    cur = None
    anchored = False
    done = False
    body_re = None
    header_indent = 0
    hist = Counter()
    with open(path, errors="replace") as f:
        for line in f:
            m = sec_re.match(line)
            if m:
                if cur is not None:
                    yield cur, hist
                cur = f"{m.group(1)} {m.group(2)}"
                hist = Counter()
                anchored = False
                done = False
                body_re = None
                continue
            if cur is None or done:
                continue
            if not anchored:
                fm = func_re.match(line)
                if fm:
                    header_indent = len(fm.group(1))
                    body_re = re.compile(
                        "^ {" + str(header_indent + 2) + "}"
                        r"(?:%(\S+) = )?((?:[A-Za-z][\w]*\.)+[A-Za-z]\w*)[\s({<]"
                    )
                    anchored = True
                    continue
                continue
            stripped = line.rstrip("\n")
            ind = len(stripped) - len(stripped.lstrip())
            if stripped.strip() and ind <= header_indent:
                if func_re.match(stripped) or not body_re.match(stripped):
                    done = True
                    continue
            m = body_re.match(stripped)
            if m:
                hist[m.group(2)] += 1
    if cur is not None:
        yield cur, hist


def main():
    path = sys.argv[1]
    secs = {}
    for name, hist in sections(path):
        secs.setdefault(name, Counter()).update(hist)
        total = sum(hist.values())
        print(f"=== {name}: {total} ops")
    if len(sys.argv) > 3 and sys.argv[2] == "--pair":
        a_name, b_name = sys.argv[3], sys.argv[4]
        a, b = secs[a_name], secs[b_name]
        print(f"=== DELTA {b_name} - {a_name}")
        keys = sorted(set(a) | set(b), key=lambda k: -(b.get(k, 0) - a.get(k, 0)))
        for k in keys:
            d = b.get(k, 0) - a.get(k, 0)
            if d:
                print(f"{d:+6d}  {k}  ({a.get(k, 0)} -> {b.get(k, 0)})")


if __name__ == "__main__":
    main()
