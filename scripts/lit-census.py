#!/usr/bin/env python3
"""lit-census.py — the machine-derived census of the reference lit tree.

Input: the pinned npu_compiler checkout (0ce4ad625), tests/lit/.
Output: docs/data/lit-census.tsv (per-file rows),
        docs/data/lit-census-passes.tsv (per-pass-invocation counts),
        docs/data/lit-census-summary.txt (the headline numbers).

Everything is derived by grep/parse — nothing hand-counted.
"""

import collections
import re
import subprocess
import sys
from pathlib import Path

REF = Path.home() / "Code/github.com/openvinotoolkit/npu_compiler"
LIT = REF / "tests" / "lit"
OUT = Path(__file__).resolve().parent.parent / "docs" / "data"

RUN_RE = re.compile(r"^//\s*RUN:\s*(.*)$", re.M)
# the pass/tool invocations on RUN lines: `vpux-opt --pass-name`,
# `vpux-iec`, `vpux-elf`, tool binaries, %s placeholders
TOOL_RE = re.compile(r"(?<![\w-])([A-Za-z][\w-]*)")
TOOL_STOP = {"FileCheck", "true", "false", "not", "and", "if", "else", "env",
             "rm", "cp", "mv", "cat", "echo", "bash", "sh", "python"}
PASS_RE = re.compile(r"--([A-Za-z0-9][\w-]*)")
REQUIRES_RE = re.compile(r"^//\s*REQUIRES:\s*(.*)$", re.M)


def main() -> int:
    if not LIT.is_dir():
        print(f"reference lit tree not found: {LIT}", file=sys.stderr)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    pass_counts = collections.Counter()
    tool_counts = collections.Counter()
    platform_counts = collections.Counter()
    suffix_counts = collections.Counter()
    check_counts = collections.Counter()
    n_files = 0
    n_mlir = 0

    for f in sorted(LIT.rglob("*")):
        if not f.is_file():
            continue
        n_files += 1
        suffix_counts[f.suffix] += 1
        if f.suffix != ".mlir":
            continue
        n_mlir += 1
        text = f.read_text(errors="replace")
        rel = f.relative_to(LIT)
        runs = RUN_RE.findall(text)
        passes = []
        tools = []
        for r in runs:
            for t in TOOL_RE.findall(r):
                if t in TOOL_STOP or len(t) <= 2 or t.split("-")[0].isdigit():
                    continue
                tools.append(t)
                tool_counts[t] += 1
            for p in PASS_RE.findall(r):
                if p in ("split-input-file", "platform"):
                    continue
                passes.append(p)
                pass_counts[p] += 1
        reqs = REQUIRES_RE.findall(text)
        for r in reqs:
            for tok in r.replace("||", " ").split():
                if tok.startswith("platform-"):
                    platform_counts[tok[len("platform-"):]] += 1
        n_checks = len(re.findall(r"CHECK", text))
        check_counts["checks"] += n_checks
        rows.append((str(rel), len(runs), ";".join(passes), ";".join(tools),
                     ";".join(reqs), n_checks))

    with open(OUT / "lit-census.tsv", "w") as fh:
        fh.write("file\tn_run_lines\tpasses\ttools\trequires\tn_checks\n")
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")

    with open(OUT / "lit-census-passes.tsv", "w") as fh:
        fh.write("pass\tn_files_invoking\n")
        for p, c in sorted(pass_counts.items(), key=lambda kv: -kv[1]):
            fh.write(f"{p}\t{c}\n")

    per_dir = collections.Counter()
    for r in rows:
        per_dir[str(Path(r[0]).parent)] += 1

    lines = []
    lines.append(f"files (all): {n_files}")
    lines.append(f".mlir files: {n_mlir}")
    lines.append(f"suffixes: {dict(suffix_counts.most_common())}")
    lines.append(f"total CHECK occurrences: {check_counts['checks']}")
    lines.append(f"distinct pass flags invoked: {len(pass_counts)}")
    lines.append(f"distinct tools: {len(tool_counts)}")
    lines.append("top tools: " + ", ".join(f"{t}={c}" for t, c in tool_counts.most_common(10)))
    lines.append("platform coverage (REQUIRES): " +
                 ", ".join(f"{p}={c}" for p, c in sorted(platform_counts.items())))
    lines.append("per-directory .mlir counts (top 30):")
    for d, c in per_dir.most_common(30):
        lines.append(f"  {d}: {c}")
    summary = "\n".join(lines)
    with open(OUT / "lit-census-summary.txt", "w") as fh:
        fh.write(summary + "\n")
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
