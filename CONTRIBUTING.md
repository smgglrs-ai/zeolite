# Contributing to zeolite

## The rules that matter

Read `TRANSLATION_PLAN.md` first — the "Hard rules" section is
load-bearing (no stand-ins, line citations, pinned layouts, no KMD-call
reordering, gates at every boundary, green at every commit). The code is
a 1:1 translation of Intel's C++ UMD; style divergences from idiomatic
Rust are usually deliberate fidelity, not sloppiness.

## Comments

Comments describe the code as it is, for a reviewer meeting it cold:
what it does, why, and the invariants that pin it. C++ source citations
(`driver.cpp:61-74`) are part of the translation discipline — keep them.

Development process history does not belong in code comments: no
session narrative, war stories ("this bit us twice"), lessons paid,
past mistakes, or commit hashes. Code states the behavior and the
constraint, not how we got there — e.g. `blob`'s overwrite guard says
"the positional argument is an output path", not the story of the files
that got clobbered. Process notes go in:
- **the commit message** — git history is the record of what happened;
- **`devlog.md`** — a gitignored local journal for working notes that
  don't belong in either (see the stub in the repo root).

## Toolchain

`rust-toolchain.toml` pins **rustc 1.101.0** — the org-wide toolchain
floor (owner ruling 2026-12-30, org #9); every CI job pins the same
version (`.github/workflows/ci.yml`). Kani's CI job installs the
pinned verifier (KANI_VERSION 0.67.0) on that floor — the
evidenced-green pairing. A distro `cargo` ignores the pin; use the
rustup shim (`~/.cargo/bin/cargo`).

## Before you push

Everything CI runs, you can run locally:

```sh
cargo build --all-targets                        # bin + lib
cargo build --manifest-path tools/zeolite-l0/Cargo.toml --all-targets
cargo test                                        # 166 tests, pure (no /dev/accel)
cargo fmt --all --check                          # + same in tools/zeolite-l0
scripts/run-kani.sh                               # 28 harnesses, OOM protocol
scripts/run-verus.sh                              # needs the Verus binary (not CI'd)
```

- **Never run bare `cargo kani`** — `scripts/run-kani.sh` runs each
  harness under `ulimit -v 8GB` + a 10-min timeout (an unbounded CBMC
  run OOM-killed a 30 GB host). If a harness hits a cap, tighten its
  `#[kani::unwind]`; do not raise the cap.
- **Hardware gates** (`zeolite exec`, `exec-dpu`, `l0diff`) need a real
  NPU (`/dev/accel`) and cannot run in CI or on arbitrary hosts. Run
  them on NPU-equipped machines when touching the submission, loader, or
  L0 paths.
- **Clippy**: CI enforces `-D warnings` over a frozen baseline allowlist
  (see the clippy job in `.github/workflows/ci.yml`). New lint classes
  fail; fix your code rather than extending the list.

## Commits

Sign off your commits (`git commit -s`). Keep the tree green at every
commit: build, tests, and fmt must pass before you finish.
