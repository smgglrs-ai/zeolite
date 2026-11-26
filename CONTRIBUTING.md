# Contributing to zeolite

## The rules that matter

Read `TRANSLATION_PLAN.md` first — the "Hard rules" section is
load-bearing (no stand-ins, line citations, pinned layouts, no KMD-call
reordering, gates at every boundary, green at every commit). The code is
a 1:1 translation of Intel's C++ UMD; style divergences from idiomatic
Rust are usually deliberate fidelity, not sloppiness.

## Toolchain

No `rust-toolchain.toml` is pinned, deliberately (same reasoning as
tempura): Kani ships and installs its own pinned toolchain in CI, and
pinning the workspace would fight `cargo kani setup`. Build/test/fmt/
clippy run on current **stable** rustc.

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
