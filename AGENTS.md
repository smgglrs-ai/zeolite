# AGENTS.md

Operational index for AI coding agents (and humans in a hurry) working
in this repo. This file points at everything else; it intentionally
duplicates nothing -- one read should orient a fresh session.

## Read in this order

1. **[TRANSLATION_PLAN.md](TRANSLATION_PLAN.md)** -- the plan *and* the
   state log. The "Hard rules" section is absolute. The **tail stage
   entries are the live, ranked `NEXT:` ladder** -- that is where
   "what to work on next" lives, updated every round. Note: the
   document's header block (Current state / Hard rules / stage plan) is
   duplicated mid-file; the stage log with the STATUS entries follows
   the second copy.
2. **[docs/vpux-coverage-census.md](docs/vpux-coverage-census.md)** --
   the machine-derived pass-coverage audit. Reproduce with
   `scripts/vpux-census-supply.py` + `zeolite vpux-census` +
   `scripts/vpux-census-diff.py`.
3. **Campaign ledgers** -- `docs/vpux-qwen-golden.md` (Qwen campaign,
   closed: byte-identical), `docs/vpux-dsgolden.md` (DeepSeek campaign,
   open), and the per-mile `docs/vpux-*-report.md`. The ledger entry in
   the plan's tail names the current milestone.
4. **[CONTRIBUTING.md](CONTRIBUTING.md)** -- toolchain, what "green"
   means, commit rules, and the Comments rule.
5. **[README.md](README.md)** -- the "Roadmap to done" table: the
   workstream-level view with links.

## Ground rules specific to this repo

- The code is a **1:1 translation of Intel's C++** -- style divergences
  from idiomatic Rust are usually deliberate fidelity. Every function
  carries its `// file.cpp:NNN` citation; never delete one.
- **No local Kani/CBMC** (Hard rule 0 -- a local run OOM-killed the
  host; ulimit caps virtual memory, not physical). Local verification
  is `cargo test` + proptest only.
- **Hardware gates** (`zeolite exec*`, `l0diff`) need a real NPU
  (`/dev/accel`, `intel_vpu` KMD). They cannot run in CI or on
  arbitrary hosts.
- **Comments describe the code, not the journey**: no session history,
  war stories, or commit hashes in comments; process notes go in the
  commit message or the gitignored `devlog.md` (see CONTRIBUTING.md).
- **CLI trap**: `zeolite blob <path>` (and `blob-dpu`, `blob-shave`)
  take their positional argument as an **output** path; the writers
  refuse flag-like paths, and any `--help` prints usage.
- Reference checkouts of Intel's C++ live outside the repo (the pinned
  paths are in TRANSLATION_PLAN.md's header). Citations name files
  relative to those checkouts.
- The blob gates are byte gates: any change that alters `zeolite blob`
  output by one byte FAILS, even if tests pass.

## The commit gate

Every commit passes `.githooks/pre-commit` — the fmt (always, both CI
scopes) + clippy (on Rust/manifest staging, both CI arms with the
frozen allowlist) + actionlint (on workflow staging) + zola (on docs
staging) mirror of `.github/workflows/ci.yml`. Per-clone setup, once:

```sh
git config core.hooksPath .githooks
```

Fail closed; `--no-verify` is forbidden for agent commits. Kani stays
CI-only (Hard rule 0); `cargo test` and cargo-deny stay round/CI-class.

## What "green" means before finishing

```sh
cargo build --all-targets
cargo test --release            # includes the byte-identity gates
cargo fmt --all --check
```

Plus, when touching emit paths on an NPU-equipped host: the relevant
`zeolite exec*` / `l0diff` hardware gate. Keep the tree green at every
commit and sign off commits (`git commit -s`).
