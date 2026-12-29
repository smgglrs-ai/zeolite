# zeolite status

## 2026-12-29b — zeolite #2 closed: the driver-side NPU memory-accounting
## investigation (census + gap analysis + design + bounded probe)

The question asked five times during the OOM war — *what would need to
change in the drivers to properly account memory?* — answered on
[#2](https://github.com/smgglrs-ai/zeolite/issues/2#issuecomment-8202465594)
and **closed as answered**. The verdict: the kernel driver already has
both accounting classes (device-wide `npu_memory_utilization`; per-process
DRM fdinfo `drm-total/resident/shared-memory`, live-verified on the LNL
NPU, kernel 7.3.8); the blindness is the Level Zero layer nulling the
entire sysman memory surface (32/32 slots + device slots 1/3/16, verified
live by ctypes against the zeolite-l0 cdylib) and reporting
`totalSize = 0` with no `physicallyDiscrete` — plus the unreported UMA
fact that NPU memory IS host DDR (double-ledgered shmem pages, pinned
live: 3.84 GB device-wide vs 3.5 GB on the workload fd vs 7.0 GB RSS at
peak, Qwen f16-ov blob exec-graph run). The design (zes tables backed by
fdinfo/sysfs + the shared-pool properties) is recorded on the issue as
GOALS with falsifiable criteria; the GB10 `NV_COHERENT_GPU_MEM_MODE_*`
comparison class is grounded with sources. Evidence bundle:
`scripts/mem-census/` @ `2a96f4e` (sampler + sysman-null probe + the
recorded runs; no driver code changed). Also observed en route: four
pre-existing "unnecessary parentheses" warnings in the lib surfaced only
by the tool workspace's standalone build (`hw_info.rs:49`,
`ngraph_passes.rs:622`, `shape_eval.rs:440/451`) — org#10 debt-class,
not this round's.

## 2026-12-29 — the org #9 dependency-versions sweep round (+ the
## gate-integrity rider)

The sweep round (org [#9](https://github.com/smgglrs-ai/org/issues/9),
the noren #6 template shape) plus the org#10 architecture audit's
gate-integrity rider, landed as one round under the repo lease.

- **The audit** (cargo-deny 0.21.0, org shared default policy,
  `--all-features`): **all four GREEN** on the two-package tree
  (zeolite + libc) — zero RUSTSEC, zero yanked, licenses exactly
  covered, sources clean. Maintenance: the deliberate libc 0.2.191 →
  0.2.192 patch bump (`cargo update -p libc`).
- **The cargo-deny gate wired and green** (`8ceb75f`, org #5 rung C —
  closing the audit's D6 row):
  `smgglrs-ai/.github/.github/workflows/cargo-deny.yml@v5`, shared
  default policy, zero tracked exceptions. First green run 52540011761
  (25 s).
- **ci.yml's trigger pointed at a nonexistent branch** (`master`; the
  default is `main`) — **zeolite's CI had NEVER run**; every
  "suite green" claim was laptop-only (the org#10 audit's V2). Fixed
  (`516073f`) + `workflow_dispatch` + the first real runs.
- **The first real CI run's findings** (run 52541065167), each fixed
  or recorded, never forced:
  - `swz_probe_writes_the_file` + `dump_layer_blob_tmp` +
    `dump_ffn_blob_tmp` — three default-suite unit tests writing to a
    hardcoded `/tmp/opencode/...` (a session environment convention
    leaked into repo code; OpenOptions does not create parent dirs, so
    they failed deterministically on runners). Fixed with portable
    `std::env::temp_dir()` paths (`a2e4f39`, `e58acce`). The remaining
    ~25 `/tmp/opencode` sites are `#[ignore]`d campaign harnesses that
    `create_dir_all` — recorded for the org#10 path-convention cleanup.
  - **The corpus gates went hermetic** (`24055fd` + `cf14e3f` +
    `12075d2` + `d10076c`): run 52546029926's census showed
    ds46_freelist_pin hard-failing on the cache-only corpus while
    vpux_frontend_check vacuously soft-skipped all five entries. The
    five GB-free fixtures (xml+bin, 724K) + their golden reference
    blobs (1.3M) are COMMITTED (tests/corpus/ + tests/*.blob + the
    pinned manifest); corpus_dir() is repo-first with the cache as
    fallback — all 55 definitions, after the fail-fast ladder
    (52554730748) showed the whole campaign-probe layer behind the
    same cache dependency; the soft-skip became a panic. CI's Test
    step runs `--no-fail-fast` (one run = the complete census, the
    ladder lesson). The 1.5G deepseek-genai golden stays cache-only
    (fail-closed at `4f2b1ab`).
  - **The complete census's three classes** (run 52558631927, 24
    failures): (1) nine more shave kernels embedded (140K, the
    gqa/mnist/m4 chains' emissions — the fixture table now carries
    15 kernels); (2) all nine wall-clock compile_perf gates
    `#[ignore]`d with the recorded reason (benchmarks vs reference
    hardware; the 2-core runner measures 2.6x — the repo's own
    hardware-gate convention); (3) the gqa14 refdump-cache cross-test
    ORDER dependency (gqa14_dbg3 sorts before gqa7_dbg — a fresh
    runner could never satisfy it) replaced by an inline emission via
    the new shared tests/gqa_emit_common.rs (the zdec17_dbg_common
    pattern). Run 52564429478 left two gqa7 stragglers — the refdump
    write now creates its directory, and the 104-K reference IR dump
    (zattn-gqa-rot.AFTER.ir) is committed at tests/refdump/
    (`0aa3d92`).
  - **The `tests/**` classification gap**: the dorny/paths-filter
    `code` set omitted `tests/**`, so test-only commits skipped
    build-test/fmt/clippy (`af2e7cb`).
  - **clippy RED on its first-ever execution** — pre-existing
    style-class debt in never-clippy'd code (operator precedence, hex
    grouping, duplicated attribute, redundant closure, manual slice
    size, identical if-blocks). Standing red until the org#10 class-1
    burn-down; recorded with the log tail on org#10.
  - **The 8 wall-clock `compile_perf` gates PASS on the 2-core
    runner** — they are not CI-hardware-bound. (They DO flake on the
    loaded laptop: load average 10+ from the parallel NPU-serving epic
    measured 1.807x vs the 1.2x budget, niced — the laptop battery
    skips them with `--skip compile_perf`, 1578 passed / 0 failed.)
  - **kani GREEN on its first-ever CI execution** — 28 harnesses on
    the runner (12m34s), and **fmt green**.
- **The four absent-golden DS gates now FAIL CLOSED** (`4f2b1ab`): the
  DeepSeek genai golden absent → panic with the regeneration pointer
  (scripts/dsgolden-export.py, docs/vpux-dsgolden.md), no more silent
  skips (the org#10 audit's V1). The goldens are GB-class model
  exports, not committable.
- **Recorded for org#10, not flipped** (design decisions):
  `r14_listunpack_probe`'s soft skip (a diagnostic probe) and
  `vpux_frontend_check`'s corpus gate (cache-only corpus → passes
  vacuously on CI runners; needs committed fixtures or an env-gated
  skip design).
- **tempura's zeolite pin** (the audit's V19): `2f9729e`, 5 commits
  behind main, blob-neutral per the audit — low risk, tempura's re-pin
  is its own round.

Commits (all `-s`, pushed): `8ceb75f` (libc + deny gate) → `516073f`
(ci.yml trigger) → `af2e7cb` (tests/** filter) → `4f2b1ab` (fail-closed
goldens) → `a2e4f39` (swz) → `e58acce` (the two dump tests) →
`24055fd` (the hermetic corpus) → `cf14e3f` (the embedded shave
kernels) → `12075d2` (all 55 corpus_dirs repo-first + --no-fail-fast)
→ `d10076c` (the census's three classes) → `0aa3d92` (the gqa7
stragglers). The CI standing state after the round: fmt ✓, kani ✓,
build-test ✓ on the hermetic tree; **clippy ✗ standing red** —
pre-existing style debt in never-clippy'd code, org#10's class-1
burn-down, recorded with its log tail.
