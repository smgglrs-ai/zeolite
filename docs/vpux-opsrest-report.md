# The remaining-dialects batch (stage39-opsrest)

**The 100%-coverage program, batch 3 — the FINAL ops batch of the
vocabulary phase: every remaining dialect def registered. The census
goal table reads 972/972.** Batch 1 was IE (stage39-opsie, 237 rows),
batch 2 was VPU (stage39-opsvpu, 262 rows); this batch closes
everything else — VPUIP, VPUIPDPU, VPURT, Const, Shave, VPURegMapped,
bytecode, ELF, ELFNPU37XX, VPUMI37XX, VPUMI40XX, VPUASM, Core,
Config, Net, HostExec, NPUReg40XX, NPUReg50XX, NPUReg60XX.

Everything here is machine-derived by the committed generator
(`scripts/opsrest-td-transcribe.py` — the IE batch's self-verifying
transcriber, generalized to every dialect tree; idempotent, `--check`
drift guard, rustfmt-clean output, supply-diffed row for row) against
the pinned npu_compiler checkout (0ce4ad625).

## (a) The per-dialect counts landed

| Dialect | supply rows | registered | notes |
|---|---|---|---|
| VPUIP | 57 | 57 | the async-wrapping/bufferization surface; +20 rows the CORRECTED census recovered (see b) |
| VPUIPDPU | 83 | 83 | the descriptor-level DPU ops (NPU37XX tree 45 + shared 8 + NPU40XX 6 + NPU50XX 9 + NPU60XX 12 + 3 interfaces) |
| VPURT | 9 | 9 | barrier/work-item ops (SW.Runtime dotted mnemonic preserved) |
| Const | 9 | 9 | Declare/Rodata/Data — the constant-section vocabulary |
| Shave | 16 | 16 | meta-ops incl. the CustomOp.* dotted family |
| VPURegMapped | 15 | 15 | register-mapped descriptors + 6 interfaces/traits |
| Bytecode | 110 | 110 | the VM instruction surface (dotted mnemonics add.i64 …) |
| ELF | 29 | 29 | the unprefixed-def tree (DataSectionOp class names) |
| ELFNPU37XX | 18 | 18 | arch ELF ops + interfaces |
| VPUMI37XX | 21 | 21 | mapped-inference tasks |
| VPUMI40XX | 24 | 24 | incl. PPETask + DPUInvariant |
| VPUASM | 16 | 16 | asm-level DMA/invariant ops |
| Core | 7 | 7 | the shared core interfaces (MultiView/GroupedView/…) |
| Config | 9 | 9 | pipeline-options/constraint ops |
| Net | 6 | 6 | network metadata ops |
| HostExec | 2 | 2 | |
| NPUReg40XX / 50XX / 60XX | 14 each | 14 each | register-level DMA/barrier tasks |
| **Total (this batch)** | **473** | **473** | 407 ops + 53 interfaces + 13 traits |

With IE (237) and VPU (262): **972/972 — the vocabulary phase
COMPLETE.**

Each entry carries (the same contract as the IE/VPU batches):

- the **.td citation** — `<td_rel>:<line> def <DefName>` (file:line +
  def name, the 1:1 form);
- the **semantic .cpp** — resolution chain, all 473 resolved: per-op
  file 92, def-name method index 200, class mention 48, interface
  file 48, shared ops.cpp 57; 28 resolve into `transforms/passes/`
  trees (marked `(transforms)` in the ledger) — the honest case where
  the ONLY file mentioning the def is the pass that consumes it (the
  arch-specific VPUIPDPU NPU50XX/60XX ops live solely in their
  expand_dpu_config pass files; no separate semantic file exists);
- the **.td summary**;
- the **trait list** — bracket entries + additional base-list
  elements + `# X.traits` concatenations, `DeclareOpInterfaceMethods<
  I, ["m"]>` collapsed to `I(m)`, comments stripped;
- the **operand/attribute/result/region tuples** — paren-matched
  extraction, operands vs attributes split by the IE batch's Attr
  heuristic EXTENDED to the `*Prop` property spellings
  (`DmaDescriptorProp`, `UnitProp` — the NPUReg40XX prop-dict ops).

## (b) The census corrections (evidence-backed, landed FIRST)

The mission goal was "934/934 mnemonics registered (or the honest
remainder … reclassified with evidence)". Auditing the supply census
before transcribing found the 934 figure itself was measuring wrong —
three bugs in `census_ops()`, each pinned with file:line evidence:

1. **The 400-char mnemonic window crossed def boundaries.** `def
   IsNotSymElementsAttr` (dialect/const/ops.td:144) is an
   `AttrConstraint` — NOT an op — but the next def's `Const_Op<
   "Rodata"` fell inside its window, manufacturing a phantom op (the
   source of the committed census's `Const / Rodata` duplicate).
   Likewise `VPUMI37XX_PPETaskOp` (:490) and `VPUMI40XX_PPETaskOp`
   (:809) recorded their NEIGHBORING DPUInvariantOp's mnemonic.
   Fixed: the window is bounded at the next `def`.
2. **Mnemonics in 2nd template-arg position were missed.**
   `VPUIP_TaskOp<1, "NNDMA", …>` spellings put the mnemonic second;
   the old regex missed the def's own header and (when a neighbor was
   within 400 chars) matched the neighbor's instead — or nothing. The
   committed census was missing **21 real ops**: the WHOLE VPUIP
   TaskOp family (NNDMA, PermuteDMA, ConvertDMA, NCEClusterTask,
   PPETask, SwKernelRun "SW.Kernel", BarProgDMA, EnqueueDMA, ExpandDMA,
   FetchDMA, GatherDMA, PerAxisTileDMA, ReadOnlyDMA, SkipDMA,
   SpaceToDepthDMA, SyncDMA, DepthToSpaceDMA, UpsamplingDMAOp,
   CompressDMAOp, DecompressDMAOp) + VPUASM_PPETask. Fixed: a
   fallback reads the first quoted template argument of an Op-ish
   base.
3. **Unprefixed def names landed in a `?` bucket.** The ELF/const/
   core/… trees spell def names bare (`def DataSectionOp : ELF_Op<
   "CreateSection">`); the census derived the dialect from the def
   name prefix only, parking 45 rows in `?`. Fixed: the dialect comes
   from the td file's own dialect directory when the name carries no
   prefix.

**Net effect on the denominator: 952 rows / 934 unique per-dialect
mnemonics → 972 rows / 972 unique (dialect, mnemonic) pairs, with the
3 within-dialect collisions GONE** (2 were the PPETask mis-mnemonics,
1 the phantom Rodata). Every delta is a real def in the pinned tree —
this is not reclassification to shrink the goal, it is correction to
measure it: the honest target was never 934, it was 972.

Also repaired (found while re-running the census): the merge commit
5881ee6 left **git conflict markers inside docs/data/census/
coverage-ops.tsv and coverage-summary.json** — the committed census
data was corrupted (two conflicting stage39 sides interleaved). The
atomic regeneration replaces both with clean machine-derived files;
coverage-passes.tsv and llm-gap.tsv were never conflicted and are
byte-identical to HEAD.

## (c) The final census table

`coverage-ops.tsv` / `coverage-summary.json` (regenerated atomically;
scanner semantics unified — see (e)):

| Dialect | supply | modeled | registered |
|---|---|---|---|
| Bytecode | 110 | 0 | **110** |
| Config | 9 | 0 | **9** |
| Const | 9 | 1 | **9** |
| Core | 7 | 1 | **7** |
| ELF | 29 | 0 | **29** |
| ELFNPU37XX | 18 | 0 | **18** |
| HostExec | 2 | 0 | **2** |
| IE | 237 | 68 | **237** |
| NPUReg40XX | 14 | 0 | **14** |
| NPUReg50XX | 14 | 0 | **14** |
| NPUReg60XX | 14 | 0 | **14** |
| Net | 6 | 0 | **6** |
| Shave | 16 | 0 | **16** |
| VPU | 262 | 37 | **262** |
| VPUASM | 16 | 0 | **16** |
| VPUIP | 57 | 19 | **57** |
| VPUIPDPU | 83 | 0 | **83** |
| VPUMI37XX | 21 | 0 | **21** |
| VPUMI40XX | 24 | 0 | **24** |
| VPURT | 9 | 5 | **9** |
| VPURegMapped | 15 | 0 | **15** |
| **Total** | **972** | **131** | **972 (100%)** |

Pass-side census byte-identical to HEAD: 533 members — translated 89,
translated-emitter 9, implemented-unregistered 3, noop family 70, loud
gap 152, silently absent 210. (The one thing this batch had to defend:
the generated table's per-def .cpp citations initially tripped the
pass census's emitter index (`VPUIP.StaticAlloc`'s only mention site
IS convert_allocations_to_declarations.cpp) — the generated registry
tables are now excluded from that index in `vpux-census-diff.py`,
keeping the pass classification unchanged.)

## (d) The behavioral ledgers per dialect

`docs/data/census/opsrest-behavioral-followups.tsv` — per def, the
machine-detected semantic surface of its resolved .cpp (the pass
campaign's entry map). Flags are regex-derived from the cited file;
for shared-file resolutions (ops.cpp fallback, `(transforms)`
mentions) they are an UPPER BOUND attributed to every def resolving
there — same honesty class as the IE ledger:

| dialect | defs | infer | verifier | builders | regions | canonicalize | fold |
|---|---|---|---|---|---|---|---|
| VPUIP | 57 | 7 | 48 | 25 | 2 | 4 | 5 |
| VPUIPDPU | 83 | 0 | 56 | 0 | 7 | 0 | 0 |
| Bytecode | 110 | 0 | 39 | 6 | 8 | 0 | 0 |
| ELF | 29 | 0 | 0 | 3 | 8 | 0 | 0 |
| ELFNPU37XX | 18 | 0 | 1 | 2 | 6 | 0 | 0 |
| VPUMI40XX | 24 | 0 | 15 | 2 | 1 | 0 | 0 |
| VPUMI37XX | 21 | 0 | 3 | 3 | 1 | 0 | 0 |
| NPUReg40XX | 14 | 0 | 1 | 11 | 0 | 0 | 0 |
| NPUReg50XX | 14 | 0 | 1 | 11 | 0 | 0 | 0 |
| NPUReg60XX | 14 | 0 | 1 | 11 | 0 | 0 | 0 |
| Shave | 16 | 0 | 5 | 0 | 4 | 0 | 0 |
| VPUASM | 16 | 0 | 0 | 4 | 3 | 0 | 0 |
| VPURegMapped | 15 | 0 | 3 | 0 | 1 | 0 | 0 |
| Const | 9 | 0 | 9 | 8 | 2 | 8 | 9 |
| Config | 9 | 0 | 3 | 0 | 3 | 0 | 0 |
| Net | 6 | 0 | 2 | 3 | 4 | 0 | 0 |
| Core | 7 | 0 | 5 | 5 | 0 | 5 | 5 |
| VPURT | 9 | 0 | 5 | 2 | 1 | 0 | 0 |
| HostExec | 2 | 0 | 0 | 1 | 1 | 0 | 0 |
| **Total** | **473** | **7** | **197** | **97** | **52** | **17** | **19** |

Reading: the verifier surface is the big debt (197 defs — VPUIPDPU's
56 and Bytecode's 39 dominate), builders second (97 — the NPUReg
descriptor builders), inferReturnTypes nearly free (7, all VPUIP).
Combined with the IE ledger (237 defs) and the VPU inventory, the
pass campaign has a machine-derived per-op entry map for all 972.

## (e) Census scanner semantics unified (OPSIE/OPSVPU RECONCILE)

The opsvpu round counted the generated tables as MODELED (262/262
"modeled"); the opsie round introduced REGISTERED (vocabulary) vs
MODELED (referenced) but only wired the IE forms. This batch unifies:
**every registration form counts toward REGISTERED** (curated
`D::new`/`OpDefinition::new`, `ie_def(`, `opsrest_def(`, and the VPU
macros `vpux_op_def!`/`vpu_op_interface!` — the latter were never in
the REGISTERED pattern, so VPU read 24/262 registered), and **the
generated tables no longer count toward MODELED** (which reverts to
its stage38 meaning: referenced by IR/pass code — VPU 37, IE 68, total
131). The two columns now measure disjoint things and the goal table
is honest: registered 972/972, modeled 131/972 (the behavioral
campaign's true starting line).

## (f) The pass-campaign entry map (the ranked next surface)

1. **Verifiers** — 197 remaining-dialect + 237 IE + the VPU
   per-op .cpp surface: the single largest machine-mapped debt;
   VPUIPDPU (56) and Bytecode (39) are the deepest single-dialect
   chunks.
2. **Builders** — 97 (NPUReg40/50/60XX descriptor builders 11 each:
   the same DmaDescriptorProp machinery our task_sections.rs already
   emits bytes for — the byte-level twin reconciliation the opsvpu
   report flagged).
3. **inferReturnTypes** — 7, all VPUIP (the TaskOp family's
   VPUIP_InferLayerReturnTypes code) — small, and it unblocks
   async-wrapping consumers.
4. **Canonicalize/fold** — 36 combined, concentrated in Const/Core
   (the shared const ops.cpp surface).
5. **The pass side** (unchanged by this batch): 152 loud gaps + 210
   silently absent of 533 — the docs/vpux-coverage-census.md §4 table
   remains the ranked owner list.

## Gates

- `cargo test` (via `scripts/build-sem.sh`): **1109 passed / 0
  failed** — including the 4 new opsrest tests (supply parity +
  per-dialect table, citations, registry resolution + structure
  survival, spot checks) and the five full-blob byte gates.
- `zeolite blob` sha256
  `795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
  — unchanged.
- `cargo fmt --check` clean; `opsrest-td-transcribe.py --check` no
  drift; `vpux-census-supply.py` / `vpux-census-diff.py` re-runs
  idempotent (the second run changes nothing).
- Goldens + corpus READ-ONLY (untouched); every cargo invocation
  through the semaphore.
