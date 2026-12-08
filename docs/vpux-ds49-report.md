# MILE-49 — the sin/cos twin order (MoveReorderBeforeEltwiseOp's clone emission) and the honest decomposition of the remainder

**Session**: stage50-ds49 (solo, Dec 8). **Mission**: the sin/cos twin
order at FA-entry and the final cascade toward `vpux-diff` IDENTICAL.

## (a) THE ROOT (with citations) — one insertion point that did not advance

### The reference's own timeline (every dump on disk, the LLM model)

| boundary | twin state | evidence |
|---|---|---|
| model XML / mid-IE (FuseScale BEFORE/AFTER) | **cos-first** (XML order, Cos layer 114 < Sin 131) | ds46-ref-fsb-BEFORE.ir:11469/11474, ds46-ref-fsa-AFTER |
| AdjustLayouts AFTER | **cos-first**, twins read the AR directly, separated by the mul/cat-chain | probe-ds19-adjlay-after.ir:3221/3227 |
| OptimizeReorders AFTER | **cos-first**, but now a per-twin `IE.Reorder` after each twin (`cos_2919 = Reorder(Cos)`, `sin_2922 = Reorder(Sin)`, both (0,3,1,2)→(0,1,2,3)) | **ds49-or-AFTER.ir:3191/3197 (fresh this session)** |
| ConvertToMemPermute AFTER | **sin-first**: ONE shared reorder after the AR, twins adjacent | ds49-ctmp-AFTER.ir:3180-3182 (fresh) |
| ConvertIEToVPUNCE BEFORE / FA-entry | **sin-first**; exec 60 = sin-named DMA (1639), 61 = sin-SW, 62 = cos-SW | deepseek-genai.ConvertIEToVPUNCE.BEFORE.ir:3186-3187, ds36-fa-before.ir:17187+ |

The flip is **IE.uniquify-branches site 2** (the `:236` member, right
after OptimizeReorders + CSE): the pattern
**`MoveReorderBeforeEltwiseOp`** (uniquify_branches.cpp:836-925,
registered at :1101) — whose doc comment (:815-827) literally diagrams
the twins:

```
//        Operation                 Operation
//        |       |        =>           |
//       Sin     Cos                 Reorder
//        |       |                 |     |
//     Reorder   Reorder           Sin   Cos
```

Mechanics (cited): `:944 rewriter.setInsertionPointAfterValue(parentOp->getResult(0))`
pins the insertion point after the parent (the cos AffineReshape);
`:946-948` creates the ONE shared Reorder there (loc = the ROOT
reorder's — plain cos, the ref dump's `cos_2907` MemPermute later);
`:951-956 rewriter.clone(*eltwiseOp, mapper)` clones each twin at the
builder's CURRENT insertion point — and an OpBuilder's point ADVANCES
past every op it inserts — so the clones land in
`parentOp->getUsers()` iteration order (:898-914), which is MLIR's use
list: **most-recently-added first** = [Sin, Cos] (Cos's use of the AR
was added first at import). The old per-twin Reorders are erased via
`:958 replaceOp`. Result: `[AR, Reorder, Sin, Cos]` — sin-first, the
reference's shape end-to-end.

### OUR bug

`src/vpux/passes/uniquify_branches.rs` — the pattern was translated
(the Sin/Cos diagram unit test existed) but the clone loop inserted
EVERY clone at a FIXED `InsertPos::After(new_reorder)`: clone 0 (Sin,
the first user) lands after the reorder, then clone 1 (Cos) lands
AFTER THE REORDER TOO — i.e. BEFORE clone 0. Our use list already
mirrors MLIR (head insertion, `uses.insert(0, u)`), so our users()
order was already [Sin, Cos] — the fixed insertion point REVERSED it
to [Cos, Sin]. Our walk's member-202 trace showed exactly that
(`IE.Reorder cos/Cos.reorder_out <- AffineReshape` then `IE.Cos` then
`IE.Sin`).

**THE FIX**: advance the insertion point per clone (the first after
the hoisted reorder, each subsequent after the previous clone) — 3
lines, mirroring the OpBuilder's advancing point. The unit test now
PINS the order (the clones must follow the use-list order).

## (b) THE LEDGER, before → after

| row | ds48 (before) | ds49 | reference |
|---|---|---|---|
| blob bytes | 1530471000 | **1530471000** (content changed, sha 98644763…6105, two runs identical) | 1530478744 |
| blob gap | +7744 | **+7744** | 0 |
| DIFF sections (of 158) | 15 | **13** — shave.text, task.shave.range.0.0, rela.shave.params.symtab now OK | 0 |
| FA-entry exec table [58..62] | cos-first twins (cos-DMA, cos-SW, sin-SW) | **[cat, cat, sin-DMA(1639), sin-SW, cos-SW] — EXACT** | [cat, cat, sin-DMA, sin-SW, cos-SW] |
| scheduler cycle records vs the ref's captured trace | 0 of 2091 | **0 of 2091 (held)** | — |
| pre-split kind mismatches (17,073 tasks) | 30 (first at 192) | **30 (first at 192) — UNCHANGED** | 0 |
| barrier records | 6608 vs 6606 (+2) | **6608 vs 6606 (+2) — UNCHANGED, now DECOMPOSED** | 6606 |

## (c) THE DIFF STATE — NOT IDENTICAL, and the remainder now honestly decomposed

`vpux-diff` 1530471000 vs 1530478744, **13 DIFF sections**
(docs/data/census/ds49-blob-diff.txt): Constant, shave.params,
managedBarrier, task.shave.invocation, task.dpu.invariant/variant,
task.dma.0.0/0.1, program.workItem, program.mapped_inference + the
three rela symtabs (dma.0.0/dma.0.1/workItem). The twin fix CLOSED
shave.text (the kernel index assignment), task.shave.range.0.0 and
rela.shave.params.symtab — but the mission's predicted cascade (the
30 mismatches and the barrier +2 collapsing with the twins) DID NOT
materialize. The remainder is TWO INDEPENDENT roots, both now
precisely bisected with fresh reference dumps:

1. **THE BARRIER +2 — decomposed to two +1 deficits** (the virtual
   barrier ledger, every boundary counted on both sides):

   | boundary | ref | ours |
   |---|---|---|
   | ConvertAsyncOpsToTasks (BT51) | 16729 | 16729 |
   | BarrierOptimization entry (post-canonicalizer) | **16728** | **16728** |
   | BarrierOptimization exit (BT85) | **6628** | **6629 (+1 — we merge ONE fewer)** |
   | AddStartBarrier exit (BT91, +1 final +1 start) | 6630 | 6631 |
   | WlmLegalizeSplitGraphToPages exit (BT93) | **6606 (−24)** | **6608 (−23, +1 — one removal deficit)** |

   Evidence: ds49-bob-BEFORE.ir (16728), ds49-bo-AFTER.ir (6628),
   ds49-asb-AFTER.ir (6630), ds49-wlm-AFTER.ir (6606) — all fresh
   this session. The next session's entries: the ONE un-merged pair
   inside `mergeBarriers`/`canBarriersBeMerged`
   (barrier_optimization.cpp:48-142 + barrier_info) and the ONE
   un-removed barrier in the wlm page legalization.

2. **THE 30 PRE-SPLIT TASK-ORDER MISMATCHES — RE-ATTRIBUTED away from
   the twins.** Mile-48 guessed the twins' FA-sort tie-break rotated
   the layer-0/1 SDPA block; with the twins fixed the mismatch set is
   BYTE-IDENTICAL (30, first at 192, same [192..282]+[725..766]
   band). The real owner is the **layer-0 attention-mask chain**: the
   reference emits the `__and__/BitwiseAnd` mask NNDMA at [192]
   BEFORE scaled_dot/k_proj/Add_1/v_proj, with the cat/Concat_2/3
   NNDMAs + the untiled BitwiseAnd SW pair at [198..201]; ours emits
   the mask chain LATER ([197..203]) with AdjustMemorySpace-style
   locs (`BitwiseAnd.input-0-CMX`, `.to_maxpool.input-0-CMX`,
   `to/Convert.input-0-CMX`) and TILED BitwiseAnd SW kernels
   (`BitwiseAndtile_`) — the twins (FA indices ~60) sit far upstream
   of the mismatch band and were never its cause; the sched trace
   matching on BOTH sides of the fix corroborates this.

3. The shave/Constant payload deltas (the allocation cascade behind
   (1)+(2)).

## (d) SUMMARY

The sin/cos twin order is root-caused, cited and FIXED:
`MoveReorderBeforeEltwiseOp` (uniquify_branches.cpp:836-925) hoists
one shared reorder and clones the twins in use-list order because the
OpBuilder's insertion point ADVANCES past each created op; our
translation cloned at a fixed point and reversed the emission. With
the 3-line fix our walk reproduces the reference's [Reorder, Sin,
Cos] at member 202, the FA-entry exec table is position-exact at
indices 58-62, and three blob sections closed (shave.text,
task.shave.range, rela.shave.params). The gate did NOT close — and
the honest finding is that mile-48's twin hypothesis, while a real
divergence, was NOT the owner of the remaining 30 task-order
mismatches or the barrier +2: the mismatches root in the layer-0
attention-mask chain (the mask DMA's creation path and position), and
the +2 barriers decompose into exactly two +1 deficits — one merge
short in BarrierOptimization, one removal short in
WlmLegalizeSplitGraphToPages — both now bisected to their pass
boundaries with fresh reference dumps.

GATES: cargo test --release **1342/0** (the five corpus byte gates
GREEN — the corpus has no twin group the pattern fires on); the LLM
walk deterministic (two independent runs, identical sha
98644763d92374baeab12d5da5a415da01ededbc4257a5980b76c607663b6105);
the scheduler trace still 0/2091 vs the reference's captured log;
`zeolite blob` sha256
795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96
EXACT (twice, fresh paths); fmt clean. TOOLS committed:
docs/data/census/ds49-blob-diff.txt (the ledger). Fresh reference
dumps under ~/.cache/zeolite/refdump/ds-ie/:
ds49-or-AFTER (OptimizeReorders AFTER — the per-twin Reorders),
ds49-ctmp-AFTER (ConvertToMemPermute AFTER — the flipped twins),
ds49-bob-BEFORE/ds49-bo-AFTER/ds49-asb-AFTER/ds49-wlm-AFTER (the
barrier-count bisection).
