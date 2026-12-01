# vpux stage29-gqa3 (2026-12-01, branch stage29-gqa3) — the members-165-240 fold family: the PermuteCast composition lands, three decline-as-error bugs fixed, the WLM SHV re-wiring arm lands; the walk to the emission crosses four more DefaultHW-tail members

THE MISSION: close gqa-rot's remaining owners toward BYTE-IDENTICAL
(rope + m4 already are) — (1) the members-165-240 transpose/AR fold
family (the one boundary delta), (2) the walk to the emission, (3) THE
GATE (`the_gqa_full_blob_diff` → IDENTICAL, 311384 B) + compile perf.

## (a) The fold-family bisect — and what landed

### The bisect (tests/gqa3_dbg.rs — the session's per-stage dump harness)

The boundary delta (AR 21-vs-20 / PC 19-vs-15 vs
`gqa-c2v-AFTER.ir`) lives ENTIRELY in two chains:

1. **The value chain (scatter_v → sv conv)** — the dominant owner.
   The reference entering `ConvertMemPermuteToOp` carries ONE
   `MemPermute(mp 3120, dst 0231)` `[4,1,1,128] → [128,4,1,1] NHWC`
   (dump-pinned, regenerated this session); OURS entered with
   `MemPermute(mp 1230) → [1,1,128,4]` + AR + PC, so OUR CMTO emits a
   `PC(PC(x))` ladder around the identity MaxPool (2 PCs in, 2 out)
   where the reference emits ONE each side.
2. **The seqlens chain** — the reference keeps `Reshape+Reshape`
   round-trips + a dead head const (10 consts vs our 9) that our
   decomposition normalizations folded away.

### Increment 1 — `FusePermuteCasts` + `FuseMemPermAndPermCast` (commit 1)

The reference's `IE.PermuteCastOp::getCanonicalizationPatterns`
(permute_cast.cpp:60-91 + permute_infer.hpp:19-61) — the
PC-composition patterns our canonicalizer lacked. Landed as the
PermuteCast-rooted twin of the MemPermute-rooted `fuse_permutations`
(the `canFuseIntoPermuteCastOp` arm keeps the PC replacement form when
BOTH ops are PCs). Result:

- gqa-rot boundary PC **19 → 16**; the pre-pool PC is now EXACTLY the
  reference's `gqa-c2v-AFTER.ir :59` form (mp 1023 / dst NHWC over the
  scatter result); the post-pool pair collapsed to one PC.
- zdec2 PC 41 → 37 at 23r-26 and 50 → 46 at 30/31 = **the reference's
  OWN number** (live dump this session: zdec2 entering
  ConvertIEToVPUNCE carries IE.PermuteCast=37 —
  `~/.cache/zeolite/refdump/zdec2-c2vnce-BEFORE.ir`).

### Increment 2 — the MoveUpThroughGather attr-name bug (commit 2)

A REAL substrate bug the walk exposed: our MoveUpThroughGather
translation read the mlir `axis_value` attr spelling where the
substrate's Gather ops carry `axis` (the importer's spelling, and
every other Gather reader) — the pattern NEVER fired on any
importer-created Gather. Fixed (gate + axis read + the new Gather's
attr + the in-AR's result order deriving from the original AR). The
cos/sin gathers now carry EXACTLY the reference's c2v form (AR
[8,64]→[1,1,8,64] above the Gather, axis 2); the ripple takes gqa's
task-graph GenericReshape 33 → 31 (TOWARD the reference's own 23).

### The remaining boundary deltas (byte-granular, all named)

After the two folds, ours and the reference are BOTH 77 ops at the c2v
exit, aligned op-for-op except:

| chain | ours | reference | root |
|---|---|---|---|
| value post-pool | PC(mp NHCW) + AR + PC(mp 0231) | ONE PC(mp 1023, dst 0231) | the mm2conv factoring: ours carries AR(.input_2.reshape_in)+Transpose([0,3,2,1]) on the v-matmul input where the reference carries the plain ov Transpose (the 232-entry dump: AR1+T2+AR2) — stage-14 MoveThroughTranspose then conjugates differently |
| seqlens | AR+const+Add+const+Add+AR (6 ops) | RS+const+Add+RS+AR+Add+AR (7 ops + dead head const) | the reference's `IE.Broadcast`-carrying chain (BroadcastInputForAdd) — ours folded the round-trips; the reference's canonicalize-slot-11 (between members 145 and 232, `gqa-canon-all-AFTER.ir`) folds member-145's transpose_out to AR BEFORE 232 sees it — our first post-13c5 canon is 15-canon (after 14a); NOTE: inserting a canon slot after 13c5 was probed and does NOT move the boundary (the net is invariant; the mm2conv factoring is the owner, not the slot) |

## (b) The walk to the emission — four more DefaultHW-tail members crossed

`gqa3_dbg_full_chain_emission_probe` (the same machinery as the
rope/m4 byte gates): the full composition — the IE chain + the
DefaultHW prefix (**9 loud no-op-proof gaps**, the recorded Concat/VF
family) + OneShotBufferize + AddBuffers + canon + the REAL DefaultHW
tail + `emit_blob`. THE GATE is NOT reached — the walk's stop chain
this session (each crossed by a fix):

1. ~~`VPUIP.MovePureViewOpBeforeCopy`~~ — inferReshapeOutputStrides'
   declines (the >1-strided-mem-dim arm, reshape_utils.cpp:110-114,
   and the left-product mismatch :144-146) were wired as PASS ERRORS;
   the reference's move_pure_view_op_before_copy.cpp:385-388 logs
   "Failed to update strides" and returns `mlir::failure()` — a
   graceful PATTERN DECLINE. **Fixed (commit 3).**
2. ~~`VPUIP.FuseConstants`~~ — getCopyAndDeclareOpForFusion's null-copyOp
   return (block-arg / ShapeCast / non-Copy producer) is a
   matchFailed TASK DECLINE ("will skip fusion for this layer");
   ours errored the pass. The gqa carrier: the sv conv's weights are
   the EAC zero-pad ConcatView product — **the reference's own
   decline** (its sv conv is not constants-fused either). **Fixed
   (commit 4).**
3. ~~`VPUIP.PatchWeightsTable`~~ — getRootBufferPointer's
   root-not-a-DeclareBuffer arm RETURNS the defaultValue (0); ours
   errored. The un-fused task keeps the table type's total size and
   relocates from base 0. **Fixed (commit 4).**
4. ~~`VPURT.WlmSplitGraphToPages`~~ — the SHV page re-wiring arm
   (barrier_pages_split.cpp:663-698) TRANSLATED (commit 5): a SHV
   task whose page is smaller than its FIFO predecessor's is
   re-assigned to the predecessor's page AND barrier-re-wired (the
   wait-barrier producers added to the predecessor's wait barriers
   unless isDepFromTaskToBarrier holds; the task re-consumes the
   predecessor's barriers, stops consuming its own; map-only
   mutations — the setWaitBarriers convention). gqa's 19-SW.Kernel
   graph crosses FIFO pages (task 19 page 0 after task 17 page 1) —
   the arm's first corpus carrier (m4's SHAVE FIFO holds one task).
5. **THE CURRENT STOP: `VPURT.AssignPhysicalBarriers` — "Barrier
   simulation (with WLM page) failed: blocked at DMA [12, 0]; DPU
   0/6; ACT 8/16; BAR 27/39"** — the barrier simulator's
   page-constrained scheduling on the 50-task/39-barrier graph:
   either a ripple of the re-wiring translation or the reference's
   own barrier-count delta (our 82 barriers vs the reference's 39+
   after the tail's barrier optimization family). THE named next
   owner.

THE vpux-diff OUTPUT: not producible this session — the blob does not
emit past AssignPhysicalBarriers. The byte-granular remainder is the
boundary table above + the emission-stop chain.

## (c) Compile perf

Not reached (the blob is not emittable). The m4/rope protocol stands
ready (`the_m4_compile_perf`'s warm-cache 5-run median over the full
chain).

## (d) The honest state

- THE GATE (`the_gqa_full_blob_diff` → IDENTICAL, 311384 B) is NOT
  asserted — cannot be honestly claimed yet.
- rope + m4 FULL-BLOB BYTE GATES GREEN through all five commits
  (re-verified after each; the FuseConstants/PatchWeightsTable
  decline fixes are byte-neutral on m4 — its task IS constants-fused
  with a root buffer, both flows unchanged).
- All 955 tests green (the mission's 943+ bar), fmt clean, `zeolite
  blob` sha256 795525b2…c96 unchanged, goldens untouched (READ-ONLY).
- The wave-6 oracle re-pinned twice with derivation notes (the PC
  composition + the gather flip).
- The zdec2 PC 41→37 flip is dump-proven toward the reference (the
  live ConvertIEToVPUNCE-entry dump).

## The board

| entry | blob gate | next owner |
|---|---|---|
| zattn-rope | IDENTICAL (66224 B) — unchanged | — (done) |
| zattn-m4 | IDENTICAL (32528 B) — unchanged | — (done) |
| zattn-gqa-rot | NOT emittable — the walk crossed 4 tail members this session | VPURT.AssignPhysicalBarriers (the page-constrained barrier simulation); then the boundary forms: the mm2conv value-chain factoring + the seqlens Broadcast/RS family |
| zdec2 | — | the AR+3/PC+4/SC-2 res-chain residual (unchanged; PC now 37 = the reference's own) |
