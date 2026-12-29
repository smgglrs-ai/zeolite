//! THE SHAVE-EXIT CENSUS GATE (mile-21, the SHAVE classes on the LLM
//! graph) — the DeepSeek genai walk's SECOND VPU-DIALECT MEMBER:
//! ConvertLayers2VPU (the LowerIE2VPU member 3, conversion/pipelines.cpp:31)
//! run over the CLOSED NCE-exit graph, its exit census == the reference's
//! own census at the ConvertLayers2VPU.AFTER boundary, every type exact,
//! 15877 ops total (docs/data/census/ds-shave-exit.txt, derived from the
//! 695 MB reference AFTER dump ds21-shave-after.ir by scripts/ds-ie-census.sh
//! — the ORDER=AFTER probe protocol, the mile-20 nce-after precedent).
//! THE BOUNDARY IS A PURE RENAME SET: every IE row of the NCE-exit census
//! crosses as IE.X -> VPU.X with its count unchanged (Slice 3109, PC 960,
//! SC 420, LC 168, Convert 117, RMS 57, RoPE 28, Multiply 85, BitwiseAnd
//! 2, Sin/Cos/Select/Tile/ReduceSum 1 each).
//!
//! The IE-exit + NCE-exit gates must PASS first — the SHAVE stage is
//! skipped when either earlier walk stage stops. Member 4 (the
//! canonicalizer) runs after the SHAVE gate and its exit census is
//! gated too: the DHW-ENTRY gate (docs/data/census/ds-dhw-entry.txt,
//! the reference's census at the section entering
//! ConcatRepeatingBlocksOutlining — the LowerIE2VPU exit IS the
//! DefaultHW entry; 15741 ops, the 56 marshalling MemPermutes folded
//! to PermuteCasts by the reference's canonicalizer). MILE-22 adds
//! the WALK assertions: the CRBO decline gate (member 2 — the 170
//! Concats declined by the reference's own outliner), the member-6
//! AFOL FIRING gate (MILE-23: AdjustForOptimizedLayers translated —
//! +112 AffineReshapes, ds-afol-after.txt the target) and the
//! WALK-BOUNDARY gate — MILE-26: THE DEFAULTHW WALK IS COMPLETE (all
//! 80 members, no loud stop): the members 63-78 crossed (member 63
//! OSC translated + dump-proven identity, the member-65 Copy-pair
//! folds −335, member 66 CMXConcat translated +84 (103 Concats
//! retyped CMX), the member-67 dead-copy erasure −3042, the workloads
//! pipeline's 5-D grouped arm, member 78 SHVOps +904) and the exit
//! census == docs/data/census/ds26-dhw-exit.txt (the reference's own
//! OutlineEntireMainContent-AFTER census, 41885 ops — THE NINTH
//! BOUNDARY: the DefaultHW exit). MILE-27 adds THE TENTH BOUNDARY: the
//! bufferization exit — the walk's exit state CROSSES
//! OneShotBufferizeVPU2VPUIP and the exit census ==
//! docs/data/census/ds27-bufferize-exit.txt (the reference's own
//! OneShotBufferize.AFTER census, 91092 ops). MILE-28 adds THE
//! ELEVENTH-BOUNDARY LEDGER: the backend past the bufferization
//! (AddBuffersForNetResults → Canonicalizer → the 100-member VPUIP
//! DefaultHW tail, member-wise) — OptimizeCopies' copySubView arm
//! crossed with its exit census ledger-pinned
//! (docs/data/census/ds28-osc-ours.txt vs the reference's own
//! OptimizeCopies.AFTER census ds28-osc-after.txt), the async family
//! crossed, and (MILE-29) the DYNAMIC-SPILL pass landed: the
//! FeasibleAllocation boundary CROSSES (the twelfth boundary — the
//! spill schedule materialized), the whole 99-member DefaultHW tail
//! completes (the multi-group FetchDMA arm included). Run with:
//! `cargo test --test ds_shave_exit_gate --release -- --ignored`
//! (FAILS CLOSED when the DeepSeek genai golden is absent -- regeneration: scripts/dsgolden-export.py, docs/vpux-dsgolden.md steps 1-3).

use std::path::PathBuf;
use std::process::Command;

fn golden_dir() -> PathBuf {
    PathBuf::from(format!(
        "{}/.cache/zeolite/deepseek-r1-1.5b-genai",
        env!("HOME")
    ))
}

#[test]
#[ignore]
fn shave_exit_census_gate() {
    let dir = golden_dir();
    let xml = dir.join("openvino_model.xml");
    let bin = dir.join("openvino_model.bin");
    if !xml.is_file() || !bin.is_file() {
        panic!(
            "ds_shave_exit_gate: FAIL-CLOSED -- the DeepSeek genai golden is absent: {xml:?}/{bin:?}. \
This gate does not silently skip (an unrun harness is a vacuous pass). \
Regenerate with scripts/dsgolden-export.py over ~/.cache/zeolite/deepseek-r1-1.5b/ \
(the NPU genai export, docs/vpux-dsgolden.md steps 1-3), or run the gate on a \
host that carries the golden export.",
            xml = xml,
            bin = bin
        );
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ie_ref = manifest.join("docs/data/census/ds-ie-exit.txt");
    let nce_ref = manifest.join("docs/data/census/ds-nce-exit.txt");
    let shave_ref = manifest.join("docs/data/census/ds-shave-exit.txt");
    let dhw_ref = manifest.join("docs/data/census/ds-dhw-entry.txt");
    let afol_ref = manifest.join("docs/data/census/ds-afol-entry.txt");
    let ense_ref = manifest.join("docs/data/census/ds-ense2-entry.txt");
    let osc_ref = manifest.join("docs/data/census/ds25-osc-entry.txt");
    let dhw_exit_ref = manifest.join("docs/data/census/ds26-dhw-exit.txt");
    let buf_exit_ref = manifest.join("docs/data/census/ds27-bufferize-exit.txt");
    for r in [
        &ie_ref,
        &nce_ref,
        &shave_ref,
        &dhw_ref,
        &afol_ref,
        &ense_ref,
        &osc_ref,
        &dhw_exit_ref,
        &buf_exit_ref,
    ] {
        assert!(
            r.is_file(),
            "the committed reference census is missing: {r:?}"
        );
    }
    let exe = env!("CARGO_BIN_EXE_zeolite");
    // MILE-31: every heavy walk/diff spawn routes through the cgroup
    // runner (scripts/heavy-run.sh — the 2026-12-05 reboot post-mortem:
    // ulimit caps virtual memory but the 14.6-GB-RSS walk + the box
    // baseline froze the host through swap thrash; MemoryMax makes the
    // kernel stop the process loudly instead)
    let heavy = manifest.join("scripts/heavy-run.sh");
    let out = Command::new(&heavy)
        .arg("16G")
        .arg("bash")
        .arg("-c")
        .arg(format!(
            "ulimit -v 24000000; exec '{}' vpux-dsie '{}' '{}' '{}'",
            exe,
            xml.display(),
            bin.display(),
            ie_ref.display()
        ))
        .env("ZEOLITE_DSIE_NCE_CENSUS", &nce_ref)
        .env("ZEOLITE_DSIE_SHAVE_CENSUS", &shave_ref)
        .env("ZEOLITE_DSIE_DHW_CENSUS", &dhw_ref)
        .env("ZEOLITE_DSIE_DHW_WALK", "1")
        .env("ZEOLITE_DSIE_DHW_EXIT_CENSUS", &dhw_exit_ref)
        .env("ZEOLITE_DSIE_BUFFERIZE", "1")
        .env("ZEOLITE_DSIE_BUFFERIZE_EXIT_CENSUS", &buf_exit_ref)
        .output()
        .expect("spawn the dsie walk");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    print!("{stdout}{stderr}");
    assert!(
        out.status.success(),
        "the dsie walk itself failed (see the printed walk table)"
    );
    assert!(
        stdout.contains("IE-EXIT CENSUS GATE PASS"),
        "THE IE-EXIT CENSUS GATE IS OPEN — the SHAVE gate presupposes it"
    );
    assert!(
        stdout.contains("NCE-EXIT CENSUS GATE PASS"),
        "THE NCE-EXIT CENSUS GATE IS OPEN — the SHAVE gate presupposes it"
    );
    assert!(
        stdout.contains("SHAVE-EXIT CENSUS GATE PASS"),
        "THE SHAVE-EXIT CENSUS GATE IS OPEN — ConvertLayers2VPU's exit \
         census no longer matches docs/data/census/ds-shave-exit.txt (the \
         reference's ConvertLayers2VPU.AFTER census, 15877 ops)"
    );
    assert!(
        stdout.contains("DHW-ENTRY CENSUS GATE PASS"),
        "THE DHW-ENTRY CENSUS GATE IS OPEN — the post-canonicalizer state \
         (the LowerIE2VPU exit = the DefaultHW entry) no longer matches \
         docs/data/census/ds-dhw-entry.txt (the reference's census entering \
         ConcatRepeatingBlocksOutlining, 15741 ops)"
    );
    // MILE-22: the CRBO decline gate holds on the LLM graph (the 170
    // Concats all declined — the reference's own member no-op,
    // dump-pinned ds21-crbo-after.ir) and the walk crosses it.
    assert!(
        stdout.contains("[DHW  2] PASS VPU.ConcatRepeatingBlocksOutlining"),
        "THE CRBO DECLINE GATE IS OPEN — member 2 no longer passes (the \
         no-op predicate broke: a Concat's repeating input branches would \
         be outlined — concat_repeating_blocks_outlining.rs)"
    );
    // MILE-23: member 6 CROSSED — AdjustForOptimizedLayers translated
    // (adjust_for_optimized_layers.rs, the 18-pattern family): the
    // reference's own +112-AffineReshape firing form lands (4 per
    // layer x 28, AdjustShapeForNCEMatMul balancing the [G,1,C,H=6,W=1]
    // activations 3x2; ds-afol-after.txt the census target, 15859).
    assert!(
        stdout.contains("[DHW  6] PASS VPU.AdjustForOptimizedLayers"),
        "member 6 AdjustForOptimizedLayers no longer passes — the AFOL \
         translation broke"
    );
    assert!(
        stdout.contains("census delta +112 after 'VPU.AdjustForOptimizedLayers'"),
        "the AFOL firing form changed — the reference adds exactly +112 \
         AffineReshapes (ds-afol-after.txt: 767 -> 879)"
    );
    assert!(
        stdout.contains("(was 767, delta +112)"),
        "the AFOL delta is not the AffineReshape row (expected \
         VPU.AffineReshape 879, was 767)"
    );
    // MILE-23: the walk boundary moved to member 14 — members 7-13
    // crossed (the absent-root no-ops + the member-10 canonicalizer
    // whose Reshape fold matches the reference: -5 Reshape, +1 AR,
    // +1 ShapeCast). MILE-24: member 14 CROSSED — THE TILING BAND
    // (ensure_nce_ops_size_requirements.rs): the FFN convs' 17920-OC
    // 3-way C tiling + the lm_head 151936-OC conv/Eltwise 19-way
    // tiling land (applyTileStrategy: fillDividedTiles with the
    // 16-alignment, makeTile, the reassembly Concat), the band's
    // members 15-37 cross (OptimizeConcat#1's EliminateConcat, the
    // SparsifyWeights firing, the band canonicalizer's const-tile
    // folds + FuseConcatsWithDifferentAxes flattening, #2 and
    // OptimizeConcat#2), and the walk stops at member 38
    // TilingStrategyAssignment — the VPUNN strategy-search boundary
    // (the embedding GatherDMA does not fit CMX untiled). The exit
    // census == the reference's own census entering #2 (the band
    // exit, docs/data/census/ds-ense2-entry.txt, 17966 ops — the
    // SECOND section of the ds23-ense1-entry.ir probe).
    assert!(
        stdout.contains("[DHW 14] PASS VPU.EnsureNCEOpsSizeRequirements#1"),
        "member 14 EnsureNCEOpsSizeRequirements#1 no longer passes — the \
         tiling-band translation broke (the C-out tiling arms)"
    );
    assert!(
        stdout.contains("census delta +3138 after 'VPU.EnsureNCEOpsSizeRequirements#1'"),
        "the tiling band's firing form changed — the reference adds exactly \
         +338 Concat / +690 NCE.Convolution / +18 NCE.Eltwise / +2092 Slice \
         at member 14 (the FFN 3-way + lm_head 19-way C tilings)"
    );
    // MILE-25: the walk boundary moved to member 14 — members 7-13
    // crossed (the absent-root no-ops + the member-10 canonicalizer
    // whose Reshape fold matches the reference: -5 Reshape, +1 AR,
    // +1 ShapeCast). MILE-24: member 14 CROSSED — THE TILING BAND
    // (ensure_nce_ops_size_requirements.rs): the FFN convs' 17920-OC
    // 3-way C tiling + the lm_head 151936-OC conv/Eltwise 19-way
    // tiling land (applyTileStrategy: fillDividedTiles with the
    // 16-alignment, makeTile, the reassembly Concat), the band's
    // members 15-37 cross (OptimizeConcat#1's EliminateConcat, the
    // SparsifyWeights firing, the band canonicalizer's const-tile
    // folds + FuseConcatsWithDifferentAxes flattening, #2 and
    // OptimizeConcat#2), and the walk stops at member 38
    // TilingStrategyAssignment — the VPUNN strategy-search boundary
    // (the embedding GatherDMA does not fit CMX untiled). The exit
    // census == the reference's own census entering #2 (the band
    // exit, docs/data/census/ds-ense2-entry.txt, 17966 ops — the
    // SECOND section of the ds23-ense1-entry.ir probe).
    assert!(
        stdout.contains("[DHW 14] PASS VPU.EnsureNCEOpsSizeRequirements#1"),
        "member 14 EnsureNCEOpsSizeRequirements#1 no longer passes — the \
         tiling-band translation broke (the C-out tiling arms)"
    );
    assert!(
        stdout.contains("census delta +3138 after 'VPU.EnsureNCEOpsSizeRequirements#1'"),
        "the tiling band's firing form changed — the reference adds exactly \
         +338 Concat / +690 NCE.Convolution / +18 NCE.Eltwise / +2092 Slice \
         at member 14 (the FFN 3-way + lm_head 19-way C tilings)"
    );
    // MILE-25: member 38 CROSSED — THE VPUNN STRATEGY-SEARCH RESOLUTION
    // (tiling_strategy_assignment.rs, the trace-pinned form): the
    // GatherDMA decline fix (only indices+output count in CMX,
    // tile_utils.cpp:1938-1980), the three pinned firing classes (the
    // 112 KV Converts [1,1,2,1] — BOTH directions, the 1151 f32→f16
    // past-KV + the 1152 f16→f32 present-KV; the 1008 FFN int4 tiles
    // [1,2,1,1] via the large-filter PIPELINING arm; the 19 lm_head
    // i8 tiles [1,20,1,1]x18 + [1,10,1,1] via the VPUNN cost search —
    // the closed-library boundary, values pinned from the reference's
    // own dump), the OPT [1,10,1,1]→[1,31,1,1] adjustment on the
    // [7936] partial tile, and ApplyTiling's products (the mile-24
    // machinery): +1139 Concat / +112 Convert / +1380 conv / +5038
    // Slice at member 53 — the reference EXACT. Members 39-62 cross
    // (CSoIC's 1D-strategy decline, the VF family's dump-proven
    // identity, the post-ApplyTiling canonicalizer's const-tile folds
    // −3118, AdjustMemorySpace's +21757 CMX Copies).
    assert!(
        stdout.contains("[DHW 38] PASS VPU.TilingStrategyAssignment"),
        "member 38 TilingStrategyAssignment no longer passes — the \
         strategy-assignment translation broke"
    );
    assert!(
        stdout.contains("census delta +7669 after 'VPU.ApplyTiling'"),
        "the ApplyTiling firing form changed — the reference adds exactly \
         +1139 Concat / +112 Convert / +1380 NCE.Convolution / +5038 Slice \
         at member 53 (the 1139 pinned strategies applied)"
    );
    // MILE-26: THE LAST 17 MEMBERS (63-79) CROSSED — THE DEFAULTHW
    // WALK IS COMPLETE (80 members, no loud stop). The member-63
    // identity (OptimizeSharedInputCopyForConcat translated, the
    // pattern declines everywhere — no Concat carries the
    // Copy(CMX→DDR)-input + ≥2-Concat-user shape; the reference's own
    // AFTER dump censuses equal to the member-63 entry, 44274 ops),
    // the member-65 canonicalizer's −335 (the VPU.Copy
    // FuseCopies/EliminateCopyPairs canonicalizations, the 195 direct
    // CMX→DDR→CMX NCE-chain pairs), member 66 CMXConcat TRANSLATED
    // (103 of 246 Concats retyped CMX: 84 input-only-arm inserts +
    // 19 output-pattern bypasses, net +84), the member-67 −3042
    // (the dead-copy erasure), the census identities 68-77 (the
    // reflect-pad match predicate, the workloads pipeline with the
    // DimsGroups5D 5-D grouped arm, the bounded-type guards), and
    // member 78 AdjustMemorySpaceForSHVOps' +904 (the RMS/
    // BitwiseAnd/Sin/Cos/Tile/ReduceSum attach-list members).
    assert!(
        stdout.contains("[DHW 64] PASS VPU.OptimizeSharedInputCopyForConcat"),
        "member 63 OptimizeSharedInputCopyForConcat no longer passes — the \
         shared-input-copy translation broke"
    );
    assert!(
        stdout.contains("census delta -335 after 'mlir.canonicalizer'")
            && stdout.contains("census delta +84 after 'VPU.CMXConcat'")
            && stdout.contains("census delta -3042 after 'mlir.canonicalizer'"),
        "the member-65/66/67 firing forms changed — the reference's own \
         probes pin -335 (the Copy pairs) / +84 (CMXConcat's 103 retyped \
         Concats) / -3042 (the dead-copy erasure)"
    );
    assert!(
        stdout.contains("[DHW 79] PASS VPU.AdjustMemorySpaceForSHVOps"),
        "member 78 AdjustMemorySpaceForSHVOps no longer passes — the SHV \
         CMX-placement translation broke"
    );
    assert!(
        stdout.contains("census delta +904 after 'VPU.AdjustMemorySpaceForSHVOps'"),
        "the SHVOps firing form changed — the reference adds exactly +904 \
         Copies at member 78 (ds26-shvops-after.txt, 19368)"
    );
    assert!(
        stdout.contains("DHW walk COMPLETE (81 members, no loud stop)"),
        "the walk no longer COMPLETES — a DefaultHW member beyond 80 \
         became loud (re-derive the boundary at the new stop, the \
         ORDER=BEFORE probe protocol)"
    );
    assert!(
        stdout.contains("DHW-EXIT CENSUS GATE PASS"),
        "THE DHW-EXIT CENSUS GATE IS OPEN — the DefaultHW-exit census \
         (the walk's completion state) no longer matches \
         docs/data/census/ds26-dhw-exit.txt (the reference's own \
         OutlineEntireMainContent-AFTER census, 41885 ops: the ninth \
         boundary — every row exact)"
    );
    // MILE-27: THE TENTH BOUNDARY — the bufferization exit. The LLM
    // graph's DefaultHW-exit state CROSSES OneShotBufferizeVPU2VPUIP
    // (the first backend member): the SW-layer patterns for the LLM's
    // own classes (RMS/BitwiseAnd/Sin/Cos/Tile/ReduceSum), the
    // LayoutCast→PermuteCast-with-marker form, the NCE trio
    // (AVEPOOL/DWCONV/MatMul), and the sparse-Copy grouping — every
    // product census-exact vs the reference's own
    // OneShotBufferize.AFTER dump (ds27-bufferize.ir, 91092 ops: the
    // 85064 regex-visible rows + the 5675 region-nested DPUTasks +
    // the 351 SwKernelRuns + the SWRuntime + the VPU.SW module).
    assert!(
        stdout.contains("BUFFERIZE CROSSED (41885 -> 91092 ops)"),
        "the bufferization no longer CROSSES on the LLM graph — a \
         bufferization pattern regressed (the SW classes / LayoutCast / \
         the NCE trio / the sparse Copy arm)"
    );
    assert!(
        stdout.contains("BUFFERIZE-EXIT CENSUS GATE PASS"),
        "THE BUFFERIZE-EXIT CENSUS GATE IS OPEN — the bufferization \
         exit census no longer matches \
         docs/data/census/ds27-bufferize-exit.txt (the reference's own \
         OneShotBufferize.AFTER census, 91092 ops: the tenth boundary — \
         every row exact)"
    );

    // MILE-28: THE ELEVENTH-BOUNDARY LEDGER — the backend past the
    // bufferization, member-wise (ZEOLITE_DSIE_BACKEND=1: the stop
    // ladder bisected at the first failing translated member; the
    // loud gaps classified + skipped, the tail runner's own
    // discipline). THE LANDED FORM: AddBuffersForNetResults +
    // Canonicalizer cross, OptimizeCopies' copySubView arm (the CMX
    // Concat window fold, optimize_copies.cpp:1086-1186) CROSSES with
    // its exit census LEDGER-EXACT vs the reference's own
    // OptimizeCopies.AFTER dump (ds28-osc-after.ir — VPUIP.Copy 18092,
    // NCEClusterTask 5619, PermuteCast 1184, GenericReshape 766,
    // ShapeCast 533, SW.Kernel 351, ConvertDMA 112, GatherDMA 2, all
    // EXACT; the +6436 memref.alloc / -314 SubView / -64 ConcatView
    // residuals are the pre-OptimizeCopies LOUD GAPS' products —
    // recorded owners, docs/data/census/ds28-osc-{ours,after}.txt),
    // and the async family (WrapIntoAsyncRegions through
    // CalculateAsyncRegionCycleCost) crosses. THE HONEST STOP:
    // FeasibleAllocation's feasible-memory scheduler stalls on
    // genuine CMX pressure (1.53 MB in use + an 885 KB op demand vs
    // the 1.57 MB budget) — the DYNAMIC SPILL pass
    // (feasible_memory_scheduler_spilling.cpp, 1957 lines) is the
    // recorded next increment. The walk PANICS there by design (the
    // C++ call-site citation), so the backend run's exit status is
    // expected non-zero.
    let osc_ours = manifest.join("docs/data/census/ds28-osc-ours.txt");
    assert!(
        osc_ours.is_file(),
        "the committed OptimizeCopies-exit census ledger is missing: {osc_ours:?}"
    );
    let out2 = Command::new(&heavy)
        .arg("19G")
        .arg("bash")
        .arg("-c")
        .arg(format!(
            "ulimit -v 24000000; exec '{}' vpux-dsie '{}' '{}' '{}'",
            exe,
            xml.display(),
            bin.display(),
            ie_ref.display()
        ))
        .env("ZEOLITE_DSIE_NCE_CENSUS", &nce_ref)
        .env("ZEOLITE_DSIE_SHAVE_CENSUS", &shave_ref)
        .env("ZEOLITE_DSIE_DHW_CENSUS", &dhw_ref)
        .env("ZEOLITE_DSIE_DHW_WALK", "1")
        .env("ZEOLITE_DSIE_DHW_EXIT_CENSUS", &dhw_exit_ref)
        .env("ZEOLITE_DSIE_BUFFERIZE", "1")
        .env("ZEOLITE_DSIE_BUFFERIZE_EXIT_CENSUS", &buf_exit_ref)
        .env("ZEOLITE_DSIE_BACKEND", "1")
        .env("ZEOLITE_DSIE_BACKEND_CENSUS", "14")
        // MILE-29: THE BLOB EMISSION inside the gate (a fresh path in
        // the refdump cache — NEVER /tmp, the blob is 1.53 GB; the
        // in-walk staged diff is skipped: blob + golden exceed the
        // walk's 18 GB cap — the standalone vpux-diff below owns it)
        .env("ZEOLITE_DSIE_BLOB", {
            let p = std::path::PathBuf::from(format!(
                "{}/.cache/zeolite/refdump/ds29-gate-llm.blob",
                env!("HOME")
            ));
            let _ = std::fs::remove_file(&p);
            p.into_os_string().into_string().unwrap()
        })
        .output()
        .expect("spawn the dsie backend walk");
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    print!("{stdout2}{stderr2}");
    assert!(
        stdout2.contains("[BE-AddBuffersForNetResults] PASS")
            && stdout2.contains("[BE-Canonicalizer] PASS"),
        "the backend prefix (AddBuffersForNetResults + Canonicalizer) no \
         longer passes on the LLM graph"
    );
    assert!(
        stdout2.contains("[BT 14] PASS VPUIP.OptimizeCopies"),
        "member BT14 OptimizeCopies no longer passes — the copySubView arm \
         (the CMX Concat window fold) regressed"
    );
    // MILE-33: OptimizeDMACopies TRANSLATED — the edge-collector /
    // copy-reuse-planner / edit-plan machinery. The LLM arbiter (the
    // reference's own member-boundary dumps ds33-odc-{before,after}):
    // the member is a NO-OP on the DeepSeek graph (the census rows
    // byte-identical, TOTAL 86541) — the approval gate's
    // zero-offset-weights-table guard cannot fire (113 weight_table
    // operands, ZERO is_zero_offset_weights_table props) — so our
    // member must pass with ZERO census delta at the same boundary
    for row in stdout2.lines().filter(|l| l.contains("[BT 13]")) {
        assert!(
            row.contains("[BT 13] PASS VPUIP.OptimizeDMACopies"),
            "the OptimizeDMACopies member no longer passes: {row:?}"
        );
        // the census-delta suffix is "  [+N op, ...]" after the rss
        // column — a zero-delta member has none
        assert!(
            !row.contains("  ["),
            "the OptimizeDMACopies member must be a ZERO-delta no-op on \
             the LLM (the reference's own member delta is empty — \
             docs/vpux-dsgolden.md (j.38)): {row:?}"
        );
    }
    // the OptimizeCopies-exit census ledger: every row of the committed
    // census file must appear verbatim in the walk's member-14 census
    let census_rows: Vec<String> = std::fs::read_to_string(&osc_ours)
        .expect("read the committed census")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.to_string())
        .collect();
    assert!(
        !census_rows.is_empty(),
        "the committed OptimizeCopies-exit census is empty"
    );
    for row in &census_rows {
        assert!(
            stdout2.contains(row),
            "THE OPTIMIZECOPIES-EXIT CENSUS LEDGER IS OPEN — the row '{row}' \
             no longer matches (docs/data/census/ds28-osc-ours.txt; the \
             reference's own boundary census is ds28-osc-after.txt — the \
             loud-gap owners are recorded in docs/vpux-dsgolden.md (j.33))"
        );
    }
    assert!(
        stdout2.contains("[BT 17] PASS VPUIP.OptimizeParallelCopies")
            && stdout2.contains("[-1708 memref.alloc, -1708 VPUIP.Copy]"),
        "OptimizeParallelCopies no longer passes with the reference-exact \
         Copy -1708 delta (the SubView-parent arm regressed — the \
         reference's own member boundary removes -1708 copies AND \
         -1708 allocs, 18092 -> 16384)"
    );
    // MILE-31: OptimizeSubviewCopies TRANSLATED — the copy-removal
    // family's first real owner. The LLM arbiter (the reference's own
    // member-boundary dumps ds31-opc-after.ir / ds31-osc-after.ir):
    // the member's delta is EXACTLY Copy -364 (336 child copies + 28
    // parent copies), SubView total unchanged (336 DDR->CMX moves),
    // memref.alloc unchanged — the reference's own delta at the same
    // boundary
    assert!(
        stdout2.contains("[BT 18] PASS VPUIP.OptimizeSubviewCopies")
            && stdout2.contains("[-364 VPUIP.Copy]"),
        "OptimizeSubviewCopies no longer passes with the reference-exact \
         Copy -364 delta (the channel-slicing SubView move regressed)"
    );
    assert!(
        stdout2.contains("[BT 19] PASS VPUIP.FuseLastCopy"),
        "FuseLastCopy no longer passes (the pre-fusion output-chain fold \
         regressed)"
    );
    assert!(
        stdout2.contains("[BT 41] PASS VPUIP.CalculateAsyncRegionCycleCost"),
        "the async family no longer crosses — a member between BT20 and \
         BT41 regressed (the census deltas in the walk table name the owner)"
    );
    // MILE-29: the spilling pass LANDED — the walk no longer stops at
    // the spill boundary. The twelfth boundary: FeasibleAllocation
    // passes (the spill schedule materialized as DeclareBuffers), the
    // whole DefaultHW tail crosses (the multi-group FetchDMA arm at
    // BT87 included), and the walk's backend leg completes.
    assert!(
        stdout2.contains("[BT 42] PASS VPUIP.FeasibleAllocation"),
        "FeasibleAllocation no longer passes — the dynamic-spill \
         machinery regressed (the in-loop eviction or the post-pass)"
    );
    assert!(
        stdout2.contains("[BT 89] PASS VPURT.AddPlaceholderFetchDMAsPWLM"),
        "the multi-group FetchDMA arm regressed (the ≥3-execution-group \
         barrier wiring)"
    );
    assert!(
        stdout2.contains("BACKEND tail COMPLETE"),
        "the backend tail no longer completes — see the walk table for \
         the member that stopped"
    );
    // MILE-30: the loud-gap ledger shrank — SetMemorySpace + the SE
    // family are now NO-OP-PROVEN on the LLM graph (the classification
    // closures: SetMemorySpace's null-mem-space mutation set is empty
    // on this substrate — the io boundary is DDR and every non-DDR
    // value is an explicitly-placed CMX buffer; the SE family's walk
    // gate never fires — no NCEClusterTask carries an
    // input_storage_element_table operand)
    for closed in [
        "[BT  8] GAP  VPUIP.SetMemorySpace",
        "[BT  9] GAP  VPUIP.ComputeSEBasePtrs",
        "[BT 10] GAP  VPUIP.ConvertSETablesToConstants",
    ] {
        let row = stdout2.lines().find(|l| l.contains(closed)).unwrap_or("");
        assert!(
            row.contains("no-op-proven"),
            "the classification closure regressed: {closed} is no longer \
             no-op-proven ({row:?})"
        );
    }
    // LFM ROUND 20: BT15 TRANSLATED — OptimizeConcatViewCopies now
    // runs (the 2->5 windowing pass). The (j.36b) no-op PROVEN ON OUR
    // SIDE TOO: the member PASSES with ZERO census delta on the
    // DeepSeek graph (all 535 concats decline the pattern's gates —
    // the reference's own md5-identical boundary sections; the 16
    // LFM firings are LFM-only, the naming-artifact trap class).
    {
        let row = stdout2
            .lines()
            .find(|l| l.contains("[BT 15]"))
            .unwrap_or("");
        assert!(
            row.contains("[BT 15] PASS VPUIP.OptimizeConcatViewCopies")
                && !row.contains("[-")
                && !row.contains("[+"),
            "the BT15 member regressed on the DeepSeek graph ({row:?}) — \
             the (j.36b) no-op must hold (PASS with zero census delta)"
        );
    }
    // LFM ROUND 21: BT3 TRANSLATED — WrapWithPermuteAsNNDMA now runs
    // (the (j.38) correction: the DS-era member-probe no-op was
    // DS-only — the naming-artifact trap, twice proven; the LFM graph
    // FIRES the FP16 arm once). The (j.38) FIRING no-op is VERIFIED ON
    // OUR SIDE: the member PASSES on the DeepSeek graph with NO
    // FIRING — no +1 VPUIP.ExpandDMA / -1 VPUIP.Expand in the delta
    // (the single rotary pad_filter Expand, pads_end=[15,0,0,0],
    // declines at hasPadAndPadAtChannel; every SwKernel declines the
    // kind gates; no PermuteDMA at BT3-entry). The [-2280
    // memref.alloc] is the driver's runLocalDCE sweeping the pre-BT3
    // loud-gap orphans — the SAME allocs the BT6 canonicalizer's
    // driver swept in the BT3-absent walks (the BT14-exit census rows
    // below are UNCHANGED, the blob byte-identical) — the r20
    // orphan-sweep class, pinned exactly.
    {
        let row = stdout2
            .lines()
            .find(|l| l.contains("[BT  3]"))
            .unwrap_or("");
        assert!(
            row.contains("[BT  3] PASS VPUIP.WrapWithPermuteAsNNDMA")
                && row.contains("[-2280 memref.alloc]"),
            "the BT3 member regressed on the DeepSeek graph ({row:?}) — the (j.38) \
             firing no-op must hold (PASS, no ExpandDMA/Expand delta) with the \
             [-2280 memref.alloc] orphan sweep (the r20 class)"
        );
    }
    assert!(
        stdout2.contains("perf.metrics pin: the DeepSeek-R1-1.5B reference-session ticks"),
        "the perf-metrics pin did not apply (expected the 59-input/57-output \
         network signature)"
    );
    // MILE-41: THE BLOB — the emission fired and the staged diff ran
    // standalone (the section-level ledger is the deliverable; the
    // committed docs/data/census/ds41-blob-diff.txt is the full form)
    // MILE-48 RE-PIN: the blob 1530470976 -> 1530471000 (THE
    // DDRToDDRCopy GAP CLOSED — optimize_copies.cpp:1210-1786,
    // isDDR2DDRConcatInput + removeDDR2DDRConcatInput: the rotary
    // pad_filter cluster's Expand input-copy now folds the way the
    // reference folds it (the parent concat's buffer dies in favor of
    // a SubView of the child expanded buffer, the outer DDR->CMX Copy
    // survives as ONE DMA) instead of ConcatViewWithCopy retargeting
    // the copies into the CMX conv-input — the scheduler head rotation
    // GONE: the pre-split task order 63 -> 30 kind mismatches (the
    // head [0..191] EXACT, first mismatch now at 192), the
    // FeasibleMemoryScheduler trace's scheduled-op event stream and
    // cycle table EXACTLY the reference's own LOG_TRACE over the whole
    // captured window (2091/2091 cycle records), the section ledger
    // 16 -> 15).
    // MILE-49 RE-PIN: the ledger 15 -> 13 (THE SIN/COS TWIN ORDER
    // FIXED — MoveReorderBeforeEltwiseOp's clone emission in
    // uniquify-branches site 2: the rewriter's insertion point ADVANCES
    // past each created op, so the cloned twins land in use-list order
    // [Sin, Cos] where our fixed insertion point reversed them; the
    // FA-entry exec table now position-EXACT at [58..62] and the
    // shave.text / task.shave.range.0.0 / rela.shave.params sections
    // went byte-OK — the blob SIZE holds at 1530471000, the order fix
    // is content-level inside size-exact sections).
    // MILE-45 RE-PIN: the blob 1530512800 -> 1530470784 (THE 15 KIND
    // MISMATCHES CLOSED — get_ordered_ops translated (the second
    // topological sort, roots [results, sinks, parameters] — the
    // layer-27 network-result boundary order) + the
    // SwKernelPerAxisTileConverter (the layer-0 mask broadcast's
    // PerAxisTileDMA) + the reindex order-preservation: the FA-entry
    // kind-sequence 15 -> 0 of 16729, the DS36 cost vector APPLIES,
    // the placement cascade converges (MetadataSection OK, the dpu/
    // dma/shave sections SIZE-EXACT) + THE PALLET GAP CLOSED (the
    // tile/reshape type builders keep the quant decoration — 4648 of
    // 4675 invariant records carry the quantile[4]x16 LUT, EXACTLY
    // the golden's 4648) — see (j.50). The walk now peaks ~19.2 GB
    // RSS in the DHW-54 canonicalizer (the quant-matching Slice folds
    // materialize more const windows) — the gate's walk budget
    // 16G/18G -> 19G/24G.
    assert!(
        stdout2.contains("BLOB EMITTED 1530478744 bytes"),
        "the LLM blob emission changed — expected 1530478744 bytes (the \
         round-5 state: the mask chain's two GAP passes translated — \
         MoveConvertBeforeGather + PropagateConvertToFuseConverter — the \
         IE-exit census gate PASSES and the blob is the golden's exact \
         size; see docs/data/census/ds51-run2-blob-diff.txt)"
    );
    // MILE-30: perf.metrics is now PINNED from the reference probe
    // (the golden blob's own perf.metrics section — the VPUNN honest
    // boundary), so the section ledger drops 22 -> 21
    let gate_blob = format!("{}/.cache/zeolite/refdump/ds29-gate-llm.blob", env!("HOME"));
    let golden_blob = format!(
        "{}/.cache/zeolite/compiler-goldens/deepseek-genai.blob",
        env!("HOME")
    );
    let out3 = Command::new(&heavy)
        .arg("12G")
        .arg("bash")
        .arg("-c")
        .arg(format!(
            "ulimit -v 12000000; exec '{}' vpux-diff '{}' '{}'",
            exe, gate_blob, golden_blob
        ))
        .output()
        .expect("spawn the staged blob diff");
    let stdout3 = String::from_utf8_lossy(&out3.stdout);
    print!("{stdout3}");
    // MILE-56 RE-PIN: THE CAMPAIGN CLOSES — the diff is IDENTICAL (the
    // ledger 6 -> 0: root 2's barrier machinery landed —
    // SimplifySchedule's reduce arm now runs on the LLM walk under the
    // DeepSeek pinned simulator cost vector
    // (docs/data/census/ds-sim-costs.tsv, the r10 capture of the
    // reference's own InferenceExecutionSimulator LOG_TRACE — the
    // multi-pin positional guard alongside the qwen vector); every
    // section byte-identical — see docs/vpux-ds56-report.md). The
    // IDENTICAL form is the single summary line (no per-section table
    // prints on a byte-equal diff — the divergence era's per-section
    // asserts are subsumed by it).
    assert!(
        out3.status.success(),
        "the blob diff no longer reports IDENTICAL — the DeepSeek golden \
         converged at MILE-56; a regression reopened a section"
    );
    assert!(
        stdout3.contains("IDENTICAL (1530478744 bytes)"),
        "the blob diff byte counts changed — expected the byte-identical \
         1530478744-byte golden form"
    );
    // MILE-30: perf.metrics FLIPPED to OK (the pinned reference
    // ticks + activity factor) — 22 -> 21 diverging sections (the
    // per-section assert retired at MILE-56: the byte-identical blob
    // subsumes every section pin)
    let diff_sections = stdout3
        .lines()
        .filter(|l| l.contains("] ") && l.contains(" DIFF "))
        .count();
    // MILE-45 RE-PIN: the ledger 21 -> 16 (the cost vector applies —
    // the placement cascade converges: MetadataSection OK, the dpu
    // invariant/variant + dma.0.0/0.1 + shave.text/params +
    // task.shave.* sections SIZE-EXACT; the remaining 13 = Constant
    // +3072, managedBarrier -24, workItem -11008 + the size-exact
    // content deltas — the barrier-graph structure, the ppe
    // static_scale fold class, and the address words behind them).
    // MILE-44 RE-PIN: the blob 1530531104 -> 1530512800 (the rotary
    // ROTATION ROOT fixed — the forced scale arm of decompose-attention
    // inserts the scale_query Multiply after its operand's producer
    // (qBatch>1, forceScaleOnResult=true on NPU40XX, :451-481): the
    // FA-entry kind-sequence 237 -> 15 mismatches, all 26 mid-layers
    // EXACT; THE PALLETIZATION LUT landed — the quant decoration
    // preserved through AdjustMemorySpace's changeMemSpace +
    // ungroup_sparse_buffers' component types, wt_plt_cfg + pallet[8]
    // matching the golden in every dpu record, 2632 tasks carrying the
    // quantile[4]x16 LUT) — see docs/data/census/ds44-blob-diff.txt + (j.49)
    // MILE-43 RE-PIN: the blob 1530497120 -> 1530531104 (the
    // view→declaration world: BreakDataFlow + ConvertAllocations-
    // ToDeclarations + ConvertFuncArgsToDeclarations + ConvertView-
    // OpsToDeclarations translated 1:1 at BT48/49/53/54 — the
    // reference's post-BT54 zero-view world; BatchMatMulToMatMul
    // FIRES at BT60 (+56/+56, 5675 NCE tasks = the reference count)
    // and the dpu sections are SIZE-EXACT (1997600/1283744 — the
    // (j.47) −56 unroll divergence CLOSED); the ledger stays 21 with
    // the dpu CONTENT diffs the next-ranked class — see
    // docs/data/census/ds43-blob-diff.txt + (j.48))
    // MILE-42: the ledger 22 -> 21 — THE METADATASECTION CLOSED (the
    // Result tensor-name UNION: the OVResult tensor_names are the
    // sorted producer-port names ∪ the Result layer's output_names —
    // xml_deserialize_util.cpp:1346-1348 + :1410-1416; golden-pinned
    // 57/57 on the ['447','448','hidden_states.9','present.0.key']
    // chains where ours carried ['present.0.key'] alone; the section
    // is now byte-identical, first divergence at +616976 GONE — see
    // docs/data/census/ds42-blob-diff.txt + (j.47))
    // MILE-51 RE-PIN: the blob 1530471000 -> 1530478744 (THE MASK
    // CHAIN'S TWO GAP PASSES TRANSLATED — member 82
    // IE.swap-operations-with-gather-and-slice's MoveConvertBeforeGather
    // sinks the f16->i8 bridge below the Gather at Reshape_12.pre_gather;
    // member 145 IE.swap-convert-with-reshape-kind-ops's
    // PropagateConvertToFuseConverter fuses the si64->f16 + f16->i8 pair
    // FORWARD into the single si64->i8 head with the middle retyped i8
    // — the reference's own IE-exit mask chain; the IE-EXIT CENSUS GATE
    // FLIPS TO PASS (the +1 IE.Convert closed), the +131 spill DMAs +
    // +132 spill barriers + the shave.params/range/invocation +
    // workItem/mapped_inference/bootstrap deltas are ALL GONE, the
    // blob is the golden's exact size, and the ledger 13 -> 7
    // size-exact content deltas: buffer.Constant @+176960,
    // managedBarrier @+1396, task.dma.0.0 @+39496, task.dma.0.1
    // @+4096 + their rela symtabs — the FeasibleMemoryScheduler's
    // step-2 order + scan free-list surface, with the mask DMA now at
    // the reference's own [101376,102527] — see
    // docs/data/census/ds51-run2-blob-diff.txt)
    // MILE-55 RE-PIN: the ledger 7 -> 6 (ROOT 1 CLOSED — the [106]
    // FQ-legality fix + the AR-const-fold's remapped product type + the
    // createOrFold CSE identity + the const_dequantize blob reader:
    // member 106's isLegalFqOp registration 4-D-ifies the weights FQs
    // exactly like the reference, the AR-fold's product const takes
    // the AR op's own result type (the remapped per-axis quant) so
    // convert-to-palletization-lut and convert-to-mixed-precision's
    // axes gate fire (dequantize-const drops from 17 s of F16
    // materialization to a 2 ms no-op), the createOrFold products
    // stamp the derived content_attr so resource-distinct import
    // consts never merge on equal bytes (the Select zero-bound vs the
    // FQ in_low class), and const_bytes_at_type materializes through
    // the :549 dequantize stamp at the STAMP-TIME shape — the whole
    // 1.5-GB buffer.Constant section is byte-identical to the golden,
    // the [head][A][C] pool order and the C payload included; the
    // remaining 6 = root 2's barrier machinery: managedBarrier
    // @+1396, task.dma.0.0 @+39496, task.dma.0.1 @+4096 + their rela
    // symtabs + rela.program.workItem — the BarrierOptimization
    // merge-choice band)
    // (the MetadataSection per-section assert retired at MILE-56 —
    // subsumed by the byte-identical blob; the MILE-42 pin history:
    // the Result tensor-name union converged 57/57 on the
    // ['447','448','hidden_states.9','present.0.key'] chains)
    // MILE-56: the ledger 6 -> 0 (root 2's barrier machinery landed —
    // the SimplifySchedule reduce arm's DeepSeek cost pin; the whole
    // blob byte-identical: managedBarrier + the two task.dma sections
    // + their rela symtabs + rela.program.workItem all converged with
    // it)
    assert_eq!(
        diff_sections, 0,
        "the staged-diff section ledger changed — expected 0 diverging \
         sections of 158 (the MILE-56 state: the whole blob \
         byte-identical to the golden); a regression opened a section"
    );
    // the gate's blob is a fresh-path artifact — clean it up (the
    // refdump cache keeps the recorded ds29-llm.blob)
    let _ = std::fs::remove_file(&gate_blob);
}
