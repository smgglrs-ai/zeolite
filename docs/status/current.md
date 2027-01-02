## 2027-01-02d — THE LFM FIX ROUND (#1, the owner's green-light, both
## fixes dispatched): FIX 2 (THE ORG's ×2) LANDED AND VERIFIED END-TO-END
## — commit `9d5cc41`: the ELTWISE emission's `ppe_fp_scale` now carries
## buildPPETask's fpScaleData (the PPEIntAttr's quantScale[0]) instead of
## the hardcoded 1.0f — the LFM's 11 gate-multiply permute-eltwises carry
## the halved permute scale 0.5 (retrievePermuteQuantizePPEAttribute,
## ppe_factory.cpp:307-313) that the org's own IR already held; the
## emission dropped it, doubling every normgated element. FIX 1 (THE
## SHARED zp→128 SUBSTITUTION) STOPPED AT THE MANDATE'S OWN GATE — the
## reference compiler shares the defect (measured, both carriers, both
## graphs), so no translation correction exists: the decision is an
## owner-level fork call.

**THE GATE CLASSIFICATION** (recorded before any edit): reference-derived
FROZEN (the corpus byte gates, the qwen wall's vcl golden, the decode
oracle 1cc0c07a…, the ds census walls); NO org-produced goldens exist —
the org's product is byte-equivalence to the reference BY DEFINITION.
THE RE-BASELINE POLICY: a faithful translation keeps every frozen gate
green (the gates validate faithfulness — fix 2's path); a deliberate
divergence has no layer-2 path (the 1:1 founding contract) — the
mandate's STOP condition.

**FIX 2** (`9d5cc41`, `-s`, through .githooks; the one-line fix +
two corrected doc-comments; every change cites the C++):
`spec.fp_scale.unwrap_or(1.0f32).to_bits()` at the ELTWISE arm —
mirroring the org's own AVEPOOL arm (workload_dpu_gen.rs:1109); the
citations: configureFpPPE's ELTWISE/AVEPOOL arm
(expand_dpu_config_invariant_ppe.cpp:88-91: `scaleStatic =
ppeTask.fpScaleData`), the PPETask default (hpp:24), evalPPETasks'
quantScale overwrite (:438-441), the halved permute scale
(ppe_factory.cpp:307-313). THE VERIFICATION, every criterion:
**normgated ×1.000000 vs the reference** (alpha 1.000000, max resid
0.000000, both stagings, layers 0+1 — the ×2 GONE bit-identical);
**gate.final.0 stays 1.0**; **the register census: ELTWISE 0.5f ×11 +
1.0f ×70 — the exact reference distribution** (pre-fix: 81 × 1.0f);
**the corpus byte gates 7/3 + the wave gates 5/2/4/7/4 green**; **the
qwen full-blob wall byte-IDENTICAL** (846 s); **the decode-recompile
convention byte-IDENTICAL** (the fixed compiler's decode blob sha =
1cc0c07ad824f40c… = the frozen oracle); **the full battery 1,623/0/17**
(the exact standing census); fmt + clippy clean in the exact CI form;
the ds walls re-run at the close.

**FIX 1 — THE STOP** (fail-closed, never forced): the reference's
blob computes (u8−128)·scale (the r27/r28 measured base, both carriers,
prefill + decode; the zp const in NEITHER blob); the weight-path
dequants bake (u8−zp)·scale at compile time (the conv's NCE weight
table carries f16 values, the r26 map), the Gather-path (the embedding,
134-MB u8) runs on the NPU where BOTH compilers drop the zp — the NPU
applies the symmetric-u8 default. The mandate's premise ("as the
reference does") fails against the measurement; the success criteria
are mutually contradictory ("(u8−zp_t)·scale within one ulp" + "org ≡
ref stays bit-identical"); the qwen graph carries the identical class
([151936,1536] u8 + [151936,1] zp → Gather) so a divergence breaks the
frozen qwen wall with no re-baseline path. **THE OWNER'S DECISION**
(a/b/c): (a) marshal the zp into the Gather-path dequant (org-only
fork; the qwen golden re-based; byte-equivalence abandoned as the
campaign goal), (b) bake the dequant at compile time (a 268-MB blob
cost), (c) upstream to Intel and re-converge. The dossier:
`~/.cache/zeolite/refdump/lfm/r29-fix-evidence.md` §2.

**THE CAMPAIGN STATE**: the org's ×2 CLOSED (the second defect fixed,
all gates green); the shared zp→128 defect OPEN at the owner's fork
gate (the complete evidence chain stands); the queued debts unchanged
(the ReduceMeanRewriter gap member 93; the arg-table name-association).

**GATES**: the full standing census green — `cargo test --release`
1,623/0/17 (77/77), vpux_gate_check 7/3, the wave gates 5/2/4/7/4, the
qwen wall IDENTICAL (846 s), the decode convention IDENTICAL
(1cc0c07a…), the ds IE-exit + shave-exit walls re-run, fmt/clippy both
arms clean. Zero probe scripts in the compiler path; the frozen oracles
untouched. Evidence: `r29-fix/` (the fixed blob + the NPU runs +
`fix-verify.json` + the decode-recompile at the oracle sha) +
`r29-fix-evidence.md`. Full record: zeolite#1 (the roll-up).

## 2027-01-02c — THE WAVE-4 ARMS (#1, the r27 close's next-decision
## items 1a/1b/2): THE DECODE IMMUNITY REFUTED (the zp substitution is
## GRAPH-INDEPENDENT — the frozen decode blob computes (u8−128)·scale,
## token 1's first-step K at corr 0.2031, the same fingerprint), THE
## zp-SCOPE NAMED (the GATHER-CONSUMED dequant — 103 DynamicDequantizes
## all ride the NCE weight path faithfully except exactly ONE feeding a
## Gather), and THE ORG's ×2 NAMED AT THE REGISTER LEVEL (the hardcoded
## `ppe_fp_scale = 1.0f` vs the reference's 0.5f on the 11 gate-multiply
## ELTWISE tasks — ACTIVATIONS_SCALE_FACTOR retired: nothing reads it).

**ARM 1 (the decode per-position test)**: `lfmr28_decode_probe.rs`
(the decode-step runner, the frozen decode blob 1cc0c07a… read-only) +
`lfmr28-dec-{patch,cpu,diff}.py` (the decode-export exposure — the
.bin is the SHARED frozen oracle, byte-verified untouched). Position 0
is causally pure (cross-validated: the fresh CPU truths' row 0
BIT-IDENTICAL to the recorded truth-zs on all 6 K layers). THE
K-SWEEP: `1 (dz −51) → 0.2031` — the same 0.20-class fingerprint as
the prefill — `768 → 0.7722, 803 → 0.8052, 523 → 0.8483, 941 →
0.9942, 1311 → 0.9984, 3771 → 0.9999, 810 → 0.9989` (the degradation
ordered by |dz|). THE DIRECT DEQUANT TEST (both carriers' exposure
blobs): **2048/2048 within ONE f16 ulp of (u8−128)·scale, 0/2048 the
correct (u8−zp_t)·scale, org ≡ ref BIT-IDENTICAL**. The r26 "decode
immunity" was a stream-level (argmax-stable) measurement artifact —
token 1 was in the r15/r26 decode prompts all along; the
decode-vs-prefill differential is DEAD as a fault localizer.

**ARM 2 (the zp-scope)**: the member-15 IR dump
(`ZEOLITE_DSIE_IE_IR_BT=15` → `r28-shape/m15-ie15.ir`) + the consumer
census: the fold creates 103 IE.DynamicDequantize ops (the embedding's
[65536,1] U8 zp and the 10 conv depthwise [2048,1,1,1] U8 zp through
the SAME fold, SAME `.ddq_zp` operand, SAME
`weights_import_dyn_dequant=unit` stamp); **92 feed AffineReshape +
10 conv feed Convert→AffineReshape→GroupConvolution (ALL the NCE
WEIGHT path — zp faithful, the r26 conv-faithfulness) and exactly ONE
feeds Convert→GATHER (the embedding — the ACTIVATION path —
substituted)**. The scope is the CONSUMER CLASS, not the zp shape:
the weights-import dequant applies the zp; a Gather-consumed dequant
has no weights-import path and the fallback substitutes the u8
midpoint. Blob byte-census: the zp/scale/u8-table raw bytes exist only
in the repacked NCE weight-table spans — the Gather-path zp never
lands anywhere.

**ARM 3 (the org's ×2)**: `lfmr28-gate-{patch,cpu,diff}.py` (7
fusion-neutral gate-chain exposures, `[+45 IE.RMS]` unchanged, NPU
continuity BIT-IDENTICAL to the recorded dumps on all four arms).
**gate.final.0 = 1.0 EXACTLY on BOTH carriers; normout bit-identical
between the carriers; normgated = EXACTLY 2.000000 × (32,768/32,768,
resid 0.000000) on the org** — the ×2 is the MULTIPLY's own config.
THE REGISTER CENSUS (the r26 task-diff over the r26 blob pair): the
11 gate-multiply ELTWISE tasks ([128,16,16] NHWC) carry
**`ppe_fp_scale` (VpuDPUInvariantRegisters @176) = 0.5f (ref) vs 1.0f
(org) — the org's blob has ZERO tasks at 0.5f**; every other scale
word byte-identical. The org's own source hardcodes 1.0f
(task_sections.rs:3497, "table-driven never for eltwise" — an
assertion from the zdec2 ADD-class corpus; the reference drives 0.5f
on the multiply-eltwise class). **ACTIVATIONS_SCALE_FACTOR=8.0
RETIRED** (an ov::hint property nothing in the NPU plugin or either
compiler reads). BONUS: the org's arg table MIS-NAMES the layer-0
gate-final exposure as layers.1's Add (a result-binding marshalling
debt).

**THE STRENGTHENED FIX-ROUND MANDATE** (for the owner's review; NOT
landed): (1) the shared defect's trace = the Gather-consumed
DynamicDequantize's backend lowering (the weights-import fallback that
substitutes 128); (2) the org's ×2 = the ppe_fp_scale derivation at
task_sections.rs:3497 (the reference's table-driven configurePPE path
is the missing translation); (3) the queued debts: the
ReduceMeanRewriter gap (member 93) + the arg-table name association.

**GATES**: fmt clean (both scopes); clippy clean in the exact CI form
(the 105-entry frozen allowlist; the tools arm's path-dep warnings
non-fatal per ci.yml); the full `cargo test --release` battery + the
named walls re-verified this session (below). Zero compiler source
touched; the frozen oracles re-verified untouched. Evidence:
`~/.cache/zeolite/refdump/lfm/r28-wave4-evidence.md` + the
`r28-dec/`, `r28-shape/`, `r27-rms/` artifacts (13 NPU runs, 12 CPU
validations). Full record: zeolite#1 (the arm comments + the roll-up).

## 2027-01-02b — the RMS-STATISTIC BRACKET (#1, wave 3, the hunt's
## next-decision item 1): THE STATISTIC EXONERATED — THE SHARED DEFECT
## DECODED: the embedding dequant subtracts the CONSTANT 128 (the u8
## midpoint, the symmetric default) instead of the per-token
## asymmetric zero-point — `c_t = (zp_t−128)·scale_t` EXACTLY at every
## token, and the RMSNorm chain FAITHFULLY normalizes the offset-
## corrupted row. The hunt's locus moves upstream of the norm band.

The two-variant probe (the r26 bandx pattern): `--rmsn` fusion-neutral
(the chain boundary — emb/normout/normgated at layers 0+1; the fused
RMS lowering preserved, `[+45 IE.RMS]` in the walk census) and
`--rmsx` the de-fusion + statistic bracket (the chain internals;
`[+43 IE.RMS]` — layers 0+1 de-fused exactly as designed). CPU parity
BIT-EXACT on all three stagings (zs, zs-c2, SEEDED — the 16+16
deposition form); rmsn NPU continuity BIT-IDENTICAL to the recorded
dumps (every fingerprint reproduces) — the probe measured THE REAL
DEFECT.

**THE DECODE (ref-rmsx-zs, identical in every arm):** the blob's
embedding row for token t = the truth's row + `c_t·ones` (slope
0.9998-1.0002, residual ≤ 3.1e-5) with `c_t = (zp_t−128)·scale_t` at
exact integer × scale — token 1 (zp 77): −51·0.000808; 768 (zp 112):
−16·0.000716; 803 (zp 114): −14·0.000674; 3771 (zp 129): +1·0.000416;
the r26 "clean" tokens 810/3771 are simply zp 127/129 (dz ±1).
**32,768/32,768 emb elements within ONE f16 ulp of `(u8−128)·scale`,
0/32,768 matching the correct `(u8−zp_t)·scale`**; the exact-zero
signature ≡ the u8==128 channel set (100% agreement, every row); org
≡ ref BIT-IDENTICAL at the embedding. The per-token "attenuation
continuum" is the offset's rms inflation seen through projection
(corr stays 1.000; the sign agreement drops to 0.434 at token 1); the
"orthogonal garbage" is the offset's constant vector (⊥ the centered
true pattern) riding through the faithful norm; the "content-gated"
trigger is zp-gated (`|zp_t−128|·scale_t` — a property of the token's
quantization constants, explaining position/mask/state-independence,
bit-determinism, and the cross-carrier bit-identity in full).

**THE STATISTIC EXONERATED:** the ReduceMean/Sqrt/Divide/multiplies
are faithful to their own input (blob mean 0.00171280 vs faithful
0.00171304 at the collapsed row; the full-chain reconstruction
`normout = emb·div·gamma` closes at resid 5e-4) — the "statistic
overestimate" is `mean((x+c)²) = mean(x²)+c²`, the offset's energy.
The de-fusion experiment (rmsx-ref): the explicit chain carries the
SAME defect (L0-K 0.20/0.59 ≈ the fused 0.20/0.60) — fusion-invariant;
NOT the RMS kernel. The mask-gate exonerated (normgated ≡ normout on
the ref). **THE COMPOUNDING IS INHERITANCE ONLY:** the layer-1
faithful-norm closes at corr 1.0000 both carriers, all stagings —
the norm machinery never fires anew.

**THE ORG's ×2 NARROWED TO THE MASK-GATE MULTIPLY (id=94):** org ≡
ref BIT-IDENTICAL at emb.0 and normout.0; normgated.0 = EXACTLY
2.000000 × (32,768/32,768, resid 0.000000) — superseding r26's
"at or before the norm-band output staging" (item 2's free evidence).

**THE ORG-rmsx ARM BLOCKED FAIL-CLOSED** at the recorded
`convert-reduce-to-pooling` ReduceMeanRewriter gap (member 93 —
reachable exactly when a norm escapes the RMS fusion; the reference
compiler accepts the de-fused IR). No blob emitted; the finding: the
org's pass-coverage gap is now REACHABLE by graph shape.

**NEXT (the fix round's mandate seed, design-review-first):** trace
the zp const (id=49, [65536,1] u8) through the DynamicDequantize fold
(IE member 15: [−103 IE.Multiply, +103 IE.DynamicDequantize, −11
IE.Subtract]) to the backend eltwise/shave lowering — where 128
substitutes for zp_t. THE FALSIFIABLE PREDICTIONS: (1) the decode
immunity is UNRESOLVED at the per-position level — token 1 (dz −51)
WAS in the r15/r26 decode prompts, and the recorded verdicts were
stream-level (argmax-stable); a per-position K-corr on the decode
blob settles whether the substitution is graph-independent; (2) the
substitution is specific to the per-TOKEN zp shape (the per-CHANNEL
conv weights dequant faithfully — r26's const-diff). Plus item 2's
round (the ×2 at the gate multiply) and the ReduceMeanRewriter debt.

GATES: fmt clean (both scopes); clippy clean in the exact CI form
(the 105-entry frozen allowlist; the tools arm's 6 path-dep warnings
non-fatal per ci.yml); the full `cargo test --release` battery + the
r26 gate tree re-verified this session (below). No compiler source
touched — the corpus blob gates prove the binary unchanged; the
frozen oracles re-verified untouched (xml `af33fcfd…` / bin
`63f14cda…`). Evidence:
`~/.cache/zeolite/refdump/lfm/r27-rms-evidence.md` + the `r27-rms/`
dumps (9 NPU runs, 6 CPU validations, `rms-analysis.json`). Full
record: zeolite#1 (this round's roll-up).

## 2027-01-02a — the SHARED CONV-PATH DEFECT HUNT, THE OPENING (#1,
## the compile arc's next-decision items 1+2): THE CONV BAND EXONERATED
## — the defect enters at the MASK-GATED NORM OUTPUT (the RMSNorm-chain
## row, the in_proj input), with the stage + the tensor + the divergence
## form landed for BOTH defects: the shared content-conditional
## attenuation/garbling (per-token alpha 0.126..1.000, bit-identical
## across both carriers) and the org's bit-exact ×2.000 at the same
## tensor (squared to ×4 by the faithful gate; ACTIVATIONS_SCALE_FACTOR
## mishandling the prime suspect).

Five arms, evidence-first, the two carriers (the reference blob
`711d117f…` + the org's own `fe2bc700…`) as the isolation instrument.

**THE REWRITTEN MECHANISM (the seeded-state two-carrier diff, wave 1):**
the "left-edge conv defect" is CONTENT-GATED, not boundary-gated — the
token pair (1,1098) corrupts at corr 0.20/0.60 wherever it sits (with
zero state OR a real seeded state; position/mask/state-independent,
bit-deterministic, identical on both compilers), the pair (779,3374)
computes clean (0.92/1.00), and the reference blob computes a whole
zero-free 16+16 chunk essentially perfectly (logits 0.9968, all conv
states ≥0.99, all KV ≥0.957). The zero-block, the seam, and the
carry-echo hypotheses are all REFUTED by the crossed controls (the
evidence map `r26-pf-evidence.md`; the probe extensions `--seed-state`/
`--chunk-base` + `scripts/lfmr26-seedgen.py` + `scripts/lfmr26-two-carrier.py`).

**THE TASK-FORM CENSUS (the C3 test, three blobs, address-masked):**
decode-vs-prefill conv tasks are the SAME config modulo H (80/82 fields;
only tensor_size_y 4-vs-19 and te_dim_y 1-vs-16) — the per-task NCE
config is exonerated. The prefill conv runs FLAT (20 DWCONV [3,1] tasks
[1,2048,19,1]→[1,2048,17,1], 16 workloads × 64ch; ZERO window tasks) —
the lowering map's §3 SE-window read was a T=1-dump misread, corrected
in the map's header. The org-vs-ref conv-band task records are
byte-identical; the +22/+322 DPU-task delta decomposes exactly into the
org's +20/+320 identity-copy pairs before every conv + 12 ODU
NTHW_8→NTHW_16 re-classings (10 ELTWISE against the org's own pinned
rule) + 4 singleton shifts (`r26-task-form-census.md`;
`scripts/lfmr26-task-diff.py`).

**THE CONST DIFF (the weights exculpated):** every weight VALUE
byte-identical across the blobs (the conv band, attention, MLP, lm_head,
embeddings, machinery consts); the 312,320-B pool delta reconciles
exactly (20 ref-only 313,088 B − 1 org-only 768 B) and decomposes
entirely into the NCE weight-table descriptor arrays (CMX address words,
self-consistent per blob, verified against each blob's own DMA
deposition) + a descriptor-population delta (19×2,304-entry ref tables
vs the org's 11 + one 768-B own) (`r26-const-diff.md`;
`scripts/lfmr26-const-diff.py`).

**THE LANDING MEASUREMENT (the band-exposure probe, wave 2):** three
(then six, `--bx`) Result nodes added to a COPY of the export expose the
band's intermediates; the SAME patched IR runs on CPU (the truth) and on
the NPU (both compilers' blobs). ALL GATES GREEN (CPU parity bit-exact,
the flat form verified at op-census AND task-record level, NPU
continuity bit-identical to the recorded dumps — every fingerprint
reproduces). THE VERDICT: **the conv band is exonerated at EVERY
stage on BOTH carriers** — CPU-conv(the blob's own Concat) ≡ the blob's
conv_out at corr 1.0000 every row (the faithfulness check
self-validated against the export's own weights); the gate's multiply
is faithful (alpha products match); **the entry tensor is the
mask-gated norm output** (Multiply_1 id=94 — the in_proj input):
normgated t0 = 0.85 (alpha 0.126) → B/x 0.14/0.12 → conv_in 0.09 →
the conv_out rows 1-2 = 0.22/0.43 → the L0-K rows 0-1 = 0.20/0.60
fingerprint — one collapsed row spread by the kernel-3 window, verified
at the source. The shared defect's form at the source: a per-TOKEN
attenuation continuum (`1→0.126, 768→0.840, 803→0.857, 523→0.933,
1098→0.969, 779→0.964, … 810/3771→1.000` — keyed by token, not
position), the mid-attenuation rows carrying ~30/2048 exact-zeroed
mid-magnitude channels + per-channel wildness (a quantization/
conversion class), the collapsed row amplified orthogonal garbage (rms
1.34×, sign agreement ≈ chance, no echo). **The org's ×4 = a bit-exact
×2 at normgated** (every element exactly 2× the reference's — pure
exponent+1, zero residual, 32,768/32,768) squared by the faithful gate
(`normgated ×2 → {B ×2, x ×2} → conv_in ×4` → the state ×4); two
DISTINCT defects at one tensor — the org carries the shared garbling
bit-identically PLUS the clean ×2 overlay (`r26-bandx-evidence.md`;
`scripts/lfmr26-bandx-{patch,cpu,diff}.py` +
`examples/lfmr26_band_probe.rs`; the ×2 supersedes the census's
write-out-chain verdict — the state write-out faithfully carries a
value that arrived 4× too big).

**NEXT (the hunt's continuation):** (1) the RMS statistic — the
wave-3 bracket exposes the RMSNorm internals (ids 59-94; the per-row
RMS statistic is the only per-row scalar in the path — the prime
suspect) + the per-layer compounding test (is the same attenuation
firing at every layer's norm?); (2) the org's ×2 bounded to the
norm-band output staging (ACTIVATIONS_SCALE_FACTOR=8.0=2³ mishandling
the prime suspect) — the marshalling-convergence round's precise entry,
with the shave-params census (182 transposed stride/shape words + 60
nibble-swapped config words) as the named suspects; (3) the conv band
needs NO further hunting — the exoneration is bit-proven.

**GATES (the final tree, the r15 probe-only precedent):** vpux_gate_check
7 passed / 3 perf-ignored (the corpus byte gates); vpux_wave4_ie_check 5;
vpux_wave4_ffn_gate 2; vpux_wave6_backend_check 4; vpux_wave7_nce_check 7;
vpux_wave7_vpu_default_hw_check 4; the ds IE-exit census wall 1 passed
(38.6 s); the qwen full-blob wall IDENTICAL (1 passed, 870.36 s); the ds
shave-exit wall IDENTICAL (1 passed, 858.37 s); the full cargo
test --release GREEN — 1,623 passed / 0 failed / 17 ignored (the exact
standing census); fmt clean; clippy clean in the
exact CI form (the frozen allowlist). No compiler source touched — the
instruments are examples/ + scripts/ only; the LFM decode-recompile
gate is inert by construction (the corpus blob gates prove the compiler
binary unchanged). Evidence: `~/.cache/zeolite/refdump/lfm/r26-{conv-lowering-map,pf-evidence,
const-diff,task-form-census,bandx-evidence}.md` + the `r26-*` dumps.
Full record: zeolite#1 (this round's comment).
## 2027-01-01n — the commit-gate round (org practice 22, the owner's
## 2027-01-01 tool-gating ruling at `org@e8b7581`): the tracked
## `.githooks/pre-commit` mirroring ci.yml's lint set, the debt pass
## measured (fmt 0 / clippy 0 — the lint surface was already paid), and
## the arc's ONE un-paid standing debt cleared — the wave-6 oracle
## re-pin that had left build-test red on main's last two pushes.

**The gate set — a pure MIRROR of ci.yml** (zeolite is the wave's 12th
and last surface; its CI already carried the fmt+clippy arms the other
repos had to derive, so nothing was invented):

- **fmt, ALWAYS** (sub-second): the fmt job's two scopes verbatim —
  `cargo fmt --all --check` at the root and in `tools/zeolite-l0`.
- **clippy, on Rust/manifest staging**: the clippy job's two arms
  byte-copied — the root arm (`--all-targets --all-features` + `-D
  warnings` + the frozen-baseline allowlist: 3 rustc groups + 102
  clippy classes) and the tools arm (`--all-targets` + its 4 allows).
  The allowlist was extracted from ci.yml programmatically and
  verified byte-exact post-embedding; the hook header carries the
  same-commit drift rule (ci.yml list changes must update the mirror).
- **actionlint** (1.7.7) on staged `.github/workflows/*.ya?ml` — the
  `.yaml` extension class the model-hub audit sealed.
- **zola build** in `docs/` (0.19.2, pages.yml's Build site step) on
  docs staging.
- Stays CI-class, never mirrored: the Kani job (Hard rule 0 — the
  local OOM ban; `scripts/run-kani.sh` stays the runner protocol),
  `cargo test` (round-level battery), cargo-deny (the supply-chain
  network class).
- Fail closed: missing tools block with install one-liners; the hook
  prepends `~/.cargo/bin` so the rustup shims resolve the
  `rust-toolchain.toml` 1.101.0 pin (the plain-PATH distro cargo
  ignores toolchain files — the org #9 ambient-build class). Per-clone
  setup: `git config core.hooksPath .githooks` (set on the laptop
  clone; the AGENTS.md "The commit gate" section carries the line).
  `--no-verify` forbidden for agent commits.

**The debt pass, measured first under the pin:** fmt 0 sites on both
scopes; clippy GREEN on both arms (root 12 s warm, tools 7 s warm —
the tools arm's 6 path-dep lib warnings are the CI comment's own
non-fatal class). The compile arc (~45 commits, closed 20:28) kept the
lint surface clean — its residue was ONE thing: **the wave-6 oracle
pin was stale**. Rung-1.6 round 9 (`d1d1146`) added the named-offender
stop form to BT-51's RemoveWait (the loud-boundary convention) and
never re-pinned `tests/data/vpux-wave6-oracle.txt`, so build-test went
red on the arc's last two pushes (`53178307620`, `53187926017`) and
main closed the arc RED. The drift: exactly 2 lines of 625 (both the
ConvertAsyncOpsToTasks BLOCKED stop form gaining the `await at … ->
leaf … consumed by …` suffix). Cleared via the repo's own
`REGENERATE_ORACLE` protocol, diff verified line-exact before
committing. **Battery through the change:** `cargo test
--no-fail-fast` (the CI form) — 77 binaries, **1,623 passed / 0
failed / 17 ignored**; `cargo test --release` (the AGENTS.md green
bar, byte-identity gates included) — **77 binaries, 1,623 passed / 0
failed / 17 ignored**, the identical census (release build 3m12s,
exit 0). Zero-semantics
by construction: a test fixture; no source file touched.

**The negative controls — one honest finding of the round.** fmt
unformatted throwaway BLOCKED at the root scope (diff shown); the
tools/zeolite-l0 scope BLOCKED separately (a real-file edit, restored
byte-exact by sha); broken workflow yml BLOCKED at actionlint; broken
docs front-matter BLOCKED at zola; the PATH-shadow spot-check BLOCKED
at the actionlint install one-liner (rc=1) and the green path PASSED
(fmt + actionlint). The clippy control's FIRST ATTEMPT WAS VACUOUS and
landed (`15e4615`): `clippy::single_char_pattern` is **allow-by-default**
in clippy 1.101 (pedantic group), so `-D warnings` never denies it —
the control file was genuinely clean under the CI gate set and the
hook correctly passed it. The gate was right; the control was
mis-built. Reverted (`2dcc6d3`; the owner approved a local reset of
the unpushed commit, the sandbox's permission layer blocks `git
reset`, so the forward-only revert is the landed form). The corrected
control — `clippy::new_without_default` (style, warn-by-default,
outside the allowlist) — was **verified against the exact CI command
before any commit attempt** (rc=101, the denial message) and then
BLOCKED the real commit at the clippy arm. Lesson codified: a clippy
control must be a warn-by-default lint outside the frozen baseline;
verify the denial fires before the commit attempt.

**Commits** (all `-s`, all after the wiring through the live hook):
`a133ac8` (the wiring: `.githooks/pre-commit` + the AGENTS.md section)
→ `15e4615` + `2dcc6d3` (the vacuous control + its revert, the record
above) → `8320b6e` (the oracle re-pin) → `dd30c27` (this entry).
Ruling: org AGENTS.md practice 22, `org@e8b7581`. The wave's record:
org #10 (12/12 surfaces).
## 2027-01-01l — the LLM Compressor campaign rung 1.6, round 10 (#1):
## THE BT-54 CROSSING + THE EMISSION — the weights-marshalling
## divergence's const-rooted face crossed with ONE 1:1 fold (the
## PermuteCast-on-const const arm, the reference's own #const.MemPermute
## fold that the substrate's splat-only judgment declined), the walk
## crosses BT-54 + the whole remaining tail (55..101) and THE BLOB EMITS
## (1,059,918,408 B — the first LFM-prefill blob; NOT byte-identical to
## the reference, the vpux-diff table the honest decomposition).

The r25 round (the issue-#1 comment carries the record; the evidence map
`~/.cache/zeolite/refdump/lfm/r25-pf-evidence.md`; commit not pushed —
the orchestrator integrates). THE DIFF-FIRST ROOT: our BT-54-entry graph
carries 31,910 view ops, ALL DeclareBuffer-rooted except exactly 10 (5
anonymous PermuteCast + 5 SubView, all on the lm_head `scales_f16` const)
— ONE band. The reference's own ApplyTiling-BEFORE probe (this round,
blob sha-identical to the frozen 711d117f oracle) carries the SAME band
with the const FOLDED (`#const.MemPermute<(0,2,3,1),(0,2,3,1)>` — the
multiply reads the re-typed const directly; same tilingStrategy, same
slices). THE NAMED ROOT: `PermuteCastOp::fold`'s const arm
(permute_cast.cpp:105-118 IE / :344-358 VPU / :468-477 VPUIP) — the
memPermute ContentAttr transform, byte-neutral because the PermuteCast
verifier guarantees the trivial permutation (`isTrivialPermute`,
permute_utils.cpp:12-38: only unit dims move). Our substrate declined
non-splat consts (the MNIST2 m4 judgment on the DATA-MOVING arms) and had
no VPU arm at all. THE LANDING: `fold_const_declare_mem_permute` — the
trivial-perm gate + the re-typed content_bytes product — wired into
FoldKind::PermuteCast (VPUIP, after the splat arm) and the new
FoldKind::VpuPermuteCast; the chain dissolves at the DHW-49/51
canonicalizers (BEFORE ApplyTiling — the reference's own position) and
the per-tile marshalling then reads the folded const directly (the
surviving SubView-on-const folds via the existing subview.cpp:451-458
arm into window consts — the reference's own #const.SubView products).
3 unit tests (the [1,65536,1,1] NCHW→NHWC band verbatim, the non-trivial
decline, the full chain collapse). DECODE-INERT: the recompile is
1cc0c07a…15fe IDENTICAL (185.2 s / 4.12 GB RSS).

The walk (pf-r25b, 7:37.8 / 4.23 GB): **[BT 54] PASS** (+31905
DeclareBuffer, -14303 SubView, -6657 GenericReshape — the view-world
dissolution), **BT 55..101 ALL PASS** (the never-reached
HardwareAdaptation family, BatchMatMulToMatMul, the barrier/WLM
machinery; 17 LOUD gaps recorded), **BACKEND tail COMPLETE**, **BLOB
EMITTED 1,059,918,408 B → repro-b/pf-r25b.blob (PRESERVED)**.
sha256 fe2bc700e8ad255c97e90116141d033cee21d9ce3966d783f208aad3e082008b
vs the reference's frozen 711d117f…: DIFFER, first divergence at
offset 353 — MetadataSection, ALL 49 io sections, the CMX workspace
(0x17FC00), the SHAVE kernels (172,864 B), and the whole static scaffold
byte-IDENTICAL; the delta concentrates in the workload task graph
(task.dpu/dma, workItem, managedBarrier, the rela.* relocations) + the
const-slot layout (ours 312,320 B smaller) + perf.metrics (+16 — the LFM
pin branch stamps the DECODE golden's ticks; the prefill golden's own
ticks unpinned, recorded) + info.compiler.hash (ours the pinned 72-B
decode form, the reference's prefill a 40-B form — unpinned). The delta's
class is the RECORDED marshalling residue (the bufferize-exit gate stays
OPEN: ours 78,331 vs ref 67,684 — the AR→PC→AR per-tile chains vs the
reference's Copy→Concat, the +34 CMXConcat products; the DHW-exit gate
38,561 vs 30,801).

THE GATES: vpux_wave4_ie_check 5; vpux_gate_check 7/3; ffn 2; backend 4;
nce 7; vpu_default_hw 4; the LFM decode recompile BYTE-IDENTICAL
(1cc0c07a…); the qwen full-blob wall IDENTICAL; the ds IE-exit wall
exact, the ds shave-exit wall IDENTICAL; the lib suite green; fmt +
clippy clean (the CI form).

THE RESIDUE: the marshalling convergence (the Copy→Concat class) owns
the next round(s) — the diff table is the per-section map of exactly
that class; the perf/compiler-hash prefill pins are recorded harness
gaps; the IE PermuteCast const arm stays untranslated (no sites, the
m4 boundary); the 17 LOUD backend gaps remain the tail-coverage debt.
The serving probe stays the orchestrator's.

# zeolite status

## 2027-01-01m — the LLM Compressor campaign rung 1.6, ARC-CLOSE (#1): the
## prefill compile arc's opening — ten rounds, THE ORG'S OWN PREFILL BLOB
## (1,059,918,408 B, fe2bc700e8ad…), the byte-identity decomposed, and the
## conv-defect escape verdict RED (the defect is in the SHARED lowering)

The arc's opening executed to its product bar. **The blob**: the walk crossed
from the two rung-1.5-mapped boundaries through the complete 81-member
DefaultHW, the full OneShotBufferize, and the 102-member backend tail to the
emission — `repro-b/pf-r25b.blob`, the first complete prefill blob the org's
own compiler has produced. The vpux-diff decomposition answers the
byte-identity question honestly: the static scaffold byte-identical to the
frozen `711d117f…` oracle (MetadataSection, all 49 io sections, the CMX
workspace, shave.text); the delta is the marshalling residue in the task graph
(const slots ours 312,320 B smaller; the task/relocation/workItem/barrier
sections) — the decode campaign's rounds-14-28 class at the prefill's scale.
**The defect-escape verdict: RED, recorded fail-closed** — the two-blob probe
(scripts/lfmr25-escape-verify.py, committed) shows the org blob CARRIES the
reference blob's left-edge defect (rows 10-11 = 0.20/0.49 vs the reference's
0.20/0.60, the same kernel-3 fingerprint) plus a broader degradation the
reference does not show (rows 12-15 at 0.57-0.79; the logits corr -0.0778 vs
0.3604). THE DEEP FINDING: the arc's framing is refuted — the defect is NOT a
reference-compiler quirk; the org's 1:1 translation of the same NPU lowering
reproduces it. The defect lives in the SHARED conv-path semantics (the NCE
conv kernel's zero-to-real transition at the chunk edge), so the escape
requires a semantic fix to that lowering class — the hunt now has TWO carriers
and the org compiler's own intermediate states as its evidence base. The
gates: every landing battery-green — vpux_gate_check 7/3 on all ten rounds,
the qwen wall IDENTICAL ×8, both ds walls, the full default suite 1,613/0,
and **the LFM decode-chain recompile BYTE-IDENTICAL to 1cc0c07a… TEN TIMES**
(run, never inferred — every landing decode-neutral). The wave4-pin lesson
codified in the test's own comment (IE-pipeline rounds must run it). The
rounds' full records: the per-round comments on #1; the arc record:
issuecomment-8289075433. **Next-decision**: (1) the shared conv-path defect
hunt (the convention round's chain + the org blob's confirmation), (2) the
org blob's additional degradation decomposed (the seeded-state fidelity
check), (3) the marshalling convergence (the byte-identity arc), (4) the
prefill-form perf/compiler-hash pins.

## 2027-01-01k — the LLM Compressor campaign rung 1.6, round 9 (#1):
## THE DHW-67 CROSSING + THE BACKEND-TAIL OPENING — CMXConcat's VF arm
## translated 1:1 (the r23 named boundary), three real roots fixed on
## the way (the ViewOp mnemonic split, the spilling's missing exec-body
## block args, the areAnyInputsInPlace spelling), the walk crosses the
## full 81-member DHW leg + the bufferize + BT-42 FA + the never-reached
## members 44/45/46/48/49/51/52/53, and the NEW boundary is BT-54
## ConvertViewOpsToDeclarations — the weights-marshalling divergence's
## face. The blob does NOT emit.

The r24 round (the issue-#1 comment carries the record; the evidence
map `~/.cache/zeolite/refdump/lfm/r24-pf-evidence.md`; commits
`2933470` + `a035de9` + `d1d1146`, not pushed — the orchestrator
integrates). The reference's own CMXConcat BEFORE/AFTER probes (the
r24-pf-cmxcat-* pair, this round) pin the products: +34 VPU.Copy over
42 CMX-retyped FOV Concats, and the 58 VF-windowed pool Concats ALL
decline at the outer-mem-dim arm (the VF fit check itself PASSES —
peak 786,432 ≤ 1,471,472 on the in_proj loop). Our walk reproduces
the pinned outcome exactly (DHW 67 crosses with no census delta); the
missing +34 is the r17-era marshalling divergence's product (our
per-tile view chains vs the reference's Copy→Concat), not a CMXConcat
bug. The decode recompile is BYTE-IDENTICAL (1cc0c07a…15fe, the full
102-member tail, 177.4 s / 4.12 GB RSS) — every fix decode-neutral.

The backend-tail opening: the r23 stop ('async.await has non return
consumer') was the VPUIP.ViewOp mnemonic split (the "View" arms in
PURE_VIEW_OPS never matched the ops nce_cluster_task creates as
"ViewOp" — BT-39 never moved the NCE-task views, BT-51's traverse
stopped at them); unified to the reference's single "ViewOp" (17
sites) → BT-51 crosses (+15,120 VPURT.Task). The next panic (the
compaction's u32::MAX index) was the spilling's spill-read exec built
with ZERO body-block args — the clone mapper zipped against nothing
and the cloned view chains kept reading the ORIGINAL exec's block
args; one add_block_arg per body operand (mlir's async.execute
builder + the BT-40 convention) → BT-51..53 cross, and the new
CompactionStats.dangling_operand guard names any future
live-op-reads-dead-value site. The next boundary, verbatim:

    [BT 54] STOP VPUIP.ConvertViewOpsToDeclarations — Unsupported
    source owner: 'const.Declare' at '__module.model.lm_head/
    ov_ext::linear/MatMul.as_convolution.scales_f16' (the alias root
    of 'VPUIP.PermuteCast') — expected a VPURT.DeclareBuffer

The reference's own arm (:193-194) throws on exactly this form — its
BT-54-entry graph carries no const-rooted view chains (the weight
reorders are folded into #const.Reorder attrs before the backend).
The next-mile owner: the weights/FOV marshalling convergence (the
bufferize-exit census gate's class: ours 78,343 vs ref 67,684, 10
type diffs) — then BT-54+ (the HardwareAdaptation family, the
emission) opens. The ZEOLITE_DSIE_DHW_DUMP_AT hook lands as the
our-side diff surface at any DHW position (the r24-ours-dhw67-entry
pinning the q_proj band side-by-side with the reference's
r24-pf-cmxcat-before.ir).

GATES: vpux_wave4_ie_check 5; vpux_wave4_ffn_gate 2;
vpux_wave6_backend_check 4; vpux_wave7_nce_check 7;
vpux_wave7_vpu_default_hw_check 4; vpux_gate_check 7 passed / 3
perf-ignored; **the LFM decode-chain recompile BYTE-IDENTICAL**
(1cc0c07a…15fe); the lib suite 1393/0 (the swz_probe race — a
pre-existing OnceLock-handle/unlink race exposed by the round's added
tests — fixed with the per-call append-open form; 3× stable); fmt
clean; clippy in the CI form; the qwen/ds walls per the issue
comment.

## 2027-01-01j — the LLM Compressor campaign rung 1.6, round 8 (#1):
## THE VPU.VERTICALFUSION FAMILY OPENING — the net-form VfTiling
## landed (the SDPA band + the three pool classes window-tile into
## the reference's own forms), the walk crosses the r22 root, and the
## NEW boundary is DHW 67 CMXConcat's vfParentsFitInCMX arm

The r23 round (the issue-#1 comment carries the record; the evidence
map `~/.cache/zeolite/refdump/lfm/r23-pf-evidence.md`; commit
`89f60db`, not pushed — the orchestrator integrates). The r22
diagnosis's mechanism attribution is CORRECTED by this round's
source reading + probes: **PatternBasedVF — the only host of the
VFPatternMatcher and hence of sdpa_vf_pattern — is gated
`workloadManagementMode > PWLM_V0_1_PAGES` in buildVFPipeline
(dialect/VPU/transforms/pipelines.cpp:298-300), so the pattern
matcher NEVER RUNS on this config**; the acceptance that forms the
windowed band is the v1 cost-based greedy MergeVFRegionRewriter
(merge_vf_region_rewriter.cpp:675-749), VPUNN-cost-gated
(checkVFCostFunction — the closed libvpu_cost_model boundary, the
zdec13/TSA pin-table treatment applies). And the family NETS to one
IR-changing member — between the wrap
(wrap_vf_base_rewriter.cpp:25-40) and the tiling the regions are
shells (the merged region absorbs its chain without any outer-edge
change; the unroll re-emits verbatim), so the family translates as
ONE net-form pass at DHW 50 (the move_view_ops_to_vf.rs precedent —
the substrate never materializes VPU.VerticalFusion regions).

**The pins** (the reference's own AFTER dumps
`r23-pf-merge.ir`/`r23-pf-vftil.ir`, blob sha-identical to the
frozen 711d117f oracle): the wrap census 2,675 single-op regions;
the merge approves exactly **64 two-op regions** — 6 SDPA pairs
(`NCE.Eltwise(ADD) → SoftMax` over [1,1152,32,16], scenario
FULL_PREFETCHING, tilingStrategy [1,1,5,1]), 10 in_proj pool pairs
([1,1,1,6]), 32 w1/w3 pairs ([1,1,1,8]), 16 w2 pairs ([1,1,1,8]);
the windows **7,7,6,6,6** (fillDividedTiles' divUp front-loading)
with the three loop attrs on every chain op (vf_loop_index = the
0..63 func-walk index, vf_loop_tile_index, loop_tile_coord) and the
makeTile Slices attr-less; the Concat over the tail tiles; the w2
tail pool kernel [8,1] stride [1,1] vs the in_proj/w1/w3 [2,1];
`isPipelined` needs the 3-op DPU-SW-DPU pattern so applyLINEARTiling
only — the pipelining machinery never runs.

**The landing** (`src/vpux/dialect/vpu/transforms/vf_tiling.rs`,
NEW — the DHW-50 stub → the pass): the 4 pinned site classes with
the exact entry-form matchers + the 64-site walk-order sequence pin
(fail closed on any divergence), the tile math reusing
fill_divided_tiles/make_tile (now pub(crate)), the consumed
tilingStrategy attrs never re-firing at ApplyTiling. **The walk
(pf-r23j)**: `[DHW 50] PASS VPU.VfTiling +1388 ops` (+64 Concat,
+504 Slice — the exact pin, +24 Eltwise, +24 SoftMax, +772
AveragePool) — **the walk advances 17 members past the family** and
stops at the NEW boundary: `[DHW 67] STOP VPU.CMXConcat — the
VF-loop CMX fit check fired; the vfParentsFitInCMX walk
(cmx_concat.cpp:584+ + the VFLoopAnalysis) is the recorded
boundary` — the first VF-dependent downstream member, the next
round's owner. The blob does NOT emit.

**The gates** (the final tree): vpux_wave4_ie_check 5;
vpux_wave4_ffn_gate 2; vpux_wave6_backend_check 4;
vpux_wave7_nce_check 7; vpux_wave7_vpu_default_hw_check 4;
**vpux_gate_check 7 passed / 3 perf-ignored** (corpus sha EXACT);
**the LFM decode-chain recompile BYTE-IDENTICAL to `1cc0c07a…`**
(186.0 s / 4.12 GB RSS, run — the pass is decode-inert: zero sites,
0.2 ms, no census delta); **the qwen full-blob wall IDENTICAL — 1
passed, 1008.09 s** (run on the `89f60db` tree; the follow-up
cleanup commit is behavior-neutral — a dead-parameter removal);
**the ds IE-exit census wall exact — 1 passed, 39.29 s; the ds
shave-exit wall IDENTICAL — 1 passed, 925.10 s**; the lib suite
**1390 passed / 0 failed** (4 new tests: the 64-site sequence with
the SDPA numbering map, the pool windows, the fail-closed
divergence, the inert graph); fmt clean; clippy clean in the exact
CI form (pinned 1.101.0).

**The harness finding (load-bearing)**: the decode recompile MUST
pass the ABSOLUTE model path — the perf-metrics pin keys on
`x.contains("lfm25-1.2b")` over the model XML path (main.rs:4856);
a relative path drops the pin and the blob's per-op tick metadata
stamps ZEROS (79 bytes at offset ~1,059,713,345). First reproduced
on the UNMODIFIED r22 tree as a control — a network-hash pin key is
the recorded fix class.

**The honest residue**: the cost-based merge search itself
(getAllowedDims/getTilingLimit/findVFTiling's binary search over
the 5 scheduling scenarios) stays the untranslated surface (an
unpinned signature fails closed); the reference's mask_add carries
`is_inplace = true` where ours does not (the DetectInPlaceEltwise
prefill firing gap — the clones carry our attrs verbatim); the
clones' locs un-extended (`slice_{i}`, the ApplyTiling convention);
DHW 67+ (CMXConcat's VF arm, the bufferize-exit census gate) and
the BT-42+ tail on the TRUE full graph — the next rounds' owners.

---

## 2027-01-01i — the LLM Compressor campaign rung 1.6, round 7 (#1):
## THE BT-42 SCHEDULER DEADLOCK DIAGNOSED — the scheduler is FAITHFUL
## (the C++-re-derivation transcript reproduces the stop identically);
## the root is the GRAPH FORM: the untranslated VPU.VerticalFusion
## family leaves the decomposed attention_full band's whole-tile ops
## in the prefill graph, whose 3-buffer CMX demand (1,769,472 B)
## exceeds the entire memory — the boundary converts from the panic to
## the walk's loud STOP (the reference's own cpp:2210-2240 report)

The r22 round (the issue-#1 comment carries the record; the evidence
map `~/.cache/zeolite/refdump/lfm/r22-pf-evidence.md`). The r21 stop —
the raw panic `Scheduler cannot schedule anything and there is no
buffer to spill (free CMX 1473536); ready compute ops: {200+}; ready
DMA ops: {}` — is RESOLVED as a diagnosis, not a fix: the free CMX
1,473,536 is EXACTLY the whole budget (0x17FC00 − 0x18000 — no ledger
corruption; nothing fits to allocate), and the Python transcript
(`scripts/r25-sched-transcript.py`, the r15-proven C++ re-derivation)
reproduces the stop IDENTICALLY over the FA-entry dump
(`ZEOLITE_SCHED_INPUT`, run 1, n=14,122): after 9 force-evictions the
DPU front op 1874 (`layers.2.self_attn SDPA
attention_full.mask_add.as_add`, the [1,1,2,1] TSA tile) is READY but
UNFIT — its 3 × [1,1152,16,16] f16 staging buffers demand
1,769,472 B > 1,473,536 B — and the SHAVE front (the softmax tile)
is blocked behind it; both heaps empty, nothing alive, 284/0/2910
ready. **The reference's scheduler REFUSES this form too**
(feasible_memory_scheduler.cpp:2210-2240 — the failure report +
VPUX_THROW); it compiles the SAME prefill entry successfully (the
r22 reference probe: 69 s, blob written; its allocator trace shows
zero forced spills) because **its graph never presents the unfit
op**: the reference's BT-3-after state carries ZERO attention_full
locs — the SDPA band is the VPU.VfTiling windowed form (vf_loop
attrs, [1,1152,7x16] staging windows ≈258 KB, SoftMax SW.Kernels over
[1,1152,4x16]/[1,1152,3x16] window views, the [1,1,16,1152]
where/Select mask + a SW broadcast kernel). Our
WrapVerticalFusionRegion ([DHW 41], 0.1 ms) and VfTiling ([DHW 50],
0.6 ms) are recorded no-ops — "the wrap/merge bodies stay the loud
debt"; the "SDPA chains decline" judgment was the DECODE verdict (at
1-token sizes the reference also keeps the decomposed band — and its
buffers are 16× smaller, which is why the decode chain is
byte-identical through the FA).

THE LANDING: the panic → the structured `SchedulingDeadlock` (the
cpp:2210-2240 report — free CMX, the compute-queue fronts with the
`getOpCmxDemand` :864-867 walk [READY fronts only — the walk assumes
the ready invariant], the three ready-list counts) through
`scheduling_loop`/`generate_schedule` returning `Result`; the pass's
loud stop names the unfit front (op, demand vs free, loc), the
blocked front, and the owning divergence (the untranslated VF
family). 1 new unit test (the over-budget front → the Err report).
The blob does NOT emit — the next round's ladder is the
VPU.VerticalFusion family (wrap_vpu_ops_in_vertical_fusion.cpp +
wrap_vf_rewriter.cpp + the sdpa_vf_pattern matcher +
vertical_fusion_tiling.cpp), a multi-round arc; the reference's FA
trace + BT-3 dumps are its oracles.

GATES: vpux_wave4_ie_check 5 passed (the IE pin unchanged);
vpux_wave4_ffn_gate 2 passed (the test's generate_schedule call site
follows the Result); vpux_wave6_backend_check 4 passed; vpux_gate_check
7 passed / 3 perf-ignored (corpus sha EXACT); the ds IE-exit census
wall exact (1 passed, 41.31 s); **the LFM decode-chain recompile
BYTE-IDENTICAL**, sha256 `1cc0c07ad824f40c65881718d944a76c
7e0a8554512f10c0ebd41019819d15fe` = the frozen decode oracle (the
full 102-member tail COMPLETE, the blob 1,060,055,904 B, 208.6 s /
4.10 GB RSS — run, not inferred); the qwen full-blob wall IDENTICAL
(1 passed, 932.79 s); the ds shave-exit wall (the FA-crossing DS
gate — 1 passed, 971.80 s); the lib suite 1386 passed / 0 failed; fmt
clean; clippy clean in the exact CI form (pinned 1.101.0, the full
ci.yml allow-list).

## 2027-01-01h — the LLM Compressor campaign rung 1.6, round 6 (#1):
## BOTH named tail boundaries LANDED — BT-3 WrapWithPermuteAsNNDMA's
## PermuteDMA rewrite + BT-23 OptimizeConvertDMAOp's back-inference —
## plus BT-19 FuseLastCopy's ConcatView arm between them; the walk
## advances BT-3 → BT-42 (39 members of never-reached tail) and the
## next boundary is the feasible-memory scheduler's LLM surface

The r21 round (the issue-#1 comment carries the record; the evidence
map `~/.cache/zeolite/refdump/lfm/r21-pf-evidence.md`). The r20 stop —
`[BT 3] STOP VPUIP.WrapWithPermuteAsNNDMA … FuseMemPermuteWithCopy:
the full Copy→MemPermute→Copy→Copy chain passed at
'GroupConvolution.reorder_in_0'` — resolved by transcribing the
rewrite body (:867-921) the LFM-campaign-era gate chains had left
loud. The reference's own BT-3 bracket (the r21-pf-bt3before/after
probes — NOTE the filter form: the reference's mlir Pass::getName() is
the BARE class name, `IR_FILTER=WrapWithPermuteAsNndma`; the
dialect-prefixed filter matches nothing and produces an empty dump)
pins the reference's products: **12 VPUIP.PermuteDMA**, all the SDPA
q/k head-transpose class (mem_perm [0,2,1,3] = NHCW, the q
[1,16,32,64]→[1,32,16,64] + k [1,16,8,64]→[1,8,16,64] pairs at
layers {2,5,8,10,12,14}.self_attn), ZERO conv-band chains — the
reference's concat band is already NHWC (the reorders folded
upstream; the weights reorders are `#const.Reorder` attrs). OUR
BT-3-entry carries 34 MemPermute chains — the reference's own 24 SDPA
roots (its 12-fire class) PLUS 10 ours-only conv-band
`GroupConvolution.reorder_in_0` chains ([1,2048,19,1] NCHW→NHWC), the
bufferize-exit marshalling divergence's own class. The rewrite is
1:1 (the PermuteDMA over the chain-head Copy's DDR source + the child
Copy's CMX buffer, the replaced op's loc, the port unset, the NWHC
decline, the three ops erased, the staging allocs at the driver's
runLocalDCE); the emitter arm (getDMATransactionFromPermutation,
ZDEC8) was already on the substrate. **The walk crosses BT-3**
(`[-7384 memref.alloc, -66 VPUIP.Copy, -22 VPUIP.SwKernelRun]`).

The next stop — BT-19 FuseLastCopy's ConcatView arm
(fuse_last_copy.cpp:240-292) — was not on the round's map; translated
on the existing cast-replay machinery (the ConcatView root continues
the fusion instead of declining, `concat_view_op` rides the type-cast
arm, the use-empty erase joins the tail). **The walk crosses BT-19**
(`[-13 memref.alloc, -13 VPUIP.Copy, -1 VPUIP.ConcatView]` — the
BT-15 concat bands' last copies).

**BT-23 — the round's boundary 2** (the r17..r20 recorded partial,
`ConvertDMAViewLikeCopy's non-empty view-chain arm fires at
'cache_params.past.conv.0.converted_to_f16'`): the 46 ConvertDMAs
split 36 empty-chain + 10 [GenericReshape] chains (the KV-cache conv
bands: `ConvertDMA(f32 [1,1,2048,3]) → GenericReshape([1,2048,3,1])
→ Copy(the concat window)`). `createNewViewLikeOps` (:116-151)
TRANSLATED — the two-phase back-inference (the output types down the
chain via BackInferUtils::inferOutputType → the per-class
BackInferViewTypeOpInterface, then the CLONES with the mapped operand
+ the overridden type, after the user Copy in chain order).
GenericReshape FULL (generic_reshape.cpp:75-105:
inferReshapeOutputType's element-type propagation over the
substrate's (elem_type, quant) pair + the per-axis-quant validity +
the compact-strides changeShapeElemType; isSupportedGenericReshape
Type's element-count + isInAndOutStridesCompatible gates — the
left-memory-products rule with getStridesMemDims; the
updateStridesForReshape repair arm reusing
move_pure_view_op_before_copy's reshaped_strides_type). The other
interface classes are loud (no chain carries them). The match
restructured 1:1 (the chain-end Copy check before the empty branch;
the non-empty gates: the user-Copy single-use + isCompactStride).
**The walk crosses BT-23** (`[-82 memref.alloc, -82 VPUIP.Copy]`) and
runs 19 MORE members — BT-24 ConvertToDMA (+12 PermuteDMA), BT-31
FuseConstants, BT-35 ConvertTransferOpsToDMAs (+9932 NNDMA), the
async family (BT-37..41) — all crossing.

**BT-42 FeasibleAllocation — the round's recorded partial.** The walk
first PANICKED in the alias construction: a consumer exec's
entry-successor arm names a producer exec placed LATER in the func
body (the wrap family's block order — '.expand_act_channels' [DPU]
reads 'aten::mul/Convert.converted_to_f16' [SHAVE_ACT]'s results from
behind; the token DAG, not the block order, carries the dep). FIXED
(landed): the deferred-edge fixpoint in AliasesInfo::with_mem_kind —
an edge whose source roots are not yet known is deferred and the
construction drains the list to a fixpoint; the resulting map is
IDENTICAL (only the construction order differs — the reference's
program-order walk assumes the SSA dominance its own graph has);
unresolved edges keep the reference's VPUX_THROW probe form. With the
model fixed, the walk enters the feasible-memory SCHEDULER and hits
the boundary: `Scheduler cannot schedule anything and there is no
buffer to spill (free CMX 1473536); ready compute ops: {200+}; ready
DMA ops: {}` — the LLM task mix's ready/spill deadlock. **The
scheduler's LLM surface (its ready/spill model over the prefill's
task mix) is the next round's owner**; behind it the whole BT-42+
cascade (StaticAllocationDDR, OptimizeAsyncDeps, PatchWeightsTable,
the HardwareAdaptation family, the blob emission) is never-reached
territory. The blob does NOT emit.

**THE GATES (the final tree):** vpux_wave4_ie_check 5 passed (the IE
pin unchanged — the round's members are VPUIP); the lib suite
**1385 passed / 0 failed** (3 new tests: the BT-3 firing + the
DDR-child decline, the BT-23 back-inference product);
vpux_wave6_backend_check 4 passed; vpux_gate_check **7 passed / 3
perf-ignored** (corpus sha EXACT — the arms fire only on the prefill
forms; the corpus graphs decline); the ds shave-exit gate (the full
wall, --ignored) **passed in 940.77 s** (the BT-3 `[-2280
memref.alloc]` orphan-sweep pin + the BT-15/BT-17 rows held — the
arms are DS-neutral); **the LFM decode-chain recompile
BYTE-IDENTICAL**, sha256 `1cc0c07ad824f40c65881718d944a76c7e0a855
4512f10c0ebd41019819d15fe` = the frozen decode oracle (4:19.15 wall /
4.12 GB RSS — the full 102-member tail COMPLETE, the blob 1,060,055,
904 bytes — run on the final tree, not inferred; every new arm is
decode-inert); the qwen full-blob wall **PASSED — 1 passed, 874.61 s**
(the byte gate: IDENTICAL); fmt clean; clippy clean in the CI form
(pinned 1.101.0, the full allow-list).

## The honest residue

The bufferize-exit census gate stays OPEN (12 type diffs, ours 75,981
vs ref 67,684) — the marshalling divergence; our BT-3's 10 conv-band
chains are its product (the reference's BT-3 fires only the 12 SDPA
pairs). The BT-42 scheduler boundary owns the next round (with the
BT-19/BT-23 reference-probe verification — the round's products are
source-derived 1:1; the probes are queued evidence).

## 2027-01-01g — the LLM Compressor campaign rung 1.6, round 5 (#1):
## the marshalling convergence LANDED — TWO roots (the convert-shape-to-4d
## extendOnH override + the lm_head [262]+ cascade), the r19 bufferize
## boundary CROSSED (BUFFERIZE CROSSED 37629 → 75981), VPU.NCE.Permute 11 =
## the reference's own count, and the walk's next stop is BT-3
## WrapWithPermuteAsNNDMA (the PermuteDMA transaction machinery)

The r20 round (the issue-#1 comment carries the record; the evidence
map `~/.cache/zeolite/refdump/lfm/r20-pf-evidence.md`). The r19
boundary — 11 ours-only VPU.PermuteQuantize where the reference's band
is PermuteCast chains + the 11th NCE.Permute over the [1,2048,1,16]
ShapeCast sandwich — resolved into TWO roots. **Root 1 (the 10
conv-band PQs, `b55c6c0`)**: our convert-shape-to-4d translation
carried a stray `MULTIPLY → extend_on_h=false` override the reference
does NOT have (convert_shape_to_4d.cpp:832-834 special-cases AddOp
only) — the wave-4 era's own comment contradicted its code. The
override fired exactly on the prefill's 2-non-trivial-dim rank<4
gating multiplies: [106] materialized the SW-only [1,1,2048,16] form
where the reference's `extendOnH` + `tryAndConvert2NCEShape` produce
the NCE-friendly [1,2048,1,16] — the SW multiply, the REAL-transpose
out_proj chain (the reorder → the [227] PQ), and the whole 10-PQ class
followed from that one inversion. Deleted; the 10 PQs VANISH (DHW-exit
37,693 → 37,629). **Root 2 (the lm_head 11th, `d9dbbad`)**: FOUR 1:1
gaps — the wave-1 `ConvertMemPermuteToPermuteQuantize`
(convert_mem_permute_to_op.cpp:433-540, the recorded scoped gap "PQ 0
enters member 292 on the corpus" — the prefill's ReduceSum MemPermute
sibling IS its form) translated with the array mem_perm spelling the
CSE keys on; the missing MemPermuteProcessing tail (:342 mlir.cse +
:343 uniquify-similar-ops — the duplicated-PQ merge) WIRED;
`AlignDimensionsForDPU` TRANSLATED (the isLegalPermuteQuantize
legality + the W-padding Expand+Slice — the [1,2048,4,4] PQ is illegal
and pads to [1,2048,4,16]; the LogSoftmax half the recorded gap); the
`ExpandPermuteQuantizeRewriter` (adjust_input_shape.cpp:1209-1330)
translated on the existing ExpandEltwisePattern machinery — the
[274] product moves to the width-aligned ShapeCast domain
[N,C,IH*IW/16,16] = [1,2048,1,16], and the wired 3rd
OptimizeSliceExpand site cancels the expand_out+Slice round-trip. The
DimensionAlignment sub-pipeline is wired (:36-41 — the second
adjust-input-shape site, the 3rd propagate-affine-reshape site). The
exit band matches the reference's IE-exit op-for-op; the DHW leg
converts the [1,2048,1,16] PQ over the r18 fourth-gate check and the
r19 isNCEPermute bufferize arm consumes it. **The walk (pf-r20f,
42.6 s)**: `BUFFERIZE CROSSED (37629 → 75981 ops)`, VPU.NCE.Permute
11 (the r18 "10 vs 11" residue CLOSED), VPU.PermuteQuantize 0 — ~20
members into the backend tail, stopping at **[BT 3]
VPUIP.WrapWithPermuteAsNNDMA** (the Copy→MemPermute→Copy→Copy chain
at the conv-band scaleshift reorder — wrap_with_permute_as_nndma.cpp:
867-921 + getDMATransactionFromPermutation, the NNDMA transaction
machinery: the next round's owner). **BT-23 OptimizeConvertDMAOp
stays behind it — unreachable; the r17/r18 partial recorded again
with the boundary renamed.** The blob does not emit. **The battery**:
vpux_wave4_ie_check 5 passed (the pin 164 → 172 updated + annotated
in the same commit — the wave4-pin lesson applied); vpux_gate_check
7/3 (corpus sha EXACT — the corpus multiplies carry ≤1 non-trivial
rank<4 dim and "PQ 0 enters member 292": both roots corpus-neutral);
the qwen full-blob wall IDENTICAL (1158 s); the ds IE-exit census
wall exact (40.21 s, re-run post-fmt 37.50 s); **the LFM decode-chain
recompile BYTE-IDENTICAL to `1cc0c07a…` (182.7 s, run on the final
tree — the new members are decode-no-ops)**; the lib suite 1382/0 (4
new tests); fmt + clippy clean in the CI form (pinned 1.101.0). The
honest residue: the DHW-exit census ours 37,629 vs ref 30,801 (the
AffineReshape +4388 / Concat +672 view-op divergence — the r17-era
class), the bufferize-exit gate OPEN (12 type diffs, ours 75,981 vs
ref 67,684) — the census-gate comparison is the next round's owner
alongside BT-3.

## 2027-01-01f — the LLM Compressor campaign rung 1.6, round 4 (#1):
## the bufferize leg's coupled pair — the isNCEPermute DPU-task mapping
## LANDED (the 198d97f guard replaced by the arm), the boundary CROSSED,
## and the walk's next stop is the marshalling residue's 11 ours-only
## VPU.PermuteQuantize

The r19 round (the issue-#1 comment carries the record; the evidence
map `~/.cache/zeolite/refdump/lfm/r19-pf-evidence.md`). The r18
judgment call named the coupled pair owning the bufferize stop; the
landing found **item 1 already converged by the r18 tree itself**: the
"un-expanded [1,16,1,2048]" premise described the pre-r18 state — with
the NCE.Permute carrier existing, DHW 6's `AdjustShapeForNCEPermute`
(adjust_for_optimized_layers.cpp:593-670, mile-23) fired (+20
VPU.ShapeCast at the DHW-6 census delta) and our conv-gate permutes
carry the reference's own expanded form op-for-op: [1,16,128,16]
NCHW→NHWC, expandedChannels 16, dstOrder NHWC, the halved-scale PPE
(NOOP, quant_scale [0.5]) — the walk STOP FORM and the reference's
r16-pf-dhwexit.ir:12934 agree field-for-field. The mandate's expansion
gate — AddExplicitPaddingBeforeNCEPermute's `isExplicitPadNeeded`
(:84) — declines on BOTH sides (every NCE.Permute carries
expandedChannels == inputChannels; the reference's own dumps carry no
Concat pads; our DHW 25 passes with zero census delta): the expansion
the pair needed is AdjustShapeForNCEPermute's W-split, not the C-pad.
**Item 2 — `addDPUTasks(..., isNCEPermute)` (bufferize_vpu_nce_ops_
interface.cpp:60-63, :65-76) — TRANSLATED**: `create_nce_cluster_task`
gains the `is_nce_permute` flag (NCEClusterTaskParams::isNCEPermute
:232; the seven bufferize callers pass it — the permute true, the
rest false), and the permuter's DPU-task words are the CHW→HCW re-map
over the substrate's stored {W,H,C} words — the left-rotation
[w,h,c]→[h,c,w]. The WtOffsetBuilder is the DisabledWtOffsetBuilder on
this form (one workload → one cluster id; no weight-table operands) —
a no-op. The 198d97f loud guard is REPLACED by the arm; the unit test
`nce_permute_workloads_stamp_the_hcw_dpu_task_words` pins the walk's
own stop-form attrs ([15,127,15] shared words) to the reference's
exact DPUTask words ([127,15,15], r16-pf-bufferize.ir:12986).
**Verified op-for-op in the stopped state**: `ZEOLITE_DSIE_BUFFERIZE_
DUMP` now also fires on the STOP (the in-order sweep's processed
prefix — `r19-pf-bufstop.ir`), and the layers.0 sandwich matches the
reference's SSA-6311..6320 chain op-for-op — ShapeCast → CMX alloc →
Copy → input ViewOp ([1,16,16,128] NHWC) → NWCH task alloc → the
NCEClusterTask (in/W/PI = the view, PO = the alloc; ELTWISE, PPE ADD;
DPUTask start [0,0,0] / end [127,15,15], mpe CUBOID_16x16) → output
ViewOp → DDR staging alloc+Copy → the ShapeCast restore. **The walk
(pf-r19a, 44.3 s, 3.69 GB RSS): the isNCEPermute boundary CROSSED** —
all 10 conv-band NCE.Permutes consumed — and the next stop, verbatim:
`[OneShotBufferizeVPU2VPUIP] VPU.PermuteQuantize at
'…layers.0.conv.out_proj/…reorder_in_0.PermuteQuantize' is bufferizable
in the reference … but its pattern is not translated` — ours-only
marshalling residue (our DHW-exit census: 11 VPU.PermuteQuantize vs
the reference's 0; its out_proj reorders are PermuteCast chains and
its lm_head reorder is the 11th NCE.Permute over the [1,2048,1,16]
sandwich). Recorded judgment call: translating the SW-layer PQ
bufferization (bufferize_sw_ops_interface.cpp:486) would codify a form
the reference's own graph never lowers — a wrong-form emission, worse
than the loud stop; the owning round is the marshalling convergence
(the 219..249 band), the r18 residue's named class. BT-23
OptimizeConvertDMAOp stays behind the new stop — the partial recorded
again. The blob does NOT emit. **The battery**: vpux_gate_check 7/3
(corpus sha EXACT); the lib suite 1378/0; fmt + clippy clean in the
CI form (pinned 1.101.0, the allow-list); the ds IE-exit census wall
exact (40.06 s); the qwen full-blob wall IDENTICAL (1 passed,
921.92 s); the LFM decode-chain recompile BYTE-IDENTICAL
(`1cc0c07a…`, 4:17.6 wall / 4.10 GB RSS, run — not inferred; the arm
is decode-inert, the decode graph carries no NCE.Permute). The honest residue: the DHW-exit census unchanged (ours
37,693 vs ref 30,801, 17 type diffs; PermuteQuantize +11 is the new
boundary's class), the bufferize-exit census gate unreachable until
the marshalling round, and the reference's
minimumHardwareExecutionCost stamp (2848, the VPUNN layer-split arm
our heuristic-form translation omits) recorded as a blob-neutral
IR-level divergence.

## 2027-01-01e — the LLM Compressor campaign rung 1.6, the third
## marshalling/tail round (#1): the lm_head band's TWO roots + the
## NCE.Permute class's two 1:1 gaps — the DHW walk runs COMPLETE (81
## members), the walk's boundary ladder mapped to the bufferize
## isNCEPermute DPU-task arm

The r18 round (the issue-#1 comment carries the full record; the probe
stems r18-pf-*: asymzp, adjlay, optreord). **Boundary 1 — the DHW-38
lm_head MemPermute [1,65536,4,4] — CROSSED, two roots** (`e12707c`):
(1) our ProcessAsymmetricZeroPoints translation forced the
subtract_reduction Add's result to the replaced conv's pre-band
[16,OC,1,1] type; the checkout's `AddOp::create` INFERS the NUMPY
broadcast [1,OC,H,W] (probe-pinned on the oracle's own post-pass dump)
— the forced type degenerated the rollback reshape's W/4 to a zero dim
and poisoned the band's whole downstream marshalling (the reorder chains
never converged). (2) Member 253's **AdjustForEltwise**
(adjust_mem_permute_around_op.cpp:281-403, the r17 round's scoped gap)
is the band's absorption owner: the least-nontrivial-permute search
(the cost model: the reduce's [1,1,4,4] and the const's [1,65536,1,1]
single-non-unit-dim inputs are trivial under any perm, so the
output-side candidate costs 0 against the current 1) retypes the
Multiply NHWC, folds the input permutes into the reduce chain and the
const (the reference's own #const.MemPermute form), and the output pair
composes to identity and folds away — the reference's own IE-exit band.
The pass's own registration of `MemPermuteOp::getCanonicalizationPatterns`
(:1680) is the fire's cleanup arm (the on-top permutes fuse inside the
pass's greedy driver). **The walk: `DHW walk COMPLETE (81 members, no
loud stop)`** — past member 38's tiling (the pinned multiply_scales
[1,5,1,1] + lm_head conv [1,32,1,1] classes fire), ApplyTiling, the
workload family — 43 members past the r17 boundary. **The NCE.Permute
class** (`c04b56c`): the r17-era census "ours 10 / ref 0" was measured
against the DECODE census file — the reference's own prefill TSA dump
carries the SAME 10 conv-band NCE.Permutes ([1,16,1,2048], the
scaleshift-reorder band) plus an 11th lm_head one operating on the
[1,2048,1,16] ShapeCast-sandwich form. Our walk now matches the 10
op-for-op: the missing isSupported fourth gate —
`checkNCEPermuteShapeCompatibility` (N==1 && W % alignment == 0 over
BOTH shapes) — declines our lm_head [1,2048,4,4] form exactly like the
reference (its SW builtin_MemPermute path), and the workload kernel
geometry gains the PermuteOpModel {1,1} arm (the NCE.Permute rides
NCEEltwiseOpModel, NPU37XX nce_op_interfaces.cpp:95,116) so member 73
crosses. **The boundary ladder's next owner (mapped, recorded)**: the
bufferize leg stops at the isNCEPermute DPU-task mapping
(bufferize_vpu_nce_ops_interface.cpp:60-63 — the {H,C,W} out-start/end
remap over the WCH-expanded [1,16,16,128] buffers; the reference's own
task form: DPUTask inStart [0,0,0] / inEnd [127,15,15], mpe
CUBOID_16x16, PPE ADD). Its emission coupling (the task_sections
tile-derivation reads the coordinate triples' [2] as the channel) needs
the expanded-channels band (the reference's NCE.Permute output
[1,16,128,16] + the ShapeCast restore) converged first — its own round.
Behind it: the BT-23 ConvertDMAViewLikeCopy non-empty view-chain arm
(the r17 record's boundary 2, createNewViewLikeOps' back-inference —
still untranslated, now unreachable until the bufferize crosses). **The
battery**: vpux_gate_check 7/3 (corpus sha EXACT); the LFM decode-chain
recompile BYTE-IDENTICAL (`1cc0c07a…`, run — not inferred); the ds
IE-exit census wall exact (37.5 s); the lib suite 1378/0 (3 new tests:
the Add-inference regression, the AdjustForEltwise fire + decline);
fmt + clippy clean in the CI form (pinned 1.101.0, the full allow-list);
the qwen full-blob wall in the round record. The honest residue: the
ShapeCast-sandwich formation (the lm_head band's [1,2048,1,16] PQ form
— a member in 219..249 whose products carry bare locs on the oracle
.so) and the IE-exit marshalling delta remain divergent; each is its
own bounded round, ranked behind the bufferize NCE.Permute arm.

## 2027-01-01d — the LLM Compressor campaign rung 1.6, the marshalling
## convergence (#1): the concat per_axis root + the SDPA band's member-240
## root — both landed, the DHW-38 boundary CROSSED

Two items (the round record: the issue-#1 comment; the probe bisect map:
`~/.cache/zeolite/refdump/lfm/r17-pf-evidence.md`). **Item 1** (`c21734a`):
`parse_concat` wrote the imported Concat's axis under a key nothing reads
("axis"); the substrate convention — the ConvertPerAxisToOffsets
canonicalizer arm, the bufferize dispatch, every concat pass — is
`per_axis` (the IE_ConcatAttr form the reference's own import builds,
concat.cpp:45-54). With the fix the arm fires 1:1 with the reference's
import path, the prefill walk's BUFFERIZE leg crosses the layers.2
KV-window concat stop (`BUFFERIZE CROSSED 18893 → 30433`; the tail stop is
now BT 23 `VPUIP.OptimizeConvertDMAOp`'s ConvertDMAViewLikeCopy view-chain
arm), and the LFM decode chain re-compiles BYTE-IDENTICAL to the frozen
`1cc0c07a…` (the divergence the reference's own decode walk absorbed,
verified). **Item 2** (`6ff56a0`): the DHW-38 mask_add boundary's root is
member **240 `IE.adjust-mem-permute-around-op`** — an untranslated
reference pass (a loud walk GAP). The probe bisect: [232]
move-permute-post-eltwise builds the same ShapeCast sandwich on both
sides; [233]'s canonicalizer collapses the tail identically; [237]
declines on both; **[240] converts the band** — its `AdjustForSoftmax`
pattern (cpp:639-735, the rewrite diagram is verbatim the band's
transformation) translated 1:1 with the exact gates (the trait table, the
memshape-consistency view check, the axis-optimality gate, the ShapeCast
relocation + NUMPY re-type, the remapped-axis SoftMax + the trailing
PermuteCast); the pass's other nine families stay the module doc's loud
scoped gaps. **The walk's DHW-38 stop moved past the mask_add** — the
pinned `lfm_pf_sdpa_eltwise`/`softmax` [1,1152,32,16] → [1,1,2,1]
strategies fire across all six attention layers, and the stop lands
~5,000 ops deeper at the NEXT uncovered form: the lm_head
`subtract_reduction.reorder_in_1` `VPU.MemPermute [1,65536,4,4]`
(ISOLATED, no pinned signature) — the next round's owner. **The battery
(both items)**: vpux_gate_check 7/3 (corpus sha EXACT); the qwen full-blob
wall IDENTICAL (868.5 s / 895.5 s); the ds IE-exit census wall exact
(35.7-37.2 s); the LFM decode-chain recompile byte-identical both times;
the lib suite 1375/0 (4 new tests); fmt + clippy (CI form) clean. The
IE-exit marshalling residue (PermuteCast ours 2,711 vs the r15-era
+2,140 class) remains — the other [240] families and the [261] executor's
scoped-gap rewriters own those bands, each its own bounded round.

## 2027-01-01c — the LLM Compressor campaign rung 1.5 item 1 (#1): the
## prefill-blob convention round — the const extraction landed, the +4-shift
## class refuted, the boundary redirected to the blob's conv-path defect

The rung-1.5 ranked item executed. **The extraction**
(`scripts/lfm-pf-const-extract.py` — the DMA-relocation const-pool reader,
the blob's own map): INTERNAL_CONSTANT_146 = `0xd5000`, 9,216 B,
**arange(0,1152) si64** (the Range op's i64 output; the dump's si32 view is
its low words) — the gather it feeds is a runtime **IDENTITY** (pad-after
`[mask | zeros(1136)]`, `gathered = mask`); INTERNAL_CONSTANT_141 =
`0x100fb3c0`, 18,432 B, **the exact IR LessEqual** (`le[r][j] = j ≤ 1136+r`,
zeros exactly `[1137+r, 1151]`); INTERNAL_CONSTANT_140 = the 1-B scalar-1
splat at `0x100fb380` whose 64-B pool alignment shifts any run-start read
of 141 by 64 columns — the "+4-slot shift" signature class, **refuted**.
**The convention pinned — negatively**: the right-anchored staging (the
probe's existing form) is the correct one (CPU 0.9998 vs the stateful
truth at both the 6-token and full-16 chunks) and the blob's mask response
matches the identity model exactly (band-sensitive, zero-past-insensitive,
popcount-equivalent outside the band: left-6 ≡ 1082-6 at 0.3576 both).
**The boundary redirected**: with the mask exonerated (the first attention
layer's K is BIT-IDENTICAL across mask forms), the blob's divergence
(same staging: CPU 0.9998 vs NPU 0.3604) is a **mask-independent,
compiler-build-independent conv-path left-edge defect** — the first ~2
rows after any zero-valued conv-input region (the cold state boundary or
the conv-gate 0→1 transition) corrupt with a kernel-3 decay (L0-K corr
0.20/0.60), compounding through the conv states (0.97 → 0.47 by conv6);
the logits ceiling across every protocol: 0.36 partial / 0.58 all-ones /
0.71 full-16 / 0.51 32-token-all-full / 0.55 145-token corpus. The
release-wheel recompile (lfm-pf.r2.blob, `203b8948…`, 20.7 s) is
bit-identical in behavior to the dev-build r1 oracle — the defect is the
export graph's NPU lowering, not a convention. **The smoke**: parity
BIT-IDENTICAL, interleave isolated, context-limit clean (3 mechanical
arms GREEN); the two greedy arms stay BLOCKED on the conv defect — fail
closed, the staging space exhausted (12 mask forms + full-chunk +
warm-tail + BOS-prefix protocols; the probe's `--pf-mask`/`--dump-state`
instruments landed). Gates: vpux_gate_check 7/3-ignored (corpus sha
EXACT), fmt/clippy clean (CI form), the qwen/ds walls re-run. **The
next-decision**: the zeolite-side prefill compile arc is now THE unlock
(the reference compiler's conv defect bypassed entirely); the conv-defect
hunt inside the reference blob is the bounded alternative. Full record:
zeolite#1 (this round's comment).

## 2027-01-01b — the LLM Compressor campaign rung 1.5 (#1): the prefill
## leg — MoveThroughSlice closed, the ladder mapped three arms deep with
## the reference oracle frozen, the two-blob probe runs end-to-end

Rung 1's named compiler blocker CLOSED and two more arms landed behind
it, each byte-gated on the corpus (sha 795525b2…c96 EXACT, every
landing): **MoveThroughSlice** (propagate_transpose.cpp:114-213 — the
PatternApplicator insertion-point semantics reproduced exactly: the
pairs land before the positionally-first slice in descending user
order) — the walk crosses the whole 273-member IE pipeline (IE-exit
16,462 ops, 39 s, 3.7 GB RSS);
**retrievePermuteQuantizePPEAttribute** (ppe_factory.cpp:292-333, the
halved-scale case-1 arm: quantScale = fpPReluAlpha = 0.5) — the NCE +
SHAVE stages crossed; **VPU.AddExplicitPaddingBeforeNCEPermute** (the
gate translated; the rewrite loud, no carrier — every NCE.Permute
declines at expandedChannels == inputChannels) — DHW 25 crossed. The
remaining prefill-compile ladder mapped loud: the tiling-strategy
pinning (the prefill's [1,16,16,6144] AveragePool, no pinned
signature) + the NCE.Permute bufferize pattern
(bufferize_vpu_nce_ops_interface.cpp:976-1160). **The oracle frozen**:
the reference compiler compiled the org's prefill export —
lfm-pf.r1.blob 1,059,902,184 B sha256 711d117f… + the 593-MB IE-exit
dump; the honest IE-exit delta decomposed (conv/slice/avgpool exact;
the AR/PC marshalling band +4,381/+2,140 — the decode campaign's
rounds-14-28 class at the prefill's scale). **The two-blob serving
probe** (examples/lfmr15_two_blob.rs): the plugin's chunked-prefill
architecture through the translated exec stack (slide-16 chunk rolls +
the slide-1 decode handoff, the plugin's own staging) — the decode
blob validated through the same path (top-2 EXACT, corr 0.88 vs the
stateful truth), the prefill blob cold-starts a TRUE-STATE-CLASS state
(layer-0 K corr 0.91 — boundary 1's fix form confirmed at the state
level, NOT the decode blob's corr-0.20 class), and the mechanical
smoke arms green (parity BIT-IDENTICAL, two-session interleave
isolated, context-limit clean). **The next boundary, precisely
named**: the reference-compiled prefill blob's SDPA mask is a
const-folded Gather (INTERNAL_CONSTANT_146; the xml's dynamic index
chain folded away) — no natural mask form reproduces the IR (best
0.74, the +4-slot shift class; the IR-side staging itself validated at
0.9997) — the folded index const's extraction is the convention round's
bounded work. Full record: zeolite#1 comment 8269050634.

## 2027-01-01 — the LLM Compressor campaign rung 1 (#1): the corpus
## artifact reproduced BYTE-IDENTICALLY, compiled to the golden blob
## BYTE-IDENTICALLY — the org is a PRODUCER of NPU-servable checkpoints

The owner's GO (2026-12-29) opened the campaign; rung 1 executed the
designed first slice. **The reproduction**: `LiquidAI/LFM2.5-1.2B-
Instruct` (the HF source) through the published recipe's own toolchain
class, version-aligned to the artifact's recorded floor (optimum-intel
2.3.0 + transformers 5.2.0 + openvino 2026.5.1), `--weight-format int4
--sym --group-size 128 --ratio 1.0` → the OpenVINO IR. **The byte-gate**
(`scripts/lfmr1-bytegate.py`): the weight stream `openvino_model.bin`
(668,995,080 B, sha `b9ebede6…910e`) **BYTE-IDENTICAL to the published
`OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov` oracle**; the graph identical
(2,838 layers, 39 op types, 1,120 const offsets, 92 i4 + 103 f16-scale
tensors bit-identical); the xml's 48-byte residue = five `rt_info`
version strings, field-mapped (Intel-internal OV build 23904 vs PyPI
23908 — not published, so full xml byte-identity is environment-bound
by construction; nncf/optimum-intel dev-snapshots; torch vintage) —
proven inert by the next gate. **The compile gate**: the reproduced IR
through `scripts/lfm-export.py` (genai bin `63f14cda…3fe3` byte-identical)
through `zeolite vpux-dsie` → **the blob sha `1cc0c07a…15fe` BYTE-IDENTICAL
to the frozen golden `lfm-genai.blob`** (1,060,055,904 B; 3:51 wall,
4,218 MB RSS). Artifact quality proven on the stateful form through
OpenVINO CPU: `generate("The capital of France is")` → `'…is **Paris**.'`.
**Arm A (llm-compressor)**: two findings — (1) the version lattice is
DISJOINT (llm-compressor's transformers floor ≥5.9 has never overlapped
optimum-intel's LFM2 ceiling ≤5.4 — the llm-compressor→OV-IR export is
lattice-blocked today; the quantization itself ran: 93 modules,
W4A16-sym-g128 + int8-asym embed, data-free); (2) the values are NOT
NNCF's: 96.6% of 1.04 B int4 codes differ, root-caused at the scale
level (llm-compressor UNSIGNED bf16 scales vs the artifact's SIGNED f16
scales, 49.7% negative; the oracle's convention validated against the
source bf16 at RTN-class error) — same nominal recipe, incompatible
implementations; llm-compressor artifacts are their own quantization
class, to be graded by ppl-gate (rung 2), not bytes. **The serve probe
(#52's model-source boundary)**: the GGUF built (llama.cpp `lfm2`);
tempura's npu path binds the reproduced blob (branch `lfm-npu-serve`:
the LFM KV-present name class `aten::to/Convert_{1,3}` — arg-order
K-first, the suffix inverts at layer 14, xml-pinned; the
attention-ordinal↔model-layer remap; the 10 conv-cache states with the
plugin's verbatim lincache semantics); the runtime convention SOLVED
(right-anchored mask + `present[1:]` roll + verbatim conv — reproduces
the stateful ground truth top-5 EXACTLY on the IR); the compiled blob
FAITHFUL given a true state (logit corr 0.9992, top-5 identical) — and
two named boundaries: the compiled blob's EMPTY-CACHE step is
mask-invariant wrong (corr 0.20; the plugin avoids it via chunked
prefill), and the prefill-shaped blob (`--input-size 16`) stops at the
untranslated `MoveThroughSlice` arm of `IE.propagate-transpose`
(propagate_transpose.cpp:114-213) — the rung-1.5 compiler round's
bounded work item. Next: rung 1.5 (the prefill leg + the two-blob
serve), rung 2 (the DeepSeek-class corpus expansion through
GPTQ/SmoothQuant, ppl-gated). Full record: zeolite#1 (comment
`8267811133` + the three milestone comments).

## 2026-12-30b — the org #9 toolchain-alignment round: the 1.101.0
## floor, the clippy census pin retired

The owner's org-wide ruling (2026-12-30, org #9): align on the most
recent stable — the floor is rustc 1.101.0 (4fe83d837, 2026-12-22).
This round IS the "toolchain-refresh round" the 1.100.0 clippy pin's
own record ([#10](https://github.com/smgglrs-ai/org/issues/10),
`475f405`) named as its lifting condition.

- **The pin set** (`e7ce0b6`): `rust-toolchain.toml` (channel 1.101.0,
  clippy + rustfmt — the repo had none; CONTRIBUTING.md's "no pin,
  deliberately" paragraph retired with it: the Kani-pairing worry it
  cited is superseded by the evidenced-green pairing). Every ci.yml
  job pins `toolchain: 1.101.0` — build-test/fmt/kani were unpinned
  `dtolnay/rust-toolchain@stable` (re-resolving on each release);
  clippy lifted 1.100.0 → 1.101.0, the frozen-baseline justification
  rewritten (the pin lifted, the baseline means what the floor
  compiler says). `rust-toolchain.toml` joined the changes/paths-filter
  code set — a toolchain flip MUST trigger the gates (an untriggered
  flip is a vacuous pass). KANI_VERSION stays 0.67.0 (the green-evidenced
  pairing with 1.101.0: first CI run 52541065167, 28 harnesses in
  12m34s); org-wide Kani realignment stays its own probe-gated round.
- **The baselined class BURNED** (`cda73ae`): the 1.101-only escape
  that forced the census pin (needless_borrows_for_generic_args, run
  52588147828) surveyed under 1.101.0 to exactly ONE site —
  convert_ie_to_vpu_nce.rs:1129, `.map_err(&fail)` → `.map_err(fail)`
  (clippy's own suggestion; the closure is non-capturing hence Copy —
  the & was truly needless; Rust-side error plumbing, no
  translation-fidelity risk). The `-A` entry left the baseline (now
  105 classes); the three deny-by-default translation findings
  (eq_op, ifs_same_cond, modulo_one) stay untouched pending the C++
  checks.
- **Batteries under 1.101.0** (rustup shim — the distro cargo ignores
  the pin): the yml-parsed clippy gate GREEN root + tools (PyYAML
  parse-then-execute, never grep); fmt GREEN root + tools; debug
  builds GREEN both crates; `cargo test --release --no-fail-fast`
  **1577 passed / 0 failed / 17 ignored** across 77 binaries — the
  byte-identity gates green on every landing, the census identical
  across both commits. The 1.100-vs-1.101 cargo-check warning diff:
  IDENTICAL classes and sites (zero new plain-build warnings; the only
  1.101 lint delta on this tree was the one burned clippy site).
- **CI**: run 52705979558 (the pin set) and run 52708920147 (the
  burn) both fully green — changes, build-test, fmt, clippy, kani;
  the cargo-deny gate green on both pushes (52705980746,
  52708921393). tempura's rev pin (`2f9729e`) unaffected: the round's
  single src change is blob-neutral by the gates.

## 2026-12-30 — zes-mem (zeolite #2 goals 1-2): the sysman memory tables,
## gated by the census replay

The recorded next-decision executed ([#2](https://github.com/smgglrs-ai/zeolite/issues/2)'s
GOALS 1–2, `347bdc0`): the zes memory surface the C++ reference nulls in
full is implemented over the counters the census proved live —
`zesDeviceEnumMemoryModules` (one module = the UMA host pool),
`zesMemoryGetProperties` (location **SYSTEM** — the spec's actual
"shares pool with host" flag class; the census's `physicallyDiscrete`
field name does not exist in any L0 header version, 1.18 or the current
spec — delivered via location + the non-zero shared-pool totals),
`zesMemoryGetState` (size = MemTotal, free = size − used so
`used = size − free` is the sysfs `npu_memory_utilization`),
`zesDeviceProcessesGetState` (per-process declared GEM size + dma-buf
share off the DRM fdinfo, summed over the process's accel fds), and
`zeDeviceGetMemoryProperties` now reports the host pool (totalSize =
MemTotal, was 0) and fills the `ze_device_memory_ext_properties_t`
pNext chain (LPDDR5X, physicalSize). `pfnGetBandwidth` stays null — no
counter exists; `zesDeviceGetState` (slot 1) stays null by scope.
Deliberate 1:1 divergence, marked at each entry point; reporting
surfaces only — the compile/exec path untouched.

**The census-replay gate** (the recorded numbers as oracle, never the
driver grading itself): `scripts/mem-census/replay_zes_mem.sh` runs the
recorded Qwen2.5-1.5B f16-ov exec-graph workload under the census
sampler AND `zes_mem_probe.py`, which cross-checks every zes number
against the kernel sources read independently (sysfs, fdinfo, meminfo;
moving counters bracketed before/after each call). Records:
`scripts/mem-census/records/replay-*`. The replay reproduced the
recorded census **byte-identically** where the counter was stable —
peak 3,837,796,352 B, staging 3,802,198,016 B, teardown 137,371,648 B,
idle baseline 68,714,496 B, per-process 3,733,483,520 B (= the census's
3,645,980 KiB) — and the staging-tick bracketed reads show the
census's headline mechanic live at the API: per-process already at
3.73 GB while device-wide still ~180 MB (the declared fdinfo-leads-
sysfs ~1.5 s lifetime delta, now visible through zes). All probe ticks
green (0 failures across 6-tick runs ×2); exec-graph PASS on hardware
twice. One census-record correction: `zes_memory_dditable_t` is 3
entries (GetProperties/GetState/GetBandwidth), not 32 — the census
probe's 256-byte read covered the 24-byte table plus zeroed buffer;
the finding (all-null) stood.

Batteries: `cargo test --release` 1350 green (byte-identity gates
included; new layout pins for the five zes structs + the DDI fill test
extended to the zes tables + fdinfo-parser fixtures taken verbatim
from the recorded census lines), fmt clean, pinned-toolchain clippy
(1.100.0, the CI gate) clean. Goal 3 (upstream ivpu `PURGEABLE` /
non-root `bo_list`) stays the upstream-kernel follow-on, recorded on
the issue. Next-decision: consumer-side adoption — the surface exists;
wiring a consumer (tempura's NPU reporting) through zes instead of
raw /proc scraping is the tempura-side round.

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
