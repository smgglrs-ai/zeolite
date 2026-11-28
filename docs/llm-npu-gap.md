# LLMs on the NPU — the gap from MNIST-class compilation to transformers

Stage LLM-gap analysis (2026-11-28). Mission: measure the distance between
zeolite's current envelope (linear f16 conv chains, fused Relu/MaxPool,
H-slab tiling, matmul-as-1x1-conv NPU head — MNIST end-to-end bit-exact at
~1 ms) and the OpenVINO "LLMs optimized for NPU" model family, then rank the
compiler increments that would put ONE transformer decoder layer on the NPU.

Evidence base: the smallest model of the family was downloaded and its IR
parsed (§1); the OpenVINO/NPU-compiler runtime mechanics were read from the
local checkouts (§2); zeolite's status is cited to its own docs and sources
(§3); the throughput projection extends `docs/benchmarks.md` §7 (§4). No new
code was written — analysis only.

---

## 1. What the model actually contains — op census of DeepSeek-R1-Distill-Qwen-1.5B-int4-gq-ov

Downloaded to `/tmp/opencode/llm-gap/` (HF API file list:
`https://huggingface.co/api/models/OpenVINO/DeepSeek-R1-Distill-Qwen-1.5B-int4-gq-ov`;
repo sha `48299f6a`, storage 1,162,895,194 B). The package is: `openvino_model.{xml,bin}`
(the graph), `openvino_tokenizer.{xml,bin}` + `openvino_detokenizer.{xml,bin}`
(tokenization is part of the OpenVINO pipeline, not the host app),
`openvino_config.json` (NNCF export metadata), `config.json` (Qwen2:
hidden 1536, 28 layers, 12 heads / **2 KV heads (GQA)**, head_dim 128,
intermediate 8960, vocab 151936, rope_theta 10000).

### 1.1 Op census (grep of `openvino_model.xml`, 2.4 MB, 5,735 edges)

| op (opset) | count | per-layer (28 layers) | role |
|---|---|---|---|
| Const | 2069 | ~66 | weights, scales, shape tensors |
| Convert | 543 | ~19 | i4→f16 weight unpack, bf16→f32, dtype plumbing |
| Multiply | 509 | ~18 | per-group dequant scale, RoPE cos/sin |
| Reshape | 369 | ~13 | GQ weight [N,G,128]→[N,K], head splits |
| Add | 257 | ~9 | biases, residual, RMSNorm ε |
| **MatMul** | **198** | **7** (q/k/v/o/gate/up/down) + lm_head ×2 | all linear layers |
| Concat | 173 | ~6 | KV append (56), rotate-half, head merge |
| Broadcast | 114 | 4 | mask/scale broadcasting |
| Transpose | 113 | 4 | BHSD ↔ BSHD |
| Slice | 113 | 4 | rotate-half halves, KV crops |
| Unsqueeze | 69 | — | rank plumbing |
| Gather | 63 | 2 | embedding lookup + beam-index re-gather of the 56 KV states |
| ReduceMean/Sqrt/Power/Divide | 57 each | 2 RMSNorm/layer + final | RMSNorm via primitives (no fused op) |
| **ReadValue / Assign** | **56 each** | **2/layer** | the KV cache (see §1.3) |
| Swish | 28 | 1 | SiLU gate activation |
| **ScaledDotProductAttention** | **28** | 1 | fused attention (opset13, `causal=false` — mask is an explicit input) |
| ShapeOf/Range/Sin/Cos/Select/LessEqual/BitwiseAnd/Subtract/Squeeze/Split/ReduceProd | ≤6 each | global (once) | dynamic causal-mask construction + RoPE tables |

Structural notes, each verified in the XML:

- **A single graph, fully dynamic sequence dims.** All four `Parameter`s
  (`input_ids`, `attention_mask`, `position_ids`, `beam_idx`) have symbolic
  dims; every MatMul input port is `[-1,-1,1536]`-class. There is NO
  prefill/decode split in the IR — one graph serves both
  (`openvino_model.xml`, Parameter/MatMul port declarations).
- **The causal mask is computed in-graph per step**: `Range` over positions,
  `LessEqual`, `BitwiseAnd` with the padded `attention_mask`, `Select` —
  6 ShapeOf + 3 Range + 1 each LessEqual/BitwiseAnd/Select (XML layer list).
  This is what lets a STATIC-shape NPU blob implement growing sequences: the
  window is fixed, the mask zeroes the padding (§2.2).
- **RoPE is explicit and computed once**: 2 MatMuls (cos/sin × hidden
  halves), 1 Sin, 1 Cos, Slice/Concat rotate-half — 28 layers reuse the
  tables via Multiply/Concat (XML: `__module.model.rotary_emb/aten::matmul/MatMul`).
- **SDPA carries an explicit attn_mask input** (port 3,
  `[-1,1,-1,-1]` f32) — the model relies on the runtime to build it; the
  op is `causal=false` (XML layer id 247 for layer 0).

### 1.2 The int4-gq weight encoding

Per linear weight, the IR carries a 4-stage dequant pattern (XML layers
41–48, layer 0 q_proj, cited verbatim):

```
Const i4  shape [N, G, 128]           (q_proj: [1536, 12, 128], offset 233841840, size 1179648 B)
  → Convert f16
  → Multiply by Const f16 [N, G, 1]   (per-group scale, group_size = 128; G = K/128)
  → Reshape [N, G·128] = [N, K]
  → Convert f32  (rt_info attribute "decompression" — the OV runtime's
                  mark that this chain is a folded weight dequant)
  → MatMul(transpose_b=true) f32
```

So "int4-gq" = **asymmetric int4, group size 128, f16 per-group scales,
expressed as ops in the graph** — there is no compressed-weight container
format in the IR. The compiler-side counterparts exist as passes:
`convert_weights_to_i4.cpp`, `weights_dequantize_to_dynamic_dequantize.cpp`,
`unroll_group_quantize.cpp`, `use_group_quant_correction.cpp`
(`npu_compiler/src/vpux_compiler/src/dialect/IE/transforms/passes/`). The
lm_head and embed_tokens are the exceptions: **u8 per-channel** with f16
scale + u8 zero-point ([151936,1536] = 233 MB each — two copies in the .bin
account for ~45% of the 1.16 GB).

Weight bytes per layer (from XML offsets/sizes): q 1.18 + k/v 0.20×2 +
o 1.18 + gate/up 6.88×2 + down 6.88 MB ≈ **23.4 MB/layer int4**; ×28
≈ 656 MB + 2×233 MB u8 heads ≈ 1.13 GB — matches the bin.

### 1.3 The KV representation — ReadValue/Assign state

- 56 `ReadValue`/`Assign` pairs (28 layers × {K,V}), opset6, each with
  `variable_id="past_key_values.<i>.{key,value}present..."`,
  `variable_type="f32"`, **`variable_shape="?,2,?,128"`**
  (batch, 2 KV heads, seq, head_dim) — GQA's 2 heads at fp32 (XML, e.g.
  layer id 14/4955).
- The initial-value input port is a zero tensor of shape `[?,2,0,128]`
  (seq len 0) — the state starts empty.
- Each step: `Gather(state, beam_idx)` → `Concat(state, new_k/v)` → the SDPA
  → `Assign(concat)` — the KV cache is an **explicitly re-materialized
  tensor** in the dataflow, not a side-effectful memory. 173 Concat /
  63 Gather / 369 Reshape are largely this plumbing.

### 1.4 NPU-specific compilation options

`openvino_config.json` carries only NNCF export metadata (default quant,
dataset null — the -gq packing is NNCF's weight-compression default for NPU
exports). The LLM-specific knobs live in the OpenVINO GenAI NPU pipeline
(fetched docs, §2.3): `MAX_PROMPT_LEN` (default 1024), `MIN_RESPONSE_LEN`
(128), `PREFILL_HINT` DYNAMIC/STATIC, `GENERATE_HINT` FAST_COMPILE/BEST_PERF,
`NPUW_LLM_PREFILL_CHUNK_SIZE` (1024), `CACHE_DIR`/`EXPORT_BLOB`/`BLOB_PATH`
blob caching. None are recorded in the model files.

---

## 2. How OpenVINO's NPU LLM runtime actually works

### 2.1 (a) KV cache in the blob — there is no state in the blob

The NPU compiler **erases the stateful ops before codegen**.
`IE::createConvertAssignReadValueToReturnsAndInputs` rewrites every
`ReadValue` into an extra network **input** named
`vpux_ie_read_value_<name>` and every `Assign` into an extra network
**output** named `vpux_ie_assign_<name>`
(`npu_compiler/src/vpux_compiler/src/dialect/IE/transforms/passes/convert_assign_and_read_value.cpp`,
AssignRewriter/ReadValueRewriter; prefixes at
`npu_compiler/src/vpux_driver_compiler/include/compatibility/prefix.hpp:22-23`).
The pass runs in the NPU40XX HW pipelines at
`NPU40XX/dialect/IE/transforms/pipelines.cpp:231` and `:312`. Downstream of
that pass the graph is stateless; the KV tensors are ordinary DDR IO
buffers, sized at compile time.

Consistently, the driver UMD has **no state handling at all**: greps for
`ReadValue|Assign|state` over
`linux-npu-driver/umd/level_zero_driver/source/ext/{graph,graph_api,elf_parser}.cpp`
return nothing state-specific — the extra KV inputs/outputs are just
argument descriptors in the parsed ELF (`graph.cpp` argument lists). There is
no HPI state mechanism, no JIT-advanced pointer, no device-resident state
patching. The "stateful inference API" is OpenVINO-runtime sugar: the OV
plugin owns host-side KV buffers, feeds them as inputs each step, and copies
the grown outputs back (or ping-pongs two buffers).

### 2.2 (b) Growing sequence length — static shapes + masks, no re-compile per step

The NPU plugin compiles the LLM with **static shapes**: the decode graph is
compiled once for a fixed context window of `MAX_PROMPT_LEN +
MIN_RESPONSE_LEN` tokens (defaults 1024+128; docs:
https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html).
Every decode step runs the SAME blob: the new token is written at the
current KV position, and the in-graph causal mask (§1.1: Range/LessEqual/
BitwiseAnd/Select over `position_ids` + `attention_mask`) zeroes the
not-yet-written window. This is why the mask subgraph exists in the IR at
all — it is the NPU's growing-sequence mechanism, and why prompts are
padded to `MAX_PROMPT_LEN` by default ("if the input prompt is shorter than
MAX_PROMPT_LEN, TTFT remains the same as if a full-length prompt was
passed" — same docs page). Prompt-length dynamism (2025.3+) re-enters via
`NPUW_LLM_PREFILL_CHUNK_SIZE` chunked re-shapes, and `GENERATE_HINT` trades
compile time for decode perf — i.e. additional compilations happen at
pipeline setup and chunk boundaries, never per token.

### 2.3 (c) Prefill vs decode split — different compilations of the same IR

One IR, two compiled artifacts: the pipeline compiles a prefill
configuration (chunked at `NPUW_LLM_PREFILL_CHUNK_SIZE`, `PREFILL_HINT`)
and a decode configuration (`GENERATE_HINT`; 1-token static shape over the
full window). Shape buckets = the chunk size and the window; both are
compile-time constants. AoT blob export (`EXPORT_BLOB`/`BLOB_PATH`,
weightless with `WEIGHTS_PATH` or full-weight with
`CACHE_MODE=OPTIMIZE_SPEED`) exists precisely because these compilations
"may take substantial time" (same docs page).

### 2.4 (d) What runs on SHAVE vs DPU vs host in an LLM layer

- **Attention: decomposed, no native SDPA on NPU40XX.**
  `NPU40XX/dialect_pipeline_strategy.cpp:46-47,68-69`: "NPU40XX has no
  native SDPA execution, so every Attention op is decomposed"
  (`forceAttentionDecomposition = true`). The attention pipeline
  (`NPU40XX/dialect/IE/transforms/pipelines.cpp:146-165`) runs
  `ConvertGQAToAttentionDMA`, `ConvertSDPAToFlashSDPA`, `FuseSDPAPass`,
  `DecomposeAttentionPass` — SDPA becomes QK^T / softmax / PV MatMuls.
- **Softmax and the activations: SHAVE act kernels.** The prebuilt kernel
  ELFs in `npu_compiler/sw_runtime_kernels/kernels/prebuild/act_shave_bin/`
  include, verbatim: `softmax.4000xx.elf`,
  `softmax_inner_mask_aware.4000xx.elf` (the decode-attention masked
  softmax), `rms_norm.4000xx.elf` (+`rms_norm_p00`),
  `rope{,_ilv,_pairwise,_pairwise_ilv}.4000xx.elf`, `swish.4000xx.elf`
  (SiLU), `gelu`, `matmul.4000xx.elf`, `gather.4000xx.elf`,
  `dynamic_reshape.4000xx.elf`, `group_normalization.4000xx.elf` — 1041
  prebuilt ELFs covering the whole LLM activation vocabulary. RoPE and
  RMSNorm are available as SINGLE prebuilt kernels even though this model's
  IR expresses them as primitives (§1.1) — the OV SDPA/decomposition passes
  re-synthesize fused forms before codegen.
- **The GEMMs: NCE/DPU.** `MatMul → NCE 1x1-conv-class task` is exactly the
  lowering zeolite's stage12 oracle demonstrated
  (`docs/dpu-field-derivation.md` "The NCE MatMul";
  `convert_IE_to_VPU_NCE.cpp` "trivial 1x1 convolution" — cited there).
  The group-quant dequant is either folded into the weight pipeline
  (`unroll_group_quantize`/`use_group_quant_correction`,
  `IE/transforms/passes/`) or lowered to a dynamic dequantize op.
- **Host: sampling, tokenization (via the separate tokenizer IRs), KV
  buffer ownership, mask/padding bookkeeping** (the OV GenAI
  LLMPipeline — no NPU counterpart; the NPU sees only tensors).

### 2.5 The honest summary of the OpenVINO answer

The OpenVINO NPU LLM runtime is: **a stateless static-shape DPU GEMM chain
+ prebuilt SHAVE activation ELFs + host-owned KV buffers round-tripped as
graph IO every step + in-graph masking to fake sequence growth**. There is
no magic state mechanism to translate — the ReadValue/Assign sugar is
deleted by the compiler before the blob exists. Everything the NPU does for
an LLM layer is expressible in the section vocabulary zeolite already
emits (`task.dpu.*`, `task.shave.*`, `task.dma.*` — the SHAVE task
structure is fully decoded in `docs/shave-golden-decode.md`).

---

## 3. The zeolite gap map

Status legend: **DONE** = hardware-proven in zeolite; **PARTIAL** = some
mechanism exists, named gap; **ABSENT** = not started. "Increment" = the
smallest unit of work to close it, sized against our existing machinery.

| LLM mechanism (from §1/§2) | zeolite status | evidence | increment |
|---|---|---|---|
| **MatMul at LLM scale** — [1,1536]×[1536,1536]…[8960] GEMVs, 198/layer-pair | **PARTIAL** — proven at [256]×[256,10] head scale only, via the KY×KX-conv framing (C_in = K as z-lines, H·W ≤ 15!) | `docs/dpu-field-derivation.md` "The NCE MatMul": our framing needs C_in multiple of 16 **and H,W ≤ 15** (4-bit kernel extents) — K=1536 as C_in works (96 z-lines), but the KY×KX framing caps K at 225 per conv | **the big one** (§3.1) |
| int4 GQ weights + dequant | **ABSENT** (MNIST-int8 recorded as out-of-envelope, `docs/real-models.md` §2) | XML §1.2; NCE has no i4-GQ container — OV decompresses in-graph | small, see §3.4 |
| KV state (ReadValue/Assign) | **DONE (mechanically)** — state is just graph IO after the compiler pass; our HPI/argument plumbing already passes arbitrary input/output buffers per exec | §2.1; zeolite `src/vpux_hpi.rs`, `src/vpu/command/job.rs` (relocated user IO every exec) | ~zero — needs only an upper bound of IO descriptors (56 extra pairs) and buffer reuse policy; check any argument-count limits in the loader |
| Concat (KV append) | **ABSENT** as an op; but the runtime pattern (§2.1) avoids needing it: host writes new K/V into the KV buffer slot, graph only reads | §1.3 | none if the mask-window design is adopted (write-in-place + mask), else a DMA-copy task |
| Causal mask (Range/LessEqual/Select) | **ABSENT** — but it can stay on HOST: the mask is [1,1,1,window] f32, KB-sized, recomputed per step | §1.1 | none on NPU — host fills a small input buffer per step (the OV plugin does exactly this) |
| Softmax (decode, masked) | **PARTIAL** — SHAVE task emission machinery DONE (invocation/range/params sections, DMA-to-CMX, barriers); no LLM kernel parameterized | `docs/shave-golden-decode.md`; `src/workload_shave.rs` | invoke the prebuilt `softmax_inner_mask_aware.4000xx.elf` — §3.2 |
| RMSNorm (ReduceMean/Sqrt/Power/Divide ×57) | same as above — prebuilt `rms_norm.4000xx.elf` exists | act_shave_bin listing | §3.2 |
| RoPE (2 MatMuls + Sin/Cos + rotate-half) | same — prebuilt `rope_pairwise_ilv.4000xx.elf` exists | act_shave_bin listing | §3.2 |
| SiLU/Swish ×28 | prebuilt `swish.4000xx.elf`; also expressible as PPE? (no — PPE set is LRELU/GELU-class, `docs/real-models.md` §5) | act_shave_bin; `ppe_factory.cpp` via real-models.md | §3.2 |
| SDPA (QK^T, PV) | **ABSENT as a fused op; decomposes to 2 more GEMVs + softmax** — NPU40XX itself decomposes it (§2.4) | `dialect_pipeline_strategy.cpp:46` | covered by the MatMul increment + softmax SHAVE |
| Embedding gather, lm_head GEMV | embedding: host (trivial lookup); lm_head: same MatMul increment at [1,1536]×[1536,151936] | XML §1.2 | §3.1 at N=151936 (weight streaming dominates) |
| bf16→f32 converts, bias adds | bias: DONE (KG weight-table word 3, stage10-integrate); converts: PPE fp_convert exists | `docs/dpu-field-derivation.md` | ~zero |
| Tokenizer / detokenizer | **ABSENT** — but out of scope (OV ships them as separate IRs; zeolite's consumer tempura has its own) | §1 file list | none |
| Static-window decode driver | **ABSENT** — no LLM runtime; but the pieces (per-exec IO re-binding, job reuse, 5k execs/s) are DONE | `docs/benchmarks.md` §3, §6 | a ~100-line step loop: bind 56 KV in/out pairs + mask + token, submit, advance position |

### 3.1 (a) MatMul at LLM scale — the multi-line z form

This is the load-bearing increment. The oracle proved the real compiler's
own framing: **a 1x1-conv task with `tensor_size1.z = K`** — K "channels"
of dense z-lines per spatial position, `weight_size = K`,
`weight_num = align16(N)` (`docs/dpu-field-derivation.md` §"The NCE
MatMul", oracle table). Our framing sidestepped it by reading K as
C_in×H×W of a KY×KX conv — valid only for K ≤ 225 (4-bit KY/KX extents).
At K = 1536/8960 the **multi-line-per-position z-line form** (16
consecutive 32-byte z-lines per position, `z_config` dense) is mandatory —
the exact layout "this emitter has not validated" (same doc, our-framing
paragraph). Increment: extend `workload_dpu.rs`/`workload_dpu_gen.rs` with
the oracle's z=K descriptor form (the fixture
`dpu_matmul_oracle_{invariant,variant}.bin` already pins the reference
bytes for [256]×[256,10] — the z=256 case IS the multi-line form), then
sweep K ∈ {1536, 8960} × N ∈ {1536, 8960} against the vcl oracle for
byte-level descriptor diffs, then hardware bit-exactness vs a CPU GEMV.
Effort: one focused codegen agent session (the pattern is the proven
stage-10 derivation method: oracle bytes → field mapping → emitter →
probe).

### 3.2 (b) SHAVE act-kernel invocation — the parameterization question

Everything structural is DONE: `task.shave.range/invocation` sections,
CMX staging, barrier wiring, the `.text` link window at 0x1d000000
(`docs/shave-golden-decode.md`; `src/workload_shave.rs` — the golden
exec-shave gate PASSES on hardware). What does not exist is **emitting the
`shave.params` (kernel_args) struct for an arbitrary prebuilt kernel**.
Each act kernel's entry signature is fixed by
`sw_runtime_kernels/kernels/inc/common_types.h` (the sw_kernel `Params`
struct: input/output MMIO descriptors, shapes, strides, axis, eps...) —
the compiler side is `VPUASM/ops/kernel_params.cpp` +
`conversion/rewriters/VPUIP2VPUMI40XX/sw_kernel_rewriter.cpp` (both cited
in shave-golden-decode.md's source list). Increment: a small table-driven
emitter that, per op, (1) copies the chosen `.4000xx.elf` `.text` into
`shave.text`, (2) fills `shave.params` from an op-spec struct, (3) wires
range/invocation/barriers exactly as the golden Convert kernel does. First
targets in dependency order: `swish` (trivial signature), `rms_norm`,
`rope_pairwise_ilv`, `softmax_inner_mask_aware` (needs the mask pointer —
one extra input descriptor). Effort: one agent session per 1–2 kernels;
the risk is signature archaeology in common_types.h, not new machinery.

### 3.3 (c) KV-state machinery

Already answered by §2.1: **there is nothing to build.** The NPU-compiler
"stateful" story deletes itself; the blob sees 56 extra input descriptors
(past K/V per layer) and 56 outputs. zeolite's exec path already re-binds
relocated user IO per job (HPI input/output buffer lists —
`src/vpux_hpi.rs`, `src/vpux_loader.rs`). The design decision to copy:
**double-buffer KV** (the OV plugin's approach — or even single-buffer
with the new token written in place before submit and the graph reading
only the masked prefix, eliminating the Concat entirely). The only checks:
descriptor-count scaling in our HPI emitter (56×2 extra IO vs today's 2)
and buffer lifetime across jobs (BO pooling — already a bench-doc
finding). Effort: days, not weeks.

### 3.4 (d) int4 weights vs NCE compressed-weight modes

Two honest options, both small:
1. **Dequant-on-host at load** (what the IR itself describes — §1.2's
   Convert/Multiply chain): expand int4→f16 once at model load into the KG
   weight-table format the DPU already consumes. Costs 4× weight memory
   (~2.6 GB f16 for the 1.5B — fits the DMA window, `docs/benchmarks.md`
   "DMA window ≥ 4 GiB") and 4× weight-read bandwidth per step. Zero
   kernel work; correct-day-one.
2. **NCE-side compression**: the NCE weight table supports sparsity
   (`nce_sparsity.cpp` — already partially translated per stage-10) and
   the compiler has `convert_weights_to_i4` / GQ passes (§1.2), but the
   i4-GQ-to-NCE-table mapping is NOT in our translated surface. This is a
   real derivation project (oracle-diff the GQ MatMul blobs) — defer
   until option 1 proves the pipeline; the bandwidth math (§4) says int4
   is what makes NPU decode interesting at all, so it lands SECOND on the
   ladder, not first.

### 3.5 (e) The scale question — projected tok/s

Assumptions (all from `docs/benchmarks.md` §7, same machine — the tempura
laptop, Lunar Lake, shared LPDDR5X):

- Decode at batch 1 is weight-stream-bound; activations/KV are noise at
  1.5 B scale.
- NPU read bandwidth: 30–60 GB/s (DMA-measured 45–60 GB/s traffic,
  pure-read could approach the top).
- Weight bytes/step for this model: int4 layer weights 656 MB + lm_head
  233 MB (u8) + embed none (gather reads one row) ≈ **0.9 GB/step**
  (option-1 f16 dequant: ~2.5 GB/step).
- KV read/write at 1k context: 28 layers × 2 × 2 heads × 128 dim × 4 B ×
  1024 ≈ 58 MB/step — ~6% overhead, ignored.

**NPU projections:**

| weights as | bytes/step | @30 GB/s | @60 GB/s |
|---|---|---|---|
| int4/u8 (as shipped) | 0.90 GB | 33 tok/s | 67 tok/s |
| f16 (dequant-on-host) | ~2.6 GB | 12 tok/s | 23 tok/s |

**CPU on the same machine**: tempura's measured BitNet 2B decode is
36 tok/s (1.24 GB resident → the CPU sustains ~45 GB/s of effective
weight streaming on the same LPDDR — `docs/benchmarks.md` §7). A 1.5 B
dense int4 on CPU streams ~0.9 GB/step through the same memory → the
same ~35–45 tok/s class. **Conclusion: the NPU 4000 offers at best ~1.5×
the CPU for this model, and only if the int4 weights stay compressed
on-the-wire AND the DPU hits the 60 GB/s pure-read rate with perfect CMX
tiling — the same verdict as benchmarks.md §7, now with the OpenVINO
model's actual byte layout in hand.** The NPU's real edge for LLMs is
power and host-offload, not throughput, on this silicon generation.

---

## 4. THE RECOMMENDED LADDER — one Qwen3 layer decodes one token, bit-exact

Target definition: layer 0 of the downloaded model, weights extracted from
`openvino_model.bin` at the XML's offsets, f16-dequantized on host
(§3.4 option 1), input = one token's hidden state [1,1536] f32/f16, KV
window = 64 tokens pre-filled, output checked bit-exact (f16-tolerance:
1-ulp class, per the real-models.md §9 finding) against a CPU reference
GEMV chain. Ranked by effort, each rung launches as one agent:

1. **The z=K MatMul form** (§3.1). Unblock [1,1536]×[1536,1536] and
   ×[1536,8960] GEMVs through the oracle-pinned 1x1-conv z-line layout.
   Fixture `dpu_matmul_oracle_*.bin` is the spec; gate = oracle byte-diff
   + hardware bit-exactness at K=1536. *Without this nothing else matters.*
2. **The SHAVE params emitter** (§3.2) with `swish.4000xx.elf` first
   (smallest signature), then `rms_norm_p00.4000xx.elf`. Gate = exec-shave
   on hardware vs CPU reference.
3. **The static-window KV + mask runtime** (§3.3): 2 extra IO buffers for
   layer 0's K/V ([1,2,64,128] f32), host-written new-token slot,
   host-built [1,1,1,64] mask, the §2.2 OV design verbatim. Gate = KV
   content identical to a reference append across 10 steps.
4. **QK^T and PV GEMVs** — rung 1's form at [1,1536]×[1536,64·seq-slice]
   with the KV buffer as the activation source (needs rung 3's IO +
   a Gather/DMA read pattern); plus `softmax_inner_mask_aware.4000xx.elf`
   and `rope_pairwise_ilv.4000xx.elf` from rung 2's emitter.
   Gate = SDPA output vs CPU reference at GQA head-mapping.
5. **Assemble layer 0**: 7 GEMVs + 2 RMSNorm + RoPE + SDPA + Swish, DPU and
   SHAVE tasks barrier-chained in one WLM blob (the multi-conv chaining
   machinery is DONE — `docs/real-models.md` §8). Gate = THE milestone:
   one token, bit-exact (1-ulp f16 class), then 10 tokens with the KV
   window advancing.
6. (Post-milestone, separate missions) int4-on-the-wire (§3.4 option 2),
   the remaining 27 layers + lm_head, shape sweep for the prefill chunk,
   and the honest re-measure of §3.5 against the real blob.

Effort estimate: rungs 1–2 are one session each; 3 is days; 4 reuses 1–3;
5 is integration. The whole ladder is plausibly 2–3 focused agent sessions
after rung 1 — and rung 1 is the only one with genuine derivation risk,
which is exactly the risk class stage 10–12 already beat three times.

## Sources

- Model: `/tmp/opencode/llm-gap/openvino_model.xml` (+ config.json,
  openvino_config.json) from
  `https://huggingface.co/OpenVINO/DeepSeek-R1-Distill-Qwen-1.5B-int4-gq-ov`
  (repo sha 48299f6a; file list via the HF API URL in §1).
- Compiler: `npu_compiler` checkout at
  `/home/fdupont/Code/github.com/openvinotoolkit/npu_compiler/` — files and
  lines cited inline (convert_assign_and_read_value.cpp, prefix.hpp:22-23,
  NPU40XX pipelines.cpp:146-165/231/312, dialect_pipeline_strategy.cpp:46-69,
  IE/transforms/passes/{convert_weights_to_i4,weights_dequantize_to_dynamic_
  dequantize,unroll_group_quantize,use_group_quant_correction}.cpp,
  sw_runtime_kernels/kernels/prebuild/act_shave_bin/ listing).
- Driver: `/home/fdupont/Code/github.com/intel/linux-npu-driver/umd/
  level_zero_driver/source/ext/` (absence of state handling — §2.1).
- Runtime config docs:
  https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html
  (MAX_PROMPT_LEN/MIN_RESPONSE_LEN/PREFILL_HINT/GENERATE_HINT/
  NPUW_LLM_PREFILL_CHUNK_SIZE/EXPORT_BLOB; fetched 2026-11-28).
- zeolite: `docs/benchmarks.md` (§1 DMA table, §7 LLM projections),
  `docs/real-models.md` (§2 int8 out-of-envelope, §5 PPE, §8 chaining,
  §9 head, §10 NCE MatMul), `docs/dpu-field-derivation.md` ("The NCE
  MatMul"), `docs/shave-golden-decode.md`, `src/{vpux_hpi,vpux_loader,
  workload_shave,workload_dpu,workload_dpu_gen}.rs`.
