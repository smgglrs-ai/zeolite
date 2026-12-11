+++
title = "The attention window"
description = "The pre-compiler-era LLM ladder: hand-derived kernel ABIs, hardware findings, and what the compiler campaign retired."
date = 2026-11-28
weight = 44
template = "docs/page.html"

[extra]
toc = true
+++

*Carved from the ladder docs —
[docs/attn-window.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/attn-window.md),
[docs/decode-window.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/decode-window.md),
[docs/llm-npu-gap.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/llm-npu-gap.md),
[docs/real-weights.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/real-weights.md)
— measured 2026-11-28, BEFORE the npu_compiler translation: the
hand-rolled workload emitter era. These pages remain accurate as
hardware findings and as the record of how the blob formats were
cracked; the byte-identical compiler superseded the hand-rolled
emitters as the way real models get to the device.*

## The compiler-as-oracle method

Before the compiler was translated, its OUTPUT was the teacher. The
vcl harness compiled single-op graphs through the real Intel compiler
and the resulting blobs were decoded field-by-field — every kernel ABI,
descriptor layout and swizzle pattern in the hand-rolled emitters was
derived by this method and hardware-verified bit-exactly:

- **The LLM ladder** (rungs): weight streaming (z=K MatMul) → the SHAVE
  act-kernel params emitter → the KV window decode blob → the attention
  block (RoPE, masked softmax, M-GEMM, the full attention step over the
  KV window, hardware-verified bit-exactly) → the full-width Qwen layer
  at the real 1.5B attention dims → multi-layer → bookends
  (embedding + lm_head + `token`) → the 28-layer skeleton.
- **Real trained weights end-to-end** — the culmination of the era: the
  NPU executing real qwen-class weights over hand-authored workload
  blobs, bit-exactly.
- **The expf pins** — the 1-ulp numerics classes of the act kernels
  closed ([docs/expf-pins.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/expf-pins.md)).

## Findings that still matter

- **cos/sin are consumed PER OUTPUT ELEMENT** in the `rope_ilv` kernel
  (`out[j]` reads `(cos[j], sin[j])`) — the OV frontend pre-interleaves
  the caches; blobs store n-wide rows and the host pre-interleaves.
- Kernel param ABIs are positional memref lists + attr blocks — pinned
  byte-exactly against the oracle fixtures and later confirmed by the
  1:1 serializer translation.
- The 88-chunk FFN boundary / span law was RE-DERIVED from first
  principles (stage 18-ffncrack) rather than tolerated — the kind of
  "why does the compiler place/tile this way" question the compiler
  translation later answered at the source level
  (the feasible-memory scheduler).

## What the campaign retired

The hand-rolled `workload_*.rs` emitters are NOT part of the compiler
translation and remain only as byte-generating fixtures for the UMD
gates (the hard rules say so explicitly — no new compiler code may
reuse their logic). A real model reaches the device today through the
byte-identical compiler chain, not through the ladder emitters; the
exec-* harnesses remain the per-kernel hardware tests.
