+++
title = "The Test Suite"
description = "1373 tests, six byte gates, and the hardware gates that stay manual."
weight = 12
template = "docs/page.html"

[extra]
toc = true
+++

```sh
cargo test --release     # 1373/0 over 73 suites
```

The suite is layered: pure unit pins that run anywhere, byte-identity
gates over the frozen corpus, and hardware gates that need
`/dev/accel/accel0` and therefore stay manual.

## The six byte gates

The core of the compiler's verification story. Each is a landed test that
emits a blob through the full Rust chain and asserts `zeolite vpux-diff`
IDENTICAL against the frozen reference golden:

| gate | corpus entry | blob |
|---|---|---|
| `the_rope_full_blob_diff` | zattn-rope — a single internal RoPE, [1,1,1,256] f16 | 66,224 B |
| `the_m4_full_blob_diff` | zattn-m4 — an [4,128]×[128,8] MatMul | 32,528 B |
| `the_gqa_full_blob_diff` | zattn-gqa-rot — GQA + RoPE, chunked-prefill form | 311,384 B |
| `the_zdec2_full_blob_diff` | zdec2 — a 2-layer static transformer decoder (89 ops) | 852,248 B |
| `the_mnist_full_blob_diff` | mnist-12 — the MNIST-12 ONNX classifier (22 ops, real trained weights) | 86,000 B |
| `tests/vpux_qwen_full_blob_gate.rs` | **qwen-1.5B — the full Qwen2.5-1.5B-Instruct int4-ov export** | **1,530,556,736 B** |

`vpux-diff` is strict — byte-identical or exit 1 — and structure-aware:
per-ELF-section decomposition, header-vs-payload, first divergent
offsets. "IDENTICAL" means every byte of every section matched.

The qwen gate is `#[ignore]`d (the one-instance rule — the full-chain
walk needs a ~19 GiB memory allowance and a quiet box) and run
explicitly:

```sh
cargo test --release --test vpux_qwen_full_blob_gate -- --ignored
```

It has been run twice — 817.07 s and 878.11 s — both PASS, both
sha-exact against the frozen golden
(`9ad746…fd13`, the reference compiler's own output).

## The unit battery

The rest of the 1373: layout `static_assert` pins for every C struct
(size/offset tests), enum/flag value pins, encode/decode roundtrips,
fixture-byte checks (C++-generated reference vectors for the bytecode
utils and cityhash), the boundary-census stubs, fold-soundness gates,
and the emit-substrate round-trip (all five corpus goldens re-emitted
byte-identically through the 1:1 ELF writer).

## The hardware gates

`zeolite exec` / `exec-dpu` / the `l0diff` differential cannot run on CI
runners. They are run manually before landing driver-path changes; the
standing protocol is documented in
[`docs/stage8-verification.md`](https://github.com/smgglrs-ai/zeolite/blob/main/docs/stage8-verification.md).

## The dormant gates

The `ds_*` tests (the DeepSeek campaign's instruments) are left dormant
in-tree — `--ignored`, not run. See the [halt
note](/docs/verification/campaign/#the-halt) on the campaign page.
