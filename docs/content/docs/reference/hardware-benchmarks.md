+++
title = "Hardware benchmarks"
description = "NPU 4000 characterization: DMA bandwidth, submission latency, and the honest caveats."
date = 2026-11-27
weight = 43
template = "docs/page.html"

[extra]
toc = true
+++

*Carved from
[docs/benchmarks.md](https://github.com/smgglrs-ai/zeolite/blob/main/docs/benchmarks.md)
(measured at the stage9-bench tree, 2026-11). Hardware: Intel Lunar
Lake NPU 4000 (`device_id 0x643e`, 6 NCE tiles, core clock 1950 MHz,
KMD `intel_vpu`, firmware MI 11.4.10) at `/dev/accel/accel0`. Raw
numbers live in `bench/results/*.json`; the real-driver comparison arm
is `bench/l0bench.c`. These numbers measure the DRIVER + device
substrate (the pre-compiler-era stack); the compiler path is gated
separately.*

Methodology: sequential measurements only (one process against the NPU
at a time); warm = back-to-back submissions on one managed queue;
cold = first submission after setup, and separately after ≥3 s idle
(the KMD autosuspend delay is 100 ms, so 3 s guarantees suspended).
Every iteration verified (copy equality / conv bit-exactness / fence
value); a mismatch aborts the suite.

## DMA copy bandwidth (the one-DMA blob)

Fixed per-job overhead (least-squares fit over the ≥256 KB points):
**a ≈ 196 µs**; asymptotic payload bandwidth **≈ 30 GB/s** (≈ 60 GB/s
engine traffic). The DMA engine tops out at ~45–60 GB/s of LPDDR
traffic — roughly half of Lunar Lake's shared LPDDR5X theoretical
~120 GB/s.

| size | warm p50 ms | GB/s payload | GB/s traffic |
|---|---|---|---|
| 64 KB | 0.190 | 0.35 | 0.69 |
| 256 KB | 0.197 | 1.33 | 2.67 |
| 1 MB | 0.234 | 4.49 | 8.97 |
| 4 MB | 0.341 | 12.29 | 24.58 |
| 16 MB | 0.742 | 22.60 | 45.21 |

After a true 3 s idle, first-submit p50 is **1.31 ms @ 4 KB** — the
wake cost is ~1.1–1.3 ms over warm, not the ~80 ms anecdotally feared
(that number likely included L0-level re-initialization).

## Submission latency: zeolite vs the real Intel driver

Same workload (the 4 KB one-DMA blob), submit→complete:

| path | warm p50 ms | after-3s-idle p50 |
|---|---|---|
| zeolite `exec` (full Graph→HPI→VpuInferenceExecute) | **0.188–0.196** | 1.30–1.52 |
| real driver (l0bench through libze_loader 1.36 + libze_intel_npu 1.39.1) | **0.119–0.132** | 1.48 |

Our per-exec p50 is ~1.5× the real driver's, honestly attributed: our
loop builds a fresh VpuJob + command buffer per execution while the L0
path reuses one closed command list; the KMD arms show the floor is
~0.15 ms, so ~40 µs of the delta is job-object churn, amortizable with
a command-list cache.

## DPU (NCE) conv — what it proves and what it does not

The fixed golden conv shape executes bit-exactly at ~5,013 execs/s
sustained through the whole zeolite stack (per-exec p50 ~0.2 ms =
dispatch overhead, not engine throughput). What is NOT measured:
engine utilization at realistic tensor sizes — that was the
compiler-era work (the emitters with shape knobs came later; the
byte-identical blobs now carry the real workloads). The LLM-relevance
projections at the end of the raw doc are just that — projections
measured before the compiler existed; treat them as history.
