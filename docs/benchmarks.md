# zeolite bench — NPU 4000 characterization & the LLM-inference verdict

Hardware: Intel Lunar Lake **NPU 4000** (`device_id 0x643e`, 6 NCE tiles,
core clock 1950 MHz, KMD `intel_vpu`, firmware MI 11.4.10) at
`/dev/accel/accel0`. Stack: zeolite @ stage9-bench (the full translated
stack; `zeolite exec`/`exec-dpu` PASS, blob sha256
`795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`).
Host: the tempura laptop (same machine as tempura's 36 tok/s BitNet CPU
decode measurements, Lunar Lake).

Tooling: `zeolite bench <suite> [--json path]` (suites: `dma`, `dpu`,
`latency`, `memory`, `scaling`, `all`); raw numbers committed at
`bench/results/*.json`; the real-driver comparison arm is
`bench/l0bench.c` (a timing variant of the l0diff harness, run against the
real `libze_loader 1.36` + `libze_intel_npu.so.1.39.1`).

## Methodology (all suites)

- Sequential measurements only, one process against the NPU at a time
  (the tempura never-concurrent-instances convention).
- **Warm** = back-to-back submissions of the same already-loaded graph on
  one managed command queue; **cold** = the first submission after graph
  setup, and separately after ≥3 s idle (the KMD runtime-PM autosuspend
  delay is **100 ms** — checked in
  `/sys/bus/pci/devices/0000:00:0b.0/power/autosuspend_delay_ms` — so a
  3 s idle guarantees the device is `suspended`).
- N per point: 300 (≤64 KB), 100 (≤1 MB), 30 (>1 MB) for DMA; 1000 for
  the DPU/latency warm loops; 500 for the KMD queue-path arms; 50 for
  BO alloc cycles. p50/mean/min reported.
- The DMA workload is the one-DMA blob (`input` → `output` copy inside
  the DMA_MEM window, both buffers CachedDma): NPU DMA engine reads
  `size` bytes and writes `size` bytes, so *traffic* = 2× *payload*.
- Every iteration is verified (copy equality / conv bit-exactness /
  fence value); a mismatch aborts the suite.

## 1. DMA copy bandwidth vs size

| size | cold ms | warm p50 ms | GB/s payload | GB/s traffic |
|---|---|---|---|---|
| 4 KB | 40.7* | 0.186 | 0.02 | 0.04 |
| 8 KB | 0.80 | 0.187 | 0.04 | 0.09 |
| 16 KB | 0.84 | 0.188 | 0.09 | 0.17 |
| 32 KB | 0.79 | 0.188 | 0.17 | 0.35 |
| 64 KB | 0.83 | 0.190 | 0.35 | 0.69 |
| 96 KB | 0.80 | 0.187 | 0.53 | 1.05 |
| 128 KB | 0.80 | 0.188 | 0.70 | 1.40 |
| 256 KB | 0.93 | 0.197 | 1.33 | 2.67 |
| 512 KB | 0.84 | 0.213 | 2.47 | 4.93 |
| 1 MB | 0.98 | 0.234 | 4.49 | 8.97 |
| 2 MB | 1.09 | 0.257 | 8.17 | 16.35 |
| 3 MB | 1.15 | 0.301 | 10.45 | 20.89 |
| 4 MB | 1.38 | 0.341 | 12.29 | 24.58 |
| 8 MB | 1.54 | 0.493 | 17.02 | 34.03 |
| 16 MB | 2.29 | 0.742 | 22.60 | 45.21 |

\* the very first exec of the process (device waking from a long
suspension + first-touch firmware scheduling); later per-size "cold"
first-submits are ~0.8–2.3 ms. After **3 s idle** (true autosuspend):
first-submit p50 **1.31 ms @ 4 KB**, **1.38 ms @ 1 MB** — i.e. the wake
cost is ~1.1–1.3 ms over warm, NOT the ~80 ms anecdotally observed
earlier in the project (that number likely included L0-level
re-initialization).

- **Fixed per-job overhead** (least-squares fit `t = a + bytes/BW` over
  the ≥256 KB points): **a ≈ 196 µs**, asymptotic **payload bandwidth
  ≈ 30 GB/s** (≈ 60 GB/s engine traffic; still not reached at 16 MB —
  45 GB/s measured there).
- The DMA engine tops out at **~45–60 GB/s of LPDDR traffic** — roughly
  half of Lunar Lake's shared LPDDR5X theoretical ~120 GB/s.

## 2. DPU (NCE) conv throughput

The emitter supports only the fixed golden conv shape (eltwise reorder
[1,4,2,2] f16 + 2×2 f16 conv → [1,4,1,1]; 64 MACs = 128 FLOPs of DPU
work per exec), so "batch scaling" is not expressible yet — repeated
execution of the fixed shape:

| N | cold ms | warm p50 ms | warm min ms | execs/s |
|---|---|---|---|---|
| 1000 | 35.0 | 0.199 | 0.145 | 5013 |

- Effective throughput: 128 FLOPs × 5013/s ≈ **6.4×10⁵ FLOP/s ≈ 1.6×10⁻⁶
  of the NPU 4000's rated ~40 TOPS (INT8)**. The tiny shape measures
  **job dispatch overhead, not engine throughput**: per-exec p50 equals
  the DMA suite's fixed overhead (~0.2 ms). After 3 s idle: p50
  1.33 ms.
- What is proven: the NCE engines execute a real conv bit-exactly, at
  ~5000 graph executions/s sustained through the whole zeolite stack.
  What is NOT measured: engine utilization at realistic tensor sizes —
  that needs a batch/shape-knobbed DPU emitter, which does not exist.

## 3. Submission latency: zeolite vs the real Intel driver

Same workload (the 4 KB one-DMA blob), submit→complete wall clock:

| path | cold ms | warm p50 ms | warm min ms | after-3s-idle p50 |
|---|---|---|---|---|
| zeolite `exec` (full Graph→HPI→VpuInferenceExecute→managed queue) | 10.2–40.7 | **0.188–0.196** | 0.144 | 1.30–1.52 |
| real driver (`l0bench`, zeGraphExecute+Sync through libze_loader 1.36 + libze_intel_npu 1.39.1) | 0.092–0.104 | **0.119–0.132** | 0.093 | 1.48 |

- Setup: our graph setup (parse + HPI + section load + command alloc)
  ≈ **0.67 ms**; the real driver's graph+queue+list setup ≈ 0.7–1.5 ms
  (it defers section loads into the first execute).
- Our per-exec p50 is ~1.5× the real driver's. Attribution: our loop
  builds a **fresh VpuJob + command buffer per execution** (the L0 path
  re-uses one closed command list); the raw KMD arms below show the
  floor is ~0.15 ms, so ~40 µs of our per-exec cost is job-object
  churn, amortizable with a command-list cache like L0's.
- Rare outlier through the real driver: one ~50 ms and one ~9.6 ms
  sample in 500 iterations (firmament housekeeping; not seen on the
  zeolite path in 1000 iterations, max 1.6 ms after idle).

### 4. KMD queue paths: legacy vs managed cmdq

copy+fence (4 KB) through the translated command layer, 500 iterations
each, fresh job per iteration:

| KMD path | warm p50 ms | warm mean ms | warm min ms |
|---|---|---|---|
| legacy `DRM_IOCTL_IVPU_SUBMIT` | 0.135–0.147 | 0.16–0.24 | 0.099–0.102 |
| managed `CMDQ_SUBMIT` | 0.136–0.146 | 0.17–0.24 | 0.100–0.107 |

**No measurable difference** (p50 delta ≤ 1 µs across runs). The managed
cmdq path is what the production L0 driver uses; there is no latency
reason to prefer either.

## 5. Memory

KMD params: core clock 1950 MHz, 64 contexts, context base
`0x1_0000_0000`, preemption buffer **28,389,376 B (~27 MiB)**, SKU 0, 6
tiles, `dma_range` + `manage_cmdq` capabilities on.

**BO allocation cost (CachedDma, the user-IO path), alloc/free split:**

| size | first alloc | alloc p50 | free p50 |
|---|---|---|---|
| 4 KB | 19 µs | 3.2 ms | 2.0 ms |
| 64 KB | 13 µs | 6.6 ms | 5.3 ms |
| 1 MB | 152 µs | 76 ms | 55 ms |
| 16 MB | 4.3 ms | 2.10 s | 0.86 s |

Phase attribution (raw driver calls, p50):

| size | CREATE ioctl | INFO ioctl | mmap | unmap | CLOSE ioctl |
|---|---|---|---|---|---|
| 1 MB | 2.2 ms | 0.9 ms | **76.7 ms** | 20.9 ms | 36.6 ms |
| 16 MB | 6.4 ms | 1.5 ms | **2174 ms** | 314 ms | 524 ms |

The steady-state cost is **mmap-dominated (~135 ms/MB ≈ 33 µs/page)**
with close/unmap next — kernel-side per-page cache maintenance for the
cached DMA mapping, not zeolite overhead (the ioctls are µs–ms). First
allocations are cheap; **churning BOs is brutally expensive — any
serving use must pool buffers and never alloc/free per request.**

**DMA_MEM window**: the probe allocated 4096 × 1 MB CachedDma BOs
without failure (probe cap), `vpu_addr` span `0x1_0000_0000`–
`0x2_0000_0000`: the window is **≥ 4 GiB** — a multi-GB model + KV cache
fits in the DMA-addressable range.

## 6. Scaling: concurrent jobs / multiple queues

k independent 4 KB DMA graphs, all submitted then all waited, 30 reps:

| config | wall p50 | per-job | throughput |
|---|---|---|---|
| k=1, one queue | 0.199 ms | 0.199 ms | 5.0 jobs/ms |
| k=2, two queues | 0.339 ms | 0.170 ms | 5.9 jobs/ms |
| k=4, four queues | 0.630 ms | 0.158 ms | 6.3 jobs/ms |
| k=2, one queue | 0.341 ms | 0.171 ms | 5.9 jobs/ms |
| k=4, one queue | 0.593 ms | 0.148 ms | 6.8 jobs/ms |

The NPU **does not serialize** hard, but pipelining gains are modest
(per-job cost drops ~20–25% at k=4; a single 4 KB DMA job is mostly
dispatch overhead, so overlap headroom is small). Multiple queues add
nothing over pending jobs on one queue. At larger payloads (where the
engine is busy, not the dispatcher) expect near-linear serialization of
the DMA engine itself — there is one memory-side pipe.

## 7. LLM-relevance projections (the tempura npu-intel question)

Assumptions (stated explicitly):
- Decode step = weight-stream-bound (the classic solo-decode regime).
  Bytes/step = model bytes; activations/KV are noise at 2 B scale.
- The only measured NPU-side memory path is the DMA engine: **~45 GB/s
  traffic at 16 MB, ~60 GB/s asymptotic**. A weight-feeding stream
  (DDR→CMX, reads dominated) is bounded by the same memory-side pipe;
  we use 30–60 GB/s as the read-bandwidth range (the copy measurement
  splits its traffic R/W, so pure reads could approach the full
  ~45–60 GB/s engine rate).
- Compute is assumed free (DPU at any reasonable utilization clears the
  compute bar, see below) — i.e. these are **ceilings**, and they
  ignore the kernel-authoring problem below.

**BitNet b1.58 2B:**
- At 1.76 bits/weight (the packing density the mission cites): 2×10⁹ ×
  1.76/8 = **440 MB/step** → 7.3–14.7 ms/step → **68–137 tok/s ceiling**.
- At tempura's measured resident size on this machine (I2S/TL2 formats,
  1.24 GB incl. scales/KV/runtime): 21–41 ms/step → **24–48 tok/s
  ceiling**.
- tempura's **CPU** decode on this very machine: **36 tok/s** (BitNet
  persistent-thread TL2 path). The CPU streams the same shared LPDDR.
  The NPU's measured DMA ceiling is the *same order* as what the CPU
  already achieves — **the NPU 4000 offers no bandwidth advantage for
  memory-bound ternary decode on this SoC**. Best case (~2× if the CPU
  leaves bandwidth on the table and the NPU hits 60 GB/s pure-read with
  perfect CMX tiling and zero stall) is a modest win that must be bought
  with:
  1. A ternary-GEMM kernel story. The NCE is a fixed-dataflow **conv
     engine** (INT8/f16 MAC arrays) — the {-1,0,1}→add/sub/skip LUT-GEMM
     that makes ternary cheap on CPU does not map to it; the fallback is
     SHAVE kernels, and SHAVE kernel authoring is a closed seam
     (prebuilt `.4000xx.elf` blobs only; no MoviTools). Stage 8 proved
     hand-crafted DPU descriptors are *possible* (the conv runs
     bit-exact), but a transformer-scale matmul pipeline is a compiler
     project, not a kernel.
  2. Weight streaming through ~1.34 MB usable CMX (`nn_slice_length`)
     at 60 GB/s with the DMA engines scheduled ahead of the MACs.
- Compute check: a 2 B ternary model decode step = 2 GMAC = 4 GOP. At
  even 5% of the rated 40 TOPS the NCE clears 500 tok/s — compute is
  not the bottleneck; **bandwidth is, and it is shared with the CPU.**

**Operational findings that would matter if a backend were built:**
- Job overhead 0.19 ms/exec is fine (≤5% of a ≥4 ms decode step at 1000+
  execs/s, and 5 parallel streams pipelining at 6+ jobs/ms).
- Runtime PM: autosuspend delay 100 ms, wake ~1.3–1.5 ms — for serving,
  disable autosuspend (`power/control := on`) or accept a sub-2 ms first
  token after idle.
- BO churn costs ~200 ms/MB (mmap cache maintenance) — pool everything;
  never allocate per request.
- DMA window ≥ 4 GiB — no addressing limit for edge models.

**Verdict: do NOT build tempura's npu-intel backend on NPU 4000 for LLM
decode.** The measured memory-side ceiling (~45–60 GB/s) matches what
tempura's CPU path already achieves on the same LPDDR, the NCE cannot
express ternary LUT-GEMM natively, and the SHAVE seam is closed. The
NPU 4000 is attractive only for (a) sub-100 MB models where 4 GiB DMA
window + 40 TOPS INT8 conv/prefill workloads dominate (not tempura's
workload), or (b) as a low-power DMA/async offload engine. Re-evaluate
on NPU 5 (Panther Lake) if its memory path measurably exceeds the CPU's
— the same zeolite bench suite answers that question directly.

## Raw JSON

`bench/results/{bench-dma,bench-dpu,bench-latency,bench-memory,bench-scaling}.json`
(emitted by `zeolite bench <suite> --json <path>`; the
`real_driver_l0bench` entry in bench-latency.json is transcribed from
the `bench/l0bench.c` runs against the real driver).
