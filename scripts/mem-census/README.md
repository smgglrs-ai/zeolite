# NPU memory-accounting census (zeolite #2)

Probe harness + recorded evidence for the driver-side NPU memory-accounting
question ([zeolite #2](https://github.com/smgglrs-ai/zeolite/issues/2)): which
surfaces can see NPU-held memory on Lunar Lake, what each one actually counts,
and where the gaps are. Kernel reference: `drivers/accel/ivpu/` (upstream, the
7.3-era tree); driver reference: this repo's `src/l0` (the 1:1 Level Zero
translation).

## The harness

- `npu_mem_sampler.sh <pid> <outdir> [interval_ms] [max_ticks]` — polls, while
  a workload holds NPU buffers:
  - `/sys/class/accel/accel0/device/npu_memory_utilization` — the KMD's
    device-wide counter: the sum of `ivpu_bo_size(bo)` over every BO on
    `vdev->bo_list` with `ivpu_bo_is_resident(bo)` — i.e. **pages allocated**,
    across ALL processes, plus the driver's own internal BOs
    (`ivpu_sysfs.c: npu_memory_utilization_show`).
  - `/proc/<pid>/fdinfo/<accel-fd>` — the DRM per-process accounting
    (`ivpu_drv.c: .show_fdinfo = drm_show_memory_stats`): `drm-client-id`,
    `drm-total-memory` (declared GEM size on the fd),
    `drm-resident-memory` (pages-backed portion; `ivpu_gem_status` reports
    only the RESIDENT flag), `drm-shared-memory` (dma-buf share).
  - `npu_busy_time_us` / `npu_current_frequency_mhz` (activity/power-state
    class), and the workload's `VmRSS`/`VmHWM`.
- `sysman_null_probe.py` — dlopens the `zeolite-l0` cdylib and live-reads the
  sysman DDI tables: which `zes*` memory-accounting entry points exist vs are
  nulled.
- `zes_mem_probe.py` — the zes-mem round's cross-check gate: live-reads the
  implemented memory tables (memory modules, memory state, process state,
  core memory properties) and verifies every number against the kernel
  sources above read independently by the probe (never against the driver
  itself). Moving counters are bracketed (one read before the call, one
  after); any mismatch exits non-zero.
- `replay_zes_mem.sh` — the census-replay gate: the recorded census
  workload under the sampler AND the probe loop at once; the
  `records/replay-*` files are its output.

Reproduce: run any NPU workload (`zeolite exec-graph <blob> -`) under the
sampler:

```sh
zeolite exec-graph "$BLOB" - "$OUT" &            # the memory holder
npu_mem_sampler.sh $! out 500 720
```

## The recorded run (`records/`, 2026-12-29, laptop LNL NPU, kernel 7.3.8)

Workload: `zeolite exec-graph` on the Qwen2.5-1.5B f16-ov blob
(`qwen-f16-genai.blob`, 3,576,661,528 B — the #52 arc's blob), 22 sampler
ticks over the ~12 s run (`qwen-samples.csv`, `qwen-fdinfo.log`).

| phase | sysfs `npu_memory_utilization` | fdinfo `drm-total/resident-memory` | workload RSS |
|---|---|---|---|
| idle baseline | 68,714,496 B (driver-internal BOs, no process holds them) | 0 | — |
| blob read + staging | 68.7 MB (unchanged) | 0 → 3,645,980 KiB total / 161,932 KiB resident | 0.27 → 6.8 GB |
| BO pages allocated | 3,802,198,016 B | 3,645,980 / 3,645,980 KiB | 7.0 GB |
| **peak (executing)** | **3,837,796,352 B** | 3,599,480 / 3,599,480 KiB | 7,007,752 KB |
| teardown | 137,371,648 B | 60,032 KiB | 7.0 GB |

Headline facts the run pins:

1. **Per-process NPU attribution exists** — but only at the DRM fdinfo layer:
   the workload's own fd carried `drm-total-memory: 3645980 KiB` before the
   device-wide sysfs counter moved (declared-size vs pages-allocated
   lifetimes differ by ~1.5 s during staging).
2. **The sysfs counter has no process attribution** and includes a 68.7 MB
   driver-internal baseline no process owns.
3. **The same physical pages are double-ledgered**: the BO's shmem pages
   count in the workload's RSS (mmap'd for staging) AND as NPU utilization —
   3.5 GB of host DRAM simultaneously "host" and "NPU" memory (the UMA
   property; there is no separate device pool).
4. **The Level Zero layer is blind by design**: `zes_memory_dditable_t` is
   nulled in full (32/32 slots); `zes_device_dditable_t` fills only
   GetProperties/EnumEngineGroups/Get — `pfnGetState` (1), `pfnProcessesGetState`
   (3), `pfnEnumMemoryModules` (16) are NULL; `zeDeviceGetMemoryProperties`
   reports `totalSize = 0` and the driver carries no
   `ze_device_memory_ext_properties_t` (`physicallyDiscrete`) at all.
5. **Root-only surfaces** (`/sys/kernel/debug/dri/*/bo_list` — per-BO with
   ctx attribution; `/sys/kernel/debug/dma_buf/bufinfo`) return EPERM
   unprivileged — content source-verified in `ivpu_debugfs.c`/`ivpu_gem.c`.

The analysis (gap analysis + the design answer + the GB10 comparison) lives
on [the issue](https://github.com/smgglrs-ai/zeolite/issues/2).
