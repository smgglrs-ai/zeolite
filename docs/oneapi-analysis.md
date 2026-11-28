# oneAPI and zeolite: what matters, what doesn't, and what (not) to translate

*Research note, 2026-11-28. Question: WHY does the Intel NPU software stack
leverage oneAPI, and does zeolite need to translate any/all of it?*

**Verdict up front: translate nothing.** oneAPI proper (SYCL/DPC++,
oneDNN/oneMKL/oneDPL) never touches the NPU path — the NPU is not a SYCL
device. The only oneAPI code the Intel NPU stack consumes is the Level Zero
header set (MIT), whose DDI protocol zeolite already implements 100%. The
Level Zero *loader* is optional middleware that we already interoperate with
differentially (l0diff passes through the real `libze_loader.so.1`), which is
strictly better than translating it. Details and evidence below.

## 1. What oneAPI actually is, layer by layer

oneAPI is Intel's umbrella programming model, not a single library
(https://oneapi-spec.uxlfoundation.org/specifications/oneapi/latest/,
https://www.oneapi.com/). Its layers, and whether the NPU path touches them:

| Layer | Components | Touches NPU? |
|---|---|---|
| Direct programming | DPC++/SYCL compiler (`intel/llvm`) | **No** — targets CPU/GPU/FPGA (https://www.intel.com/content/www/us/en/developer/tools/oneapi/data-parallel-c-plus-plus.html: "code reuse across hardware targets (CPU and GPU)"). The NPU is not a SYCL device; Intel's own forum answer for "NPU not detected in sycl": *"I don't think sycl supports npu right now, npu is not a general purpose programming device, but designed only for inferencing"* (https://community.intel.com/t5/Intel-NPU-Lunar-Lake-not-detected-in-sycl/130821). NPU access is via OpenVINO, full stop. |
| Domain libraries | oneDNN, oneMKL, oneDPL, oneTBB | **No** for the NPU driver path (CPU/GPU math libraries). oneTBB *is* a build/runtime dependency of npu_compiler — the compiler zeolite replaced (see §2.3). |
| System/runtime layer | **Level Zero API spec + loader + validation/tracing layers** (`oneapi-src/level-zero`, MIT) | **Yes — and this is the only oneAPI code the NPU stack consumes.** |

The `oneapi-src/level-zero` repo states its own scope: *"This repository
contains the following components of oneAPI: Copies of the Level Zero
Specification API C/C++ header files, Level Zero Loader, Level Zero Validation
Layer, Level Zero Tracing Layer"* (https://github.com/oneapi-src/level-zero).
The **spec** lives in a separate repo (`oneapi-src/level-zero-spec`);
`level-zero` ships headers + the loader. Level Zero is "part of oneAPI" only
in this branding sense: it is a standalone MIT-licensed C API whose headers
and loader happen to be hosted under the oneAPI org. Implementing the API
carries no oneAPI obligations — NVIDIA's and AMD's L0 drivers, our own UMD
translation, and any third party are free to implement the DDI without any
oneAPI toolchain.

**So "the NPU stack leverages oneAPI" reduces to exactly two things:**
(a) the Level Zero API headers define the ABI the NPU UMD must export, and
(b) the Level Zero loader is the process-level dispatcher that OpenVINO
actually dlopens. Neither is DPC++, SYCL, oneDNN, or anything else from the
toolkit.

## 2. The Intel NPU stack's actual oneAPI dependencies (local evidence)

### 2.1 The UMD (`intel/linux-npu-driver`): headers only

- `third_party/level-zero-headers/README.md`: *"Level Zero headers are copied
  from https://github.com/oneapi-src/level-zero"* — pinned at tag v1.33.1
  (commit 5c863340, Aug 2026). That is the **entire** oneAPI content of the
  UMD: `ze_api.h`, `ze_ddi.h`, `zes/zet/zer_*.h`, the loader header
  (`loader/ze_loader.h`) and the tracing-layer headers
  (`layers/zel_tracing_*.h`).
- `third-party-programs.txt` lists OpenCV/flatbuffers/OpenVINO/perfetto/
  yaml-cpp/googletest — **zero oneAPI toolkit components**.
- The DDI protocol: the UMD exports `zeGet*ProcAddrTable` per table
  (`umd/level_zero_driver/api/ze_driver.cpp:334-394`), which is what the
  loader calls after dlopening `libze_intel_npu.so.1` (the sonames the loader
  searches are visible in `strings libze_loader.so.1.36.0`: `libze_intel_npu`,
  `libze_intel_gpu`, `libze_intel_vpu`, `libze_null`).
- The one *behavioral* loader dependency — the `translateHandle` dlopen:
  `umd/level_zero_driver/api/zet_misc.cpp:380-447` dlopens
  `libze_loader.so.1` with `RTLD_NOW | RTLD_NOLOAD` (only attaches if the
  process already loaded a loader) and resolves `zelLoaderTranslateHandle`.
  The NPU extension entry points call it on incoming handles
  (`api/ext/ze_context.cpp:24,49`, `api/ext/ze_driver_npu.cpp:42`,
  `api/ext/ze_graph.cpp:152,157,305,311,325,384,390`). Reason: when the
  loader's intercept mode is on — `ZE_ENABLE_LOADER_INTERCEPT=1` or more than
  one driver loaded (`level-zero-src/source/loader/ze_loader.cpp:942`,
  `:960-963`) — apps hold loader-wrapped handles, and extension functions the
  loader doesn't know about receive those wrapped handles directly.
  Crucially, `zelLoaderTranslateHandleInternal` is a **pass-through when
  intercept is off** (`level-zero-src/source/loader/ze_loader_api.cpp:137-145`:
  `if(!intercept_enabled) { *handleOut = handleIn; }`) — single-driver
  deployments never translate anything.

### 2.2 The loader package (libze1.deb, extracted at /tmp/opencode/loader)

- `libze_loader.so.1.36.0`: 923 exported text symbols (all `ze*`/`zes*`/`zet*`
  entry points re-exported), linked against only libstdc++/libgcc/libc/libm
  (`ldd`) — the loader has **no oneAPI toolkit dependencies either**. It is
  self-contained middleware: driver discovery (`LD_LIBRARY_PATH`, the baked-in
  `L0_LOADER_EXTRA_DRIVER_DIR`, system paths, `ZE_ENABLE_ALT_DRIVERS` —
  `level-zero-src/source/loader/linux/driver_discovery_lin.cpp:50-60`),
  ProcAddrTable collection, optional validation/tracing layer dlopens
  (`ZE_ENABLE_VALIDATION_LAYER`, `ZE_ENABLE_TRACING_LAYER`,
  `ZE_ENABLE_NULL_DRIVER`, `ZE_ENABLE_PCI_ID_DEVICE_ORDER` — all in
  `strings`), driver/device sorting, and intercept-mode handle wrapping.
- `libze_tracing_layer.so.1.36.0` (316 exports) and
  `libze_validation_layer.so.1.36.0` (81 exports): both standalone
  (libstdc++/libc only). They implement the `zel_tracing_ddi.h` callback
  protocol — the same DDI shape our cdylib already serves, which is why they
  work in front of any conforming driver, including ours.

### 2.3 The NPU compiler (`openvinotoolkit/npu_compiler`)

Dependencies (`cmake/dependencies.cmake`, `thirdparty/`): LLVM, flatbuffers,
pugixml, vpucostmodel, npu_compiler_elf — an ordinary LLVM-based compiler.
oneAPI touches it in exactly two places: **oneTBB** as a threading dependency
(`guides/how_to_build_static.md:9,41-47`) and the **Level Zero headers**
(via `openvino::level-zero-ext`, used by `src/vm_runtime/` —
`src/vm_runtime/CMakeLists.txt:40`, `src/vm_runtime/include/vm_runtime/npu_vm_runtime.hpp:12`,
`src/vm_runtime/src/utils/kernel_execution.cpp:7`). No DPC++, no oneDNN/MKL.
Both are moot for zeolite: we replaced this compiler wholesale with our own
ONNX compiler (README "Roadmap", stage 10), and the UMD's `vcl*` dlopen of
the compiler loader (`umd/.../source/ext/vcl_symbols.hpp:87`) is already
translated (`src/l0/compiler.rs`).

## 3. zeolite's position

What zeolite already covers, per consumer:

- **Our own CLI** (`zeolite compile/exec`): talks to `/dev/accel` directly;
  no Level Zero, no loader, no oneAPI anywhere in the path.
- **The L0 DDI surface**: `src/l0/` (~18.8k lines) implements the full
  ProcAddrTable surface — 145 exported symbols under the soname
  `libze_intel_npu.so.1` (`src/l0/ddi.rs:1148-1350`,
  `tools/zeolite-l0/zeolite.exports`, TRANSLATION_PLAN.md "Stage 7b") —
  including the NPU graph extension (`src/l0/graph.rs`, `ze_graph_ext.h`
  layouts pinned in tests), metrics/sysman (`zet.rs`, `zes.rs`), and even the
  UMD's side of the loader contract: `translate_handle` with the
  `RTLD_NOLOAD` dlopen of `libze_loader.so.1` and the in-place C++ template
  overload semantics (`src/l0/zet.rs:92`, test
  `translate_handle_without_loader_fails_like_cpp` at `src/l0/zet.rs:366`).
- **The l0diff harness** (the differential gate): the *real*
  `libze_loader.so.1` + `ZE_ENABLE_ALT_DRIVERS` pointing at our cdylib →
  `zeGraphCreate -> 0x0`, arguments field-identical to the real UMD's
  (TRANSLATION_PLAN.md:168-176). This is the key architectural fact: **we
  already load through the real loader** — the loader's driver-discovery
  contract, ProcAddrTable collection, and (with one driver, intercept off)
  pass-through handles are all proven against our cdylib.
- **Hypothetical OpenVINO-on-zeolite**: OpenVINO's NPU plugin is an ordinary
  L0 application — it dlopens `libze_loader.so.1`, calls `zeInit`, enumerates
  drivers, then drives the graph extension. Everything it needs is what
  l0diff already exercises: our cdylib discoverable (co-installed in a loader
  search path, or `ZE_ENABLE_ALT_DRIVERS`), the DDI tables, the graph
  extension. The only open work for that goal would be *coverage of
  whichever graph-extension calls OV actually makes beyond what l0diff
  exercises* — i.e., more of the same translation we already do, not loader
  or oneAPI work.

## 4. What translating the loader would cost (scope check)

The prior estimate ("~1k lines of handle-table logic") is wrong by two orders
of magnitude. `oneapi-src/level-zero` `source/` (shallow clone, master@Oct
2026, at /tmp/opencode/level-zero-src):

| Piece | Lines | Content |
|---|---|---|
| `source/loader/` | 55,831 | the loader proper — `ze_ldrddi.cpp` alone is 15,839 lines (~2,000 per-entry-point `pfn` wrappers), `zes_ldrddi.cpp` 10,105, `*_driver_ddi.cpp` table plumbing, plus the genuinely interesting ~1k lines (`ze_loader.cpp` 1,045 + `ze_loader_api.cpp` 325: discovery, intercept, factories, `zelLoaderTranslateHandle`) |
| `source/layers/` | 94,329 | validation + tracing layers |
| `source/drivers/null/` | 21,209 | the null driver (`ze_nullddi.cpp` 10,079 — every entry point stubbed) |
| `source/lib`, `inc`, `utils` | 52,563 | logging, env, IPC plumbing |
| **Total** | **224,399** | |

The small conceptual core (handle factories + translate + discovery) is real
but embedded in a generated-looking wrapper ocean whose entire purpose is to
sit *between* apps and drivers.

## 5. The verdict

**Do not translate any of oneAPI.** The honest engineering breakdown:

1. **oneAPI proper (DPC++/SYCL, oneDNN, oneMKL, oneDPL):** never touches the
   NPU — the NPU is not a SYCL device, and Intel's supported NPU programming
   path is OpenVINO only. Nothing to translate, nothing to gain. oneTBB
   matters only to the Intel compiler we already replaced.
2. **Level Zero spec + DDI surface:** already 100% ours (`src/l0/`), down to
   the `translateHandle` loader callback. This was the correct thing to
   translate and it is done.
3. **The Level Zero loader:** optional middleware, 224k lines to own vs. zero
   to keep using. The real loader is a *trusted binary* in exactly the sense
   zeolite's TRANSLATION_PLAN already treats firmware and the kernel driver
   as trusted: it's a dispatcher, not a hardware contract, and our
   differential gate (l0diff) runs through it. Translating it would *reduce*
   validation quality — we'd lose the ability to diff against the real thing
   driving our cdylib.
4. **Validation/tracing layers:** available for free in front of our driver
   via the real loader (`ZE_ENABLE_VALIDATION_LAYER=1`,
   `ZE_ENABLE_TRACING_LAYER=1`) whenever we want them; they speak the same
   DDI we export. No action needed.
5. **The only future oneAPI-adjacent work worth considering:** if
   OpenVINO-on-zeolite ever becomes a goal, the work is extending our
   graph-extension coverage to OV's full call surface — a continuation of the
   existing `src/l0/graph.rs` translation, with l0diff as the gate. The
   loader, the layers, and the toolkit are all already solved by composition
   with Intel's binaries.

In short: the Intel NPU stack "leverages oneAPI" only in the sense that it
speaks the Level Zero API that oneAPI hosts. Zeolite already speaks it
natively — and where middleware exists (the loader), composing with the real
binary and diffing against it is the stronger position.
