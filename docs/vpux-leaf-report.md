# vpux-leaf wave 1 — the npu_compiler leaf crates, translated

Session: 2026-11-29, branch `stage19-vpux-leaf`, base commit `5bc4ed6`.
Reference: `~/Code/github.com/openvinotoolkit/npu_compiler` @ `0ce4ad625`.
Companion: stage19-vpux0 owns the equivalence harness + full translation
plan; this wave is the self-contained leaf foundation both stand on.

## (a) Per-crate translation status

### npu_bytecode_utils → `src/npu_vm/` — COMPLETE (14/14 files, ~4.7k C++ lines)

Every hpp+cpp pair merged into one Rust module, every function carrying
its C++ line citation:

| C++ file | Rust module | notes |
|---|---|---|
| span.hpp | span.rs | Copy-Span over `&[T]`, DYNAMIC_EXTENT |
| serialization_utils.hpp | serialization_utils.rs | memcpy→LE bytes Pod trait |
| except.{hpp,cpp} | except.rs | VmError; NPU_VM_THROW macros |
| format.{hpp,cpp} | format.rs | formatString `{}` semantics |
| print_utils.{hpp,cpp} | print_utils.rs | toHex/printIndent/formatVector |
| logger.{hpp,cpp} | logger.rs | non-developer build (level Info, no filter) |
| managed_vector.hpp | managed_vector.rs | own-or-borrow enum |
| magic_number.{hpp,cpp} | magic_number.rs | 'NPUByte\0' |
| version.{hpp,cpp} | version.rs | u16×3, patch-reset compare |
| instructions.{hpp,cpp} | instructions.rs | full VM opcode table + static/variadic size decode (incl. the CALL unsigned-count quirk) |
| section_header_table.{hpp,cpp} | section_header_table.rs | Function/Data infos, computeOffsets fixed order |
| type_section.{hpp,cpp} | type_section.rs | all 5 type codes, extractTypeByteSizes |
| bytecode_reader.{hpp,cpp} | bytecode_reader.rs | full parser + the complete disassembler (all ~80 opcodes, variadic arms) |
| network_description.{hpp,cpp} | network_description.rs | metadata parser + bindRelatedDescriptors + minimal ov element/shape mirror |

Judgment calls (rule 7): memcpy = LE bytes; exceptions → Result;
ov::PartialShape/element::Type mirrored minimally (`PartialShape`,
`ElementType`) since OV is not a dependency — dynamic dims are
`i64::MIN` (legacy) or `-1` (MLIR sentinel) per network_description.cpp:190-196;
print() keeps stdout, `print_to`/`to_display` variants exist for tests.

### vpux_utils → `src/vpux_utils/` — CORE COMPLETE (~1.9k of 5.4k C++ lines)

Translated: error (VPUX_THROW), numeric, checked_cast, mem_size (the
MemMultiplier table + conversions + alignMemSize), common_string_utils,
mask, simple_math (IntOrFloat + the full MathExpression shunting-yard),
quant_params, env, developer_build/path_utils, memory_usage (VmPeak),
simulated_annealing, Logger, and ALL software float types (float16 —
the TensorFlow-derived bit-exact conversion, bfloat16, float8_e4m3 with
its 128-entry LUT + f16 round-trip encoder, float8_e5m2 RNE-on-f16
emulation, float8_e8m0, float4_e2m1 with the C++'s own boundary table).

**Deferred (documented, not faked):**
- `src/ov/` (config.cpp 421 l, options, npu_op_extensions) — needs the
  OV public API surface; the option NAMES the vcl shell needs are
  carried in `src/vcl/compiler.rs` until then.
- `src/profiling/` (~2.4k l: parser/records/reports) — needs
  profiling.fbs (flatbuffers) + OV; the vcl profiling shell exposes RAW
  passthrough (translated) and defers layer/task decode.
- The pure-STL replacement headers (small_vector, string_ref, array_ref,
  optional, dense_map, func_ref, ...) — no Rust translation by design;
  Rust std types ARE those shims.

### vcl ABI shell → `src/vcl/` + `tools/zeolite-vcl` — SHELL COMPLETE

All of `src/vpux_driver_compiler/src/vpux_compiler_l0/` (vcl_bridge 569 l,
vcl_compiler 412 l, vcl_executable 76 l, vcl_query_network 61 l,
vcl_profiling 76 l, vcl_compiler_loader 64 l) + the C ABI header
(npu_driver_compiler.h, 354 l) + vcl_logger.hpp:
- every ABI type repr(C) with layout tests; all 22 `vcl*` symbols
  exported from the cdylib with soname `libopenvino_intel_npu_compiler.so`
  (nm-verified) — the drop-in story holds;
- the handle lifetime state machine, the two-call size/data protocols
  (blob, compatibility string, options, query result, log), the
  deviceID→platform table (MTL/ARL 0x7D1D/0xAD1D→3720, LNL 0x643E→4000,
  PTL 0xB03E→5010, WCL 0xFD3E→5020, NVL 0xD71D→6010), the 37XX/40XX
  option registries, properties (compiler 8.5, opsets 11, vcl 7.10);
- `tools/zeolite-vcl/smoke.c` dlopens the cdylib from real C and drives
  version→create→properties→options→log→destroy: PASS.

**Honest milestone:** importNetwork/queryNetwork/WS-one-shot/layer-task
profiling decode require the vpux_compiler frontend (later waves) — they
return `VCL_RESULT_ERROR_UNSUPPORTED_FEATURE` with the reason in the log
handle. No stand-ins. vcl_compiler_loader.cpp (dlopen of the CiD .so)
becomes real when the frontend exists as a loadable artifact.

### vpux_elf — already 1:1 (Stage 5), now gated

The writer lives in the separate npu_compiler_elf repo (translated 1:1
in Stage 5 as `src/elf/*`); npu_compiler's `src/vpux_elf/` contains only
the .mlir test fixtures. Added the explicit agreement gate
(`tests/vpux_leaf_check.rs::vpux_elf_writer_parser_agreement`): the
emitted blob (the `zeolite blob` bytes, sha256-pinned) passes the
UMD-side `check_magic` gate (elf_parser.cpp:1617-1630) and parses fully
through the translated vpux_elf reader.

## (b) Cross-check findings vs the derived DPU-field knowledge

**Finding 1 (scope correction):** npu_bytecode_utils is NOT the DPU
instruction-word / barrier-config encoding library. It is the
`'NPUByte\0'` managed-runtime container + register-VM ISA (add.i64,
cmd_list.add_kernel, buffer.create, ...) consumed by the new
`vm_runtime`. The DPU field encodings zeolite derived bottom-up
(docs/dpu-field-derivation.md, `src/workload_dpu*.rs`) come from the
vpux_compiler FRONTEND layers (VPUIP → workload splitting →
expand_dpu_config → VPUIPDPU2NPUReg40XX register lowering) — a later
wave, owned by the vpux0 plan. There is therefore **no overlap and no
disagreement** between this translation and the derived knowledge; the
two must not be conflated when planning wave 2. Any wave that claims to
"translate the DPU encodings" must target `src/vpux_compiler/**`, not
`src/npu_bytecode_utils/`.

**Finding 2 (bytecode format quirks worth pinning):** the format is
little-endian throughout with NO padding; section payloads are laid out
in the fixed order Func/Constant/Kernel/String/Type/Metadata
(section_header_table.cpp:237-243); string entries are individual data
entries with the NUL counted in the entry size but stripped by
getString; shape entries are packed i64 arrays in the CONSTANT section
with dynamic markers i64::MIN or -1; metadata records must consume their
entry exactly (trailing bytes = error). These are all pinned by tests.

**Finding 3 (vcl ABI):** `vcl_log_level_t` is an int over the wire and
callers can pass out-of-range values (the bridge validates and rejects);
the Rust struct carries the raw i32 for exactly this reason.

## (c) Test counts

- baseline before this wave: 389 tests
- after: **544 green** (538 unit + 6 `vpux_leaf_check` integration),
  0 failures; `cargo fmt` clean
- new tests: npu_vm 64, vpux_utils 56, vcl 31, integration 6 (the
  `vpux-leaf-check` gate: `cargo test --test vpux_leaf_check`)
- no-regression gates: `zeolite blob` sha256
  `795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96`
  unchanged; the existing binary's behavior untouched (all new code is
  new modules, wired in but inert unless invoked)
- host-side only: no /dev/accel gates run (per instructions)

## (d) What wave 2 inherits

1. `src/npu_vm/` — a complete, tested reader for the managed-runtime
   bytecode blob; wave 2 can build the vm_runtime interpreter on it, and
   the emitters (appendTo on every type) exist for the writer side.
2. `src/vpux_utils/` — the leaf utilities the frontend needs (error,
   numeric, mem_size, mask, simple_math for work-size expressions, all
   float types for quantization). Missing pieces are exactly the
   deferred subtrees: `ov/config+options` (needed by vcl for real value
   validation) and `profiling/*` (needed by the vcl profiling decode).
3. `src/vcl/` — a loadable, ABI-correct `libopenvino_intel_npu_compiler.so`
   with the option/ platform tables already real; wiring the compile
   call means implementing `import_network` against the frontend (the
   signature and error mapping are already in place).
4. `tests/vpux_leaf_check.rs` — the one-shot gate; keep it green at
   every commit.
5. The scope map above: the DPU-encoding work is in `src/vpux_compiler/**`
   (VPUIP/VPUIPDPU/NPUReg40XX layers), cross-referenced with
   docs/dpu-field-derivation.md.

Commits: c0194e5 (npu_vm), 367d77b (vpux_utils core), 7e434e0 (vcl shell
+ gate), + this report.
