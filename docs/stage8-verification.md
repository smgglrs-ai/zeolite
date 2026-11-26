# Stage 8 — Kani + Verus verification pass (2026-11-26)

Verification pass over the FROZEN zeolite translation. Harnesses only —
every finding below was triaged against the C++ references and fixed in
the HARNESSES, not the translation. Runners:
`scripts/run-kani.sh` (per-harness, 8 GB cap + 600 s timeout) and
`scripts/run-verus.sh` (drift detection + per-module proofs).

## (a) OOM post-mortem

The predecessor was killed by an unbounded CBMC run: a bare
`cargo kani` over all harnesses lets CBMC unroll every loop in every
harness to its default depth with no wall-clock or memory limit, and the
Vec/String heap modeling (allocation bookkeeping per element) blew the
30 GB host. The same class is documented in tempura's AGENTS.md
(symbolic loop bounds took >116 min per harness until `#[kani::unwind]`
bounds cut them to seconds). Fix, now protocol: (1) every harness with a
loop in its path carries `#[kani::unwind(N)]` sized to the realistic
bound (N = iterations + 1); (2) harnesses run ONE AT A TIME under
`ulimit -v 8000000` + `timeout 600`; (3) work committed after every
green batch. Two harnesses still exceeded the caps and were reduced or
retired (see (c)).

## (b) Inventory

Kani — 28 active harnesses (29 written; 1 retired, see (c)), all PASS
under the cap/timeout protocol. Runtimes: pure-arithmetic harnesses
(types/uapi/relocations) 1–7 s; align_up/prepare_layout 8–16 s;
serial_element 8 s; serial_chain 57–69 s; patch_next 121–185 s (the
105-iteration untouched-prefix loop dominates).

- elf/types.rs (3): r_info/st_info packing roundtrips, st_visibility mask
- elf/utils.rs (5): align_up (aligned+covers, zero cases), is_power_of_two
  (exhaustive vs the 0..64 enumeration), normalize_alignment, check_elf_magic
- elf/writer.rs (2): write_raw_bytes bounds (Ok/Err split + byte-exact
  write), prepare_layout invariants (extraction of writer.cpp:53-79:
  monotonic non-overlap, alignment honored, containment)
- uapi.rs (3): ioctl encode/decode roundtrip, iow/iowr direction bits,
  concrete ioctl numbers decode back to (nr, size)
- vpux_loader.rs (12): all relocation lambdas (VPU_64/32/16, MULT, OR,
  LSHIFT, MULT_SUB, SUMs, LO_21, multicast family) exercised directly on
  the unsafe read/modify/write path; to_dpu_multicast for all u32
- workload.rs (3): serial_element layout, patch_next field targeting,
  serial chain walk

Verus — 5 modules, 48 proof functions, all verified (Verus
0.2026.07.12, exit 0 from run-verus.sh):

- elf_types (15): bit-packing roundtrips for ALL inputs, unbounded
- elf_layout (9): align_up aligned/covers/minimal for all pow2
  alignments; prepareWriter accounting monotonicity by induction over
  section lists of ANY length (for ANY positive alignment — stronger
  than the pow2 hypothesis)
- ioctl (8): roundtrip for every valid (dir,type,nr,size) tuple
- serial_chain (10): 32-byte descriptor + 8-align chunk invariants for
  all payload lengths; append totals stay 8-aligned for any number of
  appends; MAIN THEOREM: forward-link chains terminate for buffers of
  any size (no cycles possible)
- struct_offsets (6): Ehdr64/Shdr64/Sym64/SerialDescriptor layout pins

## (c) Kani build story

- 25 of the inherited 29 harnesses passed as-is once bounded. Four did
  not; dispositions:
  - `to_dpu_multicast_all_valid_masks` — VERIFICATION FAILURE (real):
    see (d). Harness fixed; passes in 5 s.
  - `serial_chain_links_land_on_descriptors` — VERIFICATION FAILURE
    (real): see (d). Harness fixed; passes in 57 s.
  - `serial_element_layout_invariants` — 600 s timeout: the
    symbolic-length Vec collect `(0..data_len).map(kani::any).collect()`
    dominated. Reduced to concrete data lengths (9 unaligned + 16
    aligned); 8 s. count/esize remain symbolic.
  - `network_metadata_chain_invariants` — CBMC OOM in propositional
    reduction: fully-concrete input, but the Vec/String substrate of
    build_network_metadata (512-byte ident buffer) yields a 224,981-step
    program expression that OOMs at ANY unwind bound (512 and 48 give
    byte-identical step counts — the cost is heap modeling, not loop
    unrolling). RETIRED from the harness set (#[kani::proof] removed,
    body kept with the reason in place). Coverage: the serial_chain
    harness proves the same walk invariants on the serial_element/
    patch_next path, the byte-exact cargo test pins the output, and the
    Verus serial_chain module proves the chain properties unboundedly.
- VPU_64_MULT / VPU_64_MULT_SUB: the general multiply equivalence is
  NOT checkable with Kani 0.67/CBMC 6.8 (64-bit multiplier circuits
  stall propositional reduction — a standalone
  `a.wrapping_mul(b) == b.wrapping_mul(a)` harness stalls). Covered:
  memory containment + degenerate-operand identities (S=0, S=1, A=S).
  Recorded in the harness comments by the predecessor; kept.
- Verus tooling notes (cost a debugging round): the bit_vector tactic
  does NOT inherit the enclosing fn's requires — every
  `assert ... by (bit_vector)` restates its bounds in a per-assert
  `requires` clause; left-shifts cannot appear in bit_vector goals —
  bridge via `vstd::bits` lemmas or restate as multiplication with
  `as u64` casts; `assert_forall_by` takes the `(|x| { ensures(g); })`
  form; `nonlinear_arithmetic` is `nonlinear_arith` in this build.

## (d) Bugs found (reported, not fixed — all three were HARNESS bugs;
the translation was verified CORRECT against the C++ in each case)

1. **to_dpu_multicast harness — wrong ADDRESS_MASK model** (inherited
   harness, not the translation). The harness asserted
   `result & ADDRESS_MASK == bare`, assuming ADDRESS_MASK keeps the low
   20 bits. It does not: `ADDRESS_MASK = ~0x00C0_0000`
   (vpux_loader.cpp:40) clears ONLY bits 22-23, so `base_mask =
   (multicast_mask & 0xf) << 20` lands INSIDE the kept address bits and
   the C++ really does OR the multicast base nibble into the address
   field. The Rust translation matches the C++ 1:1 (verified against
   loader/src/vpux_loader.cpp:43-70). The fixed harness now pins the
   exact value `result == bare | base_mask`, that bits [23:22] stay
   clear, and additionally proves `broadcast_mask < 16` for ALL u32
   inputs — i.e. the C++ THROW_UNLESS guard at vpux_loader.cpp:52 is
   dead code (bits [23:22] can only encode 0..12).
2. **serial chain harness — wrong data_offset semantics** (inherited
   harness). It asserted `data_offset == 32` for every descriptor
   (descriptor-relative). The C++ emits ABSOLUTE buffer offsets
   (serial_struct_base.hpp:277: `mDataOffset = dataBufferDesc.mOffset`,
   and the deserializer reads via `getAddressOfOffset` — absolute).
   The Rust translation is correct; the harness now pins
   `data_offset == cur + 32`.
3. **Retired harness OOM** — not a bug, but the protocol decision is
   recorded above and in the harness body.

Note: the translation itself came through the pass with ZERO defects —
both real verification failures were wrong harness expectations. That is
the expected outcome for a frozen, differential-tested translation, and
it is the first machine-checked confirmation of the relocation lambdas,
the ioctl encoding, and the ELF layout accounting.

## (e) Gate outputs (2026-11-26, this worktree)

- `scripts/run-kani.sh` (discovery mode): **28 passed, 0 failed**, all
  under `ulimit -v 8 GB` + `timeout 600 s`
- `scripts/run-verus.sh`: **48 verified, 0 errors, exit 0**, drift
  detection clean (SerialDescriptor fields in sync with src/workload.rs)
- `cargo build`: 0 errors
- `cargo test`: **160 passed, 0 failed**
- `zeolite blob`: one-dma.blob sha256
  **795525b2f699354495325f8232216045608c064dcd60e1f0627be7401ec46c96**
  (unchanged)
- `zeolite exec` (hardware /dev/accel/accel0, Lunar Lake NPU 4000):
  copy+fence PASS, legacy submit PASS, managed cmdq PASS,
  own-emitted blob inference PASS — "SPIKE PASS"
