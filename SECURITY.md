# Security policy

## Reporting a vulnerability

Use the private security advisory flow on GitHub
(**Security → Report a vulnerability** on smgglrs-ai/zeolite), or contact
the maintainers directly. Do not open a public issue for a suspected
vulnerability.

## Trust model

zeolite is a from-scratch Rust translation of the Intel NPU user-space
stack. The deliverable — `tools/zeolite-l0`, a cdylib installed as
`libze_intel_npu.so.1` — is a **drop-in replacement for the proprietary
Intel UMD**, loaded by the real `libze_loader.so`. What is and is not
trusted:

**Trusted base (unchanged by this project):**
- the NPU firmware, and
- the `intel_vpu` kernel driver (`/dev/accel`) — zeolite submits jobs to
  it via ioctls and trusts its enforcement (BO bounds, job scheduling,
  address validation).

**What zeolite replaces:** everything between libze_loader and the kernel
driver — the L0 DDI surface, command buffer construction, the workload
ELF writer/loader, buffer management. The translation is 1:1 with the C++
upstream (see TRANSLATION_PLAN.md) and every layout is pinned by tests,
but this code is **not** Intel's audited binary: you are trusting the
zeolite contributors' translation instead of Intel's closed source.

**Consequences worth stating plainly:**
- The cdylib takes raw pointers across the C ABI (`ze*` DDI). Callers
  (libze_loader and applications) are inside the trust boundary — same
  assumption the real driver makes.
- A bug in zeolite can hang or crash the NPU, or submit malformed
  firmware commands; the kernel driver is the backstop for host memory
  safety, not the firmware.
- If you would not run an untrusted model/blob through the stock Intel
  driver, do not run it through zeolite either. Workload blobs are data
  consumed by firmware; a malicious blob is a firmware-level concern,
  identical to upstream.

## Scope of review

Memory safety of the Rust code is checked by the test suite (166 layout/
value/roundtrip pins), Kani bounded model checking (28 harnesses,
`scripts/run-kani.sh`), and Verus deductive proofs for the pure
integer/layout classes (`scripts/run-verus.sh`). The differential
hardware gate (`l0diff` vs the real driver) validates behavior but runs
only on NPU-equipped hosts and is not part of CI.
