+++
title = "zeolite"

[extra]
lead = "A Rust-native Intel NPU stack whose compiler emits BYTE-IDENTICAL blobs to Intel's own NPU compiler — proven on a real 1.5B-parameter LLM — plus a drop-in libze_intel_npu.so.1 Level Zero driver validated bit-for-bit against Intel's UMD. The verification method taught across the org: <a href=\"https://smgglrs-ai.github.io/org/docs/method/\">smgglrs-ai.github.io/org/docs/method</a>."
url = "/docs/getting-started/"
url_button = "Get started"
repo_version = "GitHub"
repo_license = "Open-source MIT License."
repo_url = "https://github.com/smgglrs-ai/zeolite"

[[extra.menu.main]]
name = "Learn"
section = "docs"
url = "/docs/verification/campaign/"
weight = 5

[[extra.menu.main]]
name = "Docs"
section = "docs"
url = "/docs/getting-started/"
weight = 10

# ── Feature cards (grid) ──

[[extra.list]]
title = "Byte-identical compiler"
content = "The full nGraph → IE → VPU → VPUIP → WLM → ELF chain, from scratch in Rust, emitting <strong>byte-identical</strong> blobs to Intel's release-wheel NPU compiler — 1.5 GB, 158 ELF sections, 382,447,808 machine words, zero differing, sha-pinned."

[[extra.list]]
title = "Drop-in Level Zero driver"
content = "A 1:1, line-cited Rust translation of Intel's user-mode driver. Ships as <code>libze_intel_npu.so.1</code> (145 exported symbols) and is validated by the l0diff differential harness against the real UMD — every return code, struct byte and DMA payload."

[[extra.list]]
title = "Verification-first, honestly"
content = "Six byte-identity gates in the test suite, boundary censuses exact at every pipeline stage, layout pins for every C struct. The ledgers keep every refuted theory — the gates caught our own wrong fixes mid-round more than once."

[[extra.list]]
title = "Fits in real memory"
content = "Peak RSS 5.5 GB on the full 1.5B compile — <strong>below the reference compiler's own 7.09 GB</strong> — with the emitted blob sha-identical before and after the memory campaign. That is 16 GB Meteor Lake territory."

[[extra.list]]
title = "No Intel binaries in the path"
content = "No Intel compiler, no Level Zero runtime, no driver UMD. Pure zeolite over <code>/dev/accel</code>; the only trusted components are the NPU firmware and the kernel driver."

[[extra.list]]
title = "The numbers are the pitch"
content = "Every claim on this site traces to a landed gate or a committed ledger: 1373 tests, 972/972 dialect ops registered, 42/42 serializer forms, a twenty-round campaign from a 23-section diff to zero."

# ── Deep-dive sections ──

[[extra.showcase]]
title = "Two pillars, one method"
subtitle = "1:1, byte-gated"
description = "zeolite is two independently verified artifacts — the driver translation and the compiler — bound by the same methodology: translate the reference exactly, then let a byte-diff against the reference's own output arbitrate every judgment call."
items = [
  { title = "The UMD translation", text = "Intel's user-mode driver (~45k lines C++ incl. the 18,440-line Level Zero surface) transcribed function-for-function with <code>// file.cpp:NNN</code> citations on every non-obvious branch. The differential gate: l0diff drives the real libze_loader against our cdylib installed as <code>libze_intel_npu.so.1</code> — zeGraphCreate succeeds, arguments parse IDENTICALLY, payloads verify." },
  { title = "The compiler", text = "~450k lines of C++ MLIR compiler re-built on a hand-written Rust IR substrate. The gate: <code>zeolite vpux-diff</code> — byte-identical or exit 1, per-ELF-section, first divergent offset. Five corpus models plus a full 1.5B LLM are gated this way on every commit." },
  { title = "The hard rules", text = "No stand-ins. Line citations. Pin every layout. No KMD-call reordering. Gates at every boundary — where the C++ produces bytes, byte-diff them; where it runs on the NPU, run it. Green at every commit; judgment calls reported, never hidden." },
]

[[extra.showcase]]
title = "The proof"
subtitle = "vpux-diff: IDENTICAL"
description = "Qwen2.5-1.5B-Instruct (the OpenVINO int4-ov export), compiled end-to-end by zeolite and by Intel's own release-wheel compiler: the same 1,530,556,736-byte blob, sha256-equal, down to every machine word."
items = [
  { title = "Scale", text = "1.5 GB blob, 158 ELF sections, 382,447,808 machine words, <strong>0 differing</strong>. Not a sampled comparison — every byte, every section, every word, sha-pinned to the frozen golden." },
  { title = "Deterministic", text = "This is a <a href='https://github.com/smgglrs-ai/zeolite/blob/main/tests/vpux_qwen_full_blob_gate.rs'>landed test</a>, run twice (817.07 s + 878.11 s, both sha-exact), guarding every commit — not a one-off demo." },
  { title = "Reproducible", text = "The export, the oracle run, the walk and the diff each carry a recorded reproduction script. The corpus is frozen: every sha256 in the ledger must reproduce." },
]

[[extra.showcase]]
title = "Twenty rounds to zero"
subtitle = "The campaign ledger"
description = "The first ledger against the reference golden read 23 differing sections of 158. Twenty dump-first rounds later — each attributing named owners with the reference's own traces as arbiter — the diff reads IDENTICAL."
items = [
  { title = "Shipped-binary semantics", text = "The reference's own shipped VCL binary moves use-lists <em>order-preserving</em> under replaceAllUsesWith — its public source's vendored MLIR <em>reverses</em>. Measured directly on the prebuilt at both uniquify sites; the translation follows the binary, not the source." },
  { title = "The SmallSet substrate", text = "A scheduler tie-break traced to <code>llvm::SmallSet</code>'s insertion-ordered push-back — infrastructure behavior observable in output bytes, faithfully ported." },
  { title = "The VPUNN cost boundary", text = "A whole scheduler silently defaulting to unit cycle costs at a closed prebuilt cost-model boundary, pinned from the golden's own perf.metrics section and reproduced in the sanctioned form." },
]
+++
