# STAGE51-MEM3 — THE MEMORY CAMPAIGN, PHASE 1: THE ALLOCATION PROFILE

**Branch `stage51-mem3`. The mission: attribute and then remove the
unexplained ~14 GB backend-tail mass (peak 17.3 GB vs the reference's
7.09 GB; target < 7 GB).**

The mile-46 ladder landed six levers (OV-drop, streaming emission,
free-list, Arc payloads, twin-copy elimination, DHW+BE compaction, lazy
windows) for 19.2 → 17.3 GB — but the bisects proved the mass is NOT the
predicted classes (each lever moved ~30 MB at the profile point). The
per-leg peaks: **pre 3.2 GB / DHW 11.7 GB / BE 17.3 GB**. What the mass
is made of — the 85k-op graph, the barrier/WLM structures, the const
population, or per-op allocation overhead — was UNKNOWN. Phase 1 is the
missing diagnosis.

## The instruments (commit 1)

- **`src/alloc_profile.rs`** — the global allocation profiler
  (`ZEOLITE_ALLOC_PROFILE=1`): a `#[global_allocator]` wrapper over
  System recording (a) global counters incl. PEAK live, (b) live
  bytes/count per power-of-two size class, (c) per-CALLSITE live +
  peak-live + total for every allocation ≥ 32 KiB (glibc `backtrace(3)`
  address-hash; ptr→site map on dealloc), (d) per-callsite flow for
  smalls sampled 1-in-16384. Dumps per member (summary) and at walk end
  (the full site table, with raw addresses + image base for addr2line).
- **`IrContext::memory_census`** (`ZEOLITE_DSIE_IR_CENSUS=1`) — the
  arena's structural mass table: slabs, per-op Vec fields (slack), attr
  BTreeMap/key-string/value-variant decomposition, unique Arc payloads,
  value uses/types, the content-key memo, and the attr-key top-15 table
  (the interning decision's raw material).
- **`scripts/mem3-alloc-attr.py`** — log → addr2line → the allocation
  table.
- **`scripts/mem3-alloc-walk.sh`** — the profiled LLM walk (the
  ds45-ours-fa-entry shape, 19G under the mem-gate, so the peak is
  comparable with the mile-46 numbers).

**Safety post-mortem (recorded for the future):** the first version of
the profiler SIGSEGV'd on every run — `maybe_init`'s own allocations
(the env-read Vecs) re-entered the alloc hook, which saw INITIALIZED
still false and recursed to a stack overflow. Root-caused via
coredumpctl (the repeating `maybe_init → Vec::from_iter` frames). The
init now runs under a lock + the thread-local guard, and the hook only
calls it outside the guard.

## The small-entry validation (zdec2, full-leg walk)

The instrument is byte-neutral: the walk emits the pinned 852248 B blob.
Small-entry numbers: **live 1.6 MB / peak 4.5 MB / 1.28 M allocations**
— confirming the ~14 GB class is LLM-scale-only (the K-split tiling
band, as the mile-46 r3 census predicted). The small-entry peak's top
sites: the emission `BufWriter` (1 MiB), `task_sections` Vecs — the
emission path, not the arena.

## THE ALLOCATION TABLE (the LLM walk — mem3-alloc1, the phase-1 deliverable)

The profiled walk (blob 1530471000 = the mile-48 pin EXACT — the
instruments are byte-neutral): **peak live 20.5 GB** (malloc-level, incl.
~0.5 GB profiler/census overhead; the clean-build RSS peak was 17.3 GB),
**429 M allocations / 284 GB cumulative flow** — the churn itself was a
symptom. The top mass holders by peak live:

| rank | class | peak live | callsite | nature |
|---|---|---|---|---|
| 1 | `derived_content_attr`'s key strings (format!/clone) | **11.4 GB** (n=2407, avg 4.75 MB) | canonicalizer.rs:1115 via `Vec::reserve` | transient, in-fold |
| 2-5 | `Attribute`/`BTreeMap` clones carrying those keys | **7.3 GB** (one class; the 4 site rows are inlining variants of the same callsite; 67 GB flow) | `folder_insert_known_constants` canonicalizer.rs:6836 + the attr-map clones | 7,448 keys PERSISTENT in the arena |
| 6 | the model `.bin` reads | 1.8 GB | the OV import | known |
| 7 | the emission's `TaskSections` Vecs | 1.45 GB | `emit_blob_inner` blob.rs | known (single-copy) |
| 8+ | const windows, task tables, misc | ≤1.4 GB | — | known classes |

**THE ROOT: the canonicalizer's CSE identity keys are COMPOUNDING
DEBUG STRINGS.** `derived_content_attr` builds each fold product's
identity as `format!("{base_key:?}|{transform}")` where the callers'
transforms embed `{out_ty:?}` — the full NdType Debug. On the DeepSeek
weights (per-axis quant: scales/zero-points Vecs of thousands of
entries) one type Debug is ~200 KB; each child key embeds its parent's
ENTIRE key, so fold chains compound to ~1 MB average (the IR census at
BT13: **`content_attr` 7,448 entries / 7,342.9 MB of `Opaque` string —
98.6% of the arena's attr mass**; the largest chains reach ~4.75 MB).
The arena census decomposes the rest (BT13, 95k live ops): slabs
34+28 MB, OpData inline 25 MB, BTreeMap nodes 51 MB, uses 6 MB, types
~5 MB + 159 MB quant Rcs — i.e. **the "85k-op graph" itself is ~300 MB;
it was never the mass.** The mass was the keys: ~7.3 GB persistent +
up to 11.4 GB of in-fold clones (each `content_attr_of` clone and each
attr-map clone re-copies the megabyte strings; 67+ GB of churn).

This also explains the mile-46 bisect puzzle: the levers (Arc
payloads, lazy windows, compaction, free-list) addressed the BYTES
classes — none of which were the key strings.

## Phase 2 — THE GIANT-KEY FIX (commit 2)

The keys exist ONLY for equality (the CSE triple: key + res_ty + the
move arm; `content_attr_of`'s only consumers are the CSE key and the
next derived key — audited). The fix bounds every ingredient:

- **`IrContext::type_intern`**: an insertion-ordered pool of distinct
  `NdType`s (equality by NdType's own PartialEq — the same equality
  the CSE type gate uses). `type_token(ty)` is INJECTIVE on distinct
  types by construction (a value is pushed only when no equal value is
  present), so embedding the token preserves the key's equality
  partition EXACTLY where the old form embedded the full Debug.
- The five transform sites that embedded `{out_ty:?}` (reorder,
  permute ×2, subview, affine_reshape) now embed `t{token}`; the
  `rescale` site's embedded rhs key is automatically bounded (all keys
  are now); `derived_content_attr`'s own format is bounded (~100 B).
  A fold chain's key now grows ~30 B per level instead of compounding
  to megabytes.

Partition-preservation argument (recorded): old merge ⟺
(parent-key, transform-with-type, res_ty) all equal; new merge ⟺
(parent-key', transform-with-token, res_ty) all equal — with
token-injectivity, transform-with-type equal ⟺ (transform-sans-type,
token) equal, and parent-key' equal ⟺ parent-key equal by induction.
The blob gates arbitrate the construction.

*(the after-walk measurement follows)*

### THE AFTER-MEASUREMENT (mem3-alloc2, the same profiled walk shape)

| metric | before (mem3-alloc1) | after (mem3-alloc2) | |
|---|---|---|---|
| peak live (malloc, profiler-inclusive) | 20,557 MB | **3,849 MB** | −81% |
| peak RSS (VmHWM) | ~17.3 GB (mile-46 clean baseline) | **5,490 MB** | **below the 7.09 GB reference target** |
| IR-census `content_attr` mass at BT13 | 7,342.9 MB / 7,448 keys | (bounded keys) | the class is GONE |
| walk member-time sum | 339 s | 82 s | ~4x (partly the walk-1 swap pressure; the GB-of-Debug formatting was also a real CPU wall) |
| allocation flow | 284 GB / 429 M allocs | 57 GB / 342 M | the churn collapsed |
| **blob** | 1530471000 B | **1530471000 B, sha256 IDENTICAL (6b3e02bf…9aba)** | byte-neutral |

The residual peak is the known world: the model `.bin` (1.14 GB) + the
import (post-import hwm 2.4 GB) + the const population (~1.2 GB
unique) + the emission's single-copy `TaskSections` (1.45 GB) + the
arena (~300 MB) — no unexplained mass remains. Phase 3 (the disk
spool) is NOT needed on this entry: 5.5 GB already fits the 16 GB
Meteor Lake class with headroom; the spool design doc is deferred
(recorded decision below).

## Phase 3 — the layer-sliced disk spool: DECISION

**Not built — not needed at the current mass.** The profile attributed
the peak to the key strings (now gone); the residual ~5.5 GB peak is
input-model + emission working state, both irreducible without spooling
the import itself. If a future entry (larger models, or the 12B class)
re-approaches the 16 GB line, the recorded entry point stands: the
28-layer structure with local-pass slicing (hold K layers live, spool
the rest via the IR dump format on NVMe) and the global-pass handling
(CSE stays content-keyed on the bounded identity keys — the intern
design above is exactly the compact summary the global passes need).
The instruments (the allocation profile + the IR census) are the
arbiters for that decision.

## Phase 3 — the layer-sliced disk spool (design decision)

*(recorded at the bottom of the report)*
