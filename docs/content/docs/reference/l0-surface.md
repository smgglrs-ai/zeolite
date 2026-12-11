+++
title = "The L0 surface"
description = "What the drop-in libze_intel_npu.so.1 exports, and the contract it holds."
weight = 41
template = "docs/page.html"

[extra]
toc = true
+++

`tools/zeolite-l0` builds the Level Zero cdylib. Identity:

- **Soname**: `libze_intel_npu.so.1` — the exact name the real loader
  (`libze_loader.so.1`) dlopens; the drop-in mechanism is
  `ZE_ENABLE_ALT_DRIVERS` pointing at our library installed under
  that name.
- **Exports**: only the `ze*`/`zes*`/`zet*` ProcAddrTables — **145
  symbols**, the surface enforced by rustc's anonymous version script
  (a second `--version-script` cannot link; see
  [`tools/zeolite-l0/build.rs`](https://github.com/smgglrs-ai/zeolite/blob/main/tools/zeolite-l0/build.rs)).

## Covered surface

| area | modules |
|---|---|
| core | driver/driver_handle, device, context, memory, cmdqueue, cmdlist (incl. immediate), event/eventpool/fence |
| graph extension | `ext/graph.cpp`, `ze_graph.cpp`, query_network, profiling_data, disk_cache (+ cityhash), the vcl compiler bridge |
| metrics | `zet_metric` + metric/query/streamer, translateHandle |
| sysman | `zes_misc/driver/device/engine` |
| private | the `zex*` entry points |

Wire-level identity is pinned: the internal precision/layout enums go
through `to_wire()` against the C ABI values in `ze_graph_ext.h`, and
the l0diff differential (real loader → our library) validates graph
creation, argument parsing (names/dims/precisions/layouts IDENTICAL to
`libze_intel_npu.so.1.39.1`), execution and the copy-back — the
[architecture page](/docs/architecture/umd-driver/) has the gate
protocol.

## The consumer contract

The blob's `io.*` sections (network argument tables) are structural
contract for this surface — the graph extension parses them
field-for-field, which is why they are on the frozen-invariants list
of the [equivalence protocol](/docs/verification/protocol/). A
byte-identical compiler output + this driver = the full Intel
experience with no Intel user-space binaries.
