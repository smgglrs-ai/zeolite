#!/usr/bin/env python3
"""scripts/r25-sched-transcript.py — THE FEASIBLEALLOCATION TRANSCRIPTION
(LFM round 25, the mission's item 2).

A Python re-derivation of the C++ FeasibleMemoryScheduler
(src/vpux_compiler/src/core/feasible_memory_scheduler.cpp, 2,683 l) +
PrefetchDataOps (core/prefetch_data_ops.cpp, 537 l) + the LinearScan
participation (utils/linear_scan.hpp + core/linear_scan_handler.cpp +
core/partitioner.cpp), transcribed line-cited from the reference,
consumed over OUR OWN dumped BT42-entry input
(ZEOLITE_SCHED_INPUT — feasible_allocation.rs `dump_sched_input`, two
RUN sections: run-1 = the FA-entry state, run-2 = the post-prefetch
reorder state).

THE QUESTION (r24's open bracket): our Rust scheduler and the C++ both
promote the state reads into the exec head at their own
FeasibleAllocation, DIFFERENTLY. Is our Rust a faithful transcription
(a divergence over the same input names a bug) or does the input wiring
own the order (the DS round-6 verdict shape)? The transcript settles it
empirically: C++ logic over OUR input → the would-be C++ trace + order;
diffed against our Rust ZDEC13_SCHED_TRACE + the dumped run-2 state.

usage: scripts/r25-sched-transcript.py <sched-input-dump> [--max-rounds N]
  emits the trace to stdout; the final order to stderr's last lines.

Corpus-scope judgments (recorded):
  - loop regions: none on this pipeline (computeRegionsSchedule empty;
    getReadyLoopOps = []) — scheduleLoopRegions is a no-op.
  - _activelySpillForPrefetching: false (the default; the snapshot
    capture and the fragmentation-forcing arms stay off).
  - spilling: implemented for the spill-write/read ops the eviction
    machinery produces; if the run never evicts, the arms are dead.
  - SEGMENTED buffers (areMultipleDmaPortsNeeded): false on this graph
    (no distributed buffers at FA).
"""

import ast
import bisect
import re
import sys

# ExecutorKind (our ir pin: the byte-validated order)
K_DMA_NN, K_NCE, K_DPU, K_SHAVE_NN, K_SHAVE_ACT = 0, 1, 2, 3, 4
KIND_NAME = {K_DMA_NN: "DMA_NN", K_NCE: "NCE", K_DPU: "DPU",
             K_SHAVE_NN: "SHAVE_NN", K_SHAVE_ACT: "SHAVE_ACT"}
KIND = {v: k for k, v in KIND_NAME.items()}
COMPUTE_KINDS = {K_DPU, K_SHAVE_ACT}  # VPUIPDialect::isComputeExecutorKind

BARRIER_PER_CLUSTER = 8       # feasible_memory_scheduler.hpp:569
PREFETCHING_LEVEL_LIMIT = 35  # hpp:590
INVALID = (1 << 64) - 1

# EOpType (hpp:26-36)
ORIGINAL_OP, ORIGINAL_PREFETCHED_OP = 0, 1
ORIGINAL_SPILL_READ_OP, ORIGINAL_SPILL_WRITE_OP = 2, 3
IMPLICIT_SPILL_READ_OP, IMPLICIT_SPILL_WRITE_OP = 4, 5
SPILL_TYPES = {ORIGINAL_SPILL_READ_OP, ORIGINAL_SPILL_WRITE_OP,
               IMPLICIT_SPILL_READ_OP, IMPLICIT_SPILL_WRITE_OP}
TYPE_NAME = {ORIGINAL_OP: "ORIGINAL", ORIGINAL_PREFETCHED_OP: "ORIGINAL_PREFETCHED",
             ORIGINAL_SPILL_READ_OP: "SPILL_READ", ORIGINAL_SPILL_WRITE_OP: "SPILL_WRITE",
             IMPLICIT_SPILL_READ_OP: "IMPLICIT_SPILL_READ",
             IMPLICIT_SPILL_WRITE_OP: "IMPLICIT_SPILL_WRITE"}


def trace(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# The dump parser
# ---------------------------------------------------------------------------

class Exec:
    __slots__ = ("idx", "kind", "qid", "cost", "indma", "is_out", "deps",
                 "cons", "loc", "used", "inb", "outb")


def parse_dump(path):
    runs = []
    cur = None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("RUN "):
                cur = {"execs": [], "bufs": {}, "header": line}
                runs.append(cur)
            elif line.startswith("EXEC "):
                e = Exec()
                toks = line.split(" ", 2)
                e.idx = int(toks[1])
                body = toks[2]
                m = {}
                # kind=DmaNN q=DMA_NN:1 cost=12 indma=0 out=1 deps=[..] cons=[..] loc=..
                for part in _split_top(body):
                    k, _, v = part.partition("=")
                    m[k] = v
                e.kind = KIND[m["kind"]]
                kind_s, _, id_s = m["q"].partition(":")
                assert kind_s == m["kind"]
                e.qid = int(id_s)
                e.cost = int(m["cost"])
                e.indma = m["indma"] == "1"
                e.is_out = m["out"] == "1"
                e.deps = _parse_list(m["deps"])
                e.cons = _parse_list(m["cons"])
                e.loc = m["loc"]
                cur["execs"].append(e)
            elif line.startswith("BUFS "):
                toks = line.split(" ", 2)
                i = int(toks[1])
                m = {}
                for part in _split_top(toks[2]):
                    k, _, v = part.partition("=")
                    m[k] = v
                e = cur["execs"][i]
                e.used = _parse_list(m["used"])
                e.inb = _parse_list(m["in"])
                e.outb = _parse_list(m["out"])
            elif line.startswith("BUF "):
                toks = line.split(" ", 2)
                val = toks[1]
                if val.startswith("ValueId("):
                    val = int(val[len("ValueId("):-1])
                else:
                    val = int(val)
                m = {}
                for part in _split_top(toks[2]):
                    k, _, v = part.partition("=")
                    m[k] = v
                cur["bufs"][val] = {
                    "pos": int(m["pos"]),
                    "size": int(m["size"]),
                    "align": int(m["align"]),
                    # the dump prints Rust bools (true/false)
                    "concat_user": m["concat_user"] == "true",
                    "fixed": None if m["fixed"] == "none" else int(m["fixed"]),
                    "label": m["label"],
                }
    return runs


def _split_top(s):
    """Split on spaces outside [...] and <>."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "[<":
            depth += 1
        elif ch in "]>":
            depth -= 1
        if ch == " " and depth == 0:
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def _parse_list(s):
    s = s.strip()
    if s in ("[]", ""):
        return []
    out = []
    for x in s[1:-1].split(", "):
        if x.startswith("ValueId("):
            x = x[len("ValueId("):-1]
        out.append(int(x))
    return out


# ---------------------------------------------------------------------------
# Partitioner (partitioner.cpp 1:1)
# ---------------------------------------------------------------------------

class Gap:
    __slots__ = ("begin", "end")

    def __init__(self, begin, end):
        self.begin = begin
        self.end = end

    def size(self):
        return self.end - self.begin


class Partitioner:
    """partitioner.cpp:39-347."""

    def __init__(self, total_size):
        self.gaps = [Gap(0, total_size)]
        self.total_size = total_size

    @staticmethod
    def _align_up(v, a):
        return (v + a - 1) // a * a

    def _addr_from_gap(self, pos, size, alignment):
        g = self.gaps[pos]
        if g.size() < size:
            return None
        aligned = self._align_up(g.begin, alignment)
        if aligned + size > g.end:
            return None
        return aligned

    def _use_gap(self, pos, aligned, size):
        g = self.gaps[pos]
        left = aligned - g.begin
        right = g.end - (aligned + size)
        if left == 0 and right == 0:
            self.gaps.pop(pos)
        elif left > 0 and right == 0:
            g.end = aligned
        elif left == 0 and right > 0:
            g.begin = aligned + size
        else:
            orig_begin = g.begin
            g.begin = aligned + size
            self.gaps.insert(pos, Gap(orig_begin, aligned))
        return aligned

    def alloc(self, size, alignment):
        """chooseMinimalGap (partitioner.cpp:275-330): best-fit over all
        gaps except the last (Up dir), the last only as fallback;
        strict < keeps the FIRST minimal gap."""
        if not self.gaps:
            return None
        n = len(self.gaps)
        best, best_size = None, None
        for i in range(n - 1):
            a = self._addr_from_gap(i, size, alignment)
            if a is not None and self.gaps[i].size() < (best_size if best_size is not None else INVALID):
                best, best_size = i, self.gaps[i].size()
        if best is None and self._addr_from_gap(n - 1, size, alignment) is not None:
            best = n - 1
        if best is None:
            return None
        return self._use_gap(best, self._addr_from_gap(best, size, alignment), size)

    def alloc_fixed(self, addr, size):
        """partitioner.cpp:83-128."""
        it = bisect.bisect_left([g.begin for g in self.gaps], addr)
        if it != len(self.gaps) and self.gaps[it].begin == addr:
            elem = self.gaps[it].size()
            assert elem >= size
            if elem == size:
                self.gaps.pop(it)
            else:
                self.gaps[it].begin += size
        else:
            it -= 1
            g = self.gaps[it]
            end = addr + size
            assert g.begin < addr and g.end >= end
            if g.end == end:
                g.end = addr
            else:
                tail = g.end - end
                g.end = addr
                self.gaps.insert(it + 1, Gap(end, end + tail))

    def free(self, addr, size):
        """partitioner.cpp:130-203."""
        end = addr + size
        if not self.gaps:
            self.gaps.append(Gap(addr, end))
            return
        if end == self.gaps[0].begin:
            self.gaps[0].begin -= size
            return
        if end < self.gaps[0].begin:
            self.gaps.insert(0, Gap(addr, end))
            return
        for i in range(len(self.gaps) - 1):
            g, nxt = self.gaps[i], self.gaps[i + 1]
            if addr >= g.end and end <= nxt.begin:
                if addr == g.end:
                    if end == nxt.begin:
                        g.end += size + nxt.size()
                        del self.gaps[i + 1]
                    else:
                        g.end += size
                elif end == nxt.begin:
                    nxt.begin -= size
                else:
                    self.gaps.insert(i + 1, Gap(addr, end))
                return
        last = self.gaps[-1]
        if end < last.begin:
            self.gaps.insert(len(self.gaps) - 1, Gap(addr, end))
        elif end == last.begin:
            last.begin -= size
        elif addr == last.end:
            last.end += size
        else:
            self.gaps.append(Gap(addr, end))

    def total_free_size(self):
        return sum(g.size() for g in self.gaps)


# ---------------------------------------------------------------------------
# LinearScan (linear_scan.hpp + linear_scan_handler.cpp)
# ---------------------------------------------------------------------------

class ScanHandler:
    """linear_scan_handler.cpp — sizes/alignments/addresses/alive."""

    def __init__(self, bufs, default_alignment):
        self.size = {v: b["size"] for v, b in bufs.items()}
        self.alignment = {v: b["align"] if b["align"] else default_alignment for v, b in bufs.items()}
        self.alive = set()
        self.addr = {}
        self.dynamic_spill = set()

    def mark_as_alive(self, v):
        self.alive.add(v)

    def mark_as_dead(self, v):
        self.alive.discard(v)

    def is_alive(self, v):
        return v in self.alive

    def get_address(self, v):
        return self.addr[v]

    def set_address(self, v, a):
        self.addr[v] = a

    def deallocate(self, v):
        del self.addr[v]

    def allocated(self, v, a):
        self.addr[v] = a


class LinearScan:
    def __init__(self, bufs, total, reserved, default_align):
        self.part = Partitioner(total)
        self.reserved = list(reserved)
        for a, s in reserved:
            self.part.alloc_fixed(a, s)
        self.live_ranges = []
        self.handler = ScanHandler(bufs, default_align)

    def free_dead_ranges(self):
        """linear_scan.hpp:76-83 (back-to-front)."""
        for i in range(len(self.live_ranges) - 1, -1, -1):
            v = self.live_ranges[i]
            if not self.handler.is_alive(v):
                a = self.handler.get_address(v)
                self.part.free(a, self.handler.size[v])
                self.live_ranges.pop(i)

    def _sorted_by_buf_order(self, ranges, sched):
        pass  # the SCHEDULER sorts; the scan allocates in given order

    def alloc(self, ranges, allow_spills):
        """linear_scan.hpp:93-134 — all-or-nothing (no fixed ranges on
        this path: is_fixed_alloc is the StaticAlloc arm, absent at FA)."""
        guard = []
        pending = []
        for v in ranges:
            a = self.part.alloc(self.handler.size[v], self.handler.alignment[v])
            if a is None:
                for ga, gs in reversed(guard):
                    self.part.free(ga, gs)
                return False
            guard.append((a, self.handler.size[v]))
            pending.append((v, a))
        for v, a in pending:
            self.handler.allocated(v, a)
            self.live_ranges.append(v)
        return True

    def can_alloc(self, ranges):
        """linear_scan.hpp:221-234 — the two-phase test (a scratch
        partitioner; state restored). The scratch starts from the SAME
        gap state: the reserved regions first, then every live range."""
        part = Partitioner(self.part.total_size)
        for a, s in self.reserved:
            part.alloc_fixed(a, s)
        for v in self.live_ranges:
            part.alloc_fixed(self.handler.get_address(v), self.handler.size[v])
        for v in ranges:
            a = part.alloc(self.handler.size[v], self.handler.alignment[v])
            if a is None:
                return False
        return True

    def total_free_size(self):
        return self.part.total_free_size()


# ---------------------------------------------------------------------------
# The multiset heaps (feasible_memory_scheduler.cpp:116-143)
# ---------------------------------------------------------------------------

class _HeapKey:
    """The true C++ multiset comparator: cycle, then
    compareHeapOrderWhenCycleMatch (cpp:116-128) — prefetched first, the
    spill-buffer ValueOrderCmp ONLY when BOTH carry spill buffers, then
    the op index."""
    __slots__ = ("elem", "is_begin")

    def __init__(self, elem, is_begin):
        self.elem = elem
        self.is_begin = is_begin

    def _cmp(self, other):
        a, b = self.elem, other.elem
        ca = a[1] if self.is_begin else a[2]
        cb = b[1] if other.is_begin else b[2]
        if ca != cb:
            return -1 if ca < cb else 1
        pa = a[3] == ORIGINAL_PREFETCHED_OP
        pb = b[3] == ORIGINAL_PREFETCHED_OP
        if pa and not pb:
            return -1
        if not pa and pb:
            return 1
        if a[5] is not None and b[5] is not None and a[5] != b[5]:
            return -1 if a[5] < b[5] else 1
        if a[0] != b[0]:
            return -1 if a[0] < b[0] else 1
        return 0

    def __lt__(self, other):
        return self._cmp(other) < 0


class Heap:
    """std::multiset<HeapElement> with CycleBegin/EndMinHeapOrdering."""

    def __init__(self, is_begin):
        self.is_begin = is_begin
        self.items = []  # sorted list of (key, elem)

    def insert(self, e):
        bisect.insort(self.items, (_HeapKey(e, self.is_begin), e))

    def __iter__(self):
        return iter([it[1] for it in self.items])

    def __len__(self):
        return len(self.items)

    def erase(self, e):
        k = _HeapKey(e, self.is_begin)
        # find the element by op identity (ops are unique in the heap)
        for i, (kk, ee) in enumerate(self.items):
            if ee[0] == e[0] and ee[1] == e[1] and ee[2] == e[2]:
                self.items.pop(i)
                return
        raise AssertionError(f"heap erase: op {e[0]} not found")

    def clear(self):
        self.items = []


# ---------------------------------------------------------------------------
# FeasibleMemoryScheduler (feasible_memory_scheduler.cpp 1:1)
# ---------------------------------------------------------------------------

class Scheduler:
    def __init__(self, run, dma_count, dump_bufs):
        self.execs = run["execs"]
        n = len(self.execs)
        self.n = n
        self.bufs = dump_bufs
        # the executor pipelines (cpp:52-68): singleton per kind + the two
        # DMA channels at dma_count instances each — ITERATION ORDER is the
        # BTreeMap<TaskQueueType> key order (exec_kind, id): the align trace
        # prints in this order
        pipelines = {}
        for k in (K_DMA_NN, K_DPU, K_NCE, K_SHAVE_NN, K_SHAVE_ACT):
            pipelines[(k, 0)] = [1]
        # dma.cpp:22 port*3+channel; DDR=0, CMX=1 (barrier_info.rs:382-402)
        pipelines[(K_DMA_NN, 0)] = [1] * dma_count  # DDR channel
        pipelines[(K_DMA_NN, 1)] = [1] * dma_count  # CMX channel
        self.pipelines = {q: pipelines[q] for q in sorted(pipelines)}
        self.scan = LinearScan(dump_bufs, CMX_TOTAL, [(0, CMX_RESERVED)], 64)
        # doInitSetup (cpp:2352-2403)
        self.in_degree = {i: len(e.deps) for i, e in enumerate(self.execs)}
        self.out_degree = {i: len(e.cons) for i, e in enumerate(self.execs)}
        self.output_ops = {i for i, e in enumerate(self.execs) if e.is_out}
        self.deps = [list(e.deps) for e in self.execs]
        self.cons = [list(e.cons) for e in self.execs]
        self.op_idx_end_cycle = {}
        self.buffer_producer = {}
        self.buffer_last_cycle_use = {}
        self.is_data_op = [False] * n
        self.op_level = [0] * n
        self.ready_data = set()
        self.ready_compute = set()
        self.ready_dma = set()
        self.ready_spilled = {}  # buffer -> op
        self.spill_buffer_map = {}
        self.spill_buffer_cycle_cost = {}
        self.eviction_candidates_cache = []
        self.compute_op_order = {}
        self.scheduled_ops = []
        self.cycle_begin_heap = Heap(True)
        self.cycle_end_heap = Heap(False)
        # the live-range user counts (MemLiveRangeInfo): buffer -> set(users);
        # the op's own used-buffer list MUTATES (eraseUser cpp:223
        # allBufs.erase(val) — a completed op's getUsedBuffers shrinks)
        self.live_users = {}
        self.op_used = [list(e.used) for e in self.execs]
        for i, e in enumerate(self.execs):
            for b in e.used:
                self.live_users.setdefault(b, set()).add(i)
        self._do_init_setup()

    # -- helpers -----------------------------------------------------------

    def queue_type(self, op):
        e = self.execs[op]
        return (e.kind, e.qid)

    def _deps_unordered(self, op):
        return set(self.deps[op])

    def buffer_label(self, b):
        return self.bufs[b]["label"]

    # -- doInitSetup (cpp:2352-2403) -----------------------------------------

    def _do_init_setup(self):
        # identifyDataOps (cpp:466-519)
        for i in range(self.n):
            if self._is_data_op(i):
                self.is_data_op[i] = True
        # the level model + compute op order (cpp:2368-2397)
        level = 1
        for i in range(self.n):
            if self.is_data_op[i]:
                continue
            q = self.queue_type(i)
            if q[0] not in COMPUTE_KINDS:
                continue
            self.op_level[i] = level
            for d in self._deps_unordered(i):
                if self.op_level[d] == 0:
                    self.op_level[d] = level
            trace(f"Compute op order: '{i}'")
            self.compute_op_order.setdefault(q, []).append(i)
            level += 1
        # initializeReadyLists (cpp:638-649) via distributeReadyOps
        no_deps = [i for i in range(self.n) if self.in_degree.get(i, 0) == 0]
        self._distribute_ready_ops(no_deps)
        # createBufferAsyncIdxMap (cpp:2246-2263)
        self.buffer_op_idx_map = {}
        for i in range(self.n):
            for b in self.execs[i].outb:
                self.buffer_op_idx_map.setdefault(b, []).append(i)

    def _is_data_op(self, op):
        """cpp:466-496 — DMA into CMX, not an output op, no data-op deps."""
        e = self.execs[op]
        if e.kind != K_DMA_NN:
            return False
        if op in self.output_ops:
            return False
        for d in self._deps_unordered(op):
            if self.is_data_op[d]:
                return False
        # the direction test was dumped as `indma` (the src!=CMX dst==CMX bit)
        return e.indma

    def _distribute_ready_ops(self, ready_ops):
        """cpp:550-577 (recursive)."""
        trace("Distribute new ready ops")
        for r in ready_ops:
            if self.is_data_op[r]:
                assert r not in self.ready_data
                trace(f"Add to ready data ops '{r}'")
                self.ready_data.add(r)
                new_ready = self._reduce_in_degree(r)
                self._distribute_ready_ops(new_ready)
            else:
                q = self.queue_type(r)
                if q[0] in COMPUTE_KINDS:
                    assert r not in self.ready_compute
                    trace(f"Add to ready compute ops '{r}'")
                    self.ready_compute.add(r)
                else:
                    assert r not in self.ready_dma
                    trace(f"Add to ready DMA ops '{r}'")
                    self.ready_dma.add(r)

    def _reduce_in_degree(self, op):
        """cpp:623-635."""
        zero = []
        for c in self.cons[op]:
            if self.in_degree.get(c, 0) < 2:
                zero.append(c)
                del self.in_degree[c]
            else:
                self.in_degree[c] -= 1
        return zero

    # -- the cycle model (cpp:296-374) ---------------------------------------

    def _get_executor_instance_mask(self, op):
        """cpp:309-340 — SEGMENTED absent: demand 1; DMA picks the min-cycle
        instance; others take instance 0."""
        q = self.queue_type(op)
        pipeline = self.pipelines[q]
        if q[0] == K_DMA_NN:
            idx_min, cyc_min = 0, None
            for i, c in enumerate(pipeline):
                if cyc_min is None or c < cyc_min:
                    idx_min, cyc_min = i, c
            return [idx_min]
        return [0]

    def _current_cycle_and_mask(self, op, dep_end_cycle=0):
        """cpp:358-374."""
        q = self.queue_type(op)
        mask = self._get_executor_instance_mask(op)
        earliest = dep_end_cycle
        for i in mask:
            earliest = max(earliest, self.pipelines[q][i])
        for d in self._deps_unordered(op):
            earliest = max(earliest, self.op_idx_end_cycle.get(d, 0))
        return q, mask, earliest

    # -- the memory model (cpp:521-537, 651-693, 735-753, 840-867) ----------

    def _free_memory_resources(self, elem):
        """cpp:521-537 — eraseUser mutates BOTH maps (the buffer's user
        set AND the op's own used list, cpp:221-223)."""
        op = elem[0]
        freed = False
        for b in list(self.op_used[op]):
            users = self.live_users.get(b, set())
            assert op in users, "op was not a buffer user"
            users.discard(op)
            try:
                self.op_used[op].remove(b)
            except ValueError:
                pass
            if not users:
                trace(f"Mark buffer as dead, '{self.buffer_label(b)}'")
                self.scan.handler.mark_as_dead(b)
                freed = True
        if freed:
            trace("Free non alive buffers")
            self.scan.free_dead_ranges()
        return freed

    def _sort_used_buffers(self, buffers):
        """cpp:651-693 — outDegree desc, size desc, IR pos asc."""
        items = []
        for b in buffers:
            out_degree = sum(self.out_degree[o] for o in self.buffer_op_idx_map.get(b, []))
            items.append((b, self.scan.handler.size[b], out_degree))
        items.sort(key=lambda t: (-t[2], -t[1], self.bufs[t[0]]["pos"]))
        return [t[0] for t in items]

    def _non_alive_used(self, op):
        """cpp:720-733 — getUsedBuffers is the MUTATED list."""
        return [b for b in self.op_used[op] if not self.scan.handler.is_alive(b)]

    def _buffers_to_allocate_for_op(self, op):
        """cpp:735-753 (recursive; deterministic order via a sorted set)."""
        buffers = set(self._non_alive_used(op))
        for d in self.deps[op]:
            if d in self.op_idx_end_cycle:
                continue
            assert d in self.ready_data
            buffers |= self._buffers_to_allocate_for_op(d)
        return buffers

    def _can_alloc_buffers(self, buffers):
        """cpp:2653-2662 — the SORTED order is load-bearing."""
        return self.scan.can_alloc(self._sort_used_buffers(buffers))

    def _sort_and_allocate_buffers(self, buffers):
        """cpp:2629-2650."""
        if not buffers:
            return
        trace("Allocate memory for the alive buffers")
        for b in sorted(buffers):  # BTreeSet<ValueId> order
            trace(f"3. Mark as alive '{self.buffer_label(b)}'")
            self.scan.handler.mark_as_alive(b)
        sorted_bufs = self._sort_used_buffers(buffers)
        assert self.scan.alloc(sorted_bufs, False)
        for b in sorted_bufs:
            trace(f"Allocated '{self.buffer_label(b)}' at {self.scan.handler.get_address(b)} "
                  f"size {self.scan.handler.size[b]}")

    def _op_cmx_demand(self, op):
        """cpp:864-867."""
        return sum(self.scan.handler.size[b] for b in self._buffers_to_allocate_for_op(op))

    # -- the eviction/spilling machinery (cpp:1938-2244) ---------------------

    def _eviction_priority(self, writer_op_idx, buffer):
        """cpp:1953-1975 — concat-contactable 0, compute-op result 2,
        data-op result 3 (highest = evicted first)."""
        if self.bufs[buffer]["concat_user"]:
            return 0
        if not self.is_data_op[writer_op_idx]:
            return 2
        return 3

    def _get_earliest_consumer_idx(self, op_idx):
        """cpp:1993-2006."""
        earliest = INVALID
        for c in self.cons[op_idx]:
            if self.execs[c].kind not in COMPUTE_KINDS:
                continue
            if c in self.op_idx_end_cycle:
                continue
            earliest = min(earliest, c)
        return earliest

    def _get_op_buffer_output_idx(self, op_idx, buffer):
        """cpp:1977-1991."""
        for i, b in enumerate(self.execs[op_idx].outb):
            if b == buffer:
                return i
        raise AssertionError(f"no output {buffer} of op {op_idx}")

    def _eviction_key(self, cand):
        """hpp:319-352 EvictionPriority::operator() — "less" = evicted
        FIRST: higher priority, later first consumer, smaller size (the
        512-B guard), later writer, later output idx."""
        priority, earliest, size, writer, out_idx, buffer = cand
        if earliest == INVALID:
            earliest_key = (1, 0)  # usize::MAX sorts AFTER every real idx
        else:
            earliest_key = (0, earliest)
        # the extremely-small-buffer guard: >512 evicted before <=512
        size_class = 0 if size > 512 else 1
        return (-priority, (-earliest_key[0], -earliest_key[1]), size_class, size, -writer, -out_idx)

    def _choose_candidate_for_eviction(self, alive_buffers):
        """cpp:2094-2125 — the ordered cache; a spill-write-following
        spill drains the cache."""
        last_was_spill_write = bool(self.scheduled_ops) and \
            self.scheduled_ops[-1][3] == IMPLICIT_SPILL_WRITE_OP
        if self.eviction_candidates_cache and last_was_spill_write:
            first = self.eviction_candidates_cache[0]
            del self.eviction_candidates_cache[0]
            return first
        self.eviction_candidates_cache = []
        for buffer in alive_buffers:
            writer = self.buffer_producer.get(buffer)
            assert writer is not None, "Buffer not scheduled yet, invalid eviction candidate"
            cand = (self._eviction_priority(writer, buffer),
                    self._get_earliest_consumer_idx(writer),
                    self.scan.handler.size[buffer],
                    writer,
                    self._get_op_buffer_output_idx(writer, buffer),
                    buffer)
            self.eviction_candidates_cache.append(cand)
        print(f"DBG eviction candidates: {self.eviction_candidates_cache}", file=sys.stderr)
        assert self.eviction_candidates_cache, "no alive buffer produced a eviction candidate"
        self.eviction_candidates_cache.sort(key=self._eviction_key)
        first = self.eviction_candidates_cache[0]
        del self.eviction_candidates_cache[0]
        return first

    def _evict_active_op(self, cand):
        """cpp:1938-1951."""
        priority, earliest, size, writer, out_idx, buffer = cand
        assert writer in self.op_idx_end_cycle, "Attempt to evict a non-scheduled operation"
        self.ready_spilled[buffer] = writer
        self.spill_buffer_map.setdefault(writer, set()).add(buffer)
        trace(f"Mark dynamically spilled buffer as dead, '{self.buffer_label(buffer)}'")
        self.scan.handler.mark_as_dead(buffer)
        self.scan.handler.dynamic_spill.add(buffer)
        trace("Free non alive buffers")
        self.scan.free_dead_ranges()

    def _perform_eviction_and_scheduling(self, cand, align_executors_flag):
        """cpp:2127-2194 — the spill-WRITE DMA onto the CMX channel."""
        priority, earliest, size, writer, out_idx, buffer = cand
        spill_type = IMPLICIT_SPILL_WRITE_OP  # _enableScheduleStatistics off
        trace(f"Candidate selected for eviction '{writer}' ValueId({buffer})")
        self._evict_active_op(cand)
        trace("Candidate evicted and spilled")
        dep_end_cycle = self.buffer_last_cycle_use.get(buffer, 0)
        # spill WRITE → the CMX channel (dma.cpp:22 port*3+channel: CMX=1)
        q = (K_DMA_NN, 1)
        mask = self._get_executor_instance_mask_spill(q)
        cycle = dep_end_cycle
        for i in mask:
            cycle = max(cycle, self.pipelines[q][i])
        op_cycle_cost = 1  # spilledOperationCycleCost — the unit boundary
        next_cycle = cycle + op_cycle_cost
        self._push_to_cycle_begin_heap((writer, cycle, next_cycle, spill_type, mask, buffer))
        for i in mask:
            self.pipelines[q][i] = next_cycle
        if align_executors_flag:
            self._align_executors(next_cycle)
        return next_cycle

    def _get_executor_instance_mask_spill(self, q):
        """The DMA min-cycle instance selection (cpp:309-340)."""
        pipeline = self.pipelines[q]
        idx_min, cyc_min = 0, None
        for i, c in enumerate(pipeline):
            if cyc_min is None or c < cyc_min:
                idx_min, cyc_min = i, c
        return [idx_min]

    def _force_schedule_active_op_eviction(self):
        """cpp:2204-2244."""
        trace("Unable to schedule an operation, forcing dynamic spill")
        alive = sorted(self.scan.handler.alive)
        if not alive:
            raise RuntimeError(
                "Scheduler cannot schedule anything and there is no buffer to spill")
        cand = self._choose_candidate_for_eviction(alive)
        self._perform_eviction_and_scheduling(cand, True)

    # -- heap bookkeeping (cpp:146-219, 1906-1937) ---------------------------

    def _update_buffer_cycle_use_and_producer(self, op_idx, op_cycle_end, buffer, is_new_producer):
        """cpp:146-173."""
        if is_new_producer:
            self.buffer_producer[buffer] = op_idx
        cur = self.buffer_last_cycle_use.get(buffer)
        if cur is not None:
            self.buffer_last_cycle_use[buffer] = max(cur, op_cycle_end)
        else:
            self.buffer_last_cycle_use[buffer] = op_cycle_end

    def _push_to_cycle_begin_heap(self, elem):
        """cpp:175-190 — isOriginalOp (hpp:81-84) includes PREFETCHED and
        LOOP ops: the producer updates apply to them too."""
        self.cycle_begin_heap.insert(elem)
        if elem[3] == IMPLICIT_SPILL_READ_OP:
            self._update_buffer_cycle_use_and_producer(elem[0], elem[2], elem[5], True)
        elif elem[3] in (ORIGINAL_OP, ORIGINAL_PREFETCHED_OP):
            for b in self.execs[elem[0]].outb:
                self._update_buffer_cycle_use_and_producer(elem[0], elem[2], b, True)
            for b in self.execs[elem[0]].inb:
                self._update_buffer_cycle_use_and_producer(elem[0], elem[2], b, False)
        self._insert_in_op_idx_end_cycle_map(elem[0], elem[2])

    def _insert_in_op_idx_end_cycle_map(self, op, end_cycle):
        """cpp:1906-1921."""
        if op not in self.op_idx_end_cycle:
            self.op_idx_end_cycle[op] = end_cycle
        elif self.op_idx_end_cycle[op] < end_cycle:
            self.op_idx_end_cycle[op] = end_cycle

    def _populate_scheduled_ops(self, elem):
        """cpp:2266-2337 (the spill-write's DEALLOCATE after the interval
        address is recorded; the interval bookkeeping itself is outside
        the order question)."""
        if elem[3] == IMPLICIT_SPILL_WRITE_OP and elem[5] is not None:
            # cpp:2281-2282 — deallocate only after addresses stored
            self.scan.handler.deallocate(elem[5])
        self.scheduled_ops.append(elem)
        self._insert_in_op_idx_end_cycle_map(elem[0], elem[2])
        trace(f"Scheduled op: '{elem[0]}' during cycles: {elem[1]} -> {elem[2]}, "
              f"of type: {TYPE_NAME.get(elem[3], elem[3])}")
        self.output_ops.discard(elem[0])

    # -- the scheduling arms (cpp:550-1290, 1643-1937, 2405-2450) ------------

    def scheduling_loop(self):
        """cpp:2405-2450."""
        guard = 0
        while self.output_ops:
            guard += 1
            assert guard < 5_000_000, "scheduling loop did not terminate"
            if len(self.cycle_begin_heap):
                trace("0. MOVE FROM CYCLE BEGIN TO CYCLE END HEAP")
                self._move_from_cycle_begin_to_cycle_end_heap()
            else:
                trace("1. UNSCHEDULE OPS FROM CYCLE END HEAP")
                self._unschedule_all_completing_ops()
                trace("2. SCHEDULE OPS TO CYCLE BEGIN HEAP")
                self._schedule_compute_ops()
                if not len(self.cycle_begin_heap) and not len(self.cycle_end_heap):
                    trace("3. DYNAMIC SPILL REQUIRED: FORCE DYNAMIC SPILL")
                    self._force_schedule_active_op_eviction()

    def _move_from_cycle_begin_to_cycle_end_heap(self):
        """cpp:204-219."""
        for elem in list(self.cycle_begin_heap):
            trace(f"Move opIdx '{elem[0]}'")
            self._populate_scheduled_ops(elem)
            self.cycle_end_heap.insert(elem)
        self.cycle_begin_heap.clear()

    def _find_min_scheduled_queue_cycle(self):
        """cpp:192-202 — the elem's OWN queue (spill elems carry the
        spill channel, not the op's queue)."""
        target = INVALID
        for elem in self.cycle_end_heap:
            q = self._elem_queue(elem)
            for i in self._mask_of(elem):
                target = min(target, self.pipelines[q][i])
        return target

    def _elem_queue(self, elem):
        if elem[3] == IMPLICIT_SPILL_WRITE_OP:
            return (K_DMA_NN, 1)  # the CMX channel
        if elem[3] == IMPLICIT_SPILL_READ_OP:
            return (K_DMA_NN, 0)  # the DDR channel
        return self.queue_type(elem[0])

    def _mask_of(self, elem):
        return elem[4]

    def _unschedule_all_completing_ops(self):
        """cpp:593-621."""
        min_cycle = self._find_min_scheduled_queue_cycle()
        ready = []
        for elem in list(self.cycle_end_heap):
            if elem[2] > min_cycle:
                break
            trace(f"Unschedule opIdx '{elem[0]}'")
            if self._free_memory_resources(elem):
                self._align_executors(elem[2])
            ready += self._unlock_new_ready_ops(elem)
            self.cycle_end_heap.erase(elem)
        self._distribute_ready_ops(ready)

    def _unlock_new_ready_ops(self, elem):
        """cpp:580-591 — isOriginalOp includes PREFETCHED/LOOP."""
        if elem[3] not in (ORIGINAL_OP, ORIGINAL_PREFETCHED_OP):
            return []
        if self.queue_type(elem[0])[0] not in COMPUTE_KINDS:
            return []
        return self._reduce_in_degree(elem[0])

    def _align_executors(self, cycle):
        """cpp:405-428 — the trace is unconditional per instance."""
        for q, pipeline in self.pipelines.items():
            for i in range(len(pipeline)):
                pipeline[i] = max(pipeline[i], cycle)
                name = KIND_NAME[q[0]] + (f"_{_chan(q[1])}" if q[0] == K_DMA_NN else "")
                trace(f"Aligning executor pipeline {name} = {pipeline[i]}")

    def _unscheduled_ops_on_queue(self, q):
        """cpp:539-548."""
        for elem in self.cycle_end_heap:
            if self._elem_queue(elem) == q:
                return False
        return True

    def _is_no_input_dep_compute_op(self, op):
        """cpp:499-509."""
        for d in self._deps_unordered(op):
            if not self.is_data_op[d] or self._deps_unordered(d):
                return False
        return True

    def _schedule_compute_ops(self):
        """cpp:1643-1904."""
        scheduled_ops = []
        buffers_to_allocate = set()
        compute_ops, no_input_dep = [], []
        for q in sorted(self.compute_op_order):
            queue = self.compute_op_order[q]
            if not queue:
                continue
            first = queue[0]
            trace(f"Next compute op: '{first}'")
            if first not in self.ready_compute:
                trace(f"Not ready {first}")
                continue
            if not self._unscheduled_ops_on_queue(q):
                continue
            if self._is_no_input_dep_compute_op(first):
                trace(f"Compute op '{first}' depends only on constants so added to lower prio queue")
                no_input_dep.append((first, q))
            else:
                compute_ops.append((first, q))

        to_schedule = []

        def select(ops):
            i = 0
            while i < len(ops):
                op = ops[i][0]
                buf_set = self._buffers_to_allocate_for_op(op) | set(buffers_to_allocate)
                trace(f"Try to schedule compute op: '{op}'")
                if not self._can_alloc_buffers(buf_set):
                    trace(f"Operation does not fit in memory: '{op}'")
                    i += 1
                    continue
                buffers_to_allocate.clear()
                buffers_to_allocate.update(buf_set)
                to_schedule.append(op)
                trace(f"Compute op to schedule: '{op}'")
                ops.pop(i)
            return ops

        select(compute_ops)
        if not compute_ops:
            select(no_input_dep)

        # schedule compute ops (cpp:1758-1765)
        erase = []
        for op in to_schedule:
            trace(f"Scheduling compute op: '{op}'")
            end = self._schedule_op(op, ORIGINAL_OP)
            self.ready_compute.discard(op)
            scheduled_ops.append((op, end))
            erase.append(op)
        for op in erase:
            q = self.queue_type(op)
            if self.compute_op_order.get(q):
                self.compute_op_order[q].remove(op)

        # prefetch data ops (cpp:1826-1852)
        if to_schedule:
            self._prefetch_ops(scheduled_ops, buffers_to_allocate)
            for b in sorted(buffers_to_allocate):  # BTreeSet<ValueId> order
                trace(f"5. Mark as alive '{self.buffer_label(b)}'")
                self.scan.handler.mark_as_alive(b)

        # find + schedule DMA ops (cpp:1860-1893)
        dma_to_schedule = []
        for r in sorted(self.ready_dma):
            buf_set = self._buffers_to_allocate_for_op(r) | buffers_to_allocate
            if not self._can_alloc_buffers(buf_set):
                continue
            buffers_to_allocate.clear()
            buffers_to_allocate |= buf_set
            dma_to_schedule.append(r)
        ready = []
        for op in dma_to_schedule:
            trace(f"Scheduling DMA op: '{op}'")
            end = self._schedule_op(op, ORIGINAL_OP)
            self.ready_dma.discard(op)
            scheduled_ops.append((op, end))
            ready += self._reduce_in_degree(op)
        self._distribute_ready_ops(ready)

        if dma_to_schedule:
            self._prefetch_ops(scheduled_ops, buffers_to_allocate)

        self._sort_and_allocate_buffers(buffers_to_allocate)

    def _schedule_op(self, op, op_type):
        """cpp:793-812."""
        dep_end = self._schedule_dependencies(op)
        trace(f"Scheduling op: '{op}'")
        q, mask, cycle = self._current_cycle_and_mask(op, dep_end)
        cost = self.execs[op].cost
        next_cycle = cycle + cost
        for i in mask:
            self.pipelines[q][i] = next_cycle
        self._push_to_cycle_begin_heap((op, cycle, next_cycle, op_type, mask, None))
        return next_cycle

    def _schedule_dependencies(self, op):
        """cpp:755-791 (WITH the spilled-read arm: a marked-alive buffer
        that is a dynamic spill schedules its spill-read DMA)."""
        for b in self._non_alive_used(op):
            trace(f"Mark as alive '{self.buffer_label(b)}'")
            self.scan.handler.mark_as_alive(b)
            if b in self.scan.handler.dynamic_spill:
                producer = self.buffer_producer.get(b)
                assert producer is not None, f"Failed to find buffer producer for '{b}'"
                self._schedule_spilled_op_buffer(producer, b)
        sorted_demand = {}
        for d in self._deps_unordered(op):
            if d in self.op_idx_end_cycle:
                continue
            assert d in self.ready_data
            _, _, cycle = self._current_cycle_and_mask(d)
            sorted_demand.setdefault(cycle, set()).add(d)
        for cycle in sorted(sorted_demand):
            for d in sorted(sorted_demand[cycle]):
                self._schedule_op(d, ORIGINAL_OP)
                self.ready_data.discard(d)
        return self._earliest_compute_begin_cycle(op)

    def _earliest_compute_begin_cycle(self, op):
        """cpp:1923-1937 — _opIdxEndCycleMap[] inserts 0 when absent;
        getUsedBuffers is the MUTATED list."""
        _, mask, earliest = self._current_cycle_and_mask(op)
        for b in self.op_used[op]:
            p = self.buffer_producer.get(b)
            if p is not None:
                earliest = max(self.op_idx_end_cycle.get(p, 0), earliest)
        return earliest

    # -- the prefetching arm (cpp:893-1108) -----------------------------------

    def _get_prefetch_candidates(self, last_op, last_level):
        """cpp:893-960."""
        limit = last_level + PREFETCHING_LEVEL_LIMIT
        candidates = {}
        for d in sorted(self.ready_data):
            if d > last_op:
                continue
            lvl = self.op_level[d]
            if lvl > limit:
                continue
            trace(f"Prefetch candidate: '{d}'")
            candidates.setdefault(lvl, set()).add(d)
        for buf in sorted(self.ready_spilled):
            s = self.ready_spilled[buf]
            if s > last_op:
                continue
            lvl = self._operation_level(s, True)
            if lvl > limit:
                continue
            if self.scan.handler.is_alive(buf):
                continue
            trace(f"Prefetch spill candidate: '{s}'")
            candidates.setdefault(lvl, set()).add(s)
        return candidates

    def _operation_level(self, op, spilled):
        """cpp:814-828."""
        if not spilled:
            return self.op_level[op]
        mn = INVALID
        for c in self.cons[op]:
            if c in self.op_idx_end_cycle:
                continue
            mn = min(mn, self.op_level[c])
        return mn

    def _get_prefetch_info(self, op):
        """cpp:962-985."""
        if op in self.ready_data:
            buffers = self._buffers_to_allocate_for_op(op)
            _, _, cycle = self._current_cycle_and_mask(op)
            return cycle, buffers
        if op not in self.spill_buffer_map:
            return 0, set()
        buffers = self.spill_buffer_map[op]
        cycle = 0
        for v in buffers:
            cycle = max(cycle, self._current_cycle_for_spill(v)[2])
        return cycle, buffers

    def _current_cycle_for_spill(self, buf):
        """getCurrentCycleAndExecutorInstanceMaskForSpill — the DDR channel."""
        q = (K_DMA_NN, 0)
        pipeline = self.pipelines[q]
        idx, cyc = 0, None
        for i, c in enumerate(pipeline):
            if cyc is None or c < cyc:
                idx, cyc = i, c
        return q, [idx], cyc

    def _execute_prefetch(self, op):
        """cpp:991-1012."""
        if op in self.ready_data:
            trace(f"Scheduling prefetch op: '{op}'")
            self._schedule_op(op, ORIGINAL_PREFETCHED_OP)
            self.ready_data.discard(op)
            return 1
        buffers = self._sort_used_buffers(set(self.spill_buffer_map[op]))
        for v in buffers:
            trace(f"Scheduling spill prefetch op: '{op}'")
            self.scan.handler.mark_as_alive(v)
            trace(f"Mark as alive '{self.buffer_label(v)}'")
            self._schedule_spilled_op_buffer(op, v)
        return len(buffers)

    def _schedule_spilled_op_buffer(self, op, buffer):
        """cpp:695-718."""
        q, mask, cycle = self._current_cycle_for_spill(buffer)
        trace(f"Scheduling spilled op:'{op}' at cycle {cycle}")
        del self.ready_spilled[buffer]
        if len(self.spill_buffer_map.get(op, ())) > 1:
            self.spill_buffer_map[op].discard(buffer)
        else:
            self.spill_buffer_map.pop(op, None)
        self.scan.handler.dynamic_spill.discard(buffer)
        cost = self._spilled_operation_cycle_cost(buffer)
        next_cycle = cycle + cost
        for i in mask:
            self.pipelines[q][i] = next_cycle
        self._push_to_cycle_begin_heap((op, cycle, next_cycle, IMPLICIT_SPILL_READ_OP, mask, buffer))
        return next_cycle

    def _spilled_operation_cycle_cost(self, buffer):
        """cpp:430-452 — the CMX_TO_CMX workaround pricing (unit at this
        boundary: spill_dma_cycle_cost's default)."""
        return 1

    def _prefetch_ops(self, scheduled_ops, buffers_to_allocate):
        """cpp:1015-1108."""
        alive_ops = set()
        for b in self.scan.handler.alive:
            p = self.buffer_producer.get(b)
            if p is None or not self.is_data_op[p]:
                continue
            alive_ops.add(p)
        alive_count = len(alive_ops)
        # cpp:1030 — `checked_cast<size_t>(barrierPerCluster*clusters) -
        # scheduledOps.size()` WRAPS when scheduledOps exceeds the barrier
        # count (size_t arithmetic; the huge wrapped value never gates)
        barrier_limit = (BARRIER_PER_CLUSTER - len(scheduled_ops)) & ((1 << 64) - 1)
        last_c = max((op for op, _ in scheduled_ops), default=-1)
        print(f"DBG prefetch entry: after-compute {last_c} alive_count {alive_count} "
              f"barrier_limit {barrier_limit} scheduled {len(scheduled_ops)} "
              f"alive_bufs {sorted(self.scan.handler.alive)}",
              file=sys.stderr)
        if barrier_limit <= alive_count:
            return
        last_op, last_cycle, last_level = 0, 0, 0
        for op, end in scheduled_ops:
            if self.execs[op].kind == K_DMA_NN:
                continue
            last_op = max(last_op, op)
            last_level = max(last_level, self.op_level[op])
            if self.execs[op].cost <= 1:
                continue
            last_cycle = max(last_cycle, end)
        candidates = self._get_prefetch_candidates(last_op, last_level)
        for lvl in sorted(candidates):
            for op in sorted(candidates[lvl]):
                cycle, op_buffers = self._get_prefetch_info(op)
                if not op_buffers:
                    trace(f"No buffers to allocate for: '{op}'")
                    continue
                if last_cycle != 0 and last_level + 1 < self.op_level[op] and cycle >= last_cycle:
                    print(f"DBG prefetch cand {op}: would-be-after-compute "
                          f"(lvl {self.op_level[op]} last_lvl {last_level} "
                          f"cycle {cycle} last_cycle {last_cycle})", file=sys.stderr)
                    return
                buf_set = set(op_buffers) | set(buffers_to_allocate)
                ok = self._can_alloc_buffers(buf_set)
                print(f"DBG prefetch cand {op}: can_alloc {ok} bufs {len(buf_set)} "
                      f"total {sum(self.scan.handler.size[b] for b in buf_set)}",
                      file=sys.stderr)
                if not ok:
                    return
                buffers_to_allocate.clear()
                buffers_to_allocate.update(buf_set)
                alive_count += self._execute_prefetch(op)
                if barrier_limit <= alive_count:
                    return


def _chan(qid):
    return {0: "DDR", 1: "CMX"}.get(qid % 3, "NOT_SPECIFIED")


CMX_TOTAL = 0x17FC00      # feasible_allocation.rs:88 CMX_AVAILABLE
CMX_RESERVED = 0x18000    # :84 CMX_RESERVED_HEAD


# ---------------------------------------------------------------------------
# PrefetchDataOps (prefetch_data_ops.cpp 1:1)
# ---------------------------------------------------------------------------

class PrefetchDataOps:
    def __init__(self, scheduled_ops, sched):
        """scheduled_ops: the ScheduledOp elems (op, begin, end, type, mask, spill)."""
        self.sched = sched
        self.scheduled_ops = scheduled_ops
        self.op_cost = {e[0]: e[2] - e[1] for e in scheduled_ops}
        self.data_ops = {e[0] for e in scheduled_ops
                         if sched.execs[e[0]].kind == K_DMA_NN and sched.is_data_op[e[0]]}
        self.compute_ops = {e[0] for e in scheduled_ops if sched.execs[e[0]].kind != K_DMA_NN}
        self.dma_count = sum(1 for e in scheduled_ops if sched.execs[e[0]].kind == K_DMA_NN)
        self.operation_cycles = {}
        self.prefetch_pipeline = []
        self.prefetch_pipeline_stalls = []
        self.executor_pipelines = {}
        self.prefetch_ops_defined = False
        self.deps = sched.deps
        self.cons = sched.cons

    def run(self):
        """enableDataOpPrefetching (:503-537)."""
        # pass 1
        self._perform_cycle_scheduling()
        print(f"DBG pass-1 prefetch FIFO: {self.prefetch_pipeline}", file=sys.stderr)
        print(f"DBG pass-1 compute DMA FIFO: {self.executor_pipelines.get(K_DMA_NN, [])}", file=sys.stderr)
        print(f"DBG pass-1 stalls: {self.prefetch_pipeline_stalls}", file=sys.stderr)
        self.prefetch_pipeline = self._create_data_op_pipeline()
        print(f"DBG merged data-op pipeline: {self.prefetch_pipeline}", file=sys.stderr)
        self.prefetch_ops_defined = True
        # pass 2
        self._perform_cycle_scheduling()
        return self._get_new_order()

    # :74-88 scheduleOp / :289-310 performCycleScheduling
    def _perform_cycle_scheduling(self):
        for e in self.scheduled_ops:
            if e[3] not in (ORIGINAL_OP, ORIGINAL_PREFETCHED_OP):
                continue
            op = e[0]
            if op in self.data_ops or (self.prefetch_ops_defined and op in self.operation_cycles):
                continue
            self._schedule_compute_operation(op)

    def _schedule_compute_operation(self, op):
        """(:262-286)"""
        target = self._schedule_dependencies_for_compute(op)
        cost = self.op_cost[op]
        if self.prefetch_ops_defined and self.sched.execs[op].kind != K_DMA_NN:
            self._prefetch_data_ops(target + cost)
            end = target + cost
            end = max(end, self._next_free(K_DMA_NN, False))
            target = end - cost
        self._schedule_op(op, target, cost, self.sched.execs[op].kind, False)

    def _schedule_dependencies_for_compute(self, op):
        """(:232-259)"""
        target = self._next_free(self.sched.execs[op].kind, False)
        for d in self.deps[op]:
            info = self.operation_cycles.get(d)
            if info:
                target = max(target, info[0] + info[1])
        print(f"DBG pdma: scheduleDepsForCompute op '{op}' target {target}", file=sys.stderr)
        for d in self.deps[op]:
            if d in self.operation_cycles:
                continue
            if self.prefetch_ops_defined or self.deps[d]:
                self._schedule_dma(d, target)
            else:
                self._schedule_prefetch_dma(d, target)
            info = self.operation_cycles[d]
            target = max(target, info[0] + info[1])
        return target

    def _next_free(self, kind, prefetch_fifo):
        # entries are (op, begin, cost)
        if prefetch_fifo:
            return (self.prefetch_pipeline[-1][1] + self.prefetch_pipeline[-1][2]
                    if self.prefetch_pipeline else 0)
        v = self.executor_pipelines.get(kind)
        return v[-1][1] + v[-1][2] if v else 0

    def _schedule_op(self, op, begin, cost, kind, prefetch_fifo):
        info = (begin, cost)
        if prefetch_fifo:
            self.prefetch_pipeline.append((op, begin, cost))
        else:
            self.executor_pipelines.setdefault(kind, []).append((op, begin, cost))
        self.operation_cycles[op] = info

    def _is_scheduled(self, op):
        return op in self.operation_cycles

    def _schedule_dma(self, op, optimal_end):
        """(:186-201)"""
        earliest = self._next_free(K_DMA_NN, False)
        dep_end = max((self.operation_cycles[d][0] + self.operation_cycles[d][1]
                       for d in self.deps[op] if d in self.operation_cycles), default=0)
        earliest = max(earliest, dep_end)
        cost = self.op_cost[op]
        if optimal_end != INVALID and optimal_end >= cost:
            earliest = max(earliest, optimal_end - cost)
        print(f"DBG pdma: scheduleDMA op '{op}' earliest {earliest} optimal {optimal_end} cost {cost}",
              file=sys.stderr)
        self._schedule_op(op, earliest, cost, K_DMA_NN, False)

    def _schedule_prefetch_dma(self, op, optimal_end):
        """(:157-184)"""
        earliest = self._next_free(K_DMA_NN, True)
        cost = self.op_cost[op]
        end = earliest + cost
        print(f"DBG pdma: schedulePrefetchDMA op '{op}' earliest {earliest} optimal {optimal_end} cost {cost} end {end}",
              file=sys.stderr)
        if end < optimal_end:
            self.prefetch_pipeline_stalls.append((None, earliest, optimal_end - cost - earliest))
            end = optimal_end
        elif end > optimal_end:
            if self.prefetch_pipeline_stalls:
                self._reduce_stalls(end - optimal_end)
            end = max(cost, optimal_end)
        self._schedule_op(op, end - cost, cost, K_DMA_NN, True)

    def _reduce_stalls(self, target):
        """(:125-158) — the wrap/erase semantics (the gqa14 note)."""
        freed = 0
        last = len(self.prefetch_pipeline_stalls)
        while last > 0 and freed < target:
            last -= 1
            freed += self.prefetch_pipeline_stalls[last][2]
        freed = min(freed, target)
        trace(f"Need to get back '{target}' cycles, can get '{freed}'")
        work = list(self.prefetch_pipeline_stalls)
        range_end = INVALID
        i = len(work)
        budget = 2 * len(work) + 1
        guard = 0
        while i > last:
            guard += 1
            assert guard <= budget
            idx = i - 1
            range_begin = work[idx][1] + work[idx][2]
            self._update_prefetch_pipeline(range_begin, range_end, freed)
            range_end = work[idx][1]
            cost = work[idx][2]
            freed = (freed - cost) & ((1 << 64) - 1)  # the C++ wrap
            if freed >= cost:
                work.pop(idx)
                i -= 1
        self.prefetch_pipeline_stalls = work

    def _update_prefetch_pipeline(self, from_cycle, to_cycle, adjust):
        """(:96-120)."""
        trace(f"updatePrefetchPipeline from '{from_cycle}' to '{to_cycle}' cycles '{adjust}'")
        for j in range(len(self.prefetch_pipeline) - 1, -1, -1):
            op, b, c = self.prefetch_pipeline[j]
            if b + c > to_cycle:
                continue
            if b < from_cycle:
                break
            trace(f"adjusting cycle from '{b}' to '{(b - adjust) & ((1 << 64) - 1)}'")
            self.prefetch_pipeline[j] = (op, (b - adjust) & ((1 << 64) - 1), c)

    def _prefetch_data_ops(self, target):
        """(:203-229)"""
        i = 0
        pp = list(self.prefetch_pipeline)
        removed = 0
        while i < len(pp):
            op = pp[i][0]
            deps = self.deps[op]
            if not all(d in self.operation_cycles for d in deps):
                i += 1
                continue
            if self._is_scheduled(op):
                pp.pop(i)
                continue
            if pp[i][1] > target:
                break
            self._schedule_dma(op, INVALID)
            pp.pop(i)
        self.prefetch_pipeline = pp

    def _create_data_op_pipeline(self):
        """(:313-367) — the reverse merge of the two FIFOs."""
        out = []
        compute_fifo = list(self.executor_pipelines.get(K_DMA_NN, []))
        dma_idx, prefetch_idx = len(compute_fifo), len(self.prefetch_pipeline)
        dma_fifo_rev = INVALID
        while dma_idx > 0 or prefetch_idx > 0:
            dma_begin = INVALID
            if dma_idx > 0:
                entry = compute_fifo[dma_idx - 1]
                if entry[0] not in self.data_ops:
                    dma_idx -= 1
                    continue
                dma_begin = entry[1] + entry[2]
            prefetch_begin = INVALID
            if prefetch_idx > 0:
                prefetch_begin = self.prefetch_pipeline[prefetch_idx - 1][1]
            if dma_idx == 0 or prefetch_begin >= dma_begin:
                entry = self.prefetch_pipeline[prefetch_idx - 1]
                end = min(dma_fifo_rev, entry[1] + entry[2]) if dma_fifo_rev != INVALID else entry[1] + entry[2]
                end = max(end, entry[2])
                out.append((entry[0], end - entry[2], entry[2]))
                prefetch_idx -= 1
            else:
                entry = compute_fifo[dma_idx - 1]
                end = min(dma_fifo_rev, entry[1] + entry[2]) if dma_fifo_rev != INVALID else entry[1] + entry[2]
                end = max(end, entry[2])
                out.append((entry[0], end - entry[2], entry[2]))
                dma_idx -= 1
            dma_fifo_rev = out[-1][1]
        out.reverse()
        self.operation_cycles = {}
        self.executor_pipelines = {}
        return out

    def _sorted_key(self, c):
        # sortOps (:370-392): begin, DMA-first, end, op idx — the two
        # non-DMA kinds are NOT ordered against each other
        op, begin, cost, kind = c
        kind_rank = 0 if kind == K_DMA_NN else 1
        return (begin, kind_rank, begin + cost, op)

    def _get_new_order(self):
        """(:394-476)."""
        data, compute = [], []
        for op, (begin, cost) in self.operation_cycles.items():
            entry = (op, begin, cost, self.sched.execs[op].kind)
            (data if op in self.data_ops else compute).append(entry)
        data.sort(key=self._sorted_key)
        compute.sort(key=self._sorted_key)
        order = []
        scheduled = set()
        ci = 0
        guard = 0
        while data or ci < len(compute):
            guard += 1
            assert guard < 10_000_000
            if not data:
                e = compute[ci]
                ci += 1
                order.append(e)
                scheduled.add(e[0])
                continue
            if ci >= len(compute):
                e = data.pop(0)
                order.append(e)
                scheduled.add(e[0])
                continue
            # getNextComputeCycleBegin (:422-441)
            next_begin = INVALID
            t, count = ci, 0
            while t < len(compute) and count < 2:
                if compute[t][0] in self.compute_ops:
                    count += 1
                next_begin = compute[t][1]
                t += 1
            di = 0
            while di < len(data):
                if data[di][1] >= next_begin:
                    break
                op = data[di][0]
                if not all(d in scheduled for d in self.deps[op]):
                    di += 1
                    continue
                e = data.pop(di)
                order.append(e)
                scheduled.add(e[0])
            e = compute[ci]
            ci += 1
            order.append(e)
            scheduled.add(e[0])
        return [e[0] for e in order]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    sys.setrecursionlimit(200_000)  # deep dep/recursion chains (C++ is unbounded)
    path = sys.argv[1]
    max_rounds = None
    if "--max-rounds" in sys.argv:
        max_rounds = int(sys.argv[sys.argv.index("--max-rounds") + 1])
    runs = parse_dump(path)
    # the dump APPENDS per walk; the last two RUN sections are the latest
    # walk's run1+run2
    if len(runs) > 2:
        runs = runs[-2:]
    assert len(runs) == 2, f"expected run1+run2 sections, got {len(runs)}"
    run1, run2 = runs
    n = len(run1["execs"])
    print(f"# transcript over {n} execs (run1) / {len(run2['execs'])} (run2)",
          file=sys.stderr)

    trace("Feasible Memory Scheduler init()")
    sched = Scheduler(run1, dma_count=1, dump_bufs=run1["bufs"])
    if max_rounds:
        # a bounded head verification run
        guard = 0
        while sched.output_ops and guard < max_rounds:
            guard += 1
            if len(sched.cycle_begin_heap):
                trace("0. MOVE FROM CYCLE BEGIN TO CYCLE END HEAP")
                sched._move_from_cycle_begin_to_cycle_end_heap()
            else:
                trace("1. UNSCHEDULE OPS FROM CYCLE END HEAP")
                sched._unschedule_all_completing_ops()
                trace("2. SCHEDULE OPS TO CYCLE BEGIN HEAP")
                sched._schedule_compute_ops()
        print(f"# bounded at {guard} rounds; head order: "
              f"{[e[0] for e in sched.scheduled_ops[:12]]}", file=sys.stderr)
        return

    sched.scheduling_loop()
    # generateSchedule (:2556-2585): the returned schedule is SORTED by
    # (cycleBegin, cycleEnd, opIdx) — the SCHEDULING order and the sorted
    # order are DIFFERENT lists, and everything downstream (the linearize,
    # PrefetchDataOps' pass-1 walk) consumes the sorted one. The r26 fix:
    # the transcript used to walk the scheduling order, which diverged
    # from our (faithful) Rust from pass-1 op '2' onward.
    sched.scheduled_ops.sort(key=lambda e: (e[1], e[2], e[0]))
    order1 = [e[0] for e in sched.scheduled_ops]
    print(f"# run-1 sorted schedule: {len(order1)} ops", file=sys.stderr)
    print(f"# run-1 sorted head: {order1[:12]}", file=sys.stderr)

    # linearizeScheduledComputeOps (:621-638): serial deps between
    # consecutive same-kind compute ops in the SORTED schedule. NOTE
    # (r26): the C++ reads schedOp.queueType.execKind — the ENTRY's queue
    # type, which for spill entries is DMA_NN (populateScheduledOps
    # cpp:2322-2327) even though the op's own kind is compute. The spill
    # entries are therefore SKIPPED by isComputeExecutorKind; using the
    # op's dump kind (as this transcript once did) processed the spill
    # entries too and fabricated serial deps the C++ does not add.
    prev = {}
    for e in sched.scheduled_ops:
        op = e[0]
        if e[3] in (IMPLICIT_SPILL_WRITE_OP, IMPLICIT_SPILL_READ_OP):
            continue  # the entry's queueType.execKind is DMA_NN
        kind = sched.execs[op].kind
        if kind not in COMPUTE_KINDS:
            continue
        if kind in prev and prev[kind] not in sched.deps[op]:
            sched.deps[op].append(prev[kind])
            # consumers bookkeeping for the re-derived dep
            sched.cons[prev[kind]].append(op)
        prev[kind] = op

    # PrefetchDataOps over run-1's schedule
    pd = PrefetchDataOps(sched.scheduled_ops, sched)
    new_order = pd.run()
    print(f"# prefetch new order (run-1 indices): {len(new_order)} ops",
          file=sys.stderr)
    print(f"# prefetch head: {new_order[:12]}", file=sys.stderr)

    # the ground-truth reorder check: our own walk's ZDEC13 banner (no
    # loc mapping) — `--ours-trace <path>`
    if "--ours-trace" in sys.argv:
        ours = banner_check(sys.argv[sys.argv.index("--ours-trace") + 1])
        if ours is not None:
            match = ours == new_order
            print(f"# BANNER REORDER VERDICT: {'MATCH' if match else 'DIVERGENT'}"
                  f" (ours {len(ours)} ops, transcript {len(new_order)})",
                  file=sys.stderr)
            if not match:
                for i, (a, b) in enumerate(zip(ours, new_order)):
                    if a != b:
                        print(f"#   first divergence at {i}: ours {a} trn {b}",
                              file=sys.stderr)
                        break

    # verify against the DUMPED run-2 (our Rust's own PrefetchDataOps):
    # run-2's execs are the SAME ops in the new IR order. The loc mapping
    # is OCCURRENCE-INDEXED: 1,046 loc classes carry duplicates on LFM
    # (4,334 extra execs — the .conv_in/.concat_out chains), so a plain
    # loc->idx map is lossy and once misreported DIVERGENT on an
    # otherwise-identical pair (the r26 finding). The reorder preserves
    # the within-class order, so the i-th run-1 exec of a loc maps to
    # the i-th run-2 exec of the same loc.
    from collections import defaultdict
    run1_by_loc = defaultdict(list)
    for i, e in enumerate(run1["execs"]):
        run1_by_loc[e.loc].append(i)
    run2_occ = defaultdict(int)
    dumped_order = []
    for e in run2["execs"]:
        occ = run2_occ[e.loc]
        run2_occ[e.loc] = occ + 1
        idxs = run1_by_loc.get(e.loc, [])
        dumped_order.append(idxs[occ] if occ < len(idxs) else None)
    if None in dumped_order:
        print("# WARNING: run-2 carries locs absent from run-1 (spill products?)",
              file=sys.stderr)
    else:
        match = new_order == dumped_order
        dup_classes = sum(1 for idxs in run1_by_loc.values() if len(idxs) > 1)
        approx = " APPROXIMATE (loc collisions: " \
                 f"{dup_classes} classes)" if dup_classes else ""
        print(f"# PREFETCH-REORDER VERDICT{approx}: "
              f"{'MATCH' if match else 'DIVERGENT'} "
              f"(transcript {new_order[:12]} vs dumped {dumped_order[:12]})",
              file=sys.stderr)
        if not match:
            for i, (a, b) in enumerate(zip(new_order, dumped_order)):
                if a != b:
                    print(f"#   first divergence at {i}: transcript {a} vs ours {b}",
                          file=sys.stderr)
                    break

    # run 2 over the run-2 section (the dumped post-reorder state)
    trace("Feasible Memory Scheduler init()")
    sched2 = Scheduler(run2, dma_count=1, dump_bufs=run2["bufs"])
    sched2.scheduling_loop()
    # generateSchedule's sort (:2563-2582) — run 2 returns the same form
    sched2.scheduled_ops.sort(key=lambda e: (e[1], e[2], e[0]))
    order2 = [e[0] for e in sched2.scheduled_ops]
    print(f"# run-2 sorted schedule: {len(order2)} ops", file=sys.stderr)
    print(f"# run-2 sorted head: {order2[:12]}", file=sys.stderr)
    print(f"# THE TRANSCRIPT'S FINAL EXEC ORDER: {order2}", file=sys.stderr)


def banner_check(trace_path):
    """The ZDEC13 'prefetch new order' banner in our own trace is the
    ground-truth reorder (no loc mapping) — compare against it when the
    walk's trace is available: `--ours-trace <path>`."""
    ours = None
    with open(trace_path) as f:
        for line in f:
            if line.startswith("=== ZDEC13: prefetch new order"):
                m = re.match(r"=== ZDEC13: prefetch new order \(run-1 indices\): (\[.*\]) ===",
                             line.strip())
                ours = ast.literal_eval(m.group(1))
                break
    if ours is None:
        print(f"# BANNER CHECK: no new-order banner in {trace_path}", file=sys.stderr)
        return
    return ours


if __name__ == "__main__":
    main()
