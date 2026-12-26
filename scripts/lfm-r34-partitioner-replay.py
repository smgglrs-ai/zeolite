#!/usr/bin/env python3
"""LFM round 34 — the partitioner replay over our own sched trace.

Replays run-2 of the FeasibleMemoryScheduler trace (ZDEC13_SCHED_TRACE)
through a 1:1 Python re-derivation of the Partitioner (partitioner.cpp),
checking every `Allocated buf#N at A size S` line: the replay's
chooseMinimalGap(S, 64, Up) must return A. The first mismatch localizes
the scan-state divergence — the trace's own free/alloc sequence is the
input, so a mismatch means the trace's stream and the partitioner
arithmetic disagree (i.e., our Rust's partitioner state carries
something the trace doesn't show, or the free set is mis-modeled).

The free model: `Mark buffer as dead, 'buf#N'` adds N to the pending
set; `Free non alive buffers` runs freeDeadRanges (free every pending
buffer's last-known range). `Mark dynamically spilled buffer as dead`
also marks dead. The spill-write arm's handler-deallocate (no
partitioner free) is NOT a trace event by itself.
"""
import re
import sys

RUN2 = 218_703


class P:
    def __init__(self, total):
        self.gaps = [(0, total)]
        self.total = total

    def alloc(self, size, alignment=64):
        # chooseMinimalGap, Direction::Up
        if not self.gaps:
            return None
        n = len(self.gaps)
        best = None
        best_size = None
        for i in range(n - 1):
            g = self.gaps[i]
            a = self.addr_from_gap(g, size, alignment)
            if a is not None and (best_size is None or g[1] - g[0] < best_size):
                best, best_size = i, g[1] - g[0]
        if best is None:
            g = self.gaps[n - 1]
            if self.addr_from_gap(g, size, alignment) is not None:
                best = n - 1
        if best is None:
            return None
        a = self.addr_from_gap(self.gaps[best], size, alignment)
        self.use_gap(best, a, size)
        return a

    @staticmethod
    def addr_from_gap(g, size, alignment):
        begin, end = g
        if end - begin < size:
            return None
        a = (begin + alignment - 1) // alignment * alignment
        if a + size > end:
            return None
        return a

    def use_gap(self, i, a, size):
        begin, end = self.gaps[i]
        left = a - begin
        right = end - (a + size)
        if left == 0 and right == 0:
            del self.gaps[i]
        elif left > 0 and right == 0:
            self.gaps[i] = (begin, a)
        elif left == 0 and right > 0:
            self.gaps[i] = (a + size, end)
        else:
            self.gaps[i] = (a + size, end)
            self.gaps.insert(i, (begin, a))

    def alloc_fixed(self, addr, size):
        # partitioner.cpp:83-128 allocFixed — the client is certain the
        # range at addr is free
        end = addr + size
        for i, (b, e) in enumerate(self.gaps):
            if b == addr:
                if e - b == size:
                    del self.gaps[i]
                else:
                    self.gaps[i] = (addr + size, e)
                return
            if b < addr < e:
                assert e >= end
                tail = e - end
                if tail == 0:
                    self.gaps[i] = (b, addr)
                else:
                    self.gaps[i] = (end, e)
                    self.gaps.insert(i, (b, addr))
                return
        raise AssertionError(f"alloc_fixed {addr:#x}+{size:#x} not in a gap")

    def free(self, addr, size):
        end = addr + size
        if not self.gaps:
            self.gaps.append((addr, end))
            return
        first = self.gaps[0]
        if end == first[0]:
            self.gaps[0] = (addr, first[1])
            return
        if end < first[0]:
            self.gaps.insert(0, (addr, end))
            return
        for i in range(len(self.gaps) - 1):
            gap, nxt = self.gaps[i], self.gaps[i + 1]
            if addr >= gap[1]:
                if end <= nxt[0]:
                    if addr == gap[1]:
                        if end == nxt[0]:
                            self.gaps[i] = (gap[0], end + (nxt[1] - nxt[0]))
                            del self.gaps[i + 1]
                        else:
                            self.gaps[i] = (gap[0], end)
                    elif end == nxt[0]:
                        self.gaps[i + 1] = (addr, nxt[1])
                    else:
                        self.gaps.insert(i + 1, (addr, end))
                    return
        last = self.gaps[-1]
        if end < last[0]:
            self.gaps.insert(len(self.gaps) - 1, (addr, end))
        elif end == last[0]:
            self.gaps[-1] = (addr, last[1])
        elif addr == last[1]:
            self.gaps[-1] = (last[0], end)
        else:
            self.gaps.append((addr, end))


def main():
    path = sys.argv[1]
    total = int(sys.argv[2], 0) if len(sys.argv) > 2 else 1_471_472
    stop_at = int(sys.argv[3]) if len(sys.argv) > 3 else None
    lines = open(path, errors="replace").read().splitlines()
    p = P(total)
    # LinearScan::with_reserved — the reserved CMX head [0, 0x18000)
    # (CMXStackFramesReserveMem + CMX_METADATA_SIZE, feasible_allocation.rs:584)
    p.alloc_fixed(0, 0x18000)
    # the swizzled classes' address alignment:
    # getAddressAlignmentForSwizzling(key=5, NPU40XX) = 16384 * 2 = 32768
    # (swizzling_utils.cpp:26-38). The key-5 shapes on this graph (the
    # ref FA-exit swizzlingKey rows): the seven below.
    SWIZZLED = {
        "1x16x8x128xf16", "1x16x2x128xf16", "1x16x2x1024xf16", "1x16x2x384xf16",
        "1x16x2x192xf16", "32x1x1x4xsi32", "32x16x1x1xf16",
    }
    alloc_re = re.compile(r"^Allocated 'buf#(\d+)<[^>]*>' at (\d+) size (\d+)$")
    dead_re = re.compile(r"^Mark (?:dynamally spilled )?buffer as dead, 'buf#(\d+)<".replace("dynamally", "dynamically"))
    pending = set()
    last_range = {}
    mismatches = 0
    checked = 0
    for i, line in enumerate(lines[RUN2 - 1:], start=RUN2):
        if stop_at and i > stop_at:
            break
    pending = set()
    last_range = {}
    live_list = []  # _liveRanges: the ordered alloc list, swap-and-pop removal
    mismatches = 0
    checked = 0
    for i, line in enumerate(lines[RUN2 - 1:], start=RUN2):
        if stop_at and i > stop_at:
            break
        m = alloc_re.match(line)
        if m:
            buf, addr, size = int(m.group(1)), int(m.group(2)), int(m.group(3))
            shape = line.split("<", 1)[1].split(">")[0]
            align = 32768 if shape in SWIZZLED else 64
            mine = p.alloc(size, align)
            sig = sum(e - b for b, e in p.gaps)
            print(f"alloc {mine} {size} gs {len(p.gaps)} {sig}")
            checked += 1
            if mine != addr:
                mismatches += 1
                print(f"MISMATCH line {i}: trace buf#{buf} at {addr} size {size}, replay says {mine}")
                if mismatches >= 5:
                    print(f"... stopping after 5 mismatches ({checked} checked)")
                    return
            last_range[buf] = (addr, size)
            live_list.append(buf)
            continue
        m = dead_re.match(line)
        if m:
            pending.add(int(m.group(1)))
            continue
        if line == "Free non alive buffers":
            # freeDeadRanges: back-to-front over _liveRanges, swap-and-pop
            i_lr = len(live_list) - 1
            while i_lr >= 0:
                buf = live_list[i_lr]
                if buf in pending:
                    a, s = last_range[buf]
                    p.free(a, s)
                    sig = sum(e - b for b, e in p.gaps)
                    print(f"free {a} {s} gs {len(p.gaps)} {sig}")
                    live_list[i_lr] = live_list[-1]
                    live_list.pop()
                    pending.discard(buf)
                    # the swapped-in element (from the end) was already
                    # checked — do NOT recheck: continue downward from
                    # the (now unchanged) index? No: the C++ iterates a
                    # shrinking range downward; after a pop the element
                    # that moved into i_lr came from the END (already
                    # visited), so i_lr decrements.
                    i_lr -= 1
                else:
                    i_lr -= 1
            # anything left in pending wasn't in live_list (spill paths)
            pending.clear()
    print(f"checked {checked} allocations, {mismatches} mismatches")


if __name__ == "__main__":
    main()
