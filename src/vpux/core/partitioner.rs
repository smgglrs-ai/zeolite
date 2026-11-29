//! Partitioner — 1:1 translation of
//! npu_compiler `src/vpux_compiler/src/utils/partitioner.cpp` (345 l) +
//! `include/vpux/compiler/utils/partitioner.hpp`.
//!
//! Finds and allocates unused portions of a contiguous memory array;
//! returns them after use. The gap list is kept sorted by begin address.

use crate::vpux_utils::numeric::align_val_up;

/// vpux::AddressType (partitioner.hpp:28).
pub type AddressType = u64;

/// partitioner.hpp:29.
pub const INVALID_ADDRESS: AddressType = u64::MAX;

/// partitioner.hpp:32 Direction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Direction {
    Up,
    Down,
}

/// partitioner.hpp:34-40 Gap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gap {
    pub begin: AddressType,
    pub end: AddressType,
}

impl Gap {
    pub fn size(&self) -> AddressType {
        debug_assert!(self.end > self.begin);
        self.end - self.begin
    }
}

/// partitioner.hpp:42 Partitioner.
#[derive(Clone, Debug)]
pub struct Partitioner {
    gaps: Vec<Gap>,
    total_size: AddressType,
}

impl Partitioner {
    /// partitioner.cpp:69-72.
    pub fn new(total_size: AddressType) -> Partitioner {
        assert!(total_size > 0);
        Partitioner {
            gaps: vec![Gap {
                begin: 0,
                end: total_size,
            }],
            total_size,
        }
    }

    /// partitioner.cpp:332-345 intersects.
    pub fn intersects(
        addr1: AddressType,
        size1: AddressType,
        addr2: AddressType,
        size2: AddressType,
    ) -> bool {
        let end1 = addr1 + size1;
        let end2 = addr2 + size2;
        let in_range =
            |begin: AddressType, end: AddressType, val: AddressType| val >= begin && val < end;
        in_range(addr1, end1, addr2)
            || in_range(addr1, end1, end2 - 1)
            || in_range(addr2, end2, addr1)
            || in_range(addr2, end2, end1 - 1)
    }

    /// partitioner.cpp:74-81 alloc.
    pub fn alloc(
        &mut self,
        size: AddressType,
        alignment: AddressType,
        dir: Direction,
    ) -> AddressType {
        assert!(size > 0);
        assert!(alignment > 0);
        self.choose_minimal_gap(size, alignment, dir)
    }

    /// partitioner.cpp:83-128 allocFixed — the client is certain the range
    /// at `addr` is free.
    pub fn alloc_fixed(&mut self, addr: AddressType, size: AddressType) {
        assert!(addr != INVALID_ADDRESS);
        assert!(size > 0);
        assert!(addr + size <= self.total_size);
        assert!(!self.gaps.is_empty());

        // lower_bound by gap.begin
        let it = self.gaps.partition_point(|g| g.begin < addr);

        if it != self.gaps.len() && self.gaps[it].begin == addr {
            // :97-105 — exact-begin gap
            let elem_size = self.gaps[it].size();
            assert!(elem_size >= size, "client is aware of this demand");
            if elem_size == size {
                self.gaps.remove(it);
            } else {
                self.gaps[it].begin += size;
            }
        } else {
            // :106-127 — the gap containing addr is the previous one
            assert!(it != 0);
            let it = it - 1;
            let end = addr + size;
            assert!(self.gaps[it].begin < addr);
            assert!(self.gaps[it].end >= end);

            if self.gaps[it].end == end {
                self.gaps[it].end = addr;
            } else {
                let tail_size = self.gaps[it].end - end;
                assert!(tail_size > 0);
                self.gaps[it].end = addr;
                self.gaps.insert(
                    it + 1,
                    Gap {
                        begin: end,
                        end: end + tail_size,
                    },
                );
            }
        }
    }

    /// partitioner.cpp:130-203 free — return a range, merging with
    /// adjacent gaps.
    pub fn free(&mut self, addr: AddressType, size: AddressType) {
        assert!(addr != INVALID_ADDRESS);
        assert!(size > 0);

        let end = addr + size;
        if self.gaps.is_empty() {
            // :139-142
            self.gaps.push(Gap { begin: addr, end });
            return;
        }

        let prepend = |gap: &mut Gap, size: AddressType| {
            debug_assert!(gap.begin >= size);
            gap.begin -= size;
        };
        let append = |gap: &mut Gap, size: AddressType| {
            gap.end += size;
        };

        // :160-167 — before the first gap
        {
            let first_gap = self.gaps[0];
            if end == first_gap.begin {
                prepend(&mut self.gaps[0], size);
                return;
            } else if end < first_gap.begin {
                self.gaps.insert(0, Gap { begin: addr, end });
                return;
            }
        }

        // :169-191 — between gaps
        for i in 0..self.gaps.len() - 1 {
            let gap = self.gaps[i];
            let next_gap = self.gaps[i + 1];

            if addr >= gap.end {
                if end <= next_gap.begin {
                    if addr == gap.end {
                        if end == next_gap.begin {
                            // merge all three
                            append(&mut self.gaps[i], size + next_gap.size());
                            self.gaps.remove(i + 1);
                        } else {
                            append(&mut self.gaps[i], size);
                        }
                    } else if end == next_gap.begin {
                        prepend(&mut self.gaps[i + 1], size);
                    } else {
                        self.gaps.insert(i + 1, Gap { begin: addr, end });
                    }
                    return;
                }
            }
        }

        // :193-202 — the last gap / after it
        let last = self.gaps.len() - 1;
        let last_gap = self.gaps[last];
        if end < last_gap.begin {
            self.gaps.insert(last, Gap { begin: addr, end });
        } else if end == last_gap.begin {
            prepend(&mut self.gaps[last], size);
        } else if addr == last_gap.end {
            append(&mut self.gaps[last], size);
        } else {
            self.gaps.push(Gap { begin: addr, end });
        }
    }

    /// partitioner.cpp:205-209.
    pub fn total_size(&self) -> AddressType {
        self.total_size
    }

    /// partitioner.cpp:211-215.
    pub fn total_free_size(&self) -> AddressType {
        self.gaps.iter().map(|g| g.size()).sum()
    }

    /// partitioner.cpp:217-219 — NOT used by chooseMinimalGap's tie-break
    /// (that uses minGapSize), this is the query API.
    pub fn max_free_size(&self) -> AddressType {
        self.gaps.iter().map(|g| g.size()).max().unwrap_or(0)
    }

    pub fn gaps(&self) -> &[Gap] {
        &self.gaps
    }

    /// partitioner.cpp:217-249 getAddrFromGap.
    fn get_addr_from_gap(
        &self,
        pos: usize,
        size: AddressType,
        alignment: AddressType,
        dir: Direction,
    ) -> AddressType {
        let g = &self.gaps[pos];

        if g.size() < size {
            return INVALID_ADDRESS;
        }

        if dir == Direction::Up {
            let aligned_begin = align_val_up(g.begin, alignment).expect("alignment > 0 asserted");
            if aligned_begin + size > g.end {
                return INVALID_ADDRESS;
            }
            aligned_begin
        } else {
            let mut aligned_begin =
                align_val_up(g.end - size, alignment).expect("alignment > 0 asserted");
            if aligned_begin + size > g.end {
                if g.begin + alignment > aligned_begin {
                    return INVALID_ADDRESS;
                }
                aligned_begin -= alignment;
            }
            if aligned_begin + size > g.end {
                return INVALID_ADDRESS;
            }
            aligned_begin
        }
    }

    /// partitioner.cpp:251-273 useGap.
    fn use_gap(
        &mut self,
        pos: usize,
        aligned_begin: AddressType,
        size: AddressType,
    ) -> AddressType {
        let g = self.gaps[pos];
        assert!(aligned_begin >= g.begin);
        assert!(aligned_begin + size <= g.end);

        let new_gap_left = aligned_begin - g.begin;
        let new_gap_right = g.end - (aligned_begin + size);

        if new_gap_left == 0 && new_gap_right == 0 {
            // alloc fits exactly
            self.gaps.remove(pos);
        } else if new_gap_left > 0 && new_gap_right == 0 {
            self.gaps[pos].end = aligned_begin;
        } else if new_gap_left == 0 && new_gap_right > 0 {
            self.gaps[pos].begin = aligned_begin + size;
        } else {
            // add new gap
            let orig_begin = g.begin;
            self.gaps[pos].begin = aligned_begin + size;
            self.gaps.insert(
                pos,
                Gap {
                    begin: orig_begin,
                    end: aligned_begin,
                },
            );
        }

        aligned_begin
    }

    /// partitioner.cpp:275-330 chooseMinimalGap — best-fit over the gaps;
    /// the last gap in the scan direction has the LOWEST priority and is
    /// only used if no other gap fits.
    fn choose_minimal_gap(
        &mut self,
        size: AddressType,
        alignment: AddressType,
        dir: Direction,
    ) -> AddressType {
        if self.gaps.is_empty() {
            return INVALID_ADDRESS;
        }

        let num_gaps = self.gaps.len();
        let mut min_gap_ind: Option<usize> = None;
        let mut min_gap_size = AddressType::MAX;

        if dir == Direction::Up {
            // :288-304 — scan all but the last, then the last as fallback
            for i in 0..num_gaps - 1 {
                let aligned_begin = self.get_addr_from_gap(i, size, alignment, dir);
                if aligned_begin != INVALID_ADDRESS && self.gaps[i].size() < min_gap_size {
                    min_gap_ind = Some(i);
                    min_gap_size = self.gaps[i].size();
                }
            }
            if min_gap_ind.is_none()
                && self.get_addr_from_gap(num_gaps - 1, size, alignment, dir) != INVALID_ADDRESS
            {
                min_gap_ind = Some(num_gaps - 1);
            }
        } else {
            // :305-322
            for i in (1..num_gaps).rev() {
                let aligned_begin = self.get_addr_from_gap(i, size, alignment, dir);
                if aligned_begin != INVALID_ADDRESS && self.gaps[i].size() < min_gap_size {
                    min_gap_ind = Some(i);
                    min_gap_size = self.gaps[i].size();
                }
            }
            if min_gap_ind.is_none()
                && self.get_addr_from_gap(0, size, alignment, dir) != INVALID_ADDRESS
            {
                min_gap_ind = Some(0);
            }
        }

        if let Some(ind) = min_gap_ind {
            let aligned_begin = self.get_addr_from_gap(ind, size, alignment, dir);
            return self.use_gap(ind, aligned_begin, size);
        }

        INVALID_ADDRESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_alloc_free() {
        let mut p = Partitioner::new(1024);
        let a = p.alloc(100, 1, Direction::Up);
        assert_eq!(a, 0);
        assert_eq!(p.total_free_size(), 924);
        p.free(a, 100);
        assert_eq!(p.total_free_size(), 1024);
        assert_eq!(p.gaps().len(), 1);
    }

    #[test]
    fn best_fit_and_merge() {
        let mut p = Partitioner::new(1024);
        let a = p.alloc(100, 1, Direction::Up); // [0,100)
        let b = p.alloc(100, 1, Direction::Up); // [100,200)
        let c = p.alloc(100, 1, Direction::Up); // [200,300)
        let _ = c;
        p.free(a, 100); // gap [0,100)
        p.free(c, 100); // gap [200,300) — no merge with [0,100) (b alive)
        assert_eq!(p.gaps().len(), 2);
        // best-fit: 50 fits both gaps; picks the smaller (equal here ->
        // first scanned = [0,100))
        let d = p.alloc(50, 1, Direction::Up);
        assert_eq!(d, 0);
        // freeing b merges all three regions back into one gap
        p.free(b, 100);
        p.free(d, 50);
        assert_eq!(p.gaps().len(), 1);
        assert_eq!(p.total_free_size(), 1024);
    }

    #[test]
    fn alignment() {
        let mut p = Partitioner::new(1024);
        p.alloc(33, 1, Direction::Up);
        let b = p.alloc(8, 64, Direction::Up);
        assert_eq!(b, 64); // 33..64 skipped, aligned up
    }

    #[test]
    fn down_direction() {
        let mut p = Partitioner::new(1024);
        let a = p.alloc(100, 1, Direction::Down);
        assert_eq!(a, 924); // from the top
                            // the last gap (index 0, the [0,924) one) has lowest priority in
                            // Down direction — a second alloc also lands at the top
        let b = p.alloc(24, 1, Direction::Down);
        assert_eq!(b, 900);
    }

    #[test]
    fn alloc_fixed() {
        let mut p = Partitioner::new(1024);
        p.alloc_fixed(100, 50);
        assert_eq!(p.gaps().len(), 2); // [0,100) and [150,1024)
        p.alloc_fixed(0, 100);
        p.alloc_fixed(150, 874);
        assert_eq!(p.gaps().len(), 0);
        assert_eq!(p.total_free_size(), 0);
    }

    #[test]
    fn exhaustion() {
        let mut p = Partitioner::new(100);
        assert_eq!(p.alloc(60, 1, Direction::Up), 0);
        assert_eq!(p.alloc(41, 1, Direction::Up), INVALID_ADDRESS);
        assert_eq!(p.alloc(40, 1, Direction::Up), 60);
    }

    #[test]
    fn intersects() {
        assert!(Partitioner::intersects(0, 10, 5, 10));
        assert!(Partitioner::intersects(5, 10, 0, 10));
        assert!(Partitioner::intersects(0, 10, 9, 10));
        assert!(!Partitioner::intersects(0, 10, 10, 10));
        assert!(!Partitioner::intersects(20, 10, 0, 10));
    }
}
