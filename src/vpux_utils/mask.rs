//! core/mask.{hpp,cpp} — the packed resource-availability mask
//! (mask.hpp:20-105, mask.cpp:14-104).

use crate::vpux_utils::error::VpuxException;

/// mask.hpp:23-24
pub type StorageType = u32;
/// mask.hpp:25
pub const NUM_BITS: usize = 32;

/// mask.hpp:29-91
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Mask {
    code: StorageType,
}

impl Mask {
    /// mask.cpp:16-20
    pub fn from_code(code: StorageType) -> Mask {
        Mask { code }
    }

    /// mask.cpp:22-31
    pub fn from_count(count: i32) -> Result<Mask, VpuxException> {
        crate::vpux_throw_unless!(count >= 0, "Can't create Mask from count '{0}'", count);
        crate::vpux_throw_unless!(
            (count as usize) <= NUM_BITS,
            "Can't create Mask from count '{0}'",
            count
        );
        Ok(Mask {
            code: ((1i64 << count) - 1) as StorageType,
        })
    }

    /// mask.cpp:33-42
    pub fn from_range(start: i32, end: i32) -> Result<Mask, VpuxException> {
        crate::vpux_throw_unless!(
            start >= 0 && end >= 0 && start <= end,
            "Can't create Mask from range '[{0}, {1})'",
            start,
            end
        );
        crate::vpux_throw_unless!(
            (end as usize) <= NUM_BITS,
            "Can't create Mask from range '[{0}, {1})'",
            start,
            end
        );
        Ok(Mask {
            code: (((1 << (end - start)) - 1) << start) as StorageType,
        })
    }

    /// mask.cpp:44-56
    pub fn from_indexes(indexes: &[i32]) -> Result<Mask, VpuxException> {
        let mut mask = Mask { code: 0 };
        for ind in indexes {
            crate::vpux_throw_unless!(*ind >= 0, "Can't create Mask from indexes '{0:?}'", indexes);
            crate::vpux_throw_unless!(
                (*ind as usize) < NUM_BITS,
                "Can't create Mask from indexes '{0:?}'",
                indexes
            );
            mask.code |= 1u32 << *ind;
        }
        Ok(mask)
    }

    /// mask.cpp:58-68 — popcount.
    pub fn size(&self) -> usize {
        self.code.count_ones() as usize
    }

    /// mask.cpp:70-88 — the ind-th SET bit position.
    pub fn get(&self, ind: usize) -> Result<i32, VpuxException> {
        crate::vpux_throw_unless!(
            ind < self.size(),
            "Mask index '{0}' is out of range '{1}'",
            ind,
            self.size()
        );
        let mut ind = ind;
        let mut res: i32 = 0;
        let mut temp = self.code;
        while temp > 0 {
            if temp & 1 != 0 {
                if ind == 0 {
                    return Ok(res);
                }
                ind -= 1;
            }
            temp >>= 1;
            res += 1;
        }
        unreachable!()
    }

    /// mask.cpp:90-104 — isContinous: no set bit after an unset bit that
    /// follows a set bit.
    pub fn is_continous(&self) -> bool {
        let mut met_unset_after_set = false;
        let mut met_set = false;
        let mut temp = self.code;
        while temp > 0 {
            if (temp & 1) != 0 && met_unset_after_set {
                return false;
            }
            if (temp & 1) == 0 && met_set {
                met_unset_after_set = true;
            }
            if (temp & 1) != 0 {
                met_set = true;
            }
            temp >>= 1;
        }
        true
    }

    /// mask.hpp:82
    pub fn code(&self) -> StorageType {
        self.code
    }

    /// mask.hpp:62-66 — asRange: the set-bit positions in order.
    pub fn as_range(&self) -> Vec<i32> {
        (0..self.size()).map(|i| self.get(i).unwrap()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_count_and_code() {
        let m = Mask::from_count(4).unwrap();
        assert_eq!(m.code(), 0b1111);
        assert_eq!(m.size(), 4);
        assert!(m.is_continous());
        assert!(Mask::from_count(-1).is_err());
        assert!(Mask::from_count(33).is_err());
        assert_eq!(Mask::from_count(0).unwrap().code(), 0);
    }

    #[test]
    fn from_range() {
        let m = Mask::from_range(2, 5).unwrap();
        assert_eq!(m.code(), 0b11100);
        assert_eq!(m.as_range(), vec![2, 3, 4]);
        assert!(Mask::from_range(5, 2).is_err());
    }

    #[test]
    fn from_indexes() {
        let m = Mask::from_indexes(&[0, 2, 31]).unwrap();
        assert_eq!(m.code(), 1 | 4 | (1 << 31));
        assert_eq!(m.size(), 3);
        assert!(!m.is_continous());
        assert!(Mask::from_indexes(&[32]).is_err());
    }

    #[test]
    fn get_indexes_set_bits() {
        let m = Mask::from_code(0b1010);
        assert_eq!(m.get(0).unwrap(), 1);
        assert_eq!(m.get(1).unwrap(), 3);
        assert!(m.get(2).is_err());
    }

    #[test]
    fn continous_detection() {
        assert!(Mask::from_code(0b0111).is_continous());
        assert!(Mask::from_code(0b1100).is_continous());
        assert!(!Mask::from_code(0b1001).is_continous());
        assert!(Mask::from_code(0).is_continous());
    }
}
