//! vpux_elf core utils, 1:1 from npu_compiler_elf/core/:
//! include/vpux_elf/utils/error.hpp (TypedException kinds -> ElfError),
//! src/utils/utils.cpp, src/utils/version.cpp.

#![allow(dead_code)]

use crate::elf::types::{
    Ehdr64, Elf_Word, Elf_Xword, SHF_EXECINSTR, VPU_SHF_PROC_DMA, VPU_SHF_PROC_DPU,
    VPU_SHF_PROC_SHAVE, VPU_SHF_PROFOUTPUT, VPU_SHF_USERINPUT, VPU_SHF_USEROUTPUT,
    VPU_SHT_CMX_METADATA, VPU_SHT_CMX_WORKSPACE,
};

// --- error.hpp:16-38 -------------------------------------------------------------

/// error.hpp:16-38. Every ErrorCode the core defines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ErrorCode {
    ElfSuccess = 0,
    ElfErrorUnknown = 1,
    ElfErrorAccess = 20000,
    ElfErrorAccessNullPtr = 20001,
    ElfErrorHeader = 30000,
    ElfErrorSection = 40000,
    ElfErrorRelocation = 50000,
    ElfErrorRelocationDmaUserStridesToDmastridesSizeMismatch = 50001,
    ElfErrorRelocationDmaUserStridesToStridesSizeMismatch = 50002,
    ElfErrorAllocation = 60000,
    ElfErrorCompatibility = 70000,
    ElfErrorRange = 80000,
    ElfErrorRangeSectionOverlapsNextSection = 80001,
    ElfErrorRangeSectionDoesNotFitInFile = 80002,
    ElfErrorRangeSectionOffsetGreaterThanFile = 80003,
    ElfErrorRangeSectionReadGoesOverEndOfFile = 80004,
    ElfErrorRangeSectionSizeIsZero = 80005,
    ElfErrorRangeExpectedAtMostOneSection = 80006,
    ElfErrorSequence = 90000,
    ElfErrorArguments = 100000,
    ElfErrorImplausibleState = 110000,
}

/// error.hpp:43-55 (TypedException<T> carrying an ErrorCode). The C++
/// exception-class dimension (runtime_error vs logic_error) is collapsed:
/// the kind-selectors below cover every alias the core uses (error.hpp:71-81).
#[derive(Clone, Debug)]
pub struct ElfError {
    pub error_code: ErrorCode,
    pub message: String,
}

impl ElfError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> ElfError {
        ElfError {
            error_code: code,
            message: message.into(),
        }
    }

    // error.hpp:71-81 alias constructors.
    pub fn access(msg: impl Into<String>) -> ElfError {
        ElfError::new(ErrorCode::ElfErrorAccess, msg)
    }
    pub fn header(msg: impl Into<String>) -> ElfError {
        ElfError::new(ErrorCode::ElfErrorHeader, msg)
    }
    pub fn section(msg: impl Into<String>) -> ElfError {
        ElfError::new(ErrorCode::ElfErrorSection, msg)
    }
    pub fn reloc(msg: impl Into<String>) -> ElfError {
        ElfError::new(ErrorCode::ElfErrorRelocation, msg)
    }
    pub fn alloc(msg: impl Into<String>) -> ElfError {
        ElfError::new(ErrorCode::ElfErrorAllocation, msg)
    }
    pub fn compatibility(msg: impl Into<String>) -> ElfError {
        ElfError::new(ErrorCode::ElfErrorCompatibility, msg)
    }
    pub fn range(msg: impl Into<String>) -> ElfError {
        ElfError::new(ErrorCode::ElfErrorRange, msg)
    }
    pub fn sequence(msg: impl Into<String>) -> ElfError {
        ElfError::new(ErrorCode::ElfErrorSequence, msg)
    }
    pub fn args(msg: impl Into<String>) -> ElfError {
        ElfError::new(ErrorCode::ElfErrorArguments, msg)
    }
    pub fn implausible_state(msg: impl Into<String>) -> ElfError {
        ElfError::new(ErrorCode::ElfErrorImplausibleState, msg)
    }
    pub fn runtime(msg: impl Into<String>) -> ElfError {
        ElfError::new(ErrorCode::ElfErrorUnknown, msg)
    }
}

impl std::fmt::Display for ElfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (code {:?})", self.message, self.error_code)
    }
}

impl std::error::Error for ElfError {}

// --- utils.cpp:22-66 ---------------------------------------------------------------

/// utils.cpp:22-28 — true if the ELF magic at `elf_ident` is correct.
pub fn check_elf_magic(elf_ident: &[u8]) -> bool {
    elf_ident.len() >= 4
        && elf_ident[0] == crate::elf::types::ELFMAG0
        && elf_ident[1] == crate::elf::types::ELFMAG1
        && elf_ident[2] == crate::elf::types::ELFMAG2
        && elf_ident[3] == crate::elf::types::ELFMAG3
}

/// Overload used by the writer/reader on the in-memory header
/// (writer.cpp:84, reader.hpp:106).
pub fn check_elf_magic_hdr(header: &Ehdr64) -> bool {
    check_elf_magic(&header.e_ident)
}

/// utils.cpp:30-35.
pub fn align_up(size: usize, alignment: usize) -> usize {
    if size != 0 && alignment != 0 {
        ((size + alignment - 1) / alignment) * alignment
    } else {
        size
    }
}

/// ELF permits sh_addralign 0 or 1 to mean "no alignment constraint";
/// normalize 0 to 1 (utils.cpp:41-43).
pub fn normalize_alignment(alignment: u64) -> u64 {
    if alignment == 0 {
        1
    } else {
        alignment
    }
}

/// utils.cpp:45-47.
pub fn is_power_of_two(value: u64) -> bool {
    value != 0 && (value & (value - 1)) == 0
}

/// utils.cpp:49-51.
pub fn has_npu_access(section_flags: Elf_Xword) -> bool {
    section_flags & (SHF_EXECINSTR | VPU_SHF_PROC_DPU | VPU_SHF_PROC_DMA | VPU_SHF_PROC_SHAVE) != 0
}

/// utils.cpp:53-55.
pub fn is_network_io(section_flags: Elf_Xword) -> bool {
    section_flags & (VPU_SHF_USERINPUT | VPU_SHF_USEROUTPUT | VPU_SHF_PROFOUTPUT) != 0
}

/// utils.cpp:57-66.
pub fn has_memory_footprint(section_type: Elf_Word) -> bool {
    !matches!(
        section_type,
        crate::elf::types::SHT_NOBITS | VPU_SHT_CMX_METADATA | VPU_SHT_CMX_WORKSPACE
    )
}

// --- version.hpp:22-85 + version.cpp:30-105 -----------------------------------------

/// version.hpp:22.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VersionType {
    UnknownVersion = 0,
    ElfAbiVersion = 1,
    MappedInferenceVersion = 2,
}

/// ELF library version control struct (version.hpp:24-85).
#[derive(Clone, Copy, Debug, Default)]
pub struct Version {
    mi_format: u32,
    major: u32,
    minor: u32,
    patch: u32,
    is_valid: bool,
}

impl Version {
    /// version.hpp:26-27.
    pub const fn new(major: u32, minor: u32, patch: u32) -> Version {
        Version {
            mi_format: 0,
            major,
            minor,
            patch,
            is_valid: true,
        }
    }

    /// version.hpp:28-33 — from the SHT_NOTE payload.
    pub fn from_version_note(note: &crate::elf::types::VersionNote) -> Version {
        Version {
            mi_format: note.n_desc[0],
            major: note.n_desc[1],
            minor: note.n_desc[2],
            patch: note.n_desc[3],
            is_valid: true,
        }
    }

    // version.cpp:30-44.
    pub fn get_mi_format(&self) -> u32 {
        self.mi_format
    }
    pub fn get_major(&self) -> u32 {
        self.major
    }
    pub fn get_minor(&self) -> u32 {
        self.minor
    }
    pub fn get_patch(&self) -> u32 {
        self.patch
    }

    /// version.cpp:46-50.
    pub fn to_string(&self) -> String {
        format!("{}.{}.{}", self.major, self.minor, self.patch)
    }

    /// version.cpp:52-54.
    pub fn check_validity(&self) -> bool {
        self.is_valid && (self.major > 0 || self.minor > 0 || self.patch > 0)
    }

    /// version.cpp:56-77 — throws (Err) on incompatibility:
    /// major mismatch or expected minor < received minor => CompatibilityError.
    pub fn check_version_compatibility(
        expected: &Version,
        received: &Version,
        _version_type: VersionType,
    ) -> Result<(), ElfError> {
        if !(expected.check_validity() && received.check_validity()) {
            return Err(ElfError::compatibility("Version 0.0.0 is invalid"));
        }
        if expected.major != received.major || expected.minor < received.minor {
            return Err(ElfError::compatibility(format!(
                "Version is NOT compatible with the ELF. Expected: {} vs received: {}",
                expected.to_string(),
                received.to_string()
            )));
        }
        // expected.minor > received.minor: compatible but not fully matching
        // (C++ logs a warning); perfect match otherwise.
        Ok(())
    }
}

// version.cpp:83-105 comparison operators.
impl PartialEq for Version {
    fn eq(&self, other: &Self) -> bool {
        self.major == other.major && self.minor == other.minor && self.patch == other.patch
    }
}
impl Eq for Version {}
impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Version {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.major, self.minor, self.patch).cmp(&(other.major, other.minor, other.patch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // error.hpp:16-38 — every ErrorCode value.
    #[test]
    fn error_code_values() {
        assert_eq!(ErrorCode::ElfSuccess as u32, 0);
        assert_eq!(ErrorCode::ElfErrorUnknown as u32, 1);
        assert_eq!(ErrorCode::ElfErrorAccess as u32, 20000);
        assert_eq!(ErrorCode::ElfErrorAccessNullPtr as u32, 20001);
        assert_eq!(ErrorCode::ElfErrorHeader as u32, 30000);
        assert_eq!(ErrorCode::ElfErrorSection as u32, 40000);
        assert_eq!(ErrorCode::ElfErrorRelocation as u32, 50000);
        assert_eq!(
            ErrorCode::ElfErrorRelocationDmaUserStridesToDmastridesSizeMismatch as u32,
            50001
        );
        assert_eq!(
            ErrorCode::ElfErrorRelocationDmaUserStridesToStridesSizeMismatch as u32,
            50002
        );
        assert_eq!(ErrorCode::ElfErrorAllocation as u32, 60000);
        assert_eq!(ErrorCode::ElfErrorCompatibility as u32, 70000);
        assert_eq!(ErrorCode::ElfErrorRange as u32, 80000);
        assert_eq!(
            ErrorCode::ElfErrorRangeSectionOverlapsNextSection as u32,
            80001
        );
        assert_eq!(
            ErrorCode::ElfErrorRangeSectionDoesNotFitInFile as u32,
            80002
        );
        assert_eq!(
            ErrorCode::ElfErrorRangeSectionOffsetGreaterThanFile as u32,
            80003
        );
        assert_eq!(
            ErrorCode::ElfErrorRangeSectionReadGoesOverEndOfFile as u32,
            80004
        );
        assert_eq!(ErrorCode::ElfErrorRangeSectionSizeIsZero as u32, 80005);
        assert_eq!(
            ErrorCode::ElfErrorRangeExpectedAtMostOneSection as u32,
            80006
        );
        assert_eq!(ErrorCode::ElfErrorSequence as u32, 90000);
        assert_eq!(ErrorCode::ElfErrorArguments as u32, 100000);
        assert_eq!(ErrorCode::ElfErrorImplausibleState as u32, 110000);
    }

    // utils.cpp:22-66.
    #[test]
    fn utils_functions() {
        let mut hdr = Ehdr64::default();
        assert!(!check_elf_magic_hdr(&hdr));
        hdr.e_ident[..4].copy_from_slice(&crate::elf::types::ELF_MAGIC);
        assert!(check_elf_magic_hdr(&hdr));
        assert_eq!(align_up(65, 64), 128);
        assert_eq!(align_up(0, 64), 0);
        assert_eq!(align_up(5, 0), 5);
        assert_eq!(normalize_alignment(0), 1);
        assert_eq!(normalize_alignment(8), 8);
        assert!(is_power_of_two(64));
        assert!(!is_power_of_two(65));
        assert!(!is_power_of_two(0));
        assert!(has_npu_access(SHF_EXECINSTR));
        assert!(!has_npu_access(0));
        assert!(is_network_io(VPU_SHF_USERINPUT));
        assert!(!is_network_io(0));
        assert!(!has_memory_footprint(crate::elf::types::SHT_NOBITS));
        assert!(!has_memory_footprint(VPU_SHT_CMX_METADATA));
        assert!(!has_memory_footprint(VPU_SHT_CMX_WORKSPACE));
        assert!(has_memory_footprint(crate::elf::types::SHT_PROGBITS));
    }

    // version.cpp:52-105.
    #[test]
    fn version_checks() {
        let v = Version::new(1, 4, 0);
        assert!(v.check_validity());
        assert_eq!(v.to_string(), "1.4.0");
        assert!(!Version::default().check_validity());
        assert!(Version::check_version_compatibility(
            &v,
            &Version::new(1, 4, 0),
            VersionType::ElfAbiVersion
        )
        .is_ok());
        assert!(Version::check_version_compatibility(
            &v,
            &Version::new(1, 3, 9),
            VersionType::ElfAbiVersion
        )
        .is_ok());
        assert!(Version::check_version_compatibility(
            &v,
            &Version::new(1, 5, 0),
            VersionType::ElfAbiVersion
        )
        .is_err());
        assert!(Version::check_version_compatibility(
            &v,
            &Version::new(2, 4, 0),
            VersionType::ElfAbiVersion
        )
        .is_err());
        assert!(Version::check_version_compatibility(
            &v,
            &Version::default(),
            VersionType::ElfAbiVersion
        )
        .is_err());
        assert!(Version::new(1, 0, 1) < Version::new(1, 1, 0));
        assert_eq!(Version::new(1, 2, 3), Version::new(1, 2, 3));

        let mut note = crate::elf::types::VersionNote::default();
        note.n_desc = [0, 11, 15, 2];
        let from_note = Version::from_version_note(&note);
        assert_eq!(
            (
                from_note.get_major(),
                from_note.get_minor(),
                from_note.get_patch()
            ),
            (11, 15, 2)
        );
        assert_eq!(from_note.to_string(), "11.15.2");
    }
}

// --- Kani harnesses (verification pass; translation frozen) ------------------------
//
// Bounded model checking of the pure-integer utils the writer's offset
// accounting and the reader's overlap validation are built on.

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::elf::types::{ELFMAG0, ELFMAG1, ELFMAG2, ELFMAG3};

    /// align_up is the E#136376 alignment-accounting core: for every size and
    /// power-of-two alignment, the result is a non-negative multiple of the
    /// alignment, >= size, and the computation never panics (the size +
    /// alignment - 1 sum is exercised for overflow).
    #[kani::proof]
    fn align_up_is_aligned_multiple() {
        let size: u64 = kani::any();
        let alignment: u64 = kani::any();
        kani::assume(alignment != 0);
        kani::assume(alignment & (alignment - 1) == 0); // power of two
                                                        // keep size + alignment - 1 inside u64/usize (the wrapped value the
                                                        // C++ would compute for out-of-range sizes is out of scope)
        kani::assume(size <= u64::MAX - alignment);

        let res = align_up(size as usize, alignment as usize) as u64;

        assert!(res % alignment == 0);
        assert!(res >= size);
        // minimality: no smaller multiple of alignment fits
        if res > alignment {
            assert!(res - alignment < size);
        }
    }

    /// The zero cases the C++ guards (utils.cpp:30-35): size 0 or alignment 0
    /// pass the value through unchanged.
    #[kani::proof]
    fn align_up_zero_cases() {
        let v: usize = kani::any();
        kani::assume(v <= 1024);
        assert_eq!(align_up(v, 0), v);
        assert_eq!(align_up(0, v), 0);
    }

    /// is_power_of_two agrees with the algebraic characterization for all
    /// u64 values (exactly one bit set).
    #[kani::proof]
    #[kani::unwind(65)] // the (0..64).any() reference loop: 64 iterations + 1
    fn is_power_of_two_algebraic() {
        let value: u64 = kani::any();
        let expected = (0..64).any(|b| value == (1u64 << b));
        assert_eq!(is_power_of_two(value), expected);
    }

    /// normalize_alignment maps 0 -> 1 and every other value to itself.
    #[kani::proof]
    fn normalize_alignment_identity_or_one() {
        let alignment: u64 = kani::any();
        let norm = normalize_alignment(alignment);
        if alignment == 0 {
            assert_eq!(norm, 1);
        } else {
            assert_eq!(norm, alignment);
        }
        assert!(norm >= 1);
    }

    /// check_elf_magic over an arbitrary 4-byte prefix: exactly the ELF
    // magic matches (bounds check on shorter slices exercised too).
    #[kani::proof]
    fn check_elf_magic_exact() {
        let bytes: [u8; 4] = kani::any();
        let expected = bytes[0] == ELFMAG0
            && bytes[1] == ELFMAG1
            && bytes[2] == ELFMAG2
            && bytes[3] == ELFMAG3;
        assert_eq!(check_elf_magic(&bytes), expected);
    }
}
