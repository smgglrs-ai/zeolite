//! source/ext/hash_function.hpp — HashCity (1:1). The hash is composed from
//! two parts: city256 for the compiled model and city64 for the
//! configuration; the digest is the 80-char lowercase hex string of the
//! 5-word hash table (the DiskCache key / filename).

use crate::l0::cityhash::{city_hash64_with_seed, city_hash_crc256};

/// hash_function.hpp:19-21 — HashTableSize = 5, DigestLength = 80 hex chars.
pub const HASH_TABLE_SIZE: usize = 5;
pub const DIGEST_LENGTH: usize = std::mem::size_of::<u64>() * 8 + std::mem::size_of::<u64>() * 2;

/// hash_function.hpp:14-60 class HashCity.
pub struct HashCity {
    hash: [u64; HASH_TABLE_SIZE],
}

impl Default for HashCity {
    fn default() -> Self {
        HashCity {
            hash: [0; HASH_TABLE_SIZE],
        }
    }
}

impl HashCity {
    pub fn new() -> Self {
        Self::default()
    }

    /// hash_function.hpp:29 reset.
    pub fn reset(&mut self) {
        self.hash = [0; HASH_TABLE_SIZE];
    }

    /// hash_function.hpp:31-34 updateConfigurationHash — the last table word
    /// is a chained CityHash64WithSeed over the configuration bytes.
    pub fn update_configuration_hash(&mut self, data: &[u8]) {
        let config_hash = self.hash.last_mut().unwrap();
        *config_hash = city_hash64_with_seed(data, *config_hash);
    }

    /// hash_function.hpp:35-38 final — CityHashCrc256 over the model bytes
    /// into table words 0..4, hex-encoded.
    pub fn final_(mut self, data: &[u8]) -> String {
        city_hash_crc256(data, &mut self.hash);
        Self::to_hex_string(&self.hash)
    }

    /// hash_function.hpp:40-44 getDigest.
    pub fn get_digest(data: &[u8]) -> String {
        let mut hash_result = [0u64; HASH_TABLE_SIZE];
        city_hash_crc256(data, &mut hash_result);
        Self::to_hex_string(&hash_result)
    }

    /// hash_function.hpp:47-59 toHexString — lowercase hex, zero-padded,
    /// 16 chars per word.
    fn to_hex_string(value: &[u64; HASH_TABLE_SIZE]) -> String {
        let mut s = String::with_capacity(DIGEST_LENGTH);
        for word in value {
            s.push_str(&format!("{:016x}", word));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_shape_and_pinning() {
        assert_eq!(DIGEST_LENGTH, 80);
        let d = HashCity::get_digest(b"zeolite");
        assert_eq!(d.len(), 80);
        assert!(d
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
        // Deterministic + distinct inputs differ.
        assert_eq!(d, HashCity::get_digest(b"zeolite"));
        assert_ne!(d, HashCity::get_digest(b"zeolitf"));
    }

    #[test]
    fn config_hash_chains_into_last_word() {
        // updateConfigurationHash = CityHash64WithSeed(data, previous).
        let mut h = HashCity::new();
        h.update_configuration_hash(b"abcd");
        let expect = crate::l0::cityhash::city_hash64_with_seed(b"abcd", 0);
        assert_eq!(h.hash[HASH_TABLE_SIZE - 1], expect);
        h.update_configuration_hash(b"ef");
        assert_eq!(
            h.hash[HASH_TABLE_SIZE - 1],
            crate::l0::cityhash::city_hash64_with_seed(b"ef", expect)
        );
        // final() overwrites words 0..4 with the crc256 of the model data.
        let d = h.final_(b"model");
        assert_eq!(d.len(), 80);
    }
}
