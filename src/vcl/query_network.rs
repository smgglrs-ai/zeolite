//! vcl_query_network.{hpp,cpp} — VPUXQueryNetworkL0
//! (vcl_query_network.cpp:11-61).

use crate::vcl::logger::VclLogger;
use crate::vcl::types::*;
use std::sync::Arc;

/// vcl_query_network.hpp — VPUXQueryNetworkL0.
pub struct VpuQueryNetworkL0 {
    logger: Arc<VclLogger>,
    query_result_vec: Vec<u8>,
    size: u64,
}

impl VpuQueryNetworkL0 {
    /// vcl_query_network.cpp:14-15
    pub fn new(vcl_logger: Arc<VclLogger>) -> Self {
        VpuQueryNetworkL0 {
            logger: vcl_logger,
            query_result_vec: Vec::new(),
            size: 0,
        }
    }

    /// vcl_query_network.cpp:17-35 — setQueryResult: serialize the layer
    /// map as "<name_0><name_1>...<name_n>" (BTreeMap for the C++
    /// std::map's sorted iteration).
    pub fn set_query_result(
        &mut self,
        layer_map: &std::collections::BTreeMap<String, String>,
    ) -> vcl_result_t {
        self.size = 0;
        for name in layer_map.keys() {
            self.size += name.len() as u64 + 2;
        }
        self.query_result_vec = Vec::with_capacity(self.size as usize);
        for name in layer_map.keys() {
            self.query_result_vec.push(b'<');
            self.query_result_vec.extend_from_slice(name.as_bytes());
            self.query_result_vec.push(b'>');
        }
        VCL_RESULT_SUCCESS
    }

    /// vcl_query_network.cpp:37-44 — getQueryResultSize
    pub fn get_query_result_size(&self, string_size: &mut u64) -> vcl_result_t {
        *string_size = self.size;
        VCL_RESULT_SUCCESS
    }

    /// vcl_query_network.cpp:46-60 — getQueryString: exact-size copy.
    pub fn get_query_string(&self, input_str: &mut [u8]) -> vcl_result_t {
        if input_str.len() as u64 != self.size {
            self.logger
                .output_error("Input size does not match size of queryResultString!");
            return VCL_RESULT_ERROR_INVALID_ARGUMENT; // vcl_query_network.cpp:48-51
        }
        input_str.copy_from_slice(&self.query_result_vec);
        VCL_RESULT_SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vpux_utils::logger::LogLevel;

    #[test]
    fn serialization_format() {
        let mut q =
            VpuQueryNetworkL0::new(Arc::new(VclLogger::new("NPU_VCL", LogLevel::Error, true)));
        let mut map = std::collections::BTreeMap::new();
        map.insert("conv1".to_string(), "SUPPORTED".to_string());
        map.insert("relu".to_string(), "SUPPORTED".to_string());
        assert_eq!(q.set_query_result(&map), VCL_RESULT_SUCCESS);
        // (5 + 2) + (4 + 2) = 13 (vcl_query_network.cpp:25-29)
        let mut size = 0;
        assert_eq!(q.get_query_result_size(&mut size), VCL_RESULT_SUCCESS);
        assert_eq!(size, 13);
        let mut out = vec![0u8; 13];
        assert_eq!(q.get_query_string(&mut out), VCL_RESULT_SUCCESS);
        assert_eq!(out, b"<conv1><relu>");
        // std::map iteration is sorted
        let mut m2 = std::collections::BTreeMap::new();
        m2.insert("b".to_string(), String::new());
        m2.insert("a".to_string(), String::new());
        q.set_query_result(&m2);
        let mut out = vec![0u8; 6];
        assert_eq!(q.get_query_string(&mut out), VCL_RESULT_SUCCESS);
        assert_eq!(out, b"<a><b>");
    }

    #[test]
    fn size_mismatch_rejected() {
        let mut q =
            VpuQueryNetworkL0::new(Arc::new(VclLogger::new("NPU_VCL", LogLevel::Error, true)));
        let mut map = std::collections::BTreeMap::new();
        map.insert("x".to_string(), String::new());
        q.set_query_result(&map);
        assert_eq!(
            q.get_query_string(&mut vec![0u8; 5]),
            VCL_RESULT_ERROR_INVALID_ARGUMENT
        );
    }
}
