//! core/quant_params.hpp (quant_params.hpp:17-36),
//! core/env.hpp + core/unix/env.cpp (env.cpp:12-31),
//! core/developer_build_utils.cpp (developer_build_utils.cpp:11-37),
//! core/developer_path_utils.cpp (developer_path_utils.cpp:12-28),
//! core/memory_usage.hpp + unix/memory_usage.cpp (memory_usage.cpp:12-29),
//! algorithm/simulated_annealing.{hpp,cpp} — the small leaves, one file
//! each in C++, grouped here by size.

use crate::vpux_utils::error::VpuxException;
use crate::vpux_utils::mem_size::MemSize;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// quant_params.hpp

/// quant_params.hpp:25-31
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantizationParam {
    pub reverse_scale: f32,
    pub zero_point: u8,
}

impl Default for QuantizationParam {
    fn default() -> Self {
        QuantizationParam {
            reverse_scale: 1.0,
            zero_point: 0,
        }
    }
}

/// quant_params.hpp:34-36 — QuantizationParamMap
pub type QuantizationParamMap = HashMap<String, Option<QuantizationParam>>;

// ---------------------------------------------------------------------------
// env.hpp + unix/env.cpp

/// env.cpp:13-18 — None if unset or empty.
pub fn get_env_var(name: &str) -> Option<String> {
    match std::env::var(name) {
        Ok(v) if !v.is_empty() => Some(v),
        _ => None,
    }
}

/// env.hpp:24-26
pub fn get_env_var_or(name: &str, default_value: &str) -> String {
    get_env_var(name).unwrap_or_else(|| default_value.to_string())
}

/// env.cpp:20-24
pub fn set_env_var(name: &str, value: &str) -> Result<(), VpuxException> {
    let cname = std::ffi::CString::new(name).unwrap();
    let cvalue = std::ffi::CString::new(value).unwrap();
    let ret = unsafe { libc::setenv(cname.as_ptr(), cvalue.as_ptr(), 1) };
    crate::vpux_throw_when!(ret != 0, "setenv failed");
    Ok(())
}

/// env.cpp:26-29
pub fn unset_env_var(name: &str) -> Result<(), VpuxException> {
    let cname = std::ffi::CString::new(name).unwrap();
    let ret = unsafe { libc::unsetenv(cname.as_ptr()) };
    crate::vpux_throw_when!(ret != 0, "setenv failed");
    Ok(())
}

// ---------------------------------------------------------------------------
// developer_build_utils.cpp

/// developer_build_utils.cpp:11-16 — parseEnv(string)
pub fn parse_env_string(env_var_name: &str, var: &mut String) {
    if let Ok(env) = std::env::var(env_var_name) {
        *var = env;
    }
}

/// developer_build_utils.cpp:18-31 — parseEnv(bool): empty or invalid
/// values are treated as disabled.
pub fn parse_env_bool(env_var_name: &str, var: &mut bool) {
    if let Ok(env) = std::env::var(env_var_name) {
        if env.is_empty() {
            *var = false;
            return;
        }
        *var = env.trim().parse::<i32>().map(|v| v != 0).unwrap_or(false);
    }
}

/// developer_build_utils.cpp:33-37
pub fn is_perf_debug_mode() -> bool {
    let mut result = false;
    parse_env_bool("IE_NPU_PERF_DEBUG", &mut result);
    result
}

// ---------------------------------------------------------------------------
// developer_path_utils.cpp

/// perfDebugFilesRoot (developer_path_utils.hpp declares getPerfDebugFilePath;
/// the root constant lives in the header as a StringLiteral)
pub const PERF_DEBUG_FILES_ROOT: &str = "perf_debug";

/// developer_path_utils.cpp:11-15 — concatenatePath (POSIX append with a
/// '/' separator, matching llvm::sys::path::append).
pub fn concatenate_path(base_name: &str, suffix: &str) -> String {
    let mut s = base_name.to_string();
    if !s.is_empty() && !s.ends_with('/') {
        s.push('/');
    }
    s.push_str(suffix);
    s
}

/// developer_path_utils.cpp:17-19
pub fn get_perf_debug_file_path(file_name: &str) -> String {
    concatenate_path(PERF_DEBUG_FILES_ROOT, file_name)
}

/// developer_path_utils.cpp:21-27
pub fn create_directory(path_name: &str) -> Result<(), VpuxException> {
    std::fs::create_dir_all(path_name).map_err(|e| {
        VpuxException::new(format!(
            "Failed to create directory '{0}': {1}",
            path_name, e
        ))
    })
}

// ---------------------------------------------------------------------------
// memory_usage.cpp

/// memory_usage.cpp:14-29 — getPeakMemoryUsage (VmPeak from
/// /proc/self/status, in KB).
pub fn get_peak_memory_usage() -> MemSize {
    let mut peak_mem_usage_kb: i64 = 0;
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmPeak:") {
                if let Some(first) = rest.split_whitespace().next() {
                    if let Ok(v) = first.parse::<i64>() {
                        peak_mem_usage_kb = v;
                    }
                }
            }
        }
    }
    crate::vpux_utils::mem_size::kb(peak_mem_usage_kb)
}

// ---------------------------------------------------------------------------
// algorithm/simulated_annealing.{hpp,cpp}

pub mod simulated_annealing_inline {
    // simulated_annealing.cpp:11-19
    /// Default stop condition: temperature reached zero.
    pub fn default_stop_condition(temperature: usize) -> bool {
        temperature <= 0
    }

    /// Default temperature callback: linear decrease.
    pub fn default_temperature_callback(temperature: &mut usize) {
        *temperature -= 1;
    }
}

/// simulated_annealing.hpp — the annealing loop template. `cost` is the
/// objective; `next` proposes a neighbor state; `temperature_callback`
/// cools; `stop_condition` terminates.
pub fn simulated_annealing<S>(
    initial_state: S,
    mut cost: impl FnMut(&S) -> f64,
    mut next: impl FnMut(&S) -> S,
    initial_temperature: usize,
    mut temperature_callback: impl FnMut(&mut usize),
    mut stop_condition: impl FnMut(usize) -> bool,
) -> (S, f64) {
    // simulated_annealing.hpp: the acceptance is the Metropolis criterion
    // e^(-(cost' - cost)/T) — deterministic in this translation via a
    // seeded xorshift RNG (the C++ template takes the RNG as a parameter).
    let mut state = initial_state;
    let mut current_cost = cost(&state);
    let mut temperature = initial_temperature;
    let mut rng_state: u64 = temperature as u64 ^ 0x9E3779B97F4A7C15 | 1;
    while !stop_condition(temperature) {
        let candidate = next(&state);
        let candidate_cost = cost(&candidate);
        if candidate_cost < current_cost {
            state = candidate;
            current_cost = candidate_cost;
        } else {
            // Metropolis acceptance
            let delta = candidate_cost - current_cost;
            let t = temperature.max(1) as f64;
            let accept_prob = (-delta / t).exp();
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let r = (rng_state >> 11) as f64 / (1u64 << 53) as f64;
            if r < accept_prob {
                state = candidate;
                current_cost = candidate_cost;
            }
        }
        temperature_callback(&mut temperature);
    }
    (state, current_cost)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_param_defaults() {
        let p = QuantizationParam::default();
        assert_eq!(p.reverse_scale, 1.0);
        assert_eq!(p.zero_point, 0);
    }

    #[test]
    fn env_helpers() {
        // unset variables yield None; the default form yields the default
        let name = "ZEOLITE_TEST_VPUX_ENV_UNSET_12345";
        assert_eq!(get_env_var(name), None);
        assert_eq!(get_env_var_or(name, "dflt"), "dflt");
        std::env::set_var(name, "value");
        assert_eq!(get_env_var(name).as_deref(), Some("value"));
        std::env::set_var(name, "");
        assert_eq!(get_env_var(name), None); // empty == unset (env.cpp:15)
        std::env::remove_var(name);
    }

    #[test]
    fn parse_env_bool_forms() {
        let mut b = false;
        std::env::set_var("ZEOLITE_TEST_BOOL_1", "1");
        parse_env_bool("ZEOLITE_TEST_BOOL_1", &mut b);
        assert!(b);
        std::env::set_var("ZEOLITE_TEST_BOOL_1", "junk");
        parse_env_bool("ZEOLITE_TEST_BOOL_1", &mut b);
        assert!(!b); // invalid -> disabled
        std::env::set_var("ZEOLITE_TEST_BOOL_1", "");
        parse_env_bool("ZEOLITE_TEST_BOOL_1", &mut b);
        assert!(!b); // empty -> disabled
        std::env::remove_var("ZEOLITE_TEST_BOOL_1");
    }

    #[test]
    fn paths() {
        assert_eq!(concatenate_path("a", "b"), "a/b");
        assert_eq!(concatenate_path("a/", "b"), "a/b");
        assert_eq!(get_perf_debug_file_path("x.csv"), "perf_debug/x.csv");
    }

    #[test]
    fn peak_memory_usage_reads_proc() {
        let kb = get_peak_memory_usage();
        assert!(kb.count() > 0); // VmPeak of this very process
    }

    #[test]
    fn annealing_improves_monotonically() {
        // strictly-improving chain: every candidate is accepted, so the
        // walk is deterministic and runs until the temperature hits zero
        let (state, cost) = simulated_annealing(
            0i64,
            |x| -(*x as f64),
            |x| x + 1,
            50,
            simulated_annealing_inline::default_temperature_callback,
            simulated_annealing_inline::default_stop_condition,
        );
        assert_eq!(state, 50); // 50 cooling steps
        assert_eq!(cost, -50.0);
    }
}
