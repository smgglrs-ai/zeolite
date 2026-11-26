//! Perfetto tracing layer, translated 1:1 in structure from
//! vpu_driver/source/utilities/trace_perfetto.{hpp,cpp} (108 + 171 lines).
//!
//! Perfetto is an external C++ library; the C++ has two build modes:
//! - ENABLE_NPU_PERFETTO_BUILD defined: TRACE_EVENT/TRACE_COUNTER feed
//!   perfetto track events, `DriverCounter::add/sub` update an atomic and
//!   publish to a perfetto counter track (trace_perfetto.cpp:126-159), and a
//!   file-static `TracePerfetto` object initializes the tracing session at
//!   library load (trace_perfetto.cpp:23, 44-80) and writes
//!   `intel-npu-umd.perfetto-trace` at process exit (cpp:82-94).
//! - ENABLE_NPU_PERFETTO_BUILD undefined: TRACE_* are no-op macros
//!   (trace_perfetto.hpp:48-64) and add/sub do nothing (cpp:137-139,
//!   156-158).
//!
//! Rust mapping: the `tracing` cargo feature is ENABLE_NPU_PERFETTO_BUILD.
//! Default (feature off) = the perfetto-less build: every TRACE_* expands
//! to nothing at compile time and the counters are no-ops — the default
//! build's behavior is byte-identical to the pre-stage binary.
//!
//! EMISSION SINK (judgment call, documented): with the feature on we cannot
//! link the real C++ perfetto (no C beyond libc). The events go to a
//! std-only JSON-lines sink written to the SAME file name,
//! `intel-npu-umd.perfetto-trace` (trace_perfetto.cpp:91). Each line is
//! {"cat","name","ts_ns","pid","tid",...}; counter events carry
//! {"track","track_id","unit","value"} mirroring the perfetto CounterTrack
//! fields the C++ configures (name, counter id, unit — cpp:100-117).
//! Unlike the C++ (which buffers in perfetto's 64 KiB ring and writes once
//! at static-destructor time, cpp:88-93), we append per event: Rust statics
//! have no destruction order we can rely on, and incremental appends avoid
//! losing the trace on abort. The `system` backend value selects no file
//! (the C++ system backend sends to the traced service over a socket we do
//! not have; traced connection is a no-op here).

#![allow(dead_code)]

#[cfg(feature = "tracing")]
use std::io::Write;
use std::sync::atomic::{AtomicI64, Ordering};
#[cfg(feature = "tracing")]
use std::sync::Mutex;
use std::sync::OnceLock;

/// trace_perfetto.hpp:21-26 PERFETTO_DEFINE_CATEGORIES — the five category
/// strings with their descriptions (kept as data so the sink can emit them).
pub const CATEGORY_API: &str = "API";
pub const CATEGORY_SYS: &str = "SYS";
pub const CATEGORY_NPU_ELF: &str = "NPU_ELF";
pub const CATEGORY_NPU_COMPILER: &str = "NPU_COMPILER";
pub const CATEGORY_NPU_MEMORY: &str = "NPU_MEMORY";

/// trace_perfetto.cpp:60-66 track_event_cfg — every category disabled, the
/// five above enabled (the enabled set the in-process session records).
pub const ENABLED_CATEGORIES: [&str; 5] = [
    CATEGORY_API,
    CATEGORY_SYS,
    CATEGORY_NPU_ELF,
    CATEGORY_NPU_COMPILER,
    CATEGORY_NPU_MEMORY,
];

/// trace_perfetto.hpp:68 enum class CounterUnit { None, Bytes }
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CounterUnit {
    None,
    Bytes,
}

/// trace_perfetto.cpp:27-36 toPerfettoUnit — Bytes maps to
/// CounterDescriptor::UNIT_SIZE_BYTES, everything else to
/// UNIT_UNSPECIFIED. Enum values in the JSON sink as the proto names.
fn to_perfetto_unit(unit: CounterUnit) -> &'static str {
    match unit {
        CounterUnit::Bytes => "UNIT_SIZE_BYTES",
        CounterUnit::None => "UNIT_UNSPECIFIED",
    }
}

/// trace_perfetto.hpp:30-45 class TracePerfetto — runtime enablement from
/// ZE_INTEL_NPU_LOGPERFETTO (trace_perfetto.cpp:44-49):
/// enable = !(env unset | env[0]=='0' | env empty); "system" selects the
/// system backend (traced service) instead of the in-process session.
pub struct TracePerfetto {
    enable: bool,
    is_system_backend: bool,
    /// The in-process session's event sink (None for the system backend).
    #[cfg(feature = "tracing")]
    sink: Mutex<Option<std::fs::File>>,
}

impl TracePerfetto {
    /// trace_perfetto.cpp:44-49 env parsing:
    /// `env == nullptr || env[0] == '0' || env[0] == '\0' ? false : true`,
    /// plus the `"system"` backend detection (cpp:49).
    fn parse_env(env: Option<&str>) -> (bool, bool) {
        let enable = match env {
            None => false,
            Some("") => false,
            Some(s) => !s.starts_with('0'),
        };
        let is_system_backend = enable && env == Some("system");
        (enable, is_system_backend)
    }

    /// trace_perfetto.cpp:44-80 TracePerfetto::TracePerfetto.
    fn new() -> TracePerfetto {
        let (enable, is_system_backend) =
            Self::parse_env(std::env::var("ZE_INTEL_NPU_LOGPERFETTO").ok().as_deref());

        let mut tp = TracePerfetto {
            enable,
            is_system_backend: false,
            #[cfg(feature = "tracing")]
            sink: Mutex::new(None),
        };
        if enable {
            tp.is_system_backend = is_system_backend;
            if !is_system_backend {
                // In-process backend: cfg.add_buffers()->set_size_kb(64*1024)
                // + the track_event data source with the enabled categories
                // (trace_perfetto.cpp:68-78). Here the "session" is the
                // appended event file (see the module doc for the sink
                // choice).
                #[cfg(feature = "tracing")]
                {
                    let file = std::fs::OpenOptions::new()
                        .create(true)
                        .write(true)
                        .truncate(true)
                        .open("intel-npu-umd.perfetto-trace");
                    *tp.sink.lock().unwrap() = file.ok();
                }
            }
        }
        tp
    }

    /// trace_perfetto.hpp:40 isEnabled
    pub fn is_enabled(&self) -> bool {
        self.enable
    }

    /// Write one JSON event line to the sink (in-process backend only).
    #[cfg(feature = "tracing")]
    fn write_event(&self, line: &str) {
        if let Ok(mut guard) = self.sink.lock() {
            if let Some(f) = guard.as_mut() {
                let _ = writeln!(f, "{line}");
            }
        }
    }
}

impl Default for TracePerfetto {
    fn default() -> Self {
        Self::new()
    }
}

/// trace_perfetto.cpp:23 `static TracePerfetto trace_perfetto;` — the C++
/// constructs this at library load. Rust: initialized on first use (the
/// env var is read once, at the same effective point — before any counter
/// or event can fire through this accessor).
pub fn trace_perfetto() -> &'static TracePerfetto {
    static INSTANCE: OnceLock<TracePerfetto> = OnceLock::new();
    INSTANCE.get_or_init(TracePerfetto::new)
}

/// trace_perfetto.hpp:49-51 / :53-55 TRACE_EVENT — with perfetto builds a
/// scoped slice on the given category track; without, a no-op. This macro
/// form takes the traced block explicitly (the C++ RAII object scopes the
/// slice to the enclosing block).
#[macro_export]
macro_rules! trace_event {
    ($cat:expr, $name:expr, $body:block) => {{
        #[cfg(feature = "tracing")]
        let __start = std::time::Instant::now();
        #[cfg(feature = "tracing")]
        $crate::vpu::trace::perfetto::emit_event_begin($cat, $name);
        let __result = $body;
        #[cfg(feature = "tracing")]
        $crate::vpu::trace::perfetto::emit_event_end(
            $cat,
            $name,
            __start.elapsed().as_nanos() as u64,
        );
        __result
    }};
}

/// trace_perfetto.hpp:57-59 TRACE_EVENT_BEGIN (explicit begin; used by
/// callers that pair it with TRACE_EVENT_END across function boundaries).
#[macro_export]
macro_rules! trace_event_begin {
    ($cat:expr, $name:expr) => {
        #[cfg(feature = "tracing")]
        $crate::vpu::trace::perfetto::emit_event_begin($cat, $name);
    };
}

/// trace_perfetto.hpp:61-63 TRACE_EVENT_END.
#[macro_export]
macro_rules! trace_event_end {
    ($cat:expr, $name:expr) => {
        #[cfg(feature = "tracing")]
        $crate::vpu::trace::perfetto::emit_event_end($cat, $name, 0);
    };
}

/// TRACE_EVENT_BEGIN emission (feature `tracing` only).
#[cfg(feature = "tracing")]
pub fn emit_event_begin(cat: &str, name: &str) {
    let tp = trace_perfetto();
    if !tp.is_enabled() {
        return;
    }
    let tid = unsafe { libc::gettid() };
    tp.write_event(&format!(
        "{{\"cat\": \"{cat}\", \"name\": \"{name}\", \"ph\": \"B\", \"ts\": {}, \"pid\": {}, \"tid\": {tid}}}",
        monotonic_ns(),
        std::process::id()
    ));
}

/// TRACE_EVENT_END emission (feature `tracing` only).
#[cfg(feature = "tracing")]
pub fn emit_event_end(cat: &str, name: &str, dur_ns: u64) {
    let tp = trace_perfetto();
    if !tp.is_enabled() {
        return;
    }
    let tid = unsafe { libc::gettid() };
    tp.write_event(&format!(
        "{{\"cat\": \"{cat}\", \"name\": \"{name}\", \"ph\": \"E\", \"ts\": {}, \"pid\": {}, \"tid\": {tid}, \"dur\": {dur_ns}}}",
        monotonic_ns(),
        std::process::id()
    ));
}

#[cfg(feature = "tracing")]
fn monotonic_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// trace_perfetto.hpp:70-93 class DriverCounter. C++ keeps `value` updated
/// only in perfetto builds (the fetch_add sits inside the
/// ENABLE_NPU_PERFETTO_BUILD branch, cpp:126-140); without the build, add
/// and sub are full no-ops (cpp:137-139, 156-158).
pub struct DriverCounter {
    /// trace_perfetto.hpp:88 std::string name
    pub name: &'static str,
    /// trace_perfetto.hpp:89 std::atomic<int64_t> value
    value: AtomicI64,
    /// trace_perfetto.hpp:90 CounterUnit unit
    pub unit: CounterUnit,
    /// trace_perfetto.cpp:100-117 TrackImpl — the lazily-created counter
    /// track (name + generated id + unit); created once on first publish
    /// (cpp:162).
    track: OnceLock<(String, u64)>,
}

impl DriverCounter {
    /// trace_perfetto.hpp:72 + trace_perfetto.cpp:119-122.
    pub const fn new(counter_name: &'static str, counter_unit: CounterUnit) -> DriverCounter {
        DriverCounter {
            name: counter_name,
            value: AtomicI64::new(0),
            unit: counter_unit,
            track: OnceLock::new(),
        }
    }

    /// trace_perfetto.cpp:126-140 DriverCounter::add.
    pub fn add(&self, x: usize) {
        #[cfg(not(feature = "tracing"))]
        {
            // cpp:137-139 — perfetto-less build: (void)x.
            let _ = x;
        }
        #[cfg(feature = "tracing")]
        {
            if !trace_perfetto().is_enabled() {
                return;
            }
            let value_to_add = x as i64;
            let new_val = self.value.fetch_add(value_to_add, Ordering::Relaxed) + value_to_add;
            self.publish(new_val);
        }
    }

    /// trace_perfetto.cpp:142-159 DriverCounter::sub — with the underflow
    /// LOG_E (cpp:151-153).
    pub fn sub(&self, x: usize) {
        #[cfg(not(feature = "tracing"))]
        {
            // cpp:156-158 — perfetto-less build: (void)x.
            let _ = x;
        }
        #[cfg(feature = "tracing")]
        {
            if !trace_perfetto().is_enabled() {
                return;
            }
            let value_to_sub = x as i64;
            let new_val = self.value.fetch_sub(value_to_sub, Ordering::Relaxed) - value_to_sub;
            if new_val < 0 {
                crate::log_e!(
                    "DriverCounter underflow: counter={} value={} delta={}",
                    self.name,
                    new_val,
                    x
                );
            }
            self.publish(new_val);
        }
    }

    /// The live counter value (diagnostic accessor; the C++ `value` member
    /// is private and only read inside add/sub).
    pub fn value(&self) -> i64 {
        self.value.load(Ordering::Relaxed)
    }

    /// trace_perfetto.cpp:161-169 DriverCounter::publish — create the track
    /// once (std::call_once, cpp:162) then TRACE_COUNTER("NPU_MEMORY",
    /// track, v) (cpp:165).
    fn publish(&self, v: i64) {
        let track = self.track.get_or_init(|| {
            // trace_perfetto.cpp:106 getCounterId — std::hash<std::string>.
            // libstdc++'s hash is implementation-defined; any injective-ish
            // hash serves the same purpose (a unique counter id). We use
            // Rust's DefaultHasher (SipHash) — not bit-equal to libstdc++,
            // only used as an id.
            let mut h = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&self.name, &mut h);
            (self.name.to_string(), std::hash::Hasher::finish(&h))
        });

        #[cfg(not(feature = "tracing"))]
        let _ = &track;

        #[cfg(feature = "tracing")]
        {
            let tp = trace_perfetto();
            if !tp.is_enabled() {
                return;
            }
            let tid = unsafe { libc::gettid() };
            tp.write_event(&format!(
                "{{\"cat\": \"NPU_MEMORY\", \"name\": \"counter\", \"ph\": \"C\", \"ts\": {}, \"pid\": {}, \"tid\": {tid}, \"track\": \"{}\", \"track_id\": {}, \"unit\": \"{}\", \"value\": {v}}}",
                monotonic_ns(),
                std::process::id(),
                track.0,
                track.1,
                to_perfetto_unit(self.unit),
            ));
        }
        #[cfg(not(feature = "tracing"))]
        {
            let _ = v;
        }
    }
}

/// trace_perfetto.hpp:95-106 — the inline counters, verbatim names and
/// units.
pub static NPU_MEMORY_ALLOCATED_BYTE_COUNTER: DriverCounter =
    DriverCounter::new("npu_memory_allocated_bytes", CounterUnit::Bytes);
pub static NPU_MEMORY_BUFFER_COUNTER: DriverCounter =
    DriverCounter::new("npu_memory_buffers", CounterUnit::None);
pub static SCRATCH_CACHE_BYTE_COUNTER: DriverCounter =
    DriverCounter::new("scratch_cache_bytes", CounterUnit::Bytes);
pub static SCRATCH_CACHE_BUFFER_COUNTER: DriverCounter =
    DriverCounter::new("scratch_cache_buffers", CounterUnit::None);
pub static PREEMPTION_CACHE_BYTE_COUNTER: DriverCounter =
    DriverCounter::new("preemption_cache_bytes", CounterUnit::Bytes);
pub static PREEMPTION_CACHE_BUFFER_COUNTER: DriverCounter =
    DriverCounter::new("preemption_cache_buffers", CounterUnit::None);

#[cfg(test)]
mod tests {
    use super::*;

    // trace_perfetto.hpp:95-106 — the six inline counters: names and units.
    #[test]
    fn counter_definitions() {
        assert_eq!(
            NPU_MEMORY_ALLOCATED_BYTE_COUNTER.name,
            "npu_memory_allocated_bytes"
        );
        assert_eq!(NPU_MEMORY_ALLOCATED_BYTE_COUNTER.unit, CounterUnit::Bytes);
        assert_eq!(NPU_MEMORY_BUFFER_COUNTER.name, "npu_memory_buffers");
        assert_eq!(NPU_MEMORY_BUFFER_COUNTER.unit, CounterUnit::None);
        assert_eq!(SCRATCH_CACHE_BYTE_COUNTER.name, "scratch_cache_bytes");
        assert_eq!(SCRATCH_CACHE_BYTE_COUNTER.unit, CounterUnit::Bytes);
        assert_eq!(SCRATCH_CACHE_BUFFER_COUNTER.name, "scratch_cache_buffers");
        assert_eq!(SCRATCH_CACHE_BUFFER_COUNTER.unit, CounterUnit::None);
        assert_eq!(PREEMPTION_CACHE_BYTE_COUNTER.name, "preemption_cache_bytes");
        assert_eq!(PREEMPTION_CACHE_BYTE_COUNTER.unit, CounterUnit::Bytes);
        assert_eq!(
            PREEMPTION_CACHE_BUFFER_COUNTER.name,
            "preemption_cache_buffers"
        );
        assert_eq!(PREEMPTION_CACHE_BUFFER_COUNTER.unit, CounterUnit::None);
    }

    // trace_perfetto.cpp:27-36 toPerfettoUnit.
    #[test]
    fn perfetto_unit_mapping() {
        assert_eq!(to_perfetto_unit(CounterUnit::Bytes), "UNIT_SIZE_BYTES");
        assert_eq!(to_perfetto_unit(CounterUnit::None), "UNIT_UNSPECIFIED");
    }

    // trace_perfetto.hpp:21-26 — the category set enabled by the
    // in-process session config (trace_perfetto.cpp:60-66).
    #[test]
    fn enabled_categories() {
        assert_eq!(
            ENABLED_CATEGORIES,
            ["API", "SYS", "NPU_ELF", "NPU_COMPILER", "NPU_MEMORY"]
        );
    }

    // Counter state machine (trace_perfetto.cpp:126-159): without the
    // `tracing` feature add/sub are compile-time no-ops — the value must
    // stay 0, exactly like the C++ perfetto-less build. (With the feature
    // on but ZE_INTEL_NPU_LOGPERFETTO unset in the test env, is_enabled()
    // is false and the value also stays 0 — cpp:128-129.)
    #[test]
    fn counter_disabled_noop() {
        let c = DriverCounter::new("test_counter", CounterUnit::Bytes);
        c.add(10);
        c.sub(4);
        assert_eq!(c.value(), 0);
    }

    // trace_perfetto.cpp:44-49 env parsing: unset / empty / leading '0'
    // disable, anything else enables, "system" is the system backend.
    #[test]
    fn logperfetto_env_parsing() {
        // The global instance reads the env once; test the parse logic on
        // fresh instances via the same constructor rules.
        let parse = |env: Option<&str>| TracePerfetto::parse_env(env);
        assert_eq!(parse(None), (false, false));
        assert_eq!(parse(Some("")), (false, false));
        assert_eq!(parse(Some("0")), (false, false));
        assert_eq!(parse(Some("0xyz")), (false, false));
        assert_eq!(parse(Some("1")), (true, false));
        assert_eq!(parse(Some("system")), (true, true));
    }
}
