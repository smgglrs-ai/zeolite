//! vpu_driver/source/utilities/timer.{hpp,cpp} — getAbsoluteTimePoint /
//! getAbsoluteTimeoutNanoseconds / getHostTimestamp. The L0 layer's
//! synchronize paths are built on these (cmdqueue.cpp:367, fence.cpp:39,
//! event.cpp:85).

/// timer.cpp:40-59 getAbsoluteTimeoutNanoseconds.
pub fn get_absolute_timeout_nanoseconds(user_timeout: u64) -> i64 {
    let timeout = if user_timeout > i64::MAX as u64 {
        i64::MAX
    } else {
        user_timeout as i64
    };

    let start_ns = monotonic_ns();
    let max_ns = i64::MAX;

    if timeout >= max_ns {
        return max_ns;
    }
    // Overflow-safe equivalent of the C++ second check.
    match start_ns.checked_add(timeout) {
        Some(sum) if sum >= max_ns => max_ns,
        Some(sum) => sum,
        None => max_ns,
    }
}

/// timer.cpp:32-38 getAbsoluteTimePoint — represented as the absolute
/// monotonic deadline in nanoseconds (the Rust VpuJob::wait_for_completion
/// takes exactly that).
pub fn get_absolute_time_point_ns(user_timeout: u64) -> i64 {
    get_absolute_timeout_nanoseconds(user_timeout)
}

/// timer.cpp:61-74 getHostTimestamp — CLOCK_MONOTONIC_RAW in ns.
pub fn get_host_timestamp(host_timestamp: &mut u64) -> bool {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: plain clock_gettime into a local timespec.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC_RAW, &mut ts) } != 0 {
        return false;
    }
    *host_timestamp = ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64;
    true
}

/// steady_clock::now().time_since_epoch() in ns — the clock the Stage 1-3
/// VpuJob::wait_for_completion deadline is expressed against (job.cpp
/// waitForCompletion uses VPU::getAbsoluteTimeoutNanoseconds too).
pub fn monotonic_ns() -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: plain clock_gettime into a local timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as i64 * 1_000_000_000 + ts.tv_nsec as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn absolute_timeout() {
        assert_eq!(get_absolute_timeout_nanoseconds(u64::MAX), i64::MAX);
        let now = monotonic_ns();
        let abs = get_absolute_timeout_nanoseconds(1_000_000);
        assert!(abs >= now + 999_000 && abs <= now + 1_001_000);
        let mut ts = 0u64;
        assert!(get_host_timestamp(&mut ts));
        assert!(ts > 0);
        let _ = Instant::now();
    }
}
