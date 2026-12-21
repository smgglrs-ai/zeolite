//! STAGE51-MEM3 (phase 1): THE GLOBAL ALLOCATION PROFILER — the missing
//! diagnosis instrument for the ~14 GB unexplained backend-tail mass.
//!
//! The mile-46 levers each moved ~30 MB at the profile point: the mass is
//! NOT in the predicted classes (const windows are Arc-shared/lazy, the
//! arena is compacted/free-listed). WHAT the mass is made of was unknown:
//! per-op structs? attr BTreeMaps? String keys? Vec slack? the barrier/WLM
//! working state? per-op allocation overhead (many small mallocs)?
//! Something not yet named? This module answers it at the malloc level.
//!
//! A `#[global_allocator]` wrapper over `System` that, when
//! `ZEOLITE_ALLOC_PROFILE` is set, records:
//!   - the global counters: allocation count/bytes, live bytes, PEAK live;
//!   - live bytes + live count + cumulative bytes per power-of-two size
//!     class (the many-small-vs-few-big fork);
//!   - PER-CALLSITE attribution for every allocation at or above
//!     `ZEOLITE_ALLOC_BIG_BYTES` (default 32 KiB — a backtrace is captured
//!     with glibc `backtrace(3)`, hashed to a site id; the site table
//!     tracks live/peak-live/total per callsite, and a ptr->site map makes
//!     deallocs decrement the right site);
//!   - per-callsite FLOW attribution for small allocations, sampled 1-in-
//!     `ZEOLITE_ALLOC_SAMPLE` (default 16384) — smalls cannot be
//!     live-tracked per-site (the ptr map would be millions of entries),
//!     but the flow + the size-class live table + the big-site live table
//!     together attribute the whole mass: unattributed live = global live
//!     - big-site live.
//!
//! Dumps: `dump_summary(tag)` (one line, called per walk member inside
//! maybe_compact) and `dump_full(tag)` (the site table, called near the
//! peak / at walk end; ZEOLITE_ALLOC_PROFILE=2 dumps the full table per
//! member). Site lines carry the raw frame addresses + the glibc
//! `backtrace_symbols` strings + the image base, so
//! scripts/mem3-alloc-attr.py can resolve file:line via addr2line.
//!
//! SAFETY DISCIPLINE (the allocator runs under every allocation in the
//! process):
//!   - a THREAD-LOCAL RECURSION GUARD routes profiler-internal allocations
//!     (HashMap growth, backtrace unwinding, printing) straight to System,
//!     unrecorded — no self-amplification, no re-entrant deadlock (the
//!     site-table mutex is only taken with the guard held clear);
//!   - the real System.alloc/dealloc runs FIRST and the recording after —
//!     glibc's arena lock is released before any unwinder-internal malloc
//!     can re-enter;
//!   - env parsing happens once, on the first allocation, via
//!     libc::getenv (non-allocating);
//!   - when the env var is unset, the per-alloc cost is one relaxed load
//!     (and the counters keep running only if enabled — the disabled path
//!     is a plain passthrough).
//!
//! Byte-neutrality: the profiler only OBSERVES. No pass logic reads it;
//! the blob gates arbitrate as always.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::Mutex;

const MAX_FRAMES: usize = 24;
/// Rust std B-tree: B = 6, leaf/internal nodes hold up to B-1 = 5 KV
/// pairs. The node header (parent ptr + parent_idx + len) plus 5
/// (String, Attribute) pairs — the per-entry estimate used by the IR
/// census (main.rs), kept here next to the malloc-side numbers so both
/// tables cite one constant.
pub const BTREE_B: usize = 6;

static INITIALIZED: AtomicBool = AtomicBool::new(false);
static INIT_LOCK: AtomicBool = AtomicBool::new(false);
static ENABLED: AtomicBool = AtomicBool::new(false);

static N_ALLOC: AtomicU64 = AtomicU64::new(0);
static N_DEALLOC: AtomicU64 = AtomicU64::new(0);
static B_ALLOC: AtomicU64 = AtomicU64::new(0);
static B_DEALLOC: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static SAMPLE_TICK: AtomicU64 = AtomicU64::new(0);

/// 2^0 .. 2^40 — the size-class index of an allocation is
/// (64 - leading_zeros(size - 1)) clamped.
const NCLASS: usize = 42;
static CLASS_LIVE_B: [AtomicU64; NCLASS] = [const { AtomicU64::new(0) }; NCLASS];
static CLASS_LIVE_N: [AtomicU64; NCLASS] = [const { AtomicU64::new(0) }; NCLASS];
static CLASS_TOTAL_B: [AtomicU64; NCLASS] = [const { AtomicU64::new(0) }; NCLASS];

struct Site {
    #[allow(dead_code)]
    hash: u64,
    /// raw frame addresses (stored as usize — Send for the static mutex)
    frames: [usize; MAX_FRAMES],
    depth: usize,
    /// live bytes currently held by this callsite (big allocs only)
    live: u64,
    /// the maximum live this site ever held — the transient-mass column
    peak: u64,
    /// cumulative allocated bytes (big allocs + sampled smalls)
    total: u64,
    n: u64,
}

struct Tables {
    sites: Vec<Site>,
    by_hash: HashMap<u64, u32>,
    /// ptr -> (size, site idx) — only big allocations enter the map
    ptrs: HashMap<usize, (usize, u32)>,
}

static TABLES: Mutex<Option<Tables>> = Mutex::new(None);

thread_local! {
    static GUARD: Cell<u32> = const { Cell::new(0) };
}

fn guard_enter() {
    GUARD.with(|g| g.set(g.get() + 1));
}

fn guard_exit() {
    GUARD.with(|g| g.set(g.get() - 1));
}

fn in_guard() -> bool {
    GUARD.with(|g| g.get() > 0)
}

fn getenv_num(name: &[u8], default: u64) -> u64 {
    let key = name.iter().chain(b"\0".iter()).copied().collect::<Vec<_>>();
    let v = unsafe { libc::getenv(key.as_ptr() as *const libc::c_char) };
    if v.is_null() {
        return default;
    }
    let s = unsafe { std::ffi::CStr::from_ptr(v) }.to_bytes();
    let mut val: u64 = 0;
    let mut any = false;
    for &c in s {
        if c.is_ascii_digit() {
            val = val.saturating_mul(10).saturating_add((c - b'0') as u64);
            any = true;
        } else {
            break;
        }
    }
    if any {
        val
    } else {
        default
    }
}

#[allow(dead_code)]
fn getenv_set(name: &[u8]) -> Option<Vec<u8>> {
    let key = name.iter().chain(b"\0".iter()).copied().collect::<Vec<_>>();
    let v = unsafe { libc::getenv(key.as_ptr() as *const libc::c_char) };
    if v.is_null() {
        return None;
    }
    Some(unsafe { std::ffi::CStr::from_ptr(v) }.to_bytes().to_vec())
}

fn big_threshold() -> u64 {
    // cached in a plain static once initialized (single init under the
    // first-allocation path; read-mostly)
    static BIG: AtomicU64 = AtomicU64::new(0);
    let b = BIG.load(Ordering::Relaxed);
    if b != 0 {
        return b;
    }
    let v = getenv_num(b"ZEOLITE_ALLOC_BIG_BYTES", 32768);
    BIG.store(v, Ordering::Relaxed);
    v
}

fn sample_denom() -> u64 {
    static D: AtomicU64 = AtomicU64::new(0);
    let d = D.load(Ordering::Relaxed);
    if d != 0 {
        return d;
    }
    let v = getenv_num(b"ZEOLITE_ALLOC_SAMPLE", 16384).max(1);
    D.store(v, Ordering::Relaxed);
    v
}

/// THE INIT DISCIPLINE (the 2026-12-08 stack-overflow post-mortem:
/// maybe_init's own allocations — the env-read Vecs, the HashMap —
/// re-entered the alloc hook, which saw INITIALIZED still false and
/// recursed; the SIGSEGV was that recursion blowing the stack):
///   - the hook calls `maybe_init` only OUTSIDE the guard, so the init
///     body's allocations re-enter the hook and sail past init;
///   - INIT_LOCK is the race fence: the winner runs the body, everyone
///     else spins until INITIALIZED flips (the window is microseconds).
fn maybe_init() {
    if INITIALIZED.load(Ordering::Acquire) {
        return;
    }
    if INIT_LOCK
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Acquire)
        .is_err()
    {
        while !INITIALIZED.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        return;
    }
    guard_enter();
    // std env read (allocates — guard-held, unrecorded)
    if std::env::var_os("ZEOLITE_ALLOC_PROFILE").is_some() {
        ENABLED.store(true, Ordering::Release);
        let _ = big_threshold();
        let _ = sample_denom();
        *TABLES.lock().unwrap_or_else(|e| e.into_inner()) = Some(Tables {
            sites: Vec::new(),
            by_hash: HashMap::new(),
            ptrs: HashMap::new(),
        });
    }
    guard_exit();
    INITIALIZED.store(true, Ordering::Release);
}

fn class_of(size: usize) -> usize {
    if size == 0 {
        return 0;
    }
    let c = usize::BITS as usize - (size - 1).leading_zeros() as usize;
    c.min(NCLASS - 1)
}

/// glibc backtrace(3) — unwinding only, no symbolization (that happens at
/// dump time via backtrace_symbols). Non-gnu targets get a no-op (the
/// profiler degrades to counters + size classes).
#[cfg(target_env = "gnu")]
fn capture_trace(buf: &mut [usize; MAX_FRAMES]) -> usize {
    unsafe {
        libc::backtrace(
            buf.as_mut_ptr() as *mut *mut libc::c_void,
            MAX_FRAMES as libc::c_int,
        )
    }
    .max(0) as usize
}

#[cfg(not(target_env = "gnu"))]
fn capture_trace(_buf: &mut [usize; MAX_FRAMES]) -> usize {
    0
}

#[allow(dead_code)]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_frames(frames: &[usize; MAX_FRAMES], depth: usize) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for f in frames.iter().take(depth) {
        let b = (*f as usize).to_le_bytes();
        for x in b {
            h ^= x as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// The shared recording path. `ptr`/`size` describe a fresh allocation
/// (or the post-realloc block). Takes the site-table lock only when a
/// backtrace is captured (big alloc, or the sampled 1-in-N small).
fn record_alloc(ptr: *mut u8, size: usize) {
    if in_guard() {
        return;
    }
    N_ALLOC.fetch_add(1, Ordering::Relaxed);
    B_ALLOC.fetch_add(size as u64, Ordering::Relaxed);
    let live = LIVE.fetch_add(size as i64, Ordering::Relaxed) + size as i64;
    let mut cur = PEAK.load(Ordering::Relaxed);
    while (live as u64) > cur {
        match PEAK.compare_exchange_weak(cur, live as u64, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(v) => cur = v,
        }
    }
    let cls = class_of(size);
    CLASS_LIVE_B[cls].fetch_add(size as u64, Ordering::Relaxed);
    CLASS_LIVE_N[cls].fetch_add(1, Ordering::Relaxed);
    CLASS_TOTAL_B[cls].fetch_add(size as u64, Ordering::Relaxed);

    let big = size as u64 >= big_threshold();
    let sampled = !big && (SAMPLE_TICK.fetch_add(1, Ordering::Relaxed) % sample_denom()) == 0;
    if !big && !sampled {
        return;
    }
    guard_enter();
    // capture + table update with the guard held: the unwinder's own
    // mallocs bypass recording (no recursion, no self-count)
    let mut frames = [0usize; MAX_FRAMES];
    let depth = capture_trace(&mut frames);
    let hash = if depth > 0 {
        hash_frames(&frames, depth)
    } else {
        0
    };
    let mut tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = tables.as_mut() {
        let idx = match t.by_hash.get(&hash) {
            Some(&i) => i as usize,
            None => {
                let idx = t.sites.len() as u32;
                t.sites.push(Site {
                    hash,
                    frames,
                    depth,
                    live: 0,
                    peak: 0,
                    total: 0,
                    n: 0,
                });
                t.by_hash.insert(hash, idx);
                idx as usize
            }
        };
        let site = &mut t.sites[idx];
        site.total += size as u64;
        site.n += 1;
        if big {
            site.live += size as u64;
            if site.live > site.peak {
                site.peak = site.live;
            }
            t.ptrs.insert(ptr as usize, (size, idx as u32));
        }
    }
    guard_exit();
}

/// The dealloc side: counters + class bookkeeping always; the site's
/// live column only for big blocks (they are the only ones in the ptr
/// map). Returns nothing — the ptr lookup happens under the guard.
fn record_dealloc(ptr: *mut u8, size: usize) {
    if in_guard() {
        return;
    }
    N_DEALLOC.fetch_add(1, Ordering::Relaxed);
    B_DEALLOC.fetch_add(size as u64, Ordering::Relaxed);
    LIVE.fetch_sub(size as i64, Ordering::Relaxed);
    let cls = class_of(size);
    CLASS_LIVE_B[cls].fetch_sub(size as u64, Ordering::Relaxed);
    CLASS_LIVE_N[cls].fetch_sub(1, Ordering::Relaxed);

    if (size as u64) < big_threshold() {
        return;
    }
    guard_enter();
    {
        let mut tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = tables.as_mut() {
            if let Some((sz, idx)) = t.ptrs.remove(&(ptr as usize)) {
                t.sites[idx as usize].live = t.sites[idx as usize].live.saturating_sub(sz as u64);
            }
        }
    }
    guard_exit();
}

pub struct ProfilingAlloc;

unsafe impl GlobalAlloc for ProfilingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if p.is_null() {
            return p;
        }
        if !in_guard() && !INITIALIZED.load(Ordering::Acquire) {
            maybe_init();
        }
        if ENABLED.load(Ordering::Acquire) {
            record_alloc(p, layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(layout);
        if p.is_null() {
            return p;
        }
        if !in_guard() && !INITIALIZED.load(Ordering::Acquire) {
            maybe_init();
        }
        if ENABLED.load(Ordering::Acquire) {
            record_alloc(p, layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        if ENABLED.load(Ordering::Acquire) {
            record_dealloc(ptr, layout.size());
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let old_size = layout.size();
        let p = System.realloc(ptr, layout, new_size);
        if p.is_null() {
            return p;
        }
        if !in_guard() && !INITIALIZED.load(Ordering::Acquire) {
            maybe_init();
        }
        if ENABLED.load(Ordering::Acquire) {
            // the old block is gone either way (the ptr map entry dies
            // even when System.realloc kept the address — record_alloc
            // re-inserts under the new size)
            record_dealloc(ptr, old_size);
            record_alloc(p, new_size);
        }
        p
    }
}

#[global_allocator]
static ALLOCATOR: ProfilingAlloc = ProfilingAlloc;

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}

fn fmt_mb(b: u64) -> String {
    format!("{:.1} MB", b as f64 / 1048576.0)
}

/// One summary line per call site (the per-member curve). Stderr — stdout
/// stays byte-comparable.
pub fn dump_summary(tag: &str) {
    if !enabled() {
        return;
    }
    guard_enter();
    let live = LIVE.load(Ordering::Relaxed).max(0) as u64;
    eprintln!(
        "alloc-profile: [{tag}] live {} peak {} allocs {} ({} B) deallocs {} ({} B)",
        fmt_mb(live),
        fmt_mb(PEAK.load(Ordering::Relaxed)),
        N_ALLOC.load(Ordering::Relaxed),
        B_ALLOC.load(Ordering::Relaxed),
        N_DEALLOC.load(Ordering::Relaxed),
        B_DEALLOC.load(Ordering::Relaxed),
    );
    guard_exit();
}

/// The full site table — the phase-1 deliverable's raw material. Sorted by
/// per-site PEAK live (the transient-mass column), top 40; then by current
/// live, top 20; then by cumulative flow, top 20. Each site line carries
/// its glibc symbol strings (leaf names; addr2line via the companion
/// script resolves file:line) and the raw frame addresses.
pub fn dump_full(tag: &str) {
    if !enabled() {
        return;
    }
    guard_enter();
    let live = LIVE.load(Ordering::Relaxed).max(0) as u64;
    eprintln!(
        "alloc-profile: === FULL DUMP [{tag}] live {} peak {} allocs {} ({} B) ===",
        fmt_mb(live),
        fmt_mb(PEAK.load(Ordering::Relaxed)),
        N_ALLOC.load(Ordering::Relaxed),
        B_ALLOC.load(Ordering::Relaxed),
    );
    // the size-class live table (the many-small-vs-few-big fork)
    for c in 0..NCLASS {
        let lb = CLASS_LIVE_B[c].load(Ordering::Relaxed);
        let ln = CLASS_LIVE_N[c].load(Ordering::Relaxed);
        let tb = CLASS_TOTAL_B[c].load(Ordering::Relaxed);
        if tb == 0 {
            continue;
        }
        let lo = if c == 0 { 0 } else { 1usize << (c - 1) };
        let hi = 1usize << c;
        eprintln!(
            "alloc-profile: class [{lo},{hi}) live {} in {} blocks (total flow {})",
            fmt_mb(lb),
            ln,
            fmt_mb(tb),
        );
    }
    // the image base for addr2line (PIE: vaddr = runtime - base)
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
            let exe_s = exe.to_string_lossy().to_string();
            for line in maps.lines() {
                if line.ends_with(&exe_s) {
                    if let Some(start) = line.split('-').next() {
                        if let Ok(a) = usize::from_str_radix(start, 16) {
                            eprintln!("alloc-profile: image_base 0x{a:x} ({exe_s})");
                            break;
                        }
                    }
                }
            }
        }
    }
    let tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(t) = tables.as_ref() else {
        guard_exit();
        return;
    };
    let big_live: u64 = t.sites.iter().map(|s| s.live).sum();
    eprintln!(
        "alloc-profile: big-site live {} of live {} (unattributed live {} — smalls + slack)",
        fmt_mb(big_live),
        fmt_mb(live),
        fmt_mb(live.saturating_sub(big_live)),
    );
    let mut order: Vec<u32> = (0..t.sites.len() as u32).collect();
    let sections: [(&str, fn(&Site) -> u64, usize); 3] = [
        ("PEAK-LIVE", |s: &Site| s.peak, 40),
        ("LIVE", |s: &Site| s.live, 20),
        ("TOTAL-FLOW", |s: &Site| s.total, 20),
    ];
    for (name, key, topn) in sections {
        order.sort_by_key(|&i| std::cmp::Reverse(key(&t.sites[i as usize])));
        eprintln!("alloc-profile: --- top {topn} sites by {name} ---");
        for &i in order.iter().take(topn) {
            let s = &t.sites[i as usize];
            if key(s) == 0 {
                break;
            }
            eprintln!(
                "alloc-profile: site#{i} live {} peak {} total {} n={}",
                fmt_mb(s.live),
                fmt_mb(s.peak),
                fmt_mb(s.total),
                s.n
            );
            // glibc symbolization (function+offset) — the leaf names; the
            // addresses below let the script run addr2line for file:line
            if s.depth > 0 && cfg!(target_env = "gnu") {
                let syms = unsafe {
                    libc::backtrace_symbols(
                        s.frames.as_ptr() as *mut *mut libc::c_void,
                        s.depth as i32,
                    )
                };
                if !syms.is_null() {
                    for k in 0..s.depth {
                        let c = unsafe { *syms.add(k) };
                        if c.is_null() {
                            break;
                        }
                        let sym = unsafe { std::ffi::CStr::from_ptr(c) }
                            .to_string_lossy()
                            .into_owned();
                        eprintln!("alloc-profile:   [{k}] {sym}");
                    }
                    unsafe { libc::free(syms as *mut libc::c_void) };
                }
            }
            let addrs: Vec<String> = s
                .frames
                .iter()
                .take(s.depth)
                .map(|f| format!("{:x}", *f as usize))
                .collect();
            eprintln!("alloc-profile:   addrs {}", addrs.join(" "));
        }
    }
    guard_exit();
}
