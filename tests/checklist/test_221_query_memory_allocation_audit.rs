//! Checklist item 221 — Query Memory Allocation Audit.
//!
//! ADAPTED (honest instrumentation): malloc interception without an
//! allocator shim is impossible in a parallel suite (other tests pollute
//! the counts), so the audit runs in a DEDICATED CHILD PROCESS: this binary
//! re-execs itself (`run_child_leg`) with a counting global allocator
//! compiled into it, `--test-threads 1` and a unique single-test filter —
//! a clean single-threaded window. The child measures heap-ALLOCATION
//! EVENTS during 1000 steady-state queries (after build + warmup) and
//! writes the count; the parent asserts a bounded per-query ceiling
//! (reported, generous: catches an O(N)-allocations-per-query pathology,
//! not honest per-query LUT/heap/result allocations).

use crate::cx689::*;
use std::sync::atomic::{AtomicU64, Ordering};

// The counting shim is compiled into this test binary (one
// #[global_allocator] per binary) and only OBSERVES.
pub struct CountingAlloc;
pub static ALLOC_EVENTS: AtomicU64 = AtomicU64::new(0);
pub static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        ALLOC_EVENTS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { std::alloc::System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        ALLOC_EVENTS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { std::alloc::System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        ALLOC_EVENTS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(
            new_size.saturating_sub(layout.size()) as u64,
            Ordering::Relaxed,
        );
        unsafe { std::alloc::System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: CountingAlloc = CountingAlloc;

/// The child leg: runs alone in its own process; writes the audit line.
#[test]
fn item_221_alloc_window_child() {
    if !is_child_leg() {
        return; // ordinary suite run: no-op (the measurement needs exclusivity)
    }
    let dim = 16;
    let n = 1200;
    let engine = engine_cpu(n, dim, 221);
    let cv = corpus(n, dim, 221);
    let queries: Vec<Vec<f32>> = (0..64)
        .map(|i| row(&cv, dim, (i * 13) % n).to_vec())
        .collect();
    // Warmup: steady state (page tables, allocator arenas, trace buffers).
    for i in 0..200 {
        let _ = engine
            .search(&queries[i % queries.len()], 10)
            .expect("warmup");
    }

    let before_events = ALLOC_EVENTS.load(Ordering::Relaxed);
    let before_bytes = ALLOC_BYTES.load(Ordering::Relaxed);
    for i in 0..1000 {
        let _ = engine
            .search(&queries[i % queries.len()], 10)
            .expect("audit query");
    }
    let events = ALLOC_EVENTS.load(Ordering::Relaxed) - before_events;
    let bytes = ALLOC_BYTES.load(Ordering::Relaxed) - before_bytes;

    let out = std::env::var("PX_221_OUT").expect("audit output path");
    std::fs::write(
        &out,
        format!("events={events} bytes={bytes} queries=1000\n"),
    )
    .expect("write audit");
}

#[test]
fn item_221_query_memory_allocation_audit() {
    let dir = tempfile::tempdir().expect("tmp");
    let out = dir.path().join("audit221.txt");
    let out_str = out.to_string_lossy().to_string();
    let ok = run_child_leg(
        "item_221_alloc_window_child",
        &[("PX_221_OUT", out_str.as_str())],
        &[],
        120,
    );
    assert!(
        ok,
        "item 221: the allocation-audit child leg failed to run cleanly"
    );
    let text = std::fs::read_to_string(&out).expect("audit file");
    let mut events = 0u64;
    for tok in text.split_whitespace() {
        if let Some(v) = tok.strip_prefix("events=") {
            events = v.parse().expect("events parse");
        }
    }
    let per_query = events as f64 / 1000.0;
    println!("item 221: {events} alloc events / 1000 queries = {per_query:.1} per query ({text})");
    assert!(
        events <= 500_000,
        "hot-path allocation pathology: {events} events over 1000 queries \
         ({per_query:.0}/query) — an O(N)-per-query allocation storm"
    );
}
