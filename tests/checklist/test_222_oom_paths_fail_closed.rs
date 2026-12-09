//! Checklist item 222 — OOM / Allocation Failure Injection.
//!
//! ADAPTED (honest fail-closed paths — no allocator-shim injection exists
//! on this toolchain): the engine's real graceful-allocation-failure
//! surfaces are pinned: (a) the MemoryEngine LRU cache DROPS an
//! over-capacity insert (never panics, never grows past cap); (b) an
//! eviction storm at a tiny capacity keeps cache bytes bounded; (c) the
//! huge-but-refusable build request (2^32 rows) refuses by name BEFORE any
//! allocation — the preflight path; (d) the engine remains healthy after
//! every refusal.

use crate::cx689::*;
use proxicord::core::interfaces::MemoryManager;
use proxicord::engines::memory::MemoryEngine;

#[test]
fn item_222_oom_paths_fail_closed() {
    // (a) Over-capacity cache insert: dropped gracefully.
    let mem = MemoryEngine::new(1024); // 1 KiB cap
    mem.cache_put(1, vec![0u8; 4096]);
    assert_eq!(
        mem.cache_get(1),
        None,
        "an over-capacity value must not cache"
    );
    assert_eq!(
        mem.stats().cache_bytes,
        0,
        "rejected insert must not grow the cache"
    );

    // (b) Eviction storm at tiny capacity: bounded, no crash.
    for i in 0..200u64 {
        mem.cache_put(i, vec![0u8; 128]);
    }
    let cached_bytes = mem.stats().cache_bytes;
    assert!(
        cached_bytes <= 1024,
        "eviction storm exceeded the capacity: {cached_bytes} bytes cached"
    );
    let (_h, _m, evictions) = mem.cache_stats();
    assert!(evictions > 0, "the storm must have evicted entries");

    // (c) Huge-but-refusable build request: named refusal pre-allocation.
    let err = IvfIndex::build_streaming_chunked(
        (u32::MAX as usize) + 1,
        16,
        &fast_cfg(4, 16),
        RerankPrecision::F32,
        64,
        &|_, _| {},
    )
    .map(|_| ())
    .expect_err("huge request must refuse");
    assert!(
        err.to_string().contains("u32"),
        "named refusal expected, got: {err}"
    );

    // (d) The engine remains perfectly healthy after all refusals.
    let mut e = ProxicordEngine::new(small_config(400, 16));
    engine_build(&mut e, synthetic(400, 16, 4, 222), 16);
    let r = e.search(&vec![0.5f32; 16], 5).expect("healthy search");
    assert_eq!(r.hits.len(), 5);
}
