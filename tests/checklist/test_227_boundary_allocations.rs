//! Checklist item 227 — Arena / Slab Allocator Boundary Test.
//!
//! ADAPTED to the engine's real allocator-ish surface — the MemoryEngine
//! LRU arena + the rerank store's row geometry: (a) cache inserts at
//! boundary sizes (capacity-1, exactly capacity, capacity+1) behave
//! deterministically (accept/evict/drop, never corrupt the ledger); (b)
//! the store's row_bytes law: rows tile the buffer EXACTLY (n * row_bytes
//! == bytes) at every dim class — a slab-overrun would break the sum; (c)
//! the allocation ledger (track_alloc/track_free) is exact under paired
//! use.

use crate::cx689::*;

#[test]
fn item_227_boundary_allocations() {
    // (a) Boundary sizes at a 4096-byte capacity.
    let mem = proxicord::engines::memory::MemoryEngine::new(4096);
    mem.cache_put(1, vec![0u8; 4095]); // capacity-1: accepted
    assert_eq!(mem.cache_get(1).map(|v| v.len()), Some(4095));
    mem.cache_put(2, vec![0u8; 4096]); // exactly at capacity: accepted
    assert!(
        mem.cache_get(1).is_none(),
        "the boundary insert must have evicted the older entry"
    );
    mem.cache_put(3, vec![0u8; 4097]); // capacity+1: dropped, never cached
    assert_eq!(
        mem.cache_get(3),
        None,
        "over-boundary insert must be dropped"
    );
    let (_h, _m, evictions) = mem.cache_stats();
    assert!(evictions >= 1, "at least the first entry was evicted");

    // (b) Store row tiling at several dim classes (8 / 17 / 63).
    for &dim in &[8usize, 17, 63] {
        let n = 64;
        let index = ix_build(&corpus(n, dim, 227), dim, &fast_cfg(n, dim));
        let store = index.rerank();
        assert_eq!(
            store.row_bytes() * n,
            store.bytes(),
            "dim {dim}: rows must tile the store buffer exactly"
        );
        store
            .verify_layout()
            .unwrap_or_else(|e| panic!("dim {dim}: layout verify failed: {e}"));
    }

    // (c) The allocation ledger is exact under paired track/track_free.
    let ledger = proxicord::engines::memory::MemoryEngine::new(1024);
    let before = ledger.allocated_bytes();
    ledger.track_alloc(4096);
    assert_eq!(ledger.allocated_bytes(), before + 4096);
    ledger.track_free(4096);
    assert_eq!(
        ledger.allocated_bytes(),
        before,
        "ledger must return exactly"
    );
}
