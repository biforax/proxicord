//! Checklist item 209 — Multiple Save/Load Cycles (10x Round-Trip).
//!
//! ADAPTATION of "Load -> insert 1k -> save -> reload x10" to bounded scale
//! (100 inserts per cycle): ten sequential load -> shadow-add -> merge ->
//! save cycles must grow the index monotonically with NO drift, and the
//! final artifact must be byte-stable (load -> save again = identical
//! bytes; serialization is deterministic, so round-trips cannot bloat).

use crate::common::{build_engine, synthetic};
use proxicord::api::ProxicordEngine;

#[test]
fn item_209_ten_round_trips_no_drift() {
    let dim = 16;
    let e = build_engine(600, dim, 209);
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx209.bin");
    e.save_index(Some(path.to_str().unwrap()))
        .expect("initial save");

    let mut expected_n = 600usize;
    for cycle in 0..10 {
        let mut fresh = ProxicordEngine::new(crate::common::small_config(600, dim));
        fresh
            .load_index(Some(path.to_str().unwrap()))
            .expect("cycle load must never degrade");
        // Insert 100 fresh vectors through the shadow + merge.
        let extra = synthetic(100, dim, 10, 2000 + cycle as u64);
        fresh.add_vectors(&extra, dim).expect("shadow add");
        assert_eq!(fresh.shadow_len(), 100);
        fresh.merge_shadow().expect("merge");
        expected_n += 100;
        assert_eq!(
            fresh.index_info().map(|i| i.n),
            Some(expected_n),
            "cycle {cycle}: index must grow monotonically, no loss"
        );
        // And the freshly added rows are retrievable.
        let q = &extra[0..dim];
        let r = fresh.exact_search(q, 1).expect("search cycle");
        assert!(
            r.hits.iter().any(|h| h.id >= (expected_n - 100) as u32),
            "cycle {cycle}: newly inserted vector not retrievable: {:?}",
            r.hits
        );
        fresh
            .save_index(Some(path.to_str().unwrap()))
            .expect("cycle save");
    }

    // Byte stability: loading the final artifact and saving it again must
    // produce IDENTICAL bytes (no progressive serialization bloat/drift).
    let final_bytes = std::fs::read(&path).expect("read final");
    let mut fresh = ProxicordEngine::new(crate::common::small_config(600, dim));
    fresh
        .load_index(Some(path.to_str().unwrap()))
        .expect("final load");
    let copy_path = dir.path().join("idx209_copy.bin");
    fresh
        .save_index(Some(copy_path.to_str().unwrap()))
        .expect("copy save");
    let copy_bytes = std::fs::read(&copy_path).expect("read copy");
    assert_eq!(
        final_bytes, copy_bytes,
        "round-trip 11 must be byte-identical: no serialization drift"
    );
}
