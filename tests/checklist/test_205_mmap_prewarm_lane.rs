//! Checklist item 205 — Memory-Mapped (mmap) Cold vs Warm Load.
//!
//! ADAPTATION: the prewarm lane is REAL (`RerankStore::prewarm_f16`, the
//! startup-only page prewarm over the F16 store, reached through the
//! checksummed mmap rerank sidecar — `save_index_file_backed` writes
//! `<path>.rerank`, `load_index` maps it back file-backed). Timing
//! comparisons cold-vs-warm are host-noise-dominated on a shared machine,
//! so the ASSERTED pins are functional: the mmap-sidecar artifact
//! round-trips, prewarm touches real bytes, and query results are
//! bit-identical before and after the prewarm. Measured latencies are
//! REPORTED, not asserted.

use crate::common::{f16_config, synthetic};
use proxicord::engines::config::{RerankPrecision, StorageConfig};
use proxicord::engines::index::IvfIndex;
use proxicord::engines::storage::StorageEngine;
use std::time::Instant;

#[test]
fn item_205_mmap_prewarm_lane() {
    let n = 800;
    let dim = 16;
    let corpus = synthetic(n, dim, 100, 205);

    // Build a resident F16 index, then push it through the file-backed
    // (mmap rerank sidecar) save path.
    let index = IvfIndex::build(&corpus, dim, &f16_config(n, dim), RerankPrecision::F16)
        .expect("build F16");
    assert!(!index.rerank().is_file_backed(), "fixture starts resident");
    assert!(
        index.rerank().resident_bytes() > 0,
        "fixture has real F16 bytes"
    );

    let dir = tempfile::tempdir().expect("tmp");
    let path_str = dir.path().join("idx205.bin").to_str().unwrap().to_string();
    let storage = StorageEngine::new(StorageConfig::default());
    storage
        .save_index_file_backed(&index, &path_str)
        .expect("file-backed save");
    // The rerank sidecar exists beside the artifact.
    let sidecar = std::fs::metadata(format!("{path_str}.rerank")).expect("rerank sidecar");
    assert!(
        sidecar.len() >= n as u64,
        "sidecar carries the packed F16 rows"
    );

    // Cold load: the store is mmap-backed with ZERO resident payload.
    let loaded = storage.load_index(&path_str).expect("cold load");
    assert!(
        loaded.rerank().is_file_backed(),
        "loaded store must be mmap-backed"
    );
    assert_eq!(
        loaded.rerank().resident_bytes(),
        0,
        "no heap payload behind the mmap"
    );

    // Query COLD (first touch: page faults), prewarm, query WARM: the hits
    // must be bit-identical.
    let q = &corpus[91 * dim..92 * dim];
    let t_cold = Instant::now();
    let cold = loaded.exact_search(q, 10);
    let cold_us = t_cold.elapsed().as_micros();

    let touched = loaded.prewarm_f16();
    assert!(
        touched > 0,
        "prewarm must touch the mmap-backed F16 store (touched {touched} bytes)"
    );

    let t_warm = Instant::now();
    let warm = loaded.exact_search(q, 10);
    let warm_us = t_warm.elapsed().as_micros();
    assert_eq!(cold, warm, "prewarm must never change results");
    eprintln!(
        "item 205 (informational, not asserted): cold first-query {cold_us} us, post-prewarm {warm_us} us"
    );
}
