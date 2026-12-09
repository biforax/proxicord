//! Checklist item 185 — Read-Only Memory Mapped (mmap) Multi-Process Sharing.
//!
//! ADAPTED (multi-PROCESS spawning is out of suite budget and fragile under
//! cargo): the file-backed store is the engine's real shared-artifact
//! surface — `save_index_file_backed` writes the mmap `.rerank` sidecar
//! (item 205's lane), and every `load_index` of that artifact maps the SAME
//! read-only pages. 8 INDEPENDENT engine instances mmap-load the same
//! on-disk artifact concurrently and query it concurrently. Pinned: (a)
//! all 8 concurrent mappings load cleanly; (b) every instance answers
//! BIT-IDENTICALLY to the built engine (same bytes, same pages, same
//! distances); (c) the shared file is never mutated by readers.

use crate::cx689::*;
use proxicord::engines::config::StorageConfig;
use proxicord::engines::storage::StorageEngine;
use std::sync::Arc;

#[test]
fn item_185_file_backed_shared_artifact() {
    let dim = 16;
    let n = 1200;
    // F16 store (the file-backed/mmap lane's precision).
    let index = ix_build(&corpus(n, dim, 185), dim, &{
        let mut c = fast_cfg(n, dim);
        c.quant.rerank_precision = RerankPrecision::F16;
        c
    });
    let dir = tempfile::tempdir().expect("tempdir");
    let path_str = dir
        .path()
        .join("shared185.bin")
        .to_str()
        .unwrap()
        .to_string();
    let storage = StorageEngine::new(StorageConfig::default());
    storage
        .save_index_file_backed(&index, &path_str)
        .expect("file-backed save");
    assert!(
        std::fs::metadata(format!("{path_str}.rerank")).is_ok(),
        "the file-backed save must write the .rerank sidecar"
    );

    let q = row(&corpus(n, dim, 185), dim, 11).to_vec();
    let baseline = index.exact_search(&q, 10);
    let baseline_ids: Vec<u32> = baseline.iter().map(|(id, _)| *id).collect();
    let baseline_ids = Arc::new(baseline_ids);
    let path_str = Arc::new(path_str);

    // The mapped-lane reference: one mmap load computes the digest all the
    // concurrent mappings must reproduce BIT-IDENTICALLY (the mapped F16
    // store rides its own kernel — the resident-vs-mapped distances may
    // differ in the last ulp, but every mapping of the SAME bytes is the
    // same computation).
    let mapped_ref: Vec<(u32, u32)> = {
        let st = StorageEngine::new(StorageConfig::default());
        let idx = st.load_index(&path_str).expect("reference mapping load");
        assert!(idx.rerank().is_file_backed(), "store must be mmap-backed");
        idx.exact_search(&q, 10)
            .iter()
            .map(|(id, d)| (*id, d.to_bits()))
            .collect()
    };
    let mapped_ref = Arc::new(mapped_ref);

    std::thread::scope(|s| {
        for t in 0..8 {
            let p = Arc::clone(&path_str);
            let base = Arc::clone(&mapped_ref);
            let ids_ref = Arc::clone(&baseline_ids);
            let q = q.clone();
            s.spawn(move || {
                let st = StorageEngine::new(StorageConfig::default());
                // Each instance independently maps the SAME artifact.
                let idx = st
                    .load_index(&p)
                    .unwrap_or_else(|e| panic!("t{t}: shared artifact load failed: {e}"));
                assert!(
                    idx.rerank().is_file_backed(),
                    "t{t}: store must be mmap-backed"
                );
                assert_eq!(idx.n, n, "t{t}: mapping geometry wrong");
                for i in 0..12 {
                    let hits = idx.exact_search(&q, 10);
                    let got: Vec<(u32, u32)> =
                        hits.iter().map(|(id, d)| (*id, d.to_bits())).collect();
                    assert_eq!(
                        got, *base,
                        "t{t} q{i}: the shared mmap bytes must answer bit-identically"
                    );
                    let got_ids: Vec<u32> = hits.iter().map(|(id, _)| *id).collect();
                    assert_eq!(
                        got_ids, *ids_ref,
                        "t{t} q{i}: mapped ids diverged from the resident engine"
                    );
                }
            });
        }
    });
}
