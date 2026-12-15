//! Checklist item 87 — Multi-Layer Promotion Stress (HNSW).
//!
//! "Build with low mL / high mL to test 1-layer flat graph vs 10-layer deep
//! graph."
//!
//! ADAPTATION to proxicord: there is NO hierarchy — no layers, no mL, no
//! promotion (flat IVF partitioning only; the absence is stated, not
//! simulated). The honest structure-sweep analog is the list-count axis:
//! `nlist = 1` (one flat list = the "1-layer flat graph") vs `nlist = 64`
//! (deeply partitioned). Pinned: both geometries build over the same
//! corpus, both answer with exact-budget recall 1.0, and the nlist=1 build
//! really is a single list. Build latencies REPORTED (host noise). Status:
//! ADAPTED.

use crate::cx34::*;
use std::time::Instant;

#[test]
fn item_087_flat_nlist1_vs_deep_nlist64() {
    let d = 16usize;
    let n = 800usize;
    let vectors = corpus(n, d, 1087);
    let mut cfg_flat = fast_cfg(n, d);
    cfg_flat.index.nlist = 1;
    let mut cfg_deep = fast_cfg(n, d);
    cfg_deep.index.nlist = 64;

    let t = Instant::now();
    let flat = build(&vectors, d, &cfg_flat);
    let flat_ms = t.elapsed().as_millis();
    let t = Instant::now();
    let deep = build(&vectors, d, &cfg_deep);
    let deep_ms = t.elapsed().as_millis();

    // The structure is what the knob says it is.
    assert_eq!(
        nlist_built(&flat, d),
        1,
        "nlist=1 must build a single flat list"
    );
    assert!(
        nlist_built(&deep, d) >= 32,
        "nlist=64 must build a (near-)fully partitioned structure"
    );

    // Both geometries answer exactly under the exact budget.
    let engine_flat = RetrievalEngine::new(cfg_flat.pipeline.clone());
    let engine_deep = RetrievalEngine::new(cfg_deep.pipeline.clone());
    let b_flat = exact_budget(1, n);
    let b_deep = exact_budget(nlist_built(&deep, d), n);
    for qi in [0usize, 333, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hf = search_exact(&flat, &engine_flat, &b_flat, &q, 10);
        let hd = search_exact(&deep, &engine_deep, &b_deep, &q, 10);
        assert_self_rank1(&hf, qi as u32);
        assert_self_rank1(&hd, qi as u32);
        assert_wellformed(&hf, 10, n);
        assert_wellformed(&hd, 10, n);
        let tf = brute_f64(&vectors, d, &q, 10);
        assert_eq!(
            recall_at(&hf, &tf.iter().map(|t| t.0).collect::<Vec<_>>()),
            1.0,
            "flat structure: recall@10 must be 1.0 under the exact budget (query {qi})"
        );
        assert_eq!(
            recall_at(&hd, &tf.iter().map(|t| t.0).collect::<Vec<_>>()),
            1.0,
            "deep structure: recall@10 must be 1.0 under the exact budget (query {qi})"
        );
    }

    println!("item 87 build latencies (informational): flat={flat_ms}ms deep={deep_ms}ms");
}
