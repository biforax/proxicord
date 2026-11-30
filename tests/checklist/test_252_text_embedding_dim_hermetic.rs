//! Checklist item 252 — Real-World Text Embeddings (OpenAI / BGE / E5).
//!
//! N/A (the real-data leg) + HERMETIC SYNTHETIC probe: the local
//! dbpedia-openai-100k corpus (100k x 1536) is far over the suite's
//! bounded budget (corpora <= 20k vectors; a 1536-d build at that scale is
//! minutes, not seconds). The honest substitute: an OpenAI-like HERMETIC
//| corpus at the REAL dimensionality — 1536-d, unit-normalized, clustered
//| (real text embeddings are normalized and anisotropic-clustered). Pinned
//| (bounded n=200): build at d=1536, self-retrieval rank 1, exact-budget
//| pipeline == the engine's exact scan, f64 distance-value fidelity.

use crate::cx689::*;

#[test]
fn item_252_text_embedding_dim_hermetic() {
    let dim = 1536;
    let n = 200;
    // Clustered, then EXTERNALLY unit-normalized (the OpenAI-embedding shape).
    let raw = corpus(n, dim, 252);
    let vectors = normalized(&raw, dim);
    let cfg = fast_cfg(n, dim);
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("1536-d build refused: {e}"));
    let built = nlist_built(&index, dim);
    assert!(built >= 1);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // Self-retrieval at the real dimensionality.
    for &i in &[0usize, n / 2, n - 1] {
        let hits = search_exact(&index, &engine, &budget, row(&vectors, dim, i), 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, i as u32);
    }

    // Exact-budget == the engine's exact scan (cosine-equivalent ordering
    // under unit norms).
    for &qi in &[n / 4, 3 * n / 4] {
        let q = row(&vectors, dim, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        let bf = index.exact_search(&q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = bf.iter().map(|h| h.0).collect();
        assert_eq!(got, want, "1536-d: exact-budget diverged at query {qi}");
    }

    // Distance-value fidelity vs the f64 reference.
    let q = row(&vectors, dim, 0).to_vec();
    for h in index.exact_search(&q, 3) {
        let ref_d = l2sq_f64(row(&vectors, dim, h.0 as usize), &q);
        assert!(
            (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
            "1536-d distance {} vs f64 {ref_d}",
            h.1
        );
    }
}
