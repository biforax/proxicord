//! Checklist item 71 — Monotonic Sequential IDs (0, 1, 2...).
//!
//! "Standard ID mapping check."
//!
//! Native mapping: `build_with_ids` with the identity id vector 0..n-1. The
//! engine detects the identity mapping and stores NO id translation tables
//! (`row_to_id`/`id_to_row` stay None — `public_id(row) == row` by
//! construction); explicit ids, search answers and the f64 ground truth all
//! agree. Status: IMPLEMENTED.

use crate::cx34::*;

#[test]
fn item_071_identity_ids_search_and_map_correctly() {
    let d = 16usize;
    let n = 200usize;
    let vectors = corpus(n, d, 1071);
    let ids: Vec<u32> = (0..n as u32).collect();
    let index = IvfIndex::build_with_ids(&vectors, d, &ids, &fast_cfg(n, d), RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("identity build refused: {e}"));

    // The identity mapping: every public id maps to its own row.
    for i in [0usize, 1, 99, n - 1] {
        assert_eq!(index.public_id(i as u32), Some(i as u32), "public_id({i})");
        assert_eq!(
            index.row_for_id(i as u32),
            Some(i as u32),
            "row_for_id({i})"
        );
    }

    // Search answers carry the sequential ids, matching the f64 truth.
    let engine = RetrievalEngine::new(fast_cfg(n, d).pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    for qi in [0usize, 55, 150] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, qi as u32);
        let truth = brute_f64(&vectors, d, &q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(
            got, want,
            "sequential-id answers must match the f64 truth (query {qi})"
        );
    }

    // The engine facade serves the same id space.
    let mut e = ProxicordEngine::new(engine_cfg(n, d));
    e.build(vectors.clone(), d).expect("facade build");
    let r = e
        .search(&vectors[80 * d..81 * d], 5)
        .expect("facade search");
    assert_eq!(
        r.hits[0].id, 80,
        "facade self-retrieval with the sequential id"
    );
}
