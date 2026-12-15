//! Checklist item 72 — Reverse Sequential IDs (N, N-1... 0).
//!
//! "Test ID hash-map/lookup table insertion order sensitivity."
//!
//! Native mapping: `build_with_ids` with the REVERSED id vector (row i gets
//! id n-1-i). The engine's id lookup is a HashMap keyed by the FINAL id
//! value — insertion order must be irrelevant. Pinned: the mapping is exact
//! (row_for_id(n-1-i) == i for every row), search answers carry the
//! reversed ids and match a locally computed f64 truth in the same id
//! space, and no id is lost or swapped. Status: IMPLEMENTED.

use crate::cx34::*;

/// f64 truth in the REVERSED id space: row i's public id is (n-1-i).
fn brute_f64_reversed(vectors: &[f32], d: usize, q: &[f32], k: usize) -> Vec<(u32, f32)> {
    let n = vectors.len() / d;
    let mut scored: Vec<(f64, u32)> = (0..n)
        .map(|i| (l2sq_f64(row(vectors, d, i), q), (n - 1 - i) as u32))
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    scored.truncate(k.min(n));
    scored
        .into_iter()
        .map(|(dist, id)| (id, dist as f32))
        .collect()
}

#[test]
fn item_072_reversed_ids_map_and_search_correctly() {
    let d = 16usize;
    let n = 200usize;
    let vectors = corpus(n, d, 1072);
    let ids: Vec<u32> = (0..n as u32).rev().collect(); // row i -> id n-1-i
    let index = IvfIndex::build_with_ids(&vectors, d, &ids, &fast_cfg(n, d), RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("reversed-id build refused: {e}"));

    // The mapping is exact for EVERY row, not a sample.
    for i in 0..n {
        assert_eq!(
            index.public_id(i as u32),
            Some((n - 1 - i) as u32),
            "public_id(row {i})"
        );
        assert_eq!(
            index.row_for_id((n - 1 - i) as u32),
            Some(i as u32),
            "row_for_id(id {})",
            n - 1 - i
        );
    }

    // Search answers in the reversed id space match the f64 truth.
    let engine = RetrievalEngine::new(fast_cfg(n, d).pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    for qi in [0usize, 100, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, (n - 1 - qi) as u32);
        let truth = brute_f64_reversed(&vectors, d, &q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(
            got, want,
            "reversed-id answers must match the f64 truth (query {qi})"
        );
    }
}

#[test]
fn item_072_reversed_vs_identity_builds_answer_identically() {
    // The id vector must not change the GEOMETRY: reversed-id and
    // identity-id builds over the same corpus answer the same rows (ids
    // translated), proving insertion order sensitivity is zero.
    let d = 16usize;
    let n = 128usize;
    let vectors = corpus(n, d, 2072);
    let cfg = fast_cfg(n, d);
    let fwd = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32).unwrap();
    let rev_ids: Vec<u32> = (0..n as u32).rev().collect();
    let rev = IvfIndex::build_with_ids(&vectors, d, &rev_ids, &cfg, RerankPrecision::F32).unwrap();
    let q = vectors[40 * d..41 * d].to_vec();
    let a = fwd.exact_search(&q, 10);
    let b = rev.exact_search(&q, 10);
    // Distances ascend identically (the store is bit-identical); the ids are
    // the same rows under the reversed translation (compared as SETS — exact
    // ties may order differently under the id tie-break).
    for (ha, hb) in a.iter().zip(b.iter()) {
        assert_eq!(ha.1, hb.1, "same distance at the same rank");
    }
    let translated: std::collections::HashSet<u32> = a.iter().map(|h| n as u32 - 1 - h.0).collect();
    let got: std::collections::HashSet<u32> = b.iter().map(|h| h.0).collect();
    assert_eq!(translated, got, "same rows, translated ids");
}
