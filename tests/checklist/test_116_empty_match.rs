//! Checklist item 116 — Range / Radius Search (Empty Match).
//!
//! "Query with tiny radius where 0 points qualify; verify empty result."
//!
//! ADAPTATION: no radius surface (absence stated). The empty-match contract
/// is pinned through the two real paths a tiny radius produces: (a) a
/// caller-side `d <= T` filter over the exhaustive enumeration with T below
/// the nearest true distance yields EMPTY (the honest 0-qualifying
/// outcome), and (b) the engine's own reachable empty answer — the fully
/// hard-purged index answers empty on every lane (extends item 127's pin
/// to the enumeration surface: rows stay but the facade filters them).
/// Status: ADAPTED.
use crate::cx34::*;

#[test]
fn item_116_zero_qualifying_matches_yield_empty() {
    let d = 16usize;
    let n = 200usize;
    let mut e = engine_build(n, d, 1116);
    let vectors = corpus(n, d, 1116);
    let cloned = e.clone_index().expect("clone");
    let q = vectors[50 * d..51 * d].to_vec();

    // (a) A radius below the nearest true distance: the caller-side filter
    // over the exhaustive enumeration yields EMPTY — no fabricated point.
    // The cutoff query sits BETWEEN grid points of the corpus (not a row
    // itself), so the nearest true distance is strictly positive.
    let mut q = vectors[50 * d..51 * d].to_vec();
    for c in q.iter_mut() {
        *c += 0.01;
    }
    let all = cloned.exact_search_all(&q);
    let nearest_true = all[0].1;
    assert!(nearest_true > 0.0, "the perturbed query has no exact match");
    let tiny_radius = nearest_true * 0.5; // strictly below the nearest
    let matches: Vec<(u32, f32)> = all
        .iter()
        .copied()
        .filter(|(_, dist)| *dist <= tiny_radius)
        .collect();
    assert!(
        matches.is_empty(),
        "0 qualifying points must produce an empty result"
    );
    // And with a radius that DOES include the nearest row: exactly 1.
    let one: Vec<(u32, f32)> = all
        .iter()
        .copied()
        .filter(|(_, dist)| *dist <= nearest_true)
        .collect();
    assert_eq!(
        one.len(),
        1,
        "the boundary radius includes exactly the nearest row"
    );

    // (b) The engine's own empty answer: after a full purge every lane
    // returns empty (rows stay in the store; the facade filters).
    let ids: Vec<u32> = (0..n as u32).collect();
    e.remove_vectors(&ids).expect("full purge");
    let r = e.search(&q, 10).expect("pipeline search");
    assert!(r.hits.is_empty(), "0 live vectors: empty result, fast");
    let re = e.exact_search(&q, 10).expect("exact search");
    assert!(re.hits.is_empty(), "0 live vectors: exact lane empty");
}
