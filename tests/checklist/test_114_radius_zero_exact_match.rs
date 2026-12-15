//! Checklist item 114 — Range / Radius Search (radius = 0.0).
//!
//! "Verify only exact matches are returned."
//!
//! ADAPTATION: proxicord has NO range/radius search surface (the search API
//! is top-k over squared-L2 only — absence stated). The honest radius=0
/// contract lives on the engine's exhaustive enumeration surface
/// (`exact_search_all` — the stream a radius filter would consume):
/// a self-query yields EXACTLY ONE hit at distance exactly 0.0 (the exact
/// match), no other row sits at 0.0, and a caller-side `d <= 0.0` filter
/// over the full enumeration reproduces the same single-member set.
/// Status: ADAPTED.
use crate::cx34::*;

#[test]
fn item_114_radius_zero_selects_only_the_exact_match() {
    let d = 16usize;
    let n = 300usize;
    let vectors = corpus(n, d, 1114);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    for qi in [0usize, 150, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        // The exhaustive enumeration a radius filter would scan.
        let all = index.exact_search_all(&q);
        assert_eq!(
            all.len(),
            n,
            "the enumeration covers the whole corpus, sorted"
        );
        // Exactly one exact match, and it is the query's own row.
        let exact: Vec<(u32, f32)> = all
            .iter()
            .copied()
            .filter(|(_, dist)| *dist == 0.0)
            .collect();
        assert_eq!(
            exact,
            vec![(qi as u32, 0.0f32)],
            "radius 0.0 must select exactly the self row (query {qi})"
        );
        // The top of the enumeration is that exact match.
        assert_eq!(all[0].0, qi as u32);
        assert_eq!(all[0].1, 0.0);
    }
}
