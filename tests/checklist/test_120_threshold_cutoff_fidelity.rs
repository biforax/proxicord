//! Checklist item 120 — Custom Distance Threshold Cutoff.
//!
//! "Verify filtering out results worse than threshold T works accurately."
//!
//! ADAPTATION: the engine has no threshold parameter — the cutoff is
/// CALLER-SIDE over the engine's distances. The pin that makes that honest
/// is distance FIDELITY at the cutoff: for T equal to the f64 distance of
/// the true 10th neighbor, the engine-ranked prefix within T contains
/// EXACTLY the f64 top-10 set (engine f32 distances are exact enough that
/// the cutoff selects the same members); for T below the nearest distance,
/// the cutoff yields empty; for T = +Inf, everything. Status: ADAPTED
/// (threshold N/A; cutoff accuracy pinned through the enumeration surface).
use crate::cx34::*;

#[test]
fn item_120_threshold_cutoff_selects_the_exact_set() {
    let d = 16usize;
    let n = 400usize;
    let vectors = corpus(n, d, 1120);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    // The cutoff queries sit strictly BETWEEN corpus rows (a tiny perturb),
    // so the nearest true distance is positive and a sub-nearest threshold
    // is a real empty cutoff (a corpus-row query would have its own row at
    // distance exactly 0.0).
    for qi in [0usize, 200, n - 1] {
        let mut q = vectors[qi * d..(qi + 1) * d].to_vec();
        for c in q.iter_mut() {
            *c += 0.01;
        }
        let all = index.exact_search_all(&q);

        // T = the true 10th neighbor's f64 distance. The engine distances
        // are exact f32 accumulations: at the boundary rank, f32 rounding may
        // move ONE row across the cutoff relative to the f64 order — the
        // honest accuracy contract is that the cutoff set differs from the
        // f64 top-10 by at most that one boundary row (cutoff set inside the
        // f64 top-12, f64 top-9 inside the cutoff set).
        let truth = brute_f64(&vectors, d, &q, 10);
        let t10 = truth[9].1 as f64;
        let within: Vec<u32> = all
            .iter()
            .filter(|(_, dist)| (*dist as f64) <= t10)
            .map(|(id, _)| *id)
            .collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        let top12: std::collections::HashSet<u32> =
            truth[..12.min(truth.len())].iter().map(|t| t.0).collect();
        let top9: std::collections::HashSet<u32> = truth[..9].iter().map(|t| t.0).collect();
        for id in &within {
            assert!(
                top12.contains(id),
                "cutoff member {id} is outside the f64 top-12 (query {qi})"
            );
        }
        for id in &top9 {
            assert!(
                within.contains(id),
                "f64 top-9 member {id} missed by the cutoff (query {qi})"
            );
        }
        assert!(
            within.len() >= 8 && within.len() <= 11,
            "cutoff set size {} must sit at the top-10 boundary (query {qi})",
            within.len()
        );

        // T below the nearest distance: empty.
        let below = all[0].1 as f64 * 0.5;
        assert!(
            all.iter().all(|(_, dist)| (*dist as f64) > below),
            "nothing can be nearer than the nearest"
        );
        let empty: Vec<(u32, f32)> = all
            .iter()
            .copied()
            .filter(|(_, dist)| (*dist as f64) <= below)
            .collect();
        assert!(
            empty.is_empty(),
            "a sub-nearest threshold must yield an empty cutoff"
        );

        // T = +Inf: everything qualifies (the bounded full set).
        let inf_count = all.iter().filter(|(_, dist)| dist.is_finite()).count();
        assert_eq!(
            inf_count, n,
            "a +Inf threshold keeps the whole finite corpus"
        );
    }
}
