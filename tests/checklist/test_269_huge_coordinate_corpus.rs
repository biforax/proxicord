//! Checklist item 269 — Huge Coordinate Datasets ([-1e5, +1e5]).
//!
//! REAL: the corpus scaled up to ±1e5 — squared distances reach ~1e12,
//| where f32 accumulation loses low-order bits. Pinned: (a) ordering
//| parity vs the f64 reference for sampled queries (the squared-distance
//| precision loss must not scramble the nearest-neighbor order); (b)
//| distance VALUES stay within a 1e-3 relative envelope of the f64
//| reference (the honest precision-loss bound at this scale); (c) no
//| overflow to Inf / NaN anywhere.

use crate::cx689::*;

#[test]
fn item_269_huge_coordinate_corpus() {
    let dim = 16;
    let n = 1200;
    let scale = 1e5f32;
    let mut s = 2691u64 | 1;
    let vectors: Vec<f32> = (0..n * dim).map(|_| lcg(&mut s) * 2.0 * scale).collect();

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    for qi in (0..n).step_by(101) {
        let q = row(&vectors, dim, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        let truth = brute_f64(&vectors, dim, &q, 10);

        // (c) No overflow.
        for (_, d) in &hits {
            assert!(d.is_finite(), "huge-scale distance overflowed to Inf/NaN");
        }

        // (a) Ordering parity: rank-1 exact; set parity with tie tolerance
        // (f32 at 1e12 has ~1e5 absolute ulp — near-boundary swaps allowed).
        assert_eq!(
            hits[0].0, truth[0].0,
            "huge-scale query {qi}: rank-1 diverged from f64 truth"
        );
        let truth_ids: std::collections::HashSet<u32> = truth.iter().map(|t| t.0).collect();
        let got_ids: std::collections::HashSet<u32> = hits.iter().map(|h| h.0).collect();
        if got_ids != truth_ids {
            let boundary = truth[9].1 as f64;
            for id in got_ids.symmetric_difference(&truth_ids) {
                let d = l2sq_f64(row(&vectors, dim, *id as usize), &q);
                assert!(
                    (d - boundary).abs() <= 1e-4 * boundary.max(1e-300),
                    "huge-scale query {qi}: non-tie divergence at id {id} \
                     (d={d}, boundary={boundary})"
                );
            }
        }

        // (b) Value envelope.
        for h in &hits[..3] {
            let ref_d = l2sq_f64(row(&vectors, dim, h.0 as usize), &q);
            assert!(
                (h.1 as f64 - ref_d).abs() <= 1e-3 * ref_d,
                "huge-scale distance {} vs f64 {ref_d}",
                h.1
            );
        }
    }
}
