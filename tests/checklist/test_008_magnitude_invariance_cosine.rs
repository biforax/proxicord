//! Checklist item 8 — Magnitude Invariance (Cosine).
//!
//! "Scale a vector by 1000x and 0.001x and verify identical top-K results
//! under Cosine."
//!
//! Adaptation to proxicord: cosine is not first-class. On a UNIT-norm
//! corpus, L2 ranking IS cosine ranking for any positive query scale:
//! d2(s*q, w) = s^2*|q|^2 + 1 - 2*s*(q.w) is minimized by maximizing q.w
//! regardless of s > 0. The pins: (a) on an ORTHONORMAL BASIS corpus the
//! dot products are exactly {1, 0} — gaps of 2000 at s=1000 — so the top-K
//! id SET must be identical for scale 1.0, 1000.0 and 0.001; (b) on a
//! random unit corpus the self row (dot 1.0 vs ~0.25 for the best
//! impostor) stays rank 1 at every scale — the f32 resolution note is
//! that near-tie dot products below ~ulp(s^2) can permute beyond rank 1,
//! which is plain f32 cancellation, not an engine bug, and is NOT pinned
//! as invariance. Status: ADAPTED (normalized vectors + L2 equivalence;
//! raw-L2 corpora are NOT scale invariant and must not be pinned as such).

use crate::px_common::*;

#[test]
fn query_scaling_preserves_topk_on_an_orthonormal_corpus() {
    let d = 16usize;
    let n = d;
    let mut vectors: Vec<f32> = Vec::new();
    for i in 0..d {
        let mut v = vec![0.0f32; d];
        v[i] = 1.0;
        vectors.extend_from_slice(&v);
    }
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let q0 = row(&vectors, d, 7).to_vec();
    let base = search_exact(&index, &engine, &budget, &q0, n);
    let base_ids: Vec<u32> = base.iter().map(|h| h.0).collect();

    for scale in [1000.0f32, 0.001] {
        let q: Vec<f32> = q0.iter().map(|x| x * scale).collect();
        let hits = search_exact(&index, &engine, &budget, &q, n);
        assert_wellformed(&hits, n, n);
        // Rank 1 must remain the self row (q.w = 1 beats every 0).
        assert_eq!(hits[0].0, 7, "scale {scale}: self row must stay rank 1");
        // The full ordering is preserved: every impostor dot is exactly 0,
        // so the d2 gaps (2000 at s=1000, 0.002 at s=0.001) are far above
        // the f32 ulp at those magnitudes.
        let scaled_ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
        // The impostor block (all at d2 = s^2 + 1) may permute among itself
        // only where the values tie EXACTLY — compare as a set plus the
        // rank-1 pin, and compare the impostor DISTANCES as one flat block.
        let mut got_rest: Vec<u32> = scaled_ids.clone();
        got_rest.retain(|id| *id != 7);
        got_rest.sort();
        let mut want_rest: Vec<u32> = base_ids.clone();
        want_rest.retain(|id| *id != 7);
        want_rest.sort();
        assert_eq!(
            got_rest, want_rest,
            "scale {scale}: the returned id set must be identical (cosine magnitude invariance)"
        );
        let self_dist = hits.iter().find(|h| h.0 == 7).unwrap().1;
        let expect_self = scale * scale * 1.0 + 1.0 - 2.0 * scale; // s^2 - 2s + 1 = (s-1)^2
        assert!(
            (self_dist - expect_self).abs() <= 1e-3 * (1.0 + expect_self.abs()),
            "scale {scale}: self d2 = {self_dist}, algebraic expectation (s-1)^2 = {expect_self}"
        );
    }
}

#[test]
fn self_row_stays_rank1_at_every_scale_on_a_random_unit_corpus() {
    let d = 16usize;
    let n = 128usize;
    let raw = uniform(n, d, 8001, 5.0);
    let vectors = normalized(&raw, d);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let q0 = row(&vectors, d, 7).to_vec();
    for scale in [1.0f32, 1000.0, 0.001] {
        let q: Vec<f32> = q0.iter().map(|x| x * scale).collect();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        assert_eq!(
            hits[0].0, 7,
            "scale {scale}: the self row (dot 1.0) must outrank every impostor \
             (max impostor dot ~0.5) under the L2-cosine equivalence"
        );
    }
}

#[test]
fn corpus_scaling_via_normalization_matches_cosine_ground_truth() {
    // The corpus-side half: a unit-normalized corpus must rank exactly like
    // the external cosine ground truth.
    let d = 8usize;
    let n = 96usize;
    let raw = uniform(n, d, 8002, 9.0);
    let vectors = normalized(&raw, d);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    for qi in [0usize, n / 3, 2 * n / 3] {
        let hits = search_exact(&index, &engine, &budget, row(&vectors, d, qi), 10);
        let ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
        // External cosine ground truth on the normalized corpus: ranking by
        // descending dot product == ascending L2 (all norms are 1).
        let mut truth: Vec<(u32, f64)> = (0..n)
            .filter(|i| *i != qi)
            .map(|i| {
                let dot: f64 = row(&vectors, d, i)
                    .iter()
                    .zip(row(&vectors, d, qi).iter())
                    .map(|(a, b)| (*a as f64) * (*b as f64))
                    .sum();
                (i as u32, -dot)
            })
            .collect();
        truth.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let truth_ids: Vec<u32> = truth.into_iter().map(|(id, _)| id).collect();
        let got_nonself: Vec<u32> = ids.into_iter().filter(|id| *id != qi as u32).collect();
        let want: Vec<u32> = truth_ids.into_iter().take(got_nonself.len()).collect();
        assert_eq!(
            got_nonself, want,
            "unit corpus L2 ranking must equal the external cosine ranking (query {qi})"
        );
    }
}
