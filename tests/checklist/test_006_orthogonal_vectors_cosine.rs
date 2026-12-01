//! Checklist item 6 — Orthogonal Vectors (Cosine).
//!
//! "Query strictly orthogonal vectors and verify cosine distance is 1.0."
//!
//! Adaptation to proxicord: cosine is not first-class. For unit orthogonal
//! vectors, ||a-b||^2 = 2 - 2*cos = 2, so cosine distance = d2/2 = 1.0.
//! The pin: the engine's measured d2 between distinct orthonormal basis
//! vectors is 2.0 within epsilon, and between a vector and itself 0.0.
//! Status: ADAPTED (normalized vectors + L2 equivalence, documented).

use crate::px_common::*;

#[test]
fn orthogonal_unit_vectors_have_l2_squared_two() {
    let d = 16usize;
    // The full orthonormal basis e_0..e_{d-1} plus a few unit-scaled
    // half-vectors (still orthogonal to every basis vector they exclude).
    let mut vectors: Vec<f32> = Vec::new();
    for i in 0..d {
        let mut v = vec![0.0f32; d];
        v[i] = 1.0;
        vectors.extend_from_slice(&v);
    }
    let n = d;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let rerank = index.rerank();

    for i in 0..d {
        for j in 0..d {
            let d2 = rerank.dist(i as u32, row(&vectors, d, j));
            if i == j {
                assert_eq!(d2, 0.0, "e_{i} vs e_{i}: d2 must be 0.0");
            } else {
                assert!(
                    (d2 - 2.0).abs() <= 1e-6,
                    "e_{i} vs e_{j} (orthogonal): d2 = {d2}, cosine distance = {} — \
                     must be 1.0 (d2 = 2.0)",
                    d2 / 2.0
                );
            }
        }
    }
}

#[test]
fn orthogonal_query_ranks_every_other_basis_vector_equally() {
    // Query e_0 through the pipeline: every other basis vector is at cosine
    // distance 1.0 — the answer (after e_0 itself) must be one flat block.
    let d = 8usize;
    let mut vectors: Vec<f32> = Vec::new();
    for i in 0..d {
        let mut v = vec![0.0f32; d];
        v[i] = 1.0;
        vectors.extend_from_slice(&v);
    }
    let n = d;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = row(&vectors, d, 0).to_vec();
    let hits = search_exact(&index, &engine, &budget, &q, n);
    assert_wellformed(&hits, n, n);
    assert_self_rank1(&hits, 0);
    for h in &hits[1..] {
        assert!(
            (h.1 - 2.0).abs() <= 1e-5,
            "every non-self basis vector must sit at d2 ~ 2.0 (cosine distance 1.0), got {}",
            h.1
        );
    }
}
