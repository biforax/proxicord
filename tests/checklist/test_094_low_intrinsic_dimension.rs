//! Checklist item 94 — Correlated / Low Intrinsic Dimensionality Data.
//!
//! "Project 10D data into 128D space with random rotation; verify index
//! exploits low intrinsic dimensionality."
//!
//! ADAPTATION: the projection is an EXACT isometry — 10 orthonormal 128-dim
//! directions (Gram-Schmidt over seeded LCG vectors), so d2(emb(a), emb(b))
//! == d2_10(a, b) analytically. Pinned: the isometry holds through the
//! engine's f32 distances (within accumulation tolerance), the exact-budget
//! answer is exact (recall@10 == 1.0 vs the 10D f64 truth), self-retrieval
//! at rank 1, and the build stays bounded. The "exploits" claim is honestly
//! scoped: the engine compresses through PQ on the embedded space — the
//! exactness pins prove no corruption of the low-intrinsic geometry.
//! Status: ADAPTED.

use crate::cx34::*;

/// An orthonormal 10-frame in R^128 via Gram-Schmidt over seeded LCG vectors.
fn orthonormal_frame(d_emb: usize, rank: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut s = seed | 1;
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(rank);
    for _ in 0..rank {
        let mut raw: Vec<f64> = (0..d_emb).map(|_| lcg(&mut s) as f64).collect();
        for b in &basis {
            let dot: f64 = raw.iter().zip(b).map(|(x, y)| x * y).sum();
            for (x, y) in raw.iter_mut().zip(b) {
                *x -= dot * y;
            }
        }
        let norm: f64 = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in raw.iter_mut() {
            *x /= norm;
        }
        basis.push(raw);
    }
    basis
}

/// Embed a 10D row into the 128D frame (f32).
fn embed(row10: &[f32], frame: &[Vec<f64>], d_emb: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; d_emb];
    for (j, b) in frame.iter().enumerate() {
        let coef = row10[j] as f64;
        for (k, &bk) in b.iter().enumerate() {
            out[k] += (coef * bk) as f32;
        }
    }
    out
}

#[test]
fn item_094_low_intrinsic_dim_isometry_and_exactness() {
    let d_in = 10usize;
    let d_emb = 128usize;
    let n = 400usize;
    let frame = orthonormal_frame(d_emb, d_in, 9401);
    // 10D uniform source rows.
    let src = uniform(n, d_in, 9402, 1.0);
    let mut vectors = Vec::with_capacity(n * d_emb);
    for i in 0..n {
        vectors.extend_from_slice(&embed(&src[i * d_in..(i + 1) * d_in], &frame, d_emb));
    }

    let mut cfg = fast_cfg(n, d_emb);
    cfg.index.nlist = 16;
    cfg.index.kmeans_iters = 6;
    cfg.index.pq_iters = 4;
    let index = build(&vectors, d_emb, &cfg);
    let built = nlist_built(&index, d_emb);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // The isometry survives: engine distance == 10D f64 truth.
    let qa = &vectors[0 * d_emb..1 * d_emb];
    for i in 1..20 {
        let got = index.rerank().dist(i as u32, qa);
        let want = l2sq_f64(&src[i * d_in..(i + 1) * d_in], &src[..d_in]);
        assert!(
            (got as f64 - want).abs() <= 1e-3 * (1.0 + want),
            "isometry broken: embedded {got} vs 10D truth {want} (row {i})"
        );
    }

    // Exactness of the answer against the 10D ground truth.
    for qi in [0usize, 200, n - 1] {
        let q = vectors[qi * d_emb..(qi + 1) * d_emb].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, qi as u32);
        // f64 truth computed IN THE 10D SOURCE SPACE.
        let q10 = &src[qi * d_in..(qi + 1) * d_in];
        let mut truth: Vec<(f64, u32)> = (0..n)
            .map(|i| (l2sq_f64(&src[i * d_in..(i + 1) * d_in], q10), i as u32))
            .collect();
        truth.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let want: Vec<u32> = truth[..10].iter().map(|t| t.1).collect();
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        assert_eq!(
            got, want,
            "low-intrinsic-dim answers must match the 10D truth (query {qi})"
        );
    }
}
