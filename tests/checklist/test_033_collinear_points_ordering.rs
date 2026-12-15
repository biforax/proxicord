//! Checklist item 33 — Collinear Points Ordering.
//!
//! "Insert points along a single ray (1v, 2v, 3v...) and verify strict
//! monotonic ordering."
//!
//! Adaptation to proxicord: rows k*v for k = 1..32 along one direction;
//! queried from the origin the squared distances are k^2*|v|^2 — strictly
//! monotonic in k. The pin: the full-corpus answer from the origin lists
//! the rows in exact k order with the exact k^2*|v|^2 values; queried from
//! v itself the distances are (k-1)^2*|v|^2. Status: IMPLEMENTED (L2
//! native).

use crate::px_common::*;

#[test]
fn ray_points_order_strictly_monotonic_from_the_origin() {
    let d = 8usize;
    let k_max = 32usize;
    let mut direction = Vec::with_capacity(d);
    let mut s = 33001u64;
    for _ in 0..d {
        direction.push(lcg(&mut s) * 2.0);
    }
    let dir_norm_sq: f64 = direction.iter().map(|x| (*x as f64) * (*x as f64)).sum();
    let mut vectors: Vec<f32> = Vec::new();
    for k in 1..=k_max {
        for c in &direction {
            vectors.push(*c * k as f32);
        }
    }
    let n = k_max;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let origin = vec![0.0f32; d];
    let hits = search_exact(&index, &engine, &budget, &origin, n);
    for (rank, (id, dist)) in hits.iter().enumerate() {
        let k = rank + 1;
        assert_eq!(*id, (k - 1) as u32, "row k*v must appear at rank k");
        let expect = k as f64 * k as f64 * dir_norm_sq;
        assert!(
            (*dist as f64 - expect).abs() <= 1e-4 * (1.0 + expect.abs()),
            "row {k}: d2 = {dist}, expectation k^2*|v|^2 = {expect}"
        );
    }
    // Strict monotonicity (not just non-decreasing).
    for w in hits.windows(2) {
        assert!(
            w[1].1 > w[0].1,
            "collinear ordering must be STRICTLY monotonic"
        );
    }
}

#[test]
fn ray_points_order_strictly_monotonic_from_v() {
    let d = 4usize;
    let k_max = 16usize;
    let mut vectors: Vec<f32> = Vec::new();
    for k in 1..=k_max {
        let mut v = vec![0.0f32; d];
        v[0] = k as f32;
        vectors.extend_from_slice(&v);
    }
    let n = k_max;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = vec![1.0f32, 0.0, 0.0, 0.0]; // v itself
    let hits = search_exact(&index, &engine, &budget, &q, n);
    for (rank, (id, dist)) in hits.iter().enumerate() {
        let k = rank + 1;
        assert_eq!(*id, (k - 1) as u32, "from v, row k*v must appear at rank k");
        let expect = ((k - 1) * (k - 1)) as f64;
        assert!(
            (*dist as f64 - expect).abs() <= 1e-6,
            "row {k}: d2 = {dist}, expectation (k-1)^2 = {expect}"
        );
    }
}
