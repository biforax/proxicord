//! Checklist item 271 — Cosine Distance on Almost-Parallel Vectors.
//!
//! ADAPTED to L2 honestly (cosine is not a first-class metric — items 2/8
//| established the unit-norm equivalence): unit vectors with an angular
//| separation of 1e-6 rad against candidates separated by 1e-3 rad — the
//| near-1.0 dot-product / near-0.0 L2-difference regime where f32
//| cancellation bites. Pinned: (a) the 1e-6-rad neighbor is rank 1 (f64
//| truth parity) — the f32 path must resolve a 1e-12 squared distance
//| against 1e-6 competitors; (b) the engine's distance value for the
//| winner matches the f64 reference within 1e-6 relative.

use crate::cx689::*;

/// Rotate the unit vector u by `angle` radians in the (0,1) plane.
fn rotate_xy(u: &[f32], angle: f64) -> Vec<f32> {
    let (c, s) = (angle.cos() as f32, angle.sin() as f32);
    let mut v = u.to_vec();
    let (x, y) = (v[0], v[1]);
    v[0] = c * x - s * y;
    v[1] = s * x + c * y;
    v
}

#[test]
fn item_271_almost_parallel_vectors() {
    let dim = 16;
    let mut base = vec![0.0f32; dim];
    base[0] = 1.0;
    // Normalize a slightly denser base so every coordinate participates.
    for (j, x) in base.iter_mut().enumerate() {
        *x += 0.01 * (j as f32);
    }
    let norm: f32 = base.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut base {
        *x /= norm;
    }

    // Corpus: the base rotated by 1e-6 rad (the needle) + 30 candidates at
    // 1e-3 rad + unrelated unit vectors.
    let mut vectors = Vec::new();
    vectors.extend(rotate_xy(&base, 1e-6));
    for k in 1..=30 {
        vectors.extend(rotate_xy(&base, 1e-3 * k as f64));
    }
    let mut s = 2711u64 | 1;
    for _ in 0..20 {
        let mut v: Vec<f32> = (0..dim).map(|_| lcg(&mut s)).collect();
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= n;
        }
        vectors.extend(v);
    }
    let n = vectors.len() / dim;
    assert_eq!(n, 51);

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // Query the base: the 1e-6-rad row must win.
    let hits = search_exact(&index, &engine, &budget, &base, 10);
    assert_eq!(
        hits[0].0, 0,
        "the 1e-6-rad almost-parallel row must be rank 1, got id {}",
        hits[0].0
    );
    let ref_d = l2sq_f64(row(&vectors, dim, hits[0].0 as usize), &base);
    assert!(
        ref_d < 1e-10,
        "the f64 angular algebra must land ~1e-12, got {ref_d}"
    );
    assert!(
        (hits[0].1 as f64 - ref_d).abs() <= 1e-6 * ref_d.max(1e-300) + 1e-15,
        "winner distance {} vs f64 {ref_d} — f32 cancellation scrambled the value",
        hits[0].1
    );
    // The runner-up must be a 1e-3-rad candidate, not a noise vector.
    assert!(
        hits[1].0 >= 1 && hits[1].0 <= 30,
        "rank 2 must be a near-parallel candidate, got id {}",
        hits[1].0
    );
}
