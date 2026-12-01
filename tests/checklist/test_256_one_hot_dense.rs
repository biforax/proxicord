//! Checklist item 256 — Binary / One-Hot Sparse Vectors in Dense Format.
//!
//! REAL: rows with 63 zeros and a single 1.0 at a random position (with
//| random amplitudes to keep the rows distinct), dim 64. Pinned: (a) a
//| one-hot query retrieves its own matching row at rank 1 with distance 0
//| (exact matching index position); (b) exact-budget parity with brute
//| force; (c) the L2 algebra: one-hot vs one-hot distance == the exact
//| amplitude difference (or 2.0 for mismatched unit positions), pinned
//| numerically.

use crate::cx689::*;

#[test]
fn item_256_one_hot_dense() {
    let dim = 64;
    let n = 240;
    let mut s = 2561u64 | 1;
    let mut vectors = Vec::with_capacity(n * dim);
    let mut positions = Vec::with_capacity(n);
    for _ in 0..n {
        let pos = ((lcg(&mut s) as f64 + 0.5) * dim as f64) as usize % dim;
        let amp = 0.5 + ((lcg(&mut s) as f64 + 0.5) * 1.5) as f32;
        let mut v = vec![0.0f32; dim];
        v[pos] = amp;
        positions.push((pos, amp));
        vectors.extend(v);
    }

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // (a)+(b) Exact parity + self rank 1 for sampled rows.
    for i in (0..n).step_by(23) {
        let q = vectors[i * dim..(i + 1) * dim].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 5);
        assert_self_rank1(&hits, i as u32);
        let truth = brute_f64(&vectors, dim, &q, 5);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want, "one-hot query {i} diverged");
    }

    // (c) The one-hot algebra, pinned numerically: a query one-hot at
    // position p amplitude 1.0 against rows sharing p (amplitudes a'):
    //   d2 = (1 - a')^2 for same-position rows; the nearest is the minimum.
    let p0 = positions[0].0;
    let mut probe = vec![0.0f32; dim];
    probe[p0] = 1.0;
    let want_min = positions
        .iter()
        .filter(|(p, _)| *p == p0)
        .map(|(_, a)| (1.0 - a) * (1.0 - a))
        .fold(f32::INFINITY, f32::min);
    let d_self = index.exact_search(&probe, n)[0].1;
    assert!(
        (d_self - want_min).abs() < 1e-4,
        "one-hot algebra: nearest d2 {d_self} != min (1-a')^2 {want_min}"
    );
}
