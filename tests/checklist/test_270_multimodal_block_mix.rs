//! Checklist item 270 — Multi-Modal Embedding Mix.
//!
//! REAL: concatenated blocks with different variance scales across
//| dimensions — an "image" block (dims 0..16, unit variance) and a "text"
//| block (dims 16..32, variance 1000) per cluster center; cluster id is
//| shared across blocks (the multi-modal pairing). Pinned: (a) self rank
//| 1 for rows from BOTH modal regimes; (b) exact-budget parity with brute
//| force; (c) distances f64-referenced (the mixed-scale accumulation is
//| honest).

use crate::cx689::*;

#[test]
fn item_270_multimodal_block_mix() {
    let dim = 32;
    let n = 1200;
    let mut s = 2701u64 | 1;
    let mut vectors = Vec::with_capacity(n * dim);
    for i in 0..n {
        let c = (i % 8) as f32;
        for j in 0..dim {
            let noise = lcg(&mut s) * 0.5;
            let v = if j < 16 {
                c * 1.0 + noise // image block: unit-scale centers
            } else {
                c * 1000.0 + noise * 1000.0 // text block: 1000x-scale centers
            };
            vectors.push(v);
        }
    }

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // (a) Self rank 1 in both scale regimes (image-dominant and
    // text-dominant rows differ only in their cluster id — sample both).
    for i in (0..n).step_by(173) {
        let q = row(&vectors, dim, i).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 5);
        assert_self_rank1(&hits, i as u32);
    }

    // (b)+(c) Parity + value fidelity.
    for &qi in &[0usize, n / 2, n - 1] {
        let q = row(&vectors, dim, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        let truth = brute_f64(&vectors, dim, &q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want, "multi-modal query {qi} diverged");
        let ref_d = l2sq_f64(row(&vectors, dim, hits[0].0 as usize), &q);
        assert!(
            (hits[0].1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
            "mixed-scale distance {} vs f64 {ref_d}",
            hits[0].1
        );
    }
}
