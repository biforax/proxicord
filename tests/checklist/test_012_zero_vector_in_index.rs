//! Checklist item 12 — Zero Vector in Index.
//!
//! "Insert a zero vector into the index and run 100 random queries against
//! it."
//!
//! Adaptation to proxicord: the engine builds from a flat Vec<f32> — the
//! "insert" is a corpus row. The pin: a corpus containing an all-zero row
//! builds, and 100 seeded queries always agree with the external brute
//! force about whether the zero row is the nearest (it wins exactly when
//! the query norm is below every other row's norm) and about the zero row's
//! exact distance ||q||^2. Status: IMPLEMENTED (L2 native).

use crate::px_common::*;

#[test]
fn zero_row_in_index_agrees_with_brute_force_over_100_queries() {
    let d = 8usize;
    let base = uniform(127, d, 13001, 2.0);
    // Row 0 is the all-zero vector; rows 1..127 are the uniform corpus.
    let mut vectors = vec![0.0f32; d];
    vectors.extend_from_slice(&base);
    let n = 128usize;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let mut s = 13002u64;
    for q_i in 0..100usize {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let scale = ((s >> 33) as f32) / (1u32 << 31) as f32;
        // Queries sweep tiny (norm << 1) to normal (norm ~ 2): the zero row
        // wins only for the tiny ones — both sides must agree.
        let q: Vec<f32> = (0..d)
            .map(|_| (lcg(&mut s) * 2.0) * scale * 2.0)
            .collect();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        let truth = brute_f64(&vectors, d, &q, 10);
        let got_ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let truth_ids: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(
            got_ids, truth_ids,
            "query {q_i}: answer must match the external brute force"
        );
        // The zero row's distance is exactly ||q||^2 when it appears.
        if let Some((_, dist)) = hits.iter().find(|h| h.0 == 0) {
            let q_sq: f32 = q.iter().map(|x| x * x).sum();
            assert!(
                (dist - q_sq).abs() <= 1e-5 * (1.0 + q_sq.abs()),
                "query {q_i}: zero-row distance {dist} must equal ||q||^2 = {q_sq}"
            );
        }
    }
}
