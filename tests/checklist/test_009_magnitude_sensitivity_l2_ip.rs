//! Checklist item 9 — Magnitude Sensitivity (L2/IP).
//!
//! "Scale a vector by 1000x and verify ranking shifts properly under L2 and
//! Inner Product."
//!
//! Adaptation to proxicord: L2 IS scale-sensitive (that is correct behavior)
//! and IP is not first-class — it is derived from the L2 expansion
//! ip(q, w) = (|q|^2 + |w|^2 - d2(q, w)) / 2. The pins: (a) scaling a
//! corpus row by 1000x multiplies its squared distance to the unit query by
//! the exact algebraic amount (999^2 for the self direction); (b) the
//! derived IP to the scaled row equals the direct dot product 1000.0;
//! (c) the scaled row loses rank 1 to its unscaled neighbor. Status:
//! ADAPTED (L2 native; IP derived from L2, documented).

use crate::px_common::*;

#[test]
fn scaling_a_corpus_row_shifts_l2_ranking_and_derived_ip_exactly() {
    let d = 4usize;
    // Two directions: x = [1, 0, 0, 0], y = [0, 1, 0, 0].
    let mut vectors: Vec<f32> = Vec::new();
    vectors.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]); // row 0: x
    vectors.extend_from_slice(&[0.0, 1.0, 0.0, 0.0]); // row 1: y
    let n = 2usize;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let q = vec![1.0f32, 0.0, 0.0, 0.0];

    // Before scaling: row 0 is the query itself (d2 = 0, rank 1);
    // row 1 sits at d2 = 2.
    let d2_y = index.rerank().dist(1, &q);
    assert!((d2_y - 2.0).abs() <= 1e-6, "d2(q, y) = {d2_y}, must be 2.0");
    let derived_ip = (1.0f64 + 1.0 - d2_y as f64) / 2.0;
    assert!(derived_ip.abs() <= 1e-6, "q.y must be 0, got {derived_ip}");

    // Scaled corpus: row 0 becomes 1000x.
    let scaled: Vec<f32> = vec![
        1000.0, 0.0, 0.0, 0.0, // row 0: 1000x
        0.0, 1.0, 0.0, 0.0, // row 1: y
    ];
    let index2 = build(&scaled, d, &cfg);
    let d2_scaled = index2.rerank().dist(0, &q);
    // d2(q, 1000x) = (1000 - 1)^2 = 998001 exactly.
    assert!(
        (d2_scaled - 998001.0).abs() <= 1.0,
        "d2(q, 1000x) = {d2_scaled}, must be 998001 = 999^2"
    );
    // Derived IP to the scaled row: (1 + 1e6 - 998001)/2 = 1000.
    let ip_scaled = (1.0f64 + 1e6 - d2_scaled as f64) / 2.0;
    assert!(
        (ip_scaled - 1000.0).abs() <= 1.0,
        "derived IP(q, 1000x) = {ip_scaled}, must be 1000"
    );
    // Ranking shift: y is now the nearest neighbor, the scaled row is last.
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index2, d), n);
    let hits = search_exact(&index2, &engine, &budget, &q, 2);
    assert_eq!(hits[0].0, 1, "y must take rank 1 after the 1000x scaling");
    assert_eq!(hits[1].0, 0, "the 1000x-scaled row must fall to rank 2");
}

#[test]
fn magnitude_sensitivity_is_monotone_in_the_scale_factor() {
    let d = 8usize;
    let n = 64usize;
    let vectors = corpus(n, d, 9001);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let q = row(&vectors, d, 0).to_vec();
    let q_norm: f64 = q.iter().map(|x| (*x as f64) * (*x as f64)).sum();
    // For a fixed target row w != 0, d2(s*q, w) grows monotonically for
    // s beyond the projection length (here s >= 1 with 0 < q.w < |q|^2).
    let w = row(&vectors, d, n / 2).to_vec();
    let qw: f64 = q
        .iter()
        .zip(&w)
        .map(|(a, b)| (*a as f64) * (*b as f64))
        .sum();
    let w_norm: f64 = w.iter().map(|x| (*x as f64) * (*x as f64)).sum();
    let mut prev: Option<f64> = None;
    for scale in [1.0f32, 10.0, 100.0, 1000.0] {
        let qs: Vec<f32> = q.iter().map(|x| x * scale).collect();
        let d2 = index.rerank().dist(n as u32 / 2, &qs);
        // Algebraic reference in f64.
        let expect = scale as f64 * scale as f64 * q_norm + w_norm - 2.0 * scale as f64 * qw;
        assert!(
            (d2 as f64 - expect).abs() <= 1e-3 * (1.0 + expect.abs()),
            "scale {scale}: d2 = {d2}, algebraic expectation {expect}"
        );
        if let Some(p) = prev {
            assert!(d2 as f64 > p, "d2 must grow with the scale: {d2} <= {p}");
        }
        prev = Some(d2 as f64);
    }
}
