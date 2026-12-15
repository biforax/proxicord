//! Checklist item 89 — Star-Graph / Hub Collapse.
//!
//! "Insert 1 center vector and 10,000 equidistant rim vectors; verify search
//! doesn't stall on degree explosion."
//!
//! ADAPTATION to proxicord (budget: 1 center + 999 rim on the unit sphere —
//! the 10k scale is out of the checklist budget): there is no graph degree
//! to explode; the hub stress is "one query point with an enormous
//! equidistant neighborhood". Pinned: the build completes bounded, the
//! center's query returns the FULL rim (k=999, all at distance ~1.0) without
//! stalling, every rim row self-retrieves, and per-query latency stays
//! bounded (the wall-clock bound is the "no stall" pin). Status: ADAPTED.

use crate::cx34::*;
use std::time::Instant;

/// Row 0 = the center (origin); rows 1..n = unit-sphere rim points.
fn star(n_rim: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut v = vec![0.0f32; (n_rim + 1) * d];
    let mut s = seed | 1;
    for i in 1..=n_rim {
        let mut row_v = Vec::with_capacity(d);
        for _ in 0..d {
            row_v.push(lcg(&mut s));
        }
        let norm: f64 = row_v
            .iter()
            .map(|x| (*x as f64) * (*x as f64))
            .sum::<f64>()
            .sqrt();
        for (j, x) in row_v.iter().enumerate() {
            v[i * d + j] = (*x as f64 / norm) as f32;
        }
    }
    v
}

#[test]
fn item_089_hub_collapse_does_not_stall() {
    let d = 16usize;
    let rim = 999usize;
    let n = rim + 1;
    let vectors = star(rim, d, 1089);
    let cfg = fast_cfg(n, d);
    let t0 = Instant::now();
    let index = build(&vectors, d, &cfg);
    let build_ms = t0.elapsed().as_millis();
    assert!(
        build_ms < 60_000,
        "the star corpus build must stay bounded ({build_ms}ms)"
    );

    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    // The center's query at K=n: the hub query pulls the WHOLE star —
    // itself at 0.0 then every rim point at distance ~1.0 — within a hard
    // wall-clock bound (the no-stall pin). The center legitimately answers
    // its own query first; the degree-explosion stress is the 999-member
    // equidistant neighborhood behind it.
    let q0 = vectors[..d].to_vec();
    let t = Instant::now();
    let hits = search_exact(&index, &engine, &budget, &q0, n);
    let center_us = t.elapsed().as_micros();
    assert_eq!(
        hits.len(),
        n,
        "the center's K=N query must return the whole star"
    );
    assert_eq!(hits[0].0, 0, "the center is rank 1 for its own query");
    assert_eq!(hits[0].1, 0.0, "self distance exactly 0");
    for (id, dist) in hits.iter().skip(1) {
        assert!(*id as usize >= 1, "every other answer is a rim point");
        assert!(
            (1.0 - *dist).abs() < 1e-2,
            "every rim point sits at d2~1.0 (got {dist})"
        );
    }
    let mut ids: Vec<u32> = hits.iter().skip(1).map(|h| h.0).collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        (1..n as u32).collect::<Vec<u32>>(),
        "the rim IS the answer"
    );

    // Rim self-retrieval (sampled): the sphere geometry doesn't strand rows.
    for qi in [1usize, rim / 2, rim] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 5);
        assert_self_rank1(&hits, qi as u32);
    }

    // Bounded latency for the hub query itself.
    assert!(
        center_us < 5_000_000,
        "the center's full-rim query must not stall (took {center_us}us)"
    );
    println!("item 89: center K=999 query took {center_us}us, build {build_ms}ms (informational)");
}
