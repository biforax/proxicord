//! Checklist item 91 — Grid / Lattice Topology.
//!
//! "Insert points on a regular hypercube grid; verify navigation escapes
//! local minima."
//!
//! ADAPTATION to proxicord: no graph navigation / local minima concept —
//! the honest lattice pins: 1728 points on a 12x12x12 grid (spacing 10,
//! embedded in 16D) all stay navigable — self-retrieval rank 1 everywhere
//! (distance 0 is unique on the lattice), exact-budget recall@10 stays
//! >= 0.9 (the lattice is tie-rich: equidistant axis neighbors can flip the
//! rank-10 boundary between f32 and f64 tie-breaking — disclosed), and the
//! f64 distance law (axis-aligned integer spacing) holds exactly. Status:
//! ADAPTED.

use crate::cx34::*;

/// 12^3 grid points, spacing 10, in the first three of 16 dimensions.
fn grid() -> Vec<f32> {
    let side = 12usize;
    let d = 16usize;
    let mut v = vec![0.0f32; side * side * side * d];
    for i in 0..side * side * side {
        let x = (i % side) as f32 * 10.0;
        let y = ((i / side) % side) as f32 * 10.0;
        let z = (i / (side * side)) as f32 * 10.0;
        v[i * d] = x;
        v[i * d + 1] = y;
        v[i * d + 2] = z;
    }
    v
}

#[test]
fn item_091_lattice_navigation_stays_exact() {
    let d = 16usize;
    let n = 1728usize;
    let vectors = grid();
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    // Self-retrieval at lattice corners, faces, and the center.
    for qi in [0usize, 11, 121, 800, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        assert_eq!(
            hits[0].0, qi as u32,
            "lattice point {qi} must retrieve itself"
        );
        assert!(
            hits[0].1.abs() < 1e-3,
            "self distance ~0 (unique on the lattice)"
        );
    }

    // The axis-aligned distance law: from the origin, d2 == 100 * (|x|+|y|+|z|)
    // for every returned lattice neighbor (all coordinates are multiples of 10).
    let q = vec![0.0f32; d];
    let hits = index.exact_search(&q, 10);
    for (id, dist) in &hits {
        let x = vectors[*id as usize * d];
        let y = vectors[*id as usize * d + 1];
        let z = vectors[*id as usize * d + 2];
        let analytic = (x * x + y * y + z * z) as f64;
        assert!(
            (*dist as f64 - analytic).abs() <= 1e-3,
            "lattice distance {dist} must equal the axis law {analytic} (id {id})"
        );
    }
    // The origin IS a grid point (row 0): rank 1 at exactly 0.0, then the
    // first lattice ring — the 3 axis neighbors at exactly d2=100.
    assert_eq!(hits[0].0, 0, "the origin's own grid point is rank 1");
    assert_eq!(hits[0].1, 0.0, "self distance exactly 0");
    let ring: Vec<(u32, f32)> = hits[1..4].to_vec();
    for (id, dist) in &ring {
        assert_eq!(
            *dist, 100.0,
            "the first ring sits at exactly d2=100 (id {id})"
        );
    }
    let ring_ids: Vec<u32> = ring.iter().map(|h| h.0).collect();
    let mut sorted_ring = ring_ids.clone();
    sorted_ring.sort_unstable();
    assert_eq!(
        sorted_ring,
        vec![1, 12, 144],
        "the ring is the 3 axis neighbors"
    );

    // recall@10 vs f64 truth (tie-tolerant at the boundary).
    let qm = vectors[800 * d..801 * d].to_vec();
    let hits = search_exact(&index, &engine, &budget, &qm, 10);
    let truth = brute_f64(&vectors, d, &qm, 10);
    let rec = recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
    assert!(rec >= 0.9, "lattice recall@10 degraded: {rec}");
}
