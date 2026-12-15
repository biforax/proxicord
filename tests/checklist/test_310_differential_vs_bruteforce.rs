//! Checklist item 310 — Differential Fuzzing Against Brute Force.
//!
//! REAL and valuable — 1,000 randomized, deterministic, insert-free
//! sequences of search configurations against the exact reference. The
//! engine's n <= 1000 lane is brute force over the exact rerank store, so
//! `search` must agree with `exact_search` step-for-step:
//! Phase 1 (500 steps, delete-free): identical id SETS and per-id
//! distances (within the float-path tolerance).
//! Phase 2 (500 steps with hard-purge waves): every search hit must be
//! exactly the corresponding PREFIX of the exact ranking (same ids,
//! same distances) — and the exact lane still returns min(k, live).

use crate::common::synthetic;
use rand::Rng;
use rand::SeedableRng;

#[test]
fn item_310_differential_vs_bruteforce() {
    let dim = 16;
    let n = 800;
    let corpus = synthetic(n, dim, 100, 310);
    // FORCED-CPU backend: the brute-force lane (and its stats.path) is a CPU
    // ExecutionEngine contract; on a GPU-equipped host the auto plan would
    // dispatch the query to the GPU lane ("balanced:gpu") whose own
    // correctness is a different surface. The differential pin targets the
    // CPU golden path vs the exact reference.
    let e = crate::common::build_engine_cpu_locked(n, dim, 310);

    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(310);

    // Phase 1: 500 randomized search configs, no tombstones — strict parity.
    for step in 0..500 {
        let (q, k) = random_config(&mut rng, &corpus, dim, n);
        let s = e.search(&q, k).expect("search lane");
        let x = e.exact_search(&q, k).expect("exact lane");
        assert_eq!(
            s.stats.path, "bruteforce_small",
            "step {step}: fixture must ride the exact brute-force lane"
        );
        let s_ids: std::collections::HashSet<u32> = s.hits.iter().map(|h| h.id).collect();
        let x_ids: std::collections::HashSet<u32> = x.hits.iter().map(|h| h.id).collect();
        assert_eq!(
            s_ids, x_ids,
            "step {step}: search lane diverged from brute force"
        );
        for hs in &s.hits {
            let hx = x.hits.iter().find(|h| h.id == hs.id).expect("id in exact");
            assert!(
                (hs.distance - hx.distance).abs() <= 1e-4,
                "step {step}: distance drift for id {}: {} vs {}",
                hs.id,
                hs.distance,
                hx.distance
            );
        }
    }

    // Phase 2: 500 randomized configs with hard-purge waves between them.
    let mut purged: Vec<u32> = Vec::new();
    for step in 0..500 {
        if step % 25 == 0 && purged.len() < n - 50 {
            let batch: Vec<u32> = (0..10).map(|_| rng.gen_range(0..n as u32)).collect();
            e.remove_vectors(&batch).expect("purge");
            purged.extend(batch);
        }
        let (q, k) = random_config(&mut rng, &corpus, dim, n);
        let s = e.search(&q, k).expect("search lane");
        let x = e.exact_search(&q, k).expect("exact lane");

        // Exact lane: min(k, live) hits, none purged.
        let live = n - purged.len();
        assert!(
            x.hits.len() <= k.min(live),
            "step {step}: exact returned {} > min(k={k}, live={live})",
            x.hits.len()
        );
        for h in &x.hits {
            assert!(
                !purged.contains(&h.id),
                "step {step}: purged id {} resurfaced in exact search",
                h.id
            );
        }
        // Search lane: every hit is the corresponding PREFIX of the exact
        // ranking (same id, same distance, same order).
        assert!(
            s.hits.len() <= x.hits.len(),
            "step {step}: search returned more hits than the exact ranking ({}, {})",
            s.hits.len(),
            x.hits.len()
        );
        for (i, hs) in s.hits.iter().enumerate() {
            let hx = &x.hits[i];
            assert_eq!(
                hs.id, hx.id,
                "step {step}: search hit #{i} (id {}) is not the exact ranking's prefix",
                hs.id
            );
            assert!(
                (hs.distance - hx.distance).abs() <= 1e-4,
                "step {step}: prefix distance drift at rank {i}"
            );
        }
        // And no purged id leaks through the search lane either.
        for h in &s.hits {
            assert!(
                !purged.contains(&h.id),
                "step {step}: purged id {} in search",
                h.id
            );
        }
    }
}

/// A randomized (query, k) search configuration: corpus rows, noisy rows,
/// and k anywhere in 1..=32.
fn random_config(
    rng: &mut rand_chacha::ChaCha8Rng,
    corpus: &[f32],
    dim: usize,
    n: usize,
) -> (Vec<f32>, usize) {
    let q: Vec<f32> = match rng.gen_range(0..3) {
        0 => {
            let row = rng.gen_range(0..n);
            corpus[row * dim..(row + 1) * dim].to_vec()
        }
        1 => {
            let row = rng.gen_range(0..n);
            let mut v = corpus[row * dim..(row + 1) * dim].to_vec();
            for x in v.iter_mut().take(dim) {
                *x += rng.gen::<f32>() * 0.01;
            }
            v
        }
        _ => (0..dim).map(|_| rng.gen::<f32>() * 20.0 - 10.0).collect(),
    };
    let k = rng.gen_range(1..=32usize);
    (q, k)
}
