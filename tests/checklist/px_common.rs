//! Shared fixtures for the checklist suite (items 1-60: Mathematical &
//! Distance Metric Correctness, Dimensionality & SIMD/Hardware Boundary
//! Cases). Deterministic seeded LCG corpora + exact budgets, mirroring the
//! house patterns in tests/stress_suite.rs. Every helper here is
//! deterministic; no engine source is touched.
//!
//! Included once per runner target (`checklist_cat1.rs` / `checklist_cat2.rs`)
//! as `mod px_common`; the per-item test modules `use crate::px_common::*`.

#![allow(dead_code)]

pub use proxicord::core::types::{ExecutionPath, PathBudget, Query};
pub use proxicord::engines::config::{L2Config, RerankPrecision};
pub use proxicord::engines::execution::ExecutionEngine;
pub use proxicord::engines::index::IvfIndex;
pub use proxicord::engines::retrieval::RetrievalEngine;
pub use proxicord::engines::routing::RoutingEngine;

// ---------------------------------------------------------------------------
// Deterministic corpora (the stress_suite LCG generator)
// ---------------------------------------------------------------------------

/// One LCG step -> f32 in U[-0.5, 0.5) (the stress_suite generator).
pub fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
    ((*s >> 33) as f32) / (1u32 << 31) as f32 - 0.5
}

/// Clustered corpus: 8 diagonal clusters (cluster c sits at c*10 on every
/// coordinate + U[-0.25, 0.25) noise). Row-major `n * d`. The house shape.
pub fn corpus(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut v = Vec::with_capacity(n * d);
    for i in 0..n {
        let c = (i % 8) as f32;
        for _ in 0..d {
            let r = lcg(&mut s);
            v.push(c * 10.0 + r * 0.5);
        }
    }
    v
}

/// Uniform corpus in [-scale, scale).
pub fn uniform(n: usize, d: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n * d).map(|_| lcg(&mut s) * 2.0 * scale).collect()
}

/// Unit-normalize every row of a row-major corpus (external normalization —
/// the engine has no internal normalization; see items 2/6/7/8/30).
pub fn normalized(vectors: &[f32], d: usize) -> Vec<f32> {
    let mut out = vectors.to_vec();
    for r in out.chunks_mut(d) {
        let norm = (r.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>()).sqrt();
        if norm > 0.0 {
            for x in r.iter_mut() {
                *x = (*x as f64 / norm) as f32;
            }
        }
    }
    out
}

/// Row `i` of a row-major corpus.
pub fn row<'a>(vectors: &'a [f32], d: usize, i: usize) -> &'a [f32] {
    &vectors[i * d..(i + 1) * d]
}

// ---------------------------------------------------------------------------
// Build + search helpers
// ---------------------------------------------------------------------------

/// Shape-derived config with OPQ disabled (fast, bounded builds for tests).
pub fn fast_cfg(n: usize, d: usize) -> L2Config {
    let mut cfg = L2Config::from_shape(n, d);
    cfg.opq.enabled = false;
    cfg
}

/// Build with the F32 rerank store (exact distances on the rerank path).
pub fn build(vectors: &[f32], d: usize, cfg: &L2Config) -> IvfIndex {
    IvfIndex::build(vectors, d, cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("build must succeed for a finite corpus: {e}"))
}

/// The number of lists actually built (the coarse quantizer may collapse the
/// requested nlist for tiny corpora).
pub fn nlist_built(index: &IvfIndex, d: usize) -> usize {
    index.centroids().len() / d
}

/// Exact-retrieval budget: every list probed, the whole corpus reranked
/// (house `exact_budget`). Requires `n <= pipeline.exact_rerank_top` (2000)
/// to keep the whole corpus on the rerank axis.
pub fn exact_budget(nlist_built: usize, n: usize) -> PathBudget {
    PathBudget {
        nprobe: nlist_built,
        candidate_top: 1 << 20,
        rerank_top: n,
        max_scored_vectors: 1 << 30,
        time_budget_us: 0,
    }
}

/// Search under an exact budget (house `search_exact`): must answer.
pub fn search_exact(
    index: &IvfIndex,
    engine: &RetrievalEngine,
    budget: &PathBudget,
    query: &[f32],
    k: usize,
) -> Vec<(u32, f32)> {
    engine
        .search(index, query, k, budget, ExecutionPath::Balanced)
        .unwrap_or_else(|e| panic!("exact-budget search must answer: {e}"))
        .0
}

/// External f64 brute-force top-k over a corpus (ties broken by ascending
/// id) — the ground truth the engine's distances are checked against.
pub fn brute_f64(vectors: &[f32], d: usize, query: &[f32], k: usize) -> Vec<(u32, f32)> {
    let n = vectors.len() / d;
    let mut scored: Vec<(f64, u32)> = (0..n)
        .map(|i| (l2sq_f64(row(vectors, d, i), query), i as u32))
        .collect();
    let keep = k.min(n);
    if keep == 0 {
        return Vec::new();
    }
    scored.select_nth_unstable_by(keep - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    scored.truncate(keep);
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    scored
        .into_iter()
        .map(|(d64, id)| (id, d64 as f32))
        .collect()
}

// ---------------------------------------------------------------------------
// Assertion helpers (the house answer contract)
// ---------------------------------------------------------------------------

/// Answer contract: k hits, ascending finite distances, in-domain ids.
pub fn assert_wellformed(hits: &[(u32, f32)], k: usize, n: usize) {
    assert_eq!(hits.len(), k, "an exact budget must fill k");
    for w in hits.windows(2) {
        assert!(
            w[0].1 <= w[1].1,
            "answer must ascend: {} > {}",
            w[0].1,
            w[1].1
        );
    }
    for (id, dist) in hits {
        assert!((*id as usize) < n, "id {id} out of domain [0, {n})");
        assert!(dist.is_finite(), "distance {dist} not finite");
    }
}

/// Self-retrieval: the query's own row is rank 1 at distance ~0.
pub fn assert_self_rank1(hits: &[(u32, f32)], row: u32) {
    assert_eq!(hits[0].0, row, "self-retrieval: own row must be rank 1");
    assert!(
        hits[0].1.abs() < 1e-3,
        "self distance {} must be ~0",
        hits[0].1
    );
}

// ---------------------------------------------------------------------------
// Numeric references
// ---------------------------------------------------------------------------

/// f64 reference squared L2 between two f32 rows.
pub fn l2sq_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let diff = *x as f64 - *y as f64;
            diff * diff
        })
        .sum()
}

/// f32 sequential reference squared L2 (the naive accumulator the engine's
/// SIMD reduction is compared against for drift; item 31).
pub fn l2sq_f32_seq(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        let diff = x - y;
        acc += diff * diff;
    }
    acc
}

/// Recall@k of `got` against a ground-truth id list.
pub fn recall_at(got: &[(u32, f32)], truth: &[u32]) -> f64 {
    let t: std::collections::HashSet<u32> = truth.iter().copied().collect();
    let hits = got.iter().filter(|(id, _)| t.contains(id)).count();
    hits as f64 / truth.len().max(1) as f64
}

// ---------------------------------------------------------------------------
// Dimension-boundary probe (items 36-56)
// ---------------------------------------------------------------------------

/// The checklist dimension-boundary probe: build on a clustered corpus at
/// `d`, then verify (a) lists were built, (b) self-retrieval on three rows,
/// (c) pipeline top-10 == the engine's own exact scan on two rows (wider
/// than stress_suite's self-retrieval-only pins for the shared dims),
/// (d) distance-value fidelity against an external f64 reference.
pub fn dim_boundary_probe(d: usize, n: usize, seed: u64) {
    let vectors = corpus(n, d, seed);
    let cfg = fast_cfg(n, d);
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("dim {d}: build refused: {e}"));
    let built = nlist_built(&index, d);
    assert!(built >= 1, "dim {d}: no lists built");
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // (b) Self-retrieval on three rows.
    for i in [0usize, n / 2, n - 1] {
        let hits = search_exact(&index, &engine, &budget, row(&vectors, d, i), 10.min(n));
        assert_wellformed(&hits, 10.min(n), n);
        assert_self_rank1(&hits, i as u32);
    }

    // (c) Exact-budget pipeline == the engine's exact scan.
    for qi in [n / 4, 3 * n / 4] {
        let q = row(&vectors, d, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        let bf = index.exact_search(&q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = bf.iter().map(|h| h.0).collect();
        assert_eq!(
            got, want,
            "dim {d}: exact-budget pipeline top-10 must equal the exact scan (query row {qi})"
        );
    }

    // (d) Distance values match the f64 references.
    let q = row(&vectors, d, 0).to_vec();
    for h in index.exact_search(&q, 3) {
        let ref_d = l2sq_f64(row(&vectors, d, h.0 as usize), &q);
        assert!(
            (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
            "dim {d}: distance {} vs f64 reference {ref_d}",
            h.1
        );
    }
}
