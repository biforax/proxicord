//! Checklist item 295 — Different Random Seeds Variance Check.
//!
//! Five indexes built with five different seeds over the SAME corpus: the
//! recall@10 measured on the REAL ANN lane — `RetrievalEngine::search` at
//! the row's shipped balanced budget (nprobe 6 / rerank 100), the same
//! lane/pattern as the cat9 recall rows — against a test-side exact scan
//! must stay HIGH and BOUNDED across seeds: codebook/init variance, never
//! collapse.
//!
//! FINDING (F-BK-4, CLOSED 2026-11-19): the original pin measured recall
//! through `index.exact_search` — a seed-INDEPENDENT full scan that always
//! returned 1.0, so the "variance" assertions were a tautology (the seeds
//! could not move the measured quantity at all). The re-pin measures the
//! ANN lane the seeds actually vary; the spread is asserted genuinely
//! non-zero so a seed-insensitive measurement re-reds.
//!
//! Adapted bound (the checklist's 0.2% figure was measured on the owner's
//! engine): every seed's recall@10 >= 0.60 and the max-min spread <= 0.15 —
//! collapse (a seed with broken recall or a wildly-diverging seed) trips
//! this; measured values are printed at run time.

use crate::common::{exact_topk, ix_build_locked, small_config};
use proxicord::core::types::ExecutionPath;
use proxicord::engines::retrieval::RetrievalEngine;

#[test]
fn item_295_seed_variance_bounded() {
    let dim = 16;
    let n = 1500;
    // The DISCRIMINATING distribution (item 106's documented insight):
    // clustered corpora saturate the ANN lane (every seed's self-cluster
    // rides the rank-1 list, recall pinned at 1.0 regardless of codebook
    // variance), so the seed-sensitivity pin rides a UNIFORM corpus where
    // the true top-k genuinely spans many lists and the seeds visibly move
    // the answer.
    let corpus = uniform_corpus(n, dim, 295, 4.0);

    let mut recalls = Vec::new();
    for seed in [11u64, 22, 33, 44, 55] {
        let mut cfg = small_config(n, dim);
        cfg.index.nlist = 64;
        cfg.index.kmeans_iters = 4;
        cfg.index.train_sample = 512;
        cfg.index.seed = seed;
        // The row's shipped balanced operating point: a REAL partial-probe
        // budget (8 of 64 lists, PQ-best 100 reranked) — the ANN lane the
        // seed's codebooks actually perturb (the cat9 recall-row pattern).
        cfg.paths.balanced_nprobe = 8;
        cfg.paths.balanced_rerank = 100;
        let index = ix_build_locked(&corpus, dim, &cfg);

        let engine = RetrievalEngine::new(cfg.pipeline.clone());
        let bal = cfg.path_budget(ExecutionPath::Balanced);
        let mut recall_sum = 0.0f64;
        let queries = 30;
        for i in 0..queries {
            let q = &corpus[i * 50 * dim..(i * 50 + 1) * dim];
            let gt = exact_topk(&corpus, dim, q, 10);
            let (hits, _stats) = engine
                .search(&index, q, 10, &bal, ExecutionPath::Balanced)
                .expect("balanced ANN search");
            let want: std::collections::HashSet<u32> = gt.into_iter().map(|h| h.0).collect();
            let got: std::collections::HashSet<u32> = hits.iter().map(|h| h.0).collect();
            recall_sum += got.intersection(&want).count() as f64 / 10.0;
        }
        recalls.push(recall_sum / queries as f64);
    }

    let best = recalls.iter().cloned().fold(f64::MIN, f64::max);
    let worst = recalls.iter().cloned().fold(f64::MAX, f64::min);
    eprintln!(
        "item 295 (measured, ANN lane): recall@10 across 5 seeds = {recalls:?} (spread {:.4})",
        best - worst
    );
    for (si, r) in recalls.iter().enumerate() {
        assert!(
            *r >= 0.60,
            "seed {si}: ANN-lane recall@10 collapsed to {r:.4} — a broken seed"
        );
    }
    assert!(
        best - worst <= 0.15,
        "seed variance {best:.4} - {worst:.4} = {:.4} exceeds the adapted bound",
        best - worst
    );
    // F-BK-4 discrimination: the measurement must be seed-SENSITIVE. A
    // constant recall across all five seeds means the lane under measurement
    // cannot observe codebook/init variance (the original exact_search
    // tautology), so the variance bound would be vacuous.
    assert!(
        best > worst,
        "FINDING (item 295 / F-BK-4): ANN-lane recall is IDENTICAL across all \
         five seeds ({best:.4}) — the measurement is not seed-sensitive, so \
         the variance bound pins nothing (the exact_search tautology shape)"
    );
}

/// Uniform corpus in [-scale, scale) — the item-106 discriminating
/// distribution (mirrors px_common::uniform's generator).
fn uniform_corpus(n: usize, d: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n * d)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r = ((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5;
            r * 2.0 * scale
        })
        .collect()
}
