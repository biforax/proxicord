//! Checklist item 125 — Adversarial Hubness Query.
//!
//! "Query known 'hub' vectors (vectors that appear in many k-NN lists) and
//! check latency tail."
//!
//! ADAPTATION: in IVF the natural hubs are the CLUSTER CENTROIDS — the
/// points nearest to the most stored vectors. Pinned on n=2000 / 16
/// clusters / 32 lists: for 16 centroid queries (plus the global mean), the
/// answers stay well-formed, recall@10 vs the f64 truth is >= 0.6 (hubs are
/// the documented adversarial case — degradation is disclosed, bounded, and
/// printed), the latency tail is bounded (max <= 10x the p50 over the hub
/// set, plus a hard wall-clock bound), and repeated hub queries are
/// deterministic. Status: ADAPTED (hubs = cluster centroids).
use crate::cx34::*;
use std::time::Instant;

#[test]
fn item_125_hub_queries_stay_bounded_and_exact_enough() {
    let d = 16usize;
    let n = 2000usize;
    let vectors = corpus(n, d, 1125);
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = 32;
    cfg.index.kmeans_iters = 6;
    let index = build(&vectors, d, &cfg);
    let built = nlist_built(&index, d);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // The hubs: the engine's own centroids (each is the nearest list center
    // to its bucket's rows — the mass-attraction points), plus the global
    // mean.
    let mut hubs: Vec<Vec<f32>> = (0..built)
        .map(|c| index.centroids()[c * d..(c + 1) * d].to_vec())
        .collect();
    let mut mean = vec![0.0f32; d];
    for i in 0..n {
        for j in 0..d {
            mean[j] += vectors[i * d + j] / n as f32;
        }
    }
    hubs.push(mean);

    let mut lats = Vec::new();
    let mut recalls = Vec::new();
    for (hi, hub) in hubs.iter().enumerate() {
        let t = Instant::now();
        let (hits, _) = engine
            .search(&index, hub, 10, &budget, ExecutionPath::Balanced)
            .unwrap_or_else(|e| panic!("hub query {hi} refused: {e}"));
        lats.push(t.elapsed().as_micros() as f64);
        assert!(
            !hits.is_empty() && hits.len() <= 10,
            "hub answers stay bounded by k"
        );
        assert_sorted_unique(&hits);
        for (id, dist) in &hits {
            assert!(
                (*id as usize) < n && dist.is_finite(),
                "no garbage on the adversarial hub query"
            );
        }
        let truth = brute_f64(&vectors, d, hub, 10);
        recalls.push(recall_at(
            &hits,
            &truth.iter().map(|t| t.0).collect::<Vec<_>>(),
        ));
    }

    // Determinism: a repeat hub query answers identically.
    let again = search_exact(&index, &engine, &budget, &hubs[0], 10);
    let first = search_exact(&index, &engine, &budget, &hubs[0], 10);
    assert_eq!(first, again, "hub queries must be deterministic");

    // Latency tail: max <= 10x p50 over the hub set (plus a hard bound).
    lats.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let p50 = lats[lats.len() / 2];
    let max = lats[lats.len() - 1];
    println!(
        "item 125 (informational): hub latencies p50={p50}us max={max}us; avg hub recall@10 = \
         {:.3} (min {:.3})",
        recalls.iter().sum::<f64>() / recalls.len() as f64,
        recalls.iter().cloned().fold(f64::INFINITY, f64::min)
    );
    assert!(
        max <= p50 * 10.0 + 1_000.0,
        "hub latency tail unbounded: max {max}us vs p50 {p50}us"
    );
    assert!(max < 5_000_000.0, "no hub query may stall");
    let avg_recall = recalls.iter().sum::<f64>() / recalls.len() as f64;
    assert!(
        avg_recall >= 0.6,
        "hub recall@10 collapsed below the adversarial floor: {avg_recall}"
    );
}
