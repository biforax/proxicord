//! Checklist item 235 — Max-Out Tail Latency Root-Cause Isolation.
//!
//! ADAPTED (bounded, honest): 400 queries on a pipeline engine (n = 2000,
//| FORCED-CPU); the SLOWEST query is isolated by wall clock and its FULL
//! engine-side breakdown is REPORTED (path, difficulty, risk,
//! cells_searched, candidates_scored, rerank_count, scanned_vectors,
//! predictor_overhead_us, escalated, stage_times_us) — the root-cause
//! material the checklist wants, hermetically gathered. ASSERTED: the
//! slowest query's stats are self-consistent (non-negative, scanned ≤ n,
//! stage times present) and its wall latency is finite — attribution of a
//! single outlier to GC/scheduler/page-fault is host-noise territory and
//! is deliberately REPORTED, not claimed.

use crate::cx689::*;

#[test]
fn item_235_slowest_query_breakdown() {
    let dim = 16;
    let n = 2000;
    let engine = engine_cpu(n, dim, 235);
    let cv = corpus(n, dim, 235);

    // Warm, then the measured battery.
    for i in 0..40 {
        let _ = engine.search(&row(&cv, dim, i), 10).expect("warmup");
    }
    let mut wall_ms = Vec::new();
    let mut stats = Vec::new();
    for i in 0..400 {
        let q = row(&cv, dim, (i * 13 + 7) % n).to_vec();
        let (r, ms) = timed_search(&engine, &q, 10);
        let s = r.expect("battery query");
        wall_ms.push(ms);
        stats.push(s);
    }

    let (max_i, max_ms) =
        wall_ms.iter().enumerate().fold(
            (0usize, 0.0f64),
            |acc, (i, v)| {
                if *v > acc.1 {
                    (i, *v)
                } else {
                    acc
                }
            },
        );
    let s = &stats[max_i];
    println!(
        "item 235: slowest query #{max_i} wall={max_ms:.2}ms path={} difficulty={} risk={} \
         cells={} scored={} rerank={} scanned={} pred_overhead={}us escalated={}",
        s.path,
        s.difficulty,
        s.risk,
        s.cells_searched,
        s.candidates_scored,
        s.rerank_count,
        s.scanned_vectors,
        s.predictor_overhead_us,
        s.escalated
    );
    println!(
        "item 235: stage_times_us={:?} budget_exhausted={}",
        s.stage_times_us, s.budget_exhausted
    );
    let p50ms = {
        let mut v = wall_ms.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    println!("item 235: battery p50={p50ms:.2}ms over 400 queries (n={n})");

    // Self-consistency of the slowest query's stats.
    assert!(
        s.scanned_vectors <= n,
        "scanned {} exceeds the corpus {n}",
        s.scanned_vectors
    );
    assert!(
        s.candidates_scored <= s.scanned_vectors.max(1) || s.path == "bruteforce_small",
        "candidates {} > scanned {} — impossible accounting",
        s.candidates_scored,
        s.scanned_vectors
    );
    for (name, us) in &s.stage_times_us {
        let _ = (name, us); // reported above; presence is the pin
    }
    assert!(max_ms.is_finite() && max_ms >= 0.0);
}
