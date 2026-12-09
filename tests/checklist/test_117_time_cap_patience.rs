//! Checklist item 117 — Early Termination / Patience Parameter.
//!
//! "If supported, verify early exit reduces latency on easy queries while
//! preserving recall."
//!
//! ADAPTATION: proxicord's patience knob IS real and per-request —
/// `PathBudget.time_budget_us` (0 = unlimited; "predictable degradation: on
/// timeout, return the best candidates gathered so far") — plus the
/// process-level `L2_QUERY_TIME_CAP_US` lane (read once via
/// `query_time_cap_us()`). Pinned: (a) a 1-microsecond budget on a heavy
/// n=6000 query FAILS OPEN — it answers immediately, marks
/// `budget_exhausted`, and never fabricates or panics; (b) a generous cap
/// completes with `budget_exhausted == false` and full recall@10; (c) the
/// unlimited default reports `budget_exhausted == false`; (d) the
/// process-level lane defaults to 0 (no cap) when the env var is unset.
/// Status: ADAPTED.
use crate::cx34::*;
use proxicord::engines::execution::query_time_cap_us;
use std::time::Instant;

#[test]
fn item_117_time_budget_fails_open_and_preserves_recall_when_generous() {
    let d = 16usize;
    let n = 6000usize;
    let vectors = corpus(n, d, 1117);
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = 256;
    cfg.index.kmeans_iters = 6;
    cfg.index.pq_iters = 6;
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let base = PathBudget {
        nprobe: 256,
        candidate_top: 1 << 20,
        rerank_top: 200,
        max_scored_vectors: 1 << 30,
        time_budget_us: 0,
    };
    let q = vectors[3 * d..4 * d].to_vec();

    // (c) Unlimited default.
    let (h0, s0) = engine
        .search(&index, &q, 10, &base, ExecutionPath::Balanced)
        .expect("unlimited");
    assert!(
        !s0.budget_exhausted,
        "an unlimited budget cannot be exhausted"
    );
    assert_eq!(h0.len(), 10);

    // (b) A generous cap: full answer, not exhausted, recall preserved.
    let generous = PathBudget {
        time_budget_us: 10_000_000,
        ..base
    };
    let (h1, s1) = engine
        .search(&index, &q, 10, &generous, ExecutionPath::Balanced)
        .expect("generous cap");
    assert!(
        !s1.budget_exhausted,
        "a 10-second cap is not exhausted by a ~200us query"
    );
    assert_eq!(
        h1, h0,
        "the generous cap must preserve the full answer (recall intact)"
    );

    // (a) The 1us patience: fail-open, immediate, marked, never fabricated.
    let tight = PathBudget {
        time_budget_us: 1,
        ..base
    };
    let t = Instant::now();
    let (h2, s2) = engine
        .search(&index, &q, 10, &tight, ExecutionPath::Balanced)
        .expect("the tight budget must fail open, not error or panic");
    let elapsed = t.elapsed();
    assert!(
        s2.budget_exhausted,
        "the 1us budget must be reported exhausted"
    );
    assert!(
        elapsed < std::time::Duration::from_millis(100),
        "early exit must actually exit early (took {elapsed:?})"
    );
    assert!(h2.len() <= 10, "a degraded answer is still bounded by k");
    assert_sorted_unique(&h2);
    assert!(
        h2.iter()
            .all(|(id, dist)| (*id as usize) < n && dist.is_finite()),
        "a degraded answer is never garbage"
    );

    // (d) The process-level L2_QUERY_TIME_CAP_US lane: unset env -> 0 (no
    // cap). (The var is read once per process; setting it from tests is
    // pinned in the wiring suites, not here.)
    assert_eq!(
        query_time_cap_us(),
        0,
        "L2_QUERY_TIME_CAP_US unset must resolve to no cap"
    );
}
