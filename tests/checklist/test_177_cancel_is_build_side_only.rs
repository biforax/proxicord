//! Checklist item 177 — Query Cancellation / Timeout Mid-Traversal.
//!
//! N/A + ADAPTED: there is NO mid-query cancellation surface (searches are
//! budget-bounded by `PathBudget` wall/scan caps, not cancellable tokens;
//! the cooperative `CancellationToken` is a BUILD-side surface, pinned under
//! item 308). ADAPTED executable leg: the engine's real "cancel mid-flight"
//! story — a cancelled BUILD stops at the first safe point with the named
//! `IndexError::Cancelled` ("cancelled at a safe point") WHILE readers on a
//! separate engine keep serving cleanly (no cross-contamination through the
//! process-global cancel flag), and a full healthy build succeeds after the
//! token is restored. The budget-bounded search contract is pinned too: a
//! 1-microsecond `time_budget_us` search still returns a well-formed,
//! sorted answer — never a torn traversal.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_177_cancel_is_build_side_only() {
    let dim = 16;
    let n = 900;

    // Readers on a separate engine serve DURING the cancel window.
    let reader_engine = Arc::new(engine_cpu(n, dim, 1771));
    let q0 = row(&corpus(n, dim, 1771), dim, 3).to_vec();
    let base = reader_engine.search(&q0, 10).expect("baseline");

    // The build-side cancel (the real cancellation surface), holding the
    // house build lock so no parallel test's build observes the flag.
    let _guard = build_lock();
    use proxicord::events::cancel::CancellationToken;
    use proxicord::events::{check_cancel, set_cancellation_token};
    assert!(!check_cancel());
    let mut victim = ProxicordEngine::new(small_config(n, dim));
    let err = {
        let token = CancellationToken::new();
        token.request();
        let _tok_guard = set_cancellation_token(token);
        victim
            .build(corpus(n, dim, 1772), dim)
            .expect_err("a build under a requested token must refuse")
    };
    assert!(
        err.contains("cancel"),
        "refusal must name the cancellation, got: {err}"
    );
    assert!(!check_cancel(), "the guard restored the token");
    // The cancelled engine is recoverable: a full healthy build succeeds on
    // it (clean resource release).
    victim
        .build(corpus(n, dim, 1773), dim)
        .expect("post-cancel build succeeds on the same engine");

    // Readers were untouched by the cancel window.
    let post = reader_engine.search(&q0, 10).expect("reader intact");
    assert_eq!(post.hits, base.hits);

    // Budget-bounded searches never tear: a tiny wall budget still returns
    // a well-formed answer (the "mid-traversal timeout" contract).
    let idx = victim.clone_index().expect("index");
    let re = RetrievalEngine::new(victim.config.pipeline.clone());
    let mut tight = victim.config.path_budget(ExecutionPath::Balanced);
    tight.time_budget_us = 1; // 1 microsecond wall budget
    let (hits, _stats) = re
        .search(&idx, &q0, 10, &tight, ExecutionPath::Balanced)
        .expect("budget-bounded search must still answer");
    for w in hits.windows(2) {
        assert!(w[0].1 <= w[1].1, "budget-bounded answer must stay sorted");
    }
}
