//! DEFECT-2 escalation-side wiring test (own process: the policy lane's
//! OnceLock is process-global, so a second table needs its own test target).
//!
//! The fitted escalation block's rr is the escalation rerank ceiling: with
//! the spread signal forced ON for every query (`lists: 1` — the PQ top-k
//! always spans >= 1 distinct list), the escalated queries must rerank at
//! the block's rr4000, not the config cap 2000. Pre-fix the escalated exact
//! stage clamped to 2000 (candidates_scored == 2000); with the fix it reads
//! the block's rr4000.

use proxicord::core::types::{ExecutionPath, Query};

#[path = "adaptive_wiring_env.rs"]
mod env;
use env::build_fixture;
use env::pin_lane_env;

#[test]
fn escalation_rr_drives_escalated_exact_despite_config_cap() {
    // Band rr 1000 (phase-1 depth), escalation block rr 4000 with the spread
    // threshold at 1 so every query escalates deterministically.
    pin_lane_env(
        "escalated",
        r#"{
            "bands": [{"difficulty_max": 1.0, "np": 32, "rr": 1000}],
            "esc_margin_ratio": 0.25,
            "esc_lists": 1000000,
            "escalation": {"np": 64, "rr": 4000, "margin_ratio": 0.9, "lists": 1}
        }"#,
    );
    let (index, routing, execution, probe) = build_fixture();
    for qi in 0..10u64 {
        let q = Query::new(qi, probe.clone(), 100);
        let r = execution
            .execute(&index, &routing, &q, Some(ExecutionPath::Balanced))
            .expect("adaptive lane must answer");
        assert!(
            r.stats.escalated,
            "the spread threshold 1 must escalate every query"
        );
        assert_eq!(
            r.stats.candidates_scored, 4000,
            "the escalation block's rr4000 must drive the escalated exact stage (config cap 2000 must not truncate it)"
        );
    }
}
