//! Lane Guard — execution protection for the retrieval pipeline (audit
//! contract; the reliability triad's front door).
//!
//! The execution path already had every risk signal this component exposes:
//! the pre-scan query classification (safety-guard NaN/norm checks), the
//! difficulty analysis (margin/spread metric over the shared probe order),
//! the path decision matrix, the degenerate-routing fallback, the circuit
//! breaker, and the post-scan escalation signals (list-spread guardrail,
//! M4 marginal-gain margin). They were consulted as scattered `RoutingEngine`
//! calls inside `ExecutionEngine`. Lane Guard organizes them behind ONE guard
//! API the execution path consults:
//!
//! ```text
//! query -> classify()          invalid dimension / unsafe values
//!       -> analyze()           difficulty + risk from the shared probe order
//!       -> decide_pre_scan()   path + fallback-exact + breaker enforcement
//!       -> [ scan ]
//!       -> decide_post_scan()  escalation: list-spread / margin / guardrail
//!       -> record_outcome()    breaker streak
//! ```
//!
//! This is a REFACTOR, not new logic: every decision below delegates to the
//! existing `RoutingEngine` machinery with the same thresholds and the same
//! check order, so the lane semantics are pinned by the parity tests at the
//! bottom of this file (guard decision == the pre-refactor inline conditions,
//! over randomized inputs) and by the existing execution tests
//! (`nan_query_falls_back_to_exact`, `circuit_breaker_trips_to_safety`,
//! `degenerate_query_escalates_past_fast_path`,
//! `predictive_path_is_deterministic_and_complete`).

use crate::core::interfaces::{QueryRouter, SafetyGuard};
use crate::core::types::{Analysis, ExecutionPath};
use crate::engines::config::L2Config;
use crate::engines::routing::RoutingEngine;

/// Pre-scan query classification (the guard's first consult).
///
/// `classify` reports the pre-analysis classes (`InvalidDimension`,
/// `UnsafeQuery`, `Adaptive`); `PreScanDecision.class` additionally reports
/// the post-analysis fallback cause at pre-scan time (`DegenerateRouting`
/// when the exact-centroid-tie fallback fired, `BreakerOpen` when the
/// circuit breaker forced the exhaustive lane) — RA-006: both causes used
/// to collapse into `DegenerateRouting`, mislabeling breaker-tripped
/// fallbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryClass {
    /// Dimension mismatch — reject before any lane runs (L2-003).
    InvalidDimension,
    /// NaN/inf values or an extreme norm — exact fallback (fail open).
    UnsafeQuery,
    /// Normal query; the difficulty analysis picks the lane.
    Adaptive,
    /// Degenerate routing (exact centroid tie at high difficulty) — the
    /// exhaustive lane. Reported in `PreScanDecision.class` (post-analysis,
    /// pre-scan decision; never from `classify`, which has no analysis).
    DegenerateRouting,
    /// The circuit breaker was open pre-scan — forced to the exhaustive
    /// lane (fail open), NOT a degenerate-routing decision (RA-006).
    BreakerOpen,
}

/// The guard's pre-scan decision: which lane to run, and whether the query
/// must go straight to the exhaustive fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreScanDecision {
    pub path: ExecutionPath,
    pub exact_fallback: bool,
    pub class: QueryClass,
}

/// Why the guard escalated (or didn't) after the scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscalationReason {
    None,
    /// Top-k spans too many distinct source lists (boundary/ambiguous query).
    ListSpread,
    /// k-th exact distance not comfortably below the next unprobed centroid
    /// (a better candidate may live in an unprobed list).
    Margin,
    /// Fast-lane guardrail: a tiny-probe result spread across many lists.
    FastGuardrail,
}

/// The guard's post-scan decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostScanDecision {
    pub escalate: bool,
    pub reason: EscalationReason,
}

/// One guard per execution engine; wraps the router and the policy slices the
/// lane decisions need. Cheap to construct (all fields are references/copies).
pub struct LaneGuard<'a> {
    routing: &'a RoutingEngine,
    /// Degenerate-tie fallback difficulty (`RoutingConfig::fallback_difficulty`).
    fallback_difficulty: f32,
    /// Fast-lane guardrail threshold (`RoutingConfig::fast_escalation_lists`).
    fast_guardrail_lists: usize,
    /// Predictive controller escalation signals (`PredictiveConfig`).
    predictive_enabled: bool,
    escalation_lists: usize,
    escalation_margin_ratio: f32,
}

impl<'a> LaneGuard<'a> {
    pub fn new(routing: &'a RoutingEngine, config: &L2Config) -> Self {
        Self {
            routing,
            fallback_difficulty: config.routing.fallback_difficulty,
            fast_guardrail_lists: config.routing.fast_escalation_lists,
            predictive_enabled: config.predictive.enabled,
            escalation_lists: config.predictive.escalation_lists,
            escalation_margin_ratio: config.predictive.escalation_margin_ratio,
        }
    }

    /// Step 0: classify the query before any lane runs. Dimension first
    /// (the L2-003 audit rule: a mismatched query is rejected, not routed),
    /// then the existing safety-guard evaluation (NaN/inf/extreme norm).
    /// `dim_ok` is passed in because the dimension lives on the index, not
    /// the router.
    pub fn classify(&self, dim_ok: bool, query: &[f32]) -> QueryClass {
        if !dim_ok {
            return QueryClass::InvalidDimension;
        }
        if self.routing.evaluate(query).should_fallback {
            return QueryClass::UnsafeQuery;
        }
        QueryClass::Adaptive
    }

    /// Difficulty + risk from the shared probe order (the single selection
    /// pass — the guard never recomputes centroid distances).
    pub fn analyze_order(&self, order: &[(u32, usize)]) -> Analysis {
        self.routing.analyze_from_order(order)
    }

    /// Pre-scan lane decision. `path_override` preserves the existing
    /// override semantics exactly: an override bypasses `select_path` but is
    /// still breaker-enforced, and the degenerate-tie fallback fires only on
    /// the routed (non-overridden) path.
    pub fn decide_pre_scan(
        &self,
        analysis: &Analysis,
        path_override: Option<ExecutionPath>,
    ) -> PreScanDecision {
        let routed = path_override.unwrap_or_else(|| self.routing.select_path(*analysis));
        let path = self
            .routing
            .enforce_policy(routed)
            .unwrap_or(ExecutionPath::Safety);
        let degenerate = analysis.margin == 0.0 && analysis.difficulty >= self.fallback_difficulty;
        let exact_fallback = path_override.is_none() && (degenerate || self.routing.is_tripped());
        // RA-006: name the CAUSE. A degenerate tie that fires the fallback is
        // DegenerateRouting; an open breaker forcing the exhaustive lane is
        // BreakerOpen (both at once is the degenerate decision — the query
        // would have taken the exhaustive lane anyway).
        let class = if exact_fallback {
            if degenerate {
                QueryClass::DegenerateRouting
            } else {
                QueryClass::BreakerOpen
            }
        } else {
            QueryClass::Adaptive
        };
        PreScanDecision {
            path,
            exact_fallback,
            class,
        }
    }

    /// Post-scan escalation decision for the per-query (non-fused) lane.
    ///
    /// Mirrors the M4/M4.5 conditions in `ExecutionEngine::execute` exactly:
    /// with the predictive controller active, escalate when EITHER the
    /// list-spread signal fires (`lists_used >= escalation_lists`) OR the
    /// marginal-gain margin fails (`kth_exact` not comfortably below the next
    /// unprobed centroid distance); without the controller, only the legacy
    /// Fast-lane guardrail applies. `next_centroid` = the distance of the
    /// first unprobed centroid (`f32::MAX` when the probe covered everything).
    pub fn decide_post_scan(
        &self,
        path: ExecutionPath,
        lists_used: usize,
        kth_exact: f32,
        next_centroid: f32,
    ) -> PostScanDecision {
        if self.predictive_enabled && path != ExecutionPath::Safety {
            let margin_ok = self.escalation_margin_ratio <= 0.0
                || kth_exact * (1.0 + self.escalation_margin_ratio) < next_centroid;
            let spread_ok = lists_used < self.escalation_lists;
            if !margin_ok {
                return PostScanDecision {
                    escalate: true,
                    reason: EscalationReason::Margin,
                };
            }
            if !spread_ok {
                return PostScanDecision {
                    escalate: true,
                    reason: EscalationReason::ListSpread,
                };
            }
            return PostScanDecision {
                escalate: false,
                reason: EscalationReason::None,
            };
        }
        if path == ExecutionPath::Fast && lists_used > self.fast_guardrail_lists {
            return PostScanDecision {
                escalate: true,
                reason: EscalationReason::FastGuardrail,
            };
        }
        PostScanDecision {
            escalate: false,
            reason: EscalationReason::None,
        }
    }

    /// Pre-scan lane decision for the batch (fused) lane, which has its own
    /// historical semantics: NO degenerate-tie fallback (the batch lane's
    /// fail-open check is the pre-loop `evaluate` only) and no path override.
    /// Everything else (select_path + breaker enforcement) is identical to
    /// the per-query lane.
    pub fn decide_pre_scan_batch(&self, analysis: &Analysis) -> PreScanDecision {
        let routed = self.routing.select_path(*analysis);
        let path = self
            .routing
            .enforce_policy(routed)
            .unwrap_or(ExecutionPath::Safety);
        PreScanDecision {
            path,
            exact_fallback: false,
            class: QueryClass::Adaptive,
        }
    }

    /// Post-scan escalation decision for the batch (fused) lane: the margin
    /// signal needs the sorted probe order the batch lane does not keep, so
    /// only the list-spread signals apply there (OR'd fast guardrail +
    /// predictive spread — the pre-refactor batch condition).
    pub fn decide_post_scan_batch(
        &self,
        path: ExecutionPath,
        lists_used: usize,
    ) -> PostScanDecision {
        if path == ExecutionPath::Fast && lists_used > self.fast_guardrail_lists {
            return PostScanDecision {
                escalate: true,
                reason: EscalationReason::FastGuardrail,
            };
        }
        if self.predictive_enabled
            && path != ExecutionPath::Safety
            && lists_used >= self.escalation_lists
        {
            return PostScanDecision {
                escalate: true,
                reason: EscalationReason::ListSpread,
            };
        }
        PostScanDecision {
            escalate: false,
            reason: EscalationReason::None,
        }
    }

    /// Record a successful query (resets the breaker streak).
    pub fn record_success(&self) {
        self.routing.record_success();
    }

    /// Record a failed query (may trip the breaker to the Safety lane).
    pub fn record_failure(&self) {
        self.routing.record_failure();
    }

    /// The risk level as a reportable string (the stats field's source).
    pub fn risk_str(analysis: &Analysis) -> &'static str {
        analysis.risk.as_str()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{Analysis, RiskLevel};
    use crate::engines::config::{L2Config, RoutingConfig};
    use rand::Rng;
    use rand::SeedableRng;

    fn guard_with(cfg: &L2Config) -> (LaneGuard<'static>, &'static RoutingEngine) {
        // Leak a static router so the guard's lifetime is test-friendly.
        let routing: &'static RoutingEngine =
            Box::leak(Box::new(RoutingEngine::new(RoutingConfig::default())));
        (LaneGuard::new(routing, cfg), routing)
    }

    fn analysis(difficulty: f32, margin: f32) -> Analysis {
        Analysis {
            difficulty,
            margin,
            risk: if margin == 0.0 && difficulty >= 1.0 {
                RiskLevel::High
            } else {
                RiskLevel::Low
            },
            concentration: 0.5,
        }
    }

    #[test]
    fn classify_matches_the_safety_guard_contract() {
        let (guard, _) = guard_with(&L2Config::default());
        assert_eq!(guard.classify(false, &[1.0]), QueryClass::InvalidDimension);
        assert_eq!(guard.classify(true, &[1.0]), QueryClass::Adaptive);
        assert_eq!(
            guard.classify(true, &[f32::NAN, 1.0]),
            QueryClass::UnsafeQuery
        );
        assert_eq!(
            guard.classify(true, &[f32::INFINITY]),
            QueryClass::UnsafeQuery
        );
        assert_eq!(guard.classify(true, &[1e20; 4]), QueryClass::UnsafeQuery);
    }

    #[test]
    fn pre_scan_matches_the_inline_decision_matrix() {
        // Parity with the pre-refactor ExecutionEngine conditions over
        // randomized analyses (and ties/sentinels):
        //   path  = enforce(override.unwrap_or(select_path))
        //   fallback = override.is_none()
        //              && (margin==0 && difficulty >= fallback_difficulty
        //                  || tripped)
        let cfg = L2Config::default();
        let (guard, routing) = guard_with(&cfg);
        let fd = cfg.routing.fallback_difficulty;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0x_1A4E_6E07);
        for i in 0..400 {
            let mut a = analysis(rng.gen::<f32>(), rng.gen::<f32>());
            if i % 9 == 0 {
                a.margin = 0.0; // degenerate ties
            }
            let routed = routing.select_path(a);
            for ov in [None, Some(ExecutionPath::Fast), Some(ExecutionPath::Safety)] {
                let d = guard.decide_pre_scan(&a, ov);
                let expected_path = routing.enforce_policy(ov.unwrap_or(routed)).unwrap();
                assert_eq!(d.path, expected_path, "path mismatch at {i} (ov {ov:?})");
                let degenerate = a.margin == 0.0 && a.difficulty >= fd;
                let expected_fb = ov.is_none() && (degenerate || routing.is_tripped());
                assert_eq!(d.exact_fallback, expected_fb, "fallback mismatch at {i}");
                let expected_class = if !expected_fb {
                    QueryClass::Adaptive
                } else if degenerate {
                    QueryClass::DegenerateRouting
                } else {
                    QueryClass::BreakerOpen
                };
                assert_eq!(d.class, expected_class, "class mismatch at {i}");
            }
        }
        // With the breaker open every non-Safety path is forced to Safety and
        // the fallback fires (fail open).
        routing.record_failure();
        routing.record_failure();
        routing.record_failure();
        routing.record_failure();
        routing.record_failure(); // default trip threshold 5
        assert!(routing.is_tripped());
        let d = guard.decide_pre_scan(&analysis(0.1, 1.0), Some(ExecutionPath::Fast));
        assert_eq!(
            d.path,
            ExecutionPath::Safety,
            "breaker must override the fast lane"
        );
        let d = guard.decide_pre_scan(&analysis(0.1, 1.0), None);
        assert!(d.exact_fallback, "open circuit must fail open to exact");
        routing.record_success();
        assert!(!routing.is_tripped());
    }

    #[test]
    fn breaker_tripped_fallback_is_breakeropen_not_degenerate() {
        // RA-006 closure: an open breaker + a NON-degenerate analysis must
        // report QueryClass::BreakerOpen — the fallback cause is the breaker,
        // not a degenerate centroid tie. The class contract lives on
        // PreScanDecision (post-analysis, pre-scan).
        let cfg = L2Config::default();
        let (guard, routing) = guard_with(&cfg);
        // Non-degenerate analysis: margin far from a tie.
        let a = analysis(0.1, 0.5);
        assert_ne!(a.margin, 0.0);
        let before = guard.decide_pre_scan(&a, None);
        assert_eq!(before.class, QueryClass::Adaptive);
        assert!(!before.exact_fallback);
        // Trip the breaker (default threshold 5 failures).
        for _ in 0..5 {
            routing.record_failure();
        }
        assert!(routing.is_tripped());
        let d = guard.decide_pre_scan(&a, None);
        assert!(d.exact_fallback, "open breaker fails open to exact");
        assert_eq!(d.path, ExecutionPath::Safety);
        assert_ne!(
            d.class,
            QueryClass::DegenerateRouting,
            "breaker-tripped fallback must not be labeled degenerate routing"
        );
        assert_eq!(d.class, QueryClass::BreakerOpen);
        // Both causes at once: the degenerate decision wins the label (the
        // query takes the exhaustive lane regardless).
        let deg = analysis(1.0, 0.0);
        let d2 = guard.decide_pre_scan(&deg, None);
        assert_eq!(d2.class, QueryClass::DegenerateRouting);
        routing.record_success();
        assert!(!routing.is_tripped());
    }

    #[test]
    fn post_scan_matches_the_inline_escalation_signals() {
        let cfg = L2Config::default();
        let (guard, _) = guard_with(&cfg);
        let pc = &cfg.predictive;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xE5C_A1A7E);
        for _ in 0..500 {
            let path = match rng.gen_range(0..3u8) {
                0 => ExecutionPath::Fast,
                1 => ExecutionPath::Balanced,
                _ => ExecutionPath::Safety,
            };
            let lists_used = rng.gen_range(0..12usize);
            let kth = rng.gen::<f32>() * 1000.0;
            let next = rng.gen::<f32>() * 1000.0;
            let d = guard.decide_post_scan(path, lists_used, kth, next);
            // The pre-refactor per-query condition, verbatim:
            let pred_active = pc.enabled && path != ExecutionPath::Safety;
            let margin_ok = !pred_active
                || pc.escalation_margin_ratio <= 0.0
                || kth * (1.0 + pc.escalation_margin_ratio) < next;
            let spread_ok = !pred_active || lists_used < pc.escalation_lists;
            let expected = pred_active && (!margin_ok || !spread_ok);
            assert_eq!(d.escalate, expected, "escalation mismatch");
            if expected {
                assert_ne!(d.reason, EscalationReason::None);
            } else {
                assert_eq!(d.reason, EscalationReason::None);
            }
            // Batch lane parity: (fast && spread > guardrail)
            //                 || (pred && path != safety && spread >= esc_lists)
            let db = guard.decide_post_scan_batch(path, lists_used);
            let expected_b = (path == ExecutionPath::Fast
                && lists_used > cfg.routing.fast_escalation_lists)
                || (pc.enabled
                    && path != ExecutionPath::Safety
                    && lists_used >= pc.escalation_lists);
            assert_eq!(db.escalate, expected_b, "batch escalation mismatch");
        }
    }

    #[test]
    fn margin_signal_names_the_reason_and_honors_disabled_ratio() {
        let (guard, _) = guard_with(&L2Config::default());
        // Margin fires when the k-th exact distance is at/above the next
        // centroid (ratio 0 disables the margin signal in the default config
        // -> escalation then only reports spread).
        let d = guard.decide_post_scan(ExecutionPath::Balanced, 0, 100.0, 100.0);
        // Default escalation_margin_ratio is 0.0 -> margin_ok true; spread 0
        // < 3 -> no escalation.
        assert!(!d.escalate);
        let d = guard.decide_post_scan(ExecutionPath::Balanced, 5, 100.0, 1e9);
        assert!(d.escalate);
        assert_eq!(d.reason, EscalationReason::ListSpread);
    }

    #[test]
    fn fast_guardrail_fires_only_on_the_fast_lane() {
        let mut cfg = L2Config::default();
        cfg.predictive.enabled = false;
        let (guard, _) = guard_with(&cfg);
        assert!(
            guard
                .decide_post_scan(ExecutionPath::Fast, 9, 0.0, 0.0)
                .escalate
        );
        assert!(
            !guard
                .decide_post_scan(ExecutionPath::Balanced, 9, 0.0, 0.0)
                .escalate
        );
        let d = guard.decide_post_scan(ExecutionPath::Fast, 9, 0.0, 0.0);
        assert_eq!(d.reason, EscalationReason::FastGuardrail);
    }

    #[test]
    fn analyze_order_delegates_to_the_shared_metric() {
        // The guard's analysis must be the router's analysis (same probe
        // order -> same difficulty/risk), not a reimplementation.
        let (guard, routing) = guard_with(&L2Config::default());
        use crate::engines::routing::probe_order;
        let dists = [
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            16.0, 17.0,
        ];
        let order = probe_order(&dists, 17);
        let a1 = guard.analyze_order(&order);
        let a2 = routing.analyze_from_order(&order);
        assert_eq!(a1.difficulty, a2.difficulty);
        assert_eq!(a1.margin, a2.margin);
        assert_eq!(a1.risk, a2.risk);
        // Risk string helper matches the stats source.
        assert_eq!(LaneGuard::risk_str(&a1), a1.risk.as_str());
    }
}
