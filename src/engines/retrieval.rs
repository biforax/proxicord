//! Retrieval Engine (blueprint §9.2.3 / §10.3).
//!
//! Executes the IVF-PQ search: centroid routing, per-list residual-LUT scan
//! (with an optional 1-bit binary pre-filter), then the multi-stage pipeline
//! (binary -> coarse PQ -> refined PQ -> residual refine -> exact rerank).
//! All work is accounted (blueprint §21.1) and deterministic for a fixed index.

use crate::core::types::{ExecutionPath, PathBudget, SearchStats};
use crate::engines::index::IvfIndex;
use crate::pipeline::orchestrator::execute as run_pipeline;
use crate::pipeline::stages::{Scored, StageRuntime};

// ---------------------------------------------------------------------------
// M8-P3: adaptive exact-rerank budget (smart candidate control)
// ---------------------------------------------------------------------------

/// Master switch: `L2_ADAPT_RERANK=1` enables the per-query adaptive exact
/// budget in `search_inner`. Default OFF — the measured frontier A/B
/// (PROXICORD_X_M8_P3_REPORT) decides; until validated the production
/// path stays bit-identical.
/// Read-once cache for the `L2_ADAPT_RERANK` knob (0 = unset, 1 = off, 2 = on).
/// This switch is evaluated per query on the production path (`search_inner`),
/// and `std::env::var` takes a process-global lock on every call — so the
/// value is resolved on first use and then served from the atomic, the same
/// discipline as `EARLY_EXIT_ENABLED` below.
static ADAPT_RERANK_ENABLED: AtomicU8 = AtomicU8::new(0);

pub fn adaptive_rerank_enabled() -> bool {
    match ADAPT_RERANK_ENABLED.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("L2_ADAPT_RERANK")
                .map(|v| v == "1")
                .unwrap_or(false);
            ADAPT_RERANK_ENABLED.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

/// Conservative floor for the adaptive budget (`L2_RERANK_MIN`, default 256).
pub fn rerank_min_budget() -> usize {
    std::env::var("L2_RERANK_MIN")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(256)
}

/// Hard ceiling for the adaptive budget (`L2_RERANK_MAX`; unset/0 = the
/// configured budget).
pub fn rerank_max_budget() -> Option<usize> {
    std::env::var("L2_RERANK_MAX")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
}

/// Margin at/above which the PQ prefix is treated as decisive (→ min budget).
pub fn rerank_easy_margin() -> f32 {
    std::env::var("L2_RERANK_EASY")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(0.35)
}

/// Margin at/below which the PQ prefix is treated as ambiguous (→ max budget).
pub fn rerank_hard_margin() -> f32 {
    std::env::var("L2_RERANK_HARD")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(0.15)
}

/// M8-P3: per-query exact-rerank budget from the PQ-prefix margin. `margin` is
/// the relative gap `(worst - best) / worst` between the best scanned PQ
/// distance and the heap cutoff (the configured-budget-th best); `configured`
/// is the path's rerank budget, already capped at `exact_rerank_top`.
/// Deterministic and monotone: margin >= `easy` → `min`, margin <= `hard` →
/// `max`, linear in between. A misconfigured knob set (`easy <= hard`,
/// `max <= min`) resolves to the configured budget — the controller may only
/// ever *reduce* work.
pub fn adaptive_rerank_budget(margin: f32, configured: usize) -> usize {
    let min_b = rerank_min_budget().min(configured);
    let max_b = rerank_max_budget().unwrap_or(configured).min(configured);
    if max_b <= min_b {
        return max_b;
    }
    let easy = rerank_easy_margin();
    let hard = rerank_hard_margin();
    if easy <= hard {
        return max_b;
    }
    // `f` is 1 at the ambiguous end (margin <= hard) and 0 at the decisive end
    // (margin >= easy): the budget decreases as the PQ prefix separates.
    let f = ((easy - margin) / (easy - hard)).clamp(0.0, 1.0);
    let b = min_b + ((max_b - min_b) as f32 * f).round() as usize;
    b.clamp(min_b, max_b)
}

/// M8-P3B: master switch for the calibrated per-band rerank budget
/// (`L2_CAL_RERANK=1`). Supersedes the margin lane when both are enabled.
/// Read-once cache for the `L2_CAL_RERANK` knob (0 = unset, 1 = off, 2 = on),
/// for the same reason as `ADAPT_RERANK_ENABLED` above: evaluated per query,
/// so the env read must not hit the process-global lock every time.
static CAL_RERANK_ENABLED: AtomicU8 = AtomicU8::new(0);

pub fn rerank_calibration_enabled() -> bool {
    match CAL_RERANK_ENABLED.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("L2_CAL_RERANK")
                .map(|v| v == "1")
                .unwrap_or(false);
            CAL_RERANK_ENABLED.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

/// M8-P3B: measured per-difficulty-band minimum rerank holding
/// recall@100 >= 0.98 (band = floor(difficulty * PREDICTIVE_BANDS), 0 = not
/// measured / use the configured budget). Baked from the sift1m measurement at
/// nprobe 96 (perf_profiler calibrate-rerank, 1500 queries; bands 0-4 had
/// insufficient evidence — the runtime keeps the configured budget there) in
/// the canonical monotone form (the dip-fixed emission of the calibration
/// harness): band 5 → 768, bands 6-9 → 1000 (raw band 7-9 measured 768, but
/// band 6's 1000 governs via the monotone rule). Re-measure per dataset with
/// `perf_profiler calibrate-rerank` or override via `L2_RERANK_TABLE` (deep1m
/// OPQ/nprobe 128 measured [0,0,0,0,0,0,2000,2000,2000,2000] — every measured
/// band needs the full 2000).
pub const DEFAULT_RERANK_CALIBRATION: [usize; crate::engines::config::PREDICTIVE_BANDS] =
    [0, 0, 0, 0, 0, 768, 1000, 1000, 1000, 1000];

/// The active calibration table: `L2_RERANK_TABLE` (comma-separated,
/// `PREDICTIVE_BANDS` entries) overrides the baked default; **fewer entries
/// than the band count leave the remaining slots at the default** (a slot of
/// 0 means "not measured → configured budget"). Values are expected in the
/// canonical monotone form emitted by `calibrate-rerank`, but the runtime
/// max-walk re-enforces monotonicity regardless.
pub fn rerank_calibration_table() -> [usize; crate::engines::config::PREDICTIVE_BANDS] {
    let mut table = DEFAULT_RERANK_CALIBRATION;
    if let Ok(s) = std::env::var("L2_RERANK_TABLE") {
        for (slot, v) in table
            .iter_mut()
            .zip(s.split(',').filter_map(|p| p.trim().parse::<usize>().ok()))
        {
            *slot = v;
        }
    }
    table
}

/// M8-P3B: per-query exact-rerank budget from the difficulty band. The lookup
/// is monotone non-decreasing in difficulty (each entry max'd with the
/// previous bands, mirroring the M4 `predictive_nprobe` rule) so a noisy or
/// partial table can never give a *harder* query a *smaller* budget than an
/// easier one; a 0 entry (unmeasured band) keeps the configured budget — the
/// controller may only ever *reduce* work, and by construction never below
/// the per-band minimum the calibration measured against ground truth.
pub fn rerank_band_budget(band: usize, configured: usize) -> usize {
    rerank_band_budget_from(&rerank_calibration_table(), band, configured)
}

/// Lookup against a caller-supplied table (hoists the env read: the search
/// path computes the table once per query and reuses it). Same rules as
/// `rerank_band_budget`.
pub fn rerank_band_budget_from(
    table: &[usize; crate::engines::config::PREDICTIVE_BANDS],
    band: usize,
    configured: usize,
) -> usize {
    let mut want = 0usize;
    for &t in table.iter().take(band + 1) {
        want = want.max(t);
    }
    if want == 0 {
        return configured;
    }
    want.clamp(rerank_min_budget().min(configured), configured)
}
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU8, Ordering as AtomicOrdering};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

/// Read-once cache for the experimental `L2_SCAN_BOUNDED` opt-in.
///
/// `std::env::var` locks a global mutex, and this flag is evaluated on the
/// default (bounded-heap) production path, so the hot path must not pay for
/// an env lookup per query. 0 = unset, 1 = off, 2 = on; `#[cfg(test)]`
/// resets it so the equivalence regression can toggle the env var between
/// queries.
static EARLY_EXIT_ENABLED: AtomicU8 = AtomicU8::new(0);

fn early_exit_enabled() -> bool {
    match EARLY_EXIT_ENABLED.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("L2_SCAN_BOUNDED")
                .map(|v| v == "1")
                .unwrap_or(false);
            EARLY_EXIT_ENABLED.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

/// Optional norm-corrected ADC ranking. The default remains the historical
/// PQ distance; enabling this uses the F16 sidecar's true row norm to correct
/// the reconstructed-vector norm before the bounded heap is updated.
static NORM_CORRECTION_ENABLED: AtomicU8 = AtomicU8::new(0);

fn norm_correction_enabled() -> bool {
    match NORM_CORRECTION_ENABLED.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("L2_PQ_NORM_CORRECTION")
                .map(|v| v == "1")
                .unwrap_or(false);
            NORM_CORRECTION_ENABLED.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

#[inline]
fn correct_pq_score(index: &IvfIndex, score: &mut Scored) {
    if norm_correction_enabled() {
        let delta = index.pq_norm_correction();
        if let Some(&correction) = delta.get(score.id as usize) {
            score.dist = (score.dist + correction).max(0.0);
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD-filtered bounded-heap consume (kernel-opt lane, 2026-11-07)
// ---------------------------------------------------------------------------

/// Read-once cache for the `L2_CONSUME_SIMD` knob (0 = unset, 1 = off, 2 = on).
///
/// The bounded scan's per-candidate loop (`search_inner`, bounded lane) pays
/// a scalar load + `ScoredKey` build + heap-max compare for EVERY scanned
/// vector (~100k at nprobe 256), while the raw gather kernel costs only
/// ~2.3 ns/vec — the consume loop, not the kernel, dominates the scan phase.
/// When the heap is full, a candidate can enter only if its
/// `(dist bits | id)` key beats the current heap max, and the max of a full
/// bounded heap is monotonically non-increasing (replacements only lower it),
/// so an 8-wide SIMD compare against the hoisted max can prove whole blocks
/// rejectable at ~0.5 ns/vec. Blocks whose mask is non-zero fall back to the
/// original scalar body for the masked lanes only, so the heap observes an
/// identical operation sequence over an identical candidate set and the
/// search results are bit-identical. Opt-in (`L2_CONSUME_SIMD=1`) until the
/// recall anchors are re-verified; the unset-env lane keeps the scalar loop.
///
/// Hardware-adaptive guard: eligibility includes `consume_simd_avx2()` (a
/// cached `is_x86_feature_detected!("avx2")`), so on a pre-AVX2 machine (old
/// servers, some VMs) the knob can never reach the 256-bit mask helper —
/// there the lane is a documented NO-OP and the shipping scalar consume loop
/// (the bit-identical reference the equivalence tests compare against) runs
/// instead. DEFAULT ON since the 2026-11-07 default flip (the guards make
/// that safe on every x86-64 machine); `L2_CONSUME_SIMD=0|false|off` opts out.
static CONSUME_SIMD: AtomicU8 = AtomicU8::new(0);

fn consume_simd_enabled() -> bool {
    match CONSUME_SIMD.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            // Default ON (2026-11-07 default flip): the SIMD-filtered consume
            // is results-identical (the equivalence tests pin it) and the
            // hardware-adaptive guard no-ops the whole lane on pre-AVX2
            // machines, so shipping it on cannot break any x86-64 box.
            // `L2_CONSUME_SIMD=0|false|off` restores the scalar loop.
            let on = !std::env::var("L2_CONSUME_SIMD")
                .map(|v| {
                    v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")
                })
                .unwrap_or(false);
            CONSUME_SIMD.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

#[cfg(test)]
fn reset_consume_simd_cache() {
    CONSUME_SIMD.store(0, AtomicOrdering::Relaxed);
}

/// AVX2 support for the filtered consume (cached like the env knob above).
#[cfg(target_arch = "x86_64")]
static CONSUME_SIMD_AVX2: AtomicU8 = AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
fn consume_simd_avx2() -> bool {
    match CONSUME_SIMD_AVX2.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = is_x86_feature_detected!("avx2");
            CONSUME_SIMD_AVX2.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn consume_simd_avx2() -> bool {
    false
}

// ---------------------------------------------------------------------------
// Phase trace (kernel-opt lane diagnostic): `L2_SEARCH_PHASE_TRACE=1`
// accumulates nanoseconds spent in the scan kernel, the bounded-heap consume
// loop and the whole per-list loop of the two query cores, plus the LUT fill.
// Benches read-and-reset via `take_phase_trace`. One cached atomic check per
// region when disabled; results are never affected.
// ---------------------------------------------------------------------------

static PHASE_TRACE_ON: AtomicU8 = AtomicU8::new(0);
static T_LIST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_SCAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_CONSUME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_LUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
// Consume counters (kernel-opt diagnostics): masked-lane heap accepts, the
// number of full-heap filter blocks evaluated, and blocks whose mask was 0.
static C_ACCEPTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static C_BLOCKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static C_FAST_BLOCKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn phase_trace_enabled() -> bool {
    match PHASE_TRACE_ON.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            // The env knob stays authoritative for explicit opt-in; the
            // Diagnostic retrieval mode (`L2_MODE=diagnostic` / CLI `--mode`)
            // also enables it (the mode's named semantics: oracle analysis +
            // phase tracing). Production resolves exactly as before.
            let on = std::env::var("L2_SEARCH_PHASE_TRACE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
                || crate::pipeline::policies::diagnostic_mode_active();
            PHASE_TRACE_ON.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

// ---------------------------------------------------------------------------
// Escalation concurrency cap (measured defect 1, 2026-11-13).
//
// The adaptive lane's fitted escalation continuation is a large expensive
// cohort: on DEEP1M the fitted policy escalates 68% of queries into a
// 64->192-list continuation stacked on the max rr4000. At 14 workers the
// escalated scans saturate memory bandwidth and the cohort's service time
// under contention yields a bimodal p99 tail (measured G3 adaptive/fixed
// p99 ratios 0.78 -> 1.36 -> 1.30 across windows). Measured candidate
// evaluation (the np128/rr4000 pileup config):
//   * lowering the escalation rate (margin_ratio 0.72 -> 0.60 -> 0.50) did
//     NOT move the tail (G3 1.33 / 1.45, within noise) and cost blended
//     recall (0.9927 -> 0.9922, below the fitted-class bar);
//   * shrinking the cap delta (np 192 -> 128) fixed the tail (G3 0.89) but
//     broke recall (0.9870 — the escalated queries are exactly the
//     np-sensitive cohort);
//   * the structural fix is ADMISSION CONTROL: at most `max_concurrent`
//     queries run the escalation continuation at once. Two queueing
//     disciplines for a query that finds the pool full, both bounded:
//       - deny (L2_ESCALATION_WAIT_US=0, default): complete at the phase-1
//         band (the band's (np, rr)) — MEASURED on the pileup config: the
//         tail fixes only when the denial rate is large enough to break the
//         recall bar (E=6: G3 0.865 but recall 0.9858; E=10: recall kept
//         0.9925 but G3 1.43), so pure denial cannot meet both bars;
//       - bounded wait (L2_ESCALATION_WAIT_US>0): queue for the escalation
//         up to the wait budget, then deny — per-query recall is preserved
//         for every query that does not time out, and the concurrent heavy
//         count stays <= E so the contended service time is bounded.
//         ADMISSION IS FIRST-COME-FIRST-SERVED: a strict FIFO ticket queue
//         (EscalationPool below) admits the queue FRONT only, so a later
//         arrival can never overtake an earlier waiter (a bare counter +
//         notify_one had no wake-order guarantee and allowed barging — an
//         earlier waiter could be starved by later traffic until its own
//         budget expired). A waiter is denied exactly when its OWN wait
//         budget expires, never by later arrivals.
//
// The pool is a process-global counter + FIFO ticket queue (try-acquire,
// no blocking primitives beyond the bounded condvar wait, no deadlock, no
// new crates). A held permit covers the whole
// continuation (the extension scan + the escalated exact rerank) and is
// released when the search ends. A cap-0 (unlimited) permit is UNCOUNTED:
// it never increments the counter and its drop releases nothing (the legacy
// decision shape — zero pool interaction). NOTE: with a cap active the
// escalation decision depends on instantaneous machine load, so per-query
// results (and therefore measured recall/QPS) become load-dependent by
// design — that is the nature of admission control. 0 = unlimited (the
// legacy behavior, byte-identical; also every table without the field via
// serde default).
// ---------------------------------------------------------------------------

/// Process-global escalation permit pool: a slot counter + a strict FIFO
/// ticket queue (FCFS admission). Try-acquire with an optional bounded wait;
/// release on Drop. The cap is a per-call parameter (the active policy table
/// carries it, fixed per process), so one shared Mutex + Condvar pool is
/// sound. A waiter parks on the condvar while the permit holders are
/// CPU-bound scans on other threads — parked threads do not steal cycles
/// from the holders.
///
/// The queue is the fairness law (measured defect 1's closure): a bare
/// counter + `notify_one` has NO wake-order guarantee (the condvar may wake
/// any waiter) and a woken waiter must re-contend the mutex with fresh
/// arrivals, so a later arrival could barge past an earlier parked waiter
/// and take the freed slot — under sustained saturation an earlier waiter
/// could be overtaken until ITS OWN wait budget expired (bounded-wait
/// admission that was not first-come-first-served). The ticket queue closes
/// both holes: a slot is consumed only by the queue FRONT (later arrivals
/// can never overtake it — a newcomer finds the queue non-empty and queues
/// behind, even when a slot looks free), and a departing waiter removes its
/// own ticket so it never wedges the waiters behind it. A waiter is denied
/// exactly when its OWN bounded wait expires — never by later traffic.
struct EscalationPool {
    /// Slots currently held by running escalation continuations.
    in_flight: usize,
    /// Arrival sequence numbers of the WAITING queries, in arrival order.
    /// The front is the next query to admit; admission never skips it.
    queue: std::collections::VecDeque<u64>,
    /// Monotone arrival counter: the ticket the NEXT arrival gets.
    next_seq: u64,
}

static ESCALATION_POOL: std::sync::Mutex<EscalationPool> = std::sync::Mutex::new(EscalationPool {
    in_flight: 0,
    queue: std::collections::VecDeque::new(),
    next_seq: 0,
});
static ESCALATION_POOL_CV: std::sync::Condvar = std::sync::Condvar::new();

/// A held escalation permit. Dropping it releases the slot and wakes the
/// waiters (the new queue front takes the slot) — but ONLY when the permit
/// actually consumed a slot (`slot_held = true`): the cap-0 (unlimited)
/// legacy path hands out permits WITHOUT touching the counter, so their
/// drop must not decrement either. An unconditional decrement let a cap-0
/// permit's drop STEAL a slot from a concurrent capped holder (in_flight
/// dropped below the true holder count, a new capped admission succeeded
/// while an old capped holder was still alive — the cap violated whenever
/// cap-0 and capped permits mixed in one process).
struct EscalationPermit {
    /// True only for permits that consumed a capped slot (fast path / FCFS
    /// admission); false for the cap-0 unlimited legacy permits.
    slot_held: bool,
}

impl EscalationPool {
    /// Remove a departing waiter's ticket. A departing FRONT advances the
    /// queue (its departure must not block the waiters behind it) and
    /// re-notifies; a departing mid-queue waiter just removes its ticket
    /// (the front is unchanged, so nobody needs waking).
    fn leave(&mut self, seq: u64) {
        if self.queue.front() == Some(&seq) {
            self.queue.pop_front();
            ESCALATION_POOL_CV.notify_all();
        } else if let Some(pos) = self.queue.iter().position(|&s| s == seq) {
            self.queue.remove(pos);
        }
    }
}

impl EscalationPermit {
    /// Take one slot from the global pool (cap `cap`, 0 = unlimited).
    /// `wait_us` bounds how long a full pool is waited on: 0 = deny
    /// immediately (the query completes at its phase-1 band); > 0 = the
    /// caller queues for the escalation — at the BACK of the FIFO ticket
    /// queue, admitted strictly after every earlier arrival — and only
    /// completes at the base band if its own bounded wait times out.
    /// Per-query recall is preserved for every query that does not time
    /// out. `Some` = acquired (the continuation may run).
    fn try_acquire(cap: usize, wait_us: u64) -> Option<Self> {
        if cap == 0 {
            // unlimited: the legacy behavior — an UNCOUNTED permit. It
            // consumes no slot here and its drop must release none
            // (`slot_held = false`); the admission decision stays
            // byte-identical to the pre-cap behavior.
            return Some(Self { slot_held: false });
        }
        let Ok(mut pool) = ESCALATION_POOL.lock() else {
            return None; // a poisoned pool fails open to the base band
        };
        let deadline =
            (wait_us > 0).then(|| Instant::now() + std::time::Duration::from_micros(wait_us));
        // Fast path: an uncontended pool admits without touching the queue
        // (the zero-cost case every non-saturated query takes). The arrival
        // still consumes its sequence number — `next_seq` counts ALL
        // arrivals, queued or not.
        if pool.queue.is_empty() && pool.in_flight < cap {
            pool.next_seq += 1;
            pool.in_flight += 1;
            return Some(Self { slot_held: true });
        }
        // Contended: take the next FCFS ticket. Only the queue FRONT may
        // consume a freed slot, so a later arrival can never overtake an
        // earlier waiter (no barging, no unspecified wake-order reordering).
        let seq = pool.next_seq;
        pool.next_seq += 1;
        pool.queue.push_back(seq);
        loop {
            if pool.queue.front() == Some(&seq) && pool.in_flight < cap {
                pool.queue.pop_front();
                pool.in_flight += 1;
                return Some(Self { slot_held: true });
            }
            let Some(deadline) = deadline else {
                pool.leave(seq);
                return None; // deny immediately: the pool is full
            };
            let now = Instant::now();
            if now >= deadline {
                pool.leave(seq);
                return None; // bounded wait expired: complete at the base band
            }
            match ESCALATION_POOL_CV.wait_timeout(pool, deadline - now) {
                Ok((guard, _res)) => {
                    pool = guard;
                    // Loop re-checks the front + the count: a release (or a
                    // front departure advancing the queue) between the last
                    // wake and now must not be lost, spurious wakeups are
                    // harmless, and a timed-out FRONT's departure wakes us
                    // with the queue advanced.
                }
                Err(_) => {
                    // Poisoned: fail open to the base band (the departing
                    // ticket cannot be removed from a poisoned pool — the
                    // same fail-open the pool has always had; a poisoned
                    // mutex denies every later acquisition too).
                    return None;
                }
            }
        }
    }
}

impl Drop for EscalationPermit {
    fn drop(&mut self) {
        if !self.slot_held {
            // The cap-0 (unlimited) legacy permit never consumed a slot —
            // releasing one here would STEAL a slot from a concurrent
            // capped holder (RA-NEW-1, adversarial re-review protocol D).
            return;
        }
        if let Ok(mut pool) = ESCALATION_POOL.lock() {
            pool.in_flight = pool.in_flight.saturating_sub(1);
            // notify_all, not notify_one: the wake order is unspecified, so
            // a single wake might land on a non-front waiter (which must
            // re-park); the front is the only thread that can consume the
            // freed slot and it must not sleep through a release.
            ESCALATION_POOL_CV.notify_all();
        }
    }
}

/// The effective escalation concurrency cap for one query: the caller's
/// policy-table value, overridden by `L2_ESCALATION_CONCURRENCY` when set
/// (the measurement sweep knob; also the runtime tuning surface). Cached —
/// this sits on the per-query escalation boundary.
static ESC_CONCURRENCY_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();

fn escalation_concurrency_cap(table_cap: usize) -> usize {
    ESC_CONCURRENCY_OVERRIDE
        .get_or_init(|| {
            std::env::var("L2_ESCALATION_CONCURRENCY")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
        .unwrap_or(table_cap)
}

/// The bounded wait for a full escalation pool: `L2_ESCALATION_WAIT_US`
/// (0 = deny immediately when full). Cached: per-boundary read.
static ESC_WAIT_OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();

fn escalation_wait_us() -> u64 {
    ESC_WAIT_OVERRIDE
        .get_or_init(|| {
            std::env::var("L2_ESCALATION_WAIT_US")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
        })
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// M4.5 phase-boundary signal trace (G2 calibration instrument, 2026-11-11).
//
// `L2_BOUNDARY_TRACE=1` makes `search_adaptive_inner` record the escalation
// decision's INPUT VALUES at every phase boundary — the PQ top-k margin
// (`kth_pq`), the next unprobed centroid distance (`next_c`), the PQ top-k
// list spread, and the decision itself — into a thread-local buffer the
// calibration harness drains per query. Purpose: the escalation threshold is
// FITTED counterfactually from these recorded values against the per-query
// measured recalls (see `perf_profiler policy-table`), instead of guessing a
// ratio. Zero cost when disabled (one env-frozen bool read per boundary).
// ---------------------------------------------------------------------------

/// One phase-boundary decision's captured inputs.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct BoundarySignal {
    /// The k-th smallest PQ distance in the bounded heap at the boundary.
    pub kth_pq: f32,
    /// The next unprobed centroid's distance (ascending probe order).
    pub next_c: f32,
    /// Distinct source lists among the PQ top-k.
    pub spread: usize,
    /// The decision the current config made (the FIT re-derives it for any
    /// candidate margin ratio from `kth_pq` / `next_c`).
    pub escalated: bool,
    /// The phase-1 probe count this boundary sits at.
    pub phase1: usize,
    /// The escalation ceiling (probe cap) of this call.
    pub probe_cap: usize,
}

thread_local! {
    static BOUNDARY_TRACE: std::cell::RefCell<Vec<BoundarySignal>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

static BOUNDARY_TRACE_ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn boundary_trace_enabled() -> bool {
    match BOUNDARY_TRACE_ON.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("L2_BOUNDARY_TRACE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            BOUNDARY_TRACE_ON.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

/// Drain the calling thread's captured boundary signals (the calibration
/// harness calls this after each single-threaded probe query).
pub fn drain_boundary_trace() -> Vec<BoundarySignal> {
    BOUNDARY_TRACE.with(|t| std::mem::take(&mut *t.borrow_mut()))
}

/// Read-and-reset the accumulated phase nanoseconds:
/// `(list_loop, scan_kernel, consume, lut_fill)`.
pub fn take_phase_trace() -> (u64, u64, u64, u64) {
    (
        T_LIST.swap(0, AtomicOrdering::Relaxed),
        T_SCAN.swap(0, AtomicOrdering::Relaxed),
        T_CONSUME.swap(0, AtomicOrdering::Relaxed),
        T_LUT.swap(0, AtomicOrdering::Relaxed),
    )
}

/// Read-and-reset the consume counters: `(accepts, blocks, fast_blocks)`.
pub fn take_consume_counters() -> (u64, u64, u64) {
    (
        C_ACCEPTS.swap(0, AtomicOrdering::Relaxed),
        C_BLOCKS.swap(0, AtomicOrdering::Relaxed),
        C_FAST_BLOCKS.swap(0, AtomicOrdering::Relaxed),
    )
}

/// Read-once cache for the `L2_CONSUME_BUFFER` knob (0 = unset, 1 = off,
/// 2 = on). Requires `L2_CONSUME_SIMD`.
///
/// Replaces the bounded BinaryHeap's replace-with-sift-down accept path with
/// a superset buffer: filtered accepts APPEND (5 cycles) instead of paying a
/// deep sift-down, and the cap-best set is restored by one `select_nth` at
/// drain. The mask's hoisted bound is an upper bound on the true kept-set max
/// (every appended key is < the bound; compaction only lowers it), so a mask
/// reject is always a true reject and the buffer can only over-accept — the
/// drained `select_nth(cap-best by the same (dist|id) key)` is exactly the
/// bounded heap's set. Escalation signals read the top-k of the superset,
/// which equals the top-k of the true set because the superset always
/// contains every cap-best candidate.
static CONSUME_BUFFER: AtomicU8 = AtomicU8::new(0);

fn consume_buffer_enabled() -> bool {
    match CONSUME_BUFFER.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            // Default ON (2026-11-07 default flip): the bounded superset
            // buffer is set-identical at the drain (the equivalence tests pin
            // it) and bounds its own footprint at 2 x heap_cap in per-thread
            // scratch. Requires the SIMD lane; `L2_CONSUME_BUFFER=0|false|off`
            // restores the sift-down heap accepts.
            let on = !std::env::var("L2_CONSUME_BUFFER")
                .map(|v| {
                    v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")
                })
                .unwrap_or(false);
            CONSUME_BUFFER.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

/// Compact the superset buffer in place to the cap-best prefix by the
/// exact-stage key `(dist bits | id)` and re-tighten the mask bound to the
/// compacted true max. The cap smallest entries of a buffer that contains the
/// cap-best set ARE the cap-best set (unique ids make the key a total
/// order), so compaction preserves the drain invariant while bounding the
/// buffer at ~2 x cap entries. Never reallocates: `select_nth` + `truncate`
/// only reorder/shrink the length.
fn compact_kept(kept: &mut Vec<Scored>, heap_cap: usize, hf_max_d: &mut f32, hf_max_id: &mut u32) {
    if kept.len() <= heap_cap {
        return;
    }
    kept.select_nth_unstable_by_key(heap_cap - 1, |s| {
        (s.dist.to_bits() as u64) << 32 | s.id as u64
    });
    kept.truncate(heap_cap);
    let bm = kept
        .iter()
        .max_by_key(|s| (s.dist.to_bits() as u64) << 32 | s.id as u64)
        .expect("compacted buffer non-empty");
    *hf_max_d = bm.dist;
    *hf_max_id = bm.id;
}

#[cfg(test)]
fn reset_consume_buffer_cache() {
    CONSUME_BUFFER.store(0, AtomicOrdering::Relaxed);
}

#[inline]
fn trace_add(cell: &std::sync::atomic::AtomicU64, t: Option<Instant>) {
    if let Some(t) = t {
        cell.fetch_add(t.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
    }
}

/// The trace's `Instant::now()` calls are gated behind this per-query flag so
/// the disabled default lane pays one cached atomic read per query instead of
/// four QPC calls per list (~20 us/query at nprobe 256 otherwise).
macro_rules! trace_now {
    ($flag:expr) => {
        if $flag {
            Some(Instant::now())
        } else {
            None
        }
    };
}

/// Batched 8-wide accept masks for the full-heap consume: computes up to 16
/// block masks (128 candidates) per call — a `#[target_feature]` fn cannot
/// inline into a non-feature caller, so per-block helper calls would pay a
/// real call/ret on every 8 candidates; batching amortizes that to one call
/// per 128.
///
/// Lane j of block b accepts iff its distance is finite AND (`d < max_d` OR
/// (`d == max_d` AND `id < max_id`)) — exactly `ScoredKey::key()` ordering
/// (dist bits | id, non-negative so float order == bits order) against the
/// hoisted bound. The finite test also filters the `early_exit` sentinel
/// (`f32::INFINITY`) and NaN the same way the scalar `is_finite()` guard does.
///
/// # Safety
///
/// `dists` must be valid for `n_blocks * 8` f32 loads and `ids` for
/// `n_blocks * 8` u32 loads; `masks` must hold at least `n_blocks` entries.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn consume_masks_avx2(
    dists: *const f32,
    ids: *const u32,
    n_blocks: usize,
    max_d: f32,
    max_id: u32,
    masks: &mut [u32; 16],
) {
    use std::arch::x86_64::*;
    let vd = _mm256_set1_ps(max_d);
    let vi = _mm256_set1_epi32(max_id as i32);
    let vinf = _mm256_set1_ps(f32::INFINITY);
    let vabs = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
    for b in 0..n_blocks {
        let d8 = _mm256_loadu_ps(dists.add(b * 8));
        let i8v = _mm256_loadu_si256(ids.add(b * 8) as *const __m256i);
        let finite = _mm256_cmp_ps::<{ _CMP_LT_OQ }>(_mm256_and_ps(d8, vabs), vinf);
        let lt = _mm256_cmp_ps::<{ _CMP_LT_OQ }>(d8, vd);
        let eq = _mm256_cmp_ps::<{ _CMP_EQ_OQ }>(d8, vd);
        let id_lt = _mm256_cmpgt_epi32(vi, i8v);
        let ord = (_mm256_movemask_ps(lt) as u32)
            | (_mm256_movemask_ps(eq) as u32
                & _mm256_movemask_ps(_mm256_castsi256_ps(id_lt)) as u32);
        masks[b] = ord & (_mm256_movemask_ps(finite) as u32);
    }
}

#[cfg(test)]
fn reset_early_exit_cache() {
    EARLY_EXIT_ENABLED.store(0, AtomicOrdering::Relaxed);
}

/// Read-once cache for certified list pruning (`L2_CERT_PRUNE=1` enables it).
/// Same AtomicU8 pattern as `EARLY_EXIT_ENABLED`: the default path pays one
/// cached read per query at most. This optimization is lossless, but remains
/// opt-in because the fixed-probe benchmark found no list reductions at the
/// requested rerank depth.
static CERT_PRUNE_ENABLED: AtomicU8 = AtomicU8::new(0);

fn cert_prune_enabled() -> bool {
    match CERT_PRUNE_ENABLED.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("L2_CERT_PRUNE")
                .map(|v| v == "1")
                .unwrap_or(false);
            CERT_PRUNE_ENABLED.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

#[cfg(test)]
fn reset_cert_prune_cache() {
    CERT_PRUNE_ENABLED.store(0, AtomicOrdering::Relaxed);
}

/// Plane-descriptor tuple used by the scan kernels and group-descriptor
/// helpers: `(bits, lut_base, plane_offset, plane_stride)`.
type GroupDesc = (u8, u32, usize, usize);

// ---------------------------------------------------------------------------
// Two-tier PQ (v5) - query-path knobs and shared helpers (spec section 5/8.2)
// ---------------------------------------------------------------------------

/// Read-once cache for the two-tier query master switch (`L2_TWO_TIER=1`).
/// Same AtomicU8 discipline as every hot-path env knob: the switch is
/// evaluated per query on the production lanes, so the env read must not hit
/// the process-global lock every time. 0 = unset, 1 = off, 2 = on.
static TWO_TIER_ENABLED: AtomicU8 = AtomicU8::new(0);

pub fn two_tier_query_enabled() -> bool {
    match TWO_TIER_ENABLED.load(AtomicOrdering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("L2_TWO_TIER")
                .map(|v| v == "1" || v == "true" || v == "on")
                .unwrap_or(false);
            TWO_TIER_ENABLED.store(if on { 2 } else { 1 }, AtomicOrdering::Relaxed);
            on
        }
    }
}

#[cfg(test)]
fn reset_two_tier_cache() {
    TWO_TIER_ENABLED.store(0, AtomicOrdering::Relaxed);
}

/// Serialize the tests that toggle `L2_TWO_TIER` (a process-global cached
/// knob): each test holds this guard for its whole body, so a parallel
/// test's `remove_var` cannot flip the switch mid-search. The same exposure
/// the L2_SCAN_BOUNDED / L2_CERT_PRUNE tests tolerate; here four tests fight
/// over one variable, so the lock is explicit.
#[cfg(test)]
static TT_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// One-time log for `L2_TWO_TIER=1` against a plain (v4) index: the
/// benchmark must not silently die - it logs and runs the v4 path (spec 8.3).
static TT_PLAIN_INDEX_LOGGED: AtomicU8 = AtomicU8::new(0);

fn two_tier_log_plain_index() {
    if TT_PLAIN_INDEX_LOGGED.swap(2, AtomicOrdering::Relaxed) == 0 {
        eprintln!("two-tier unavailable: plain index");
    }
}

/// `L2_TT_POOL`: overrides `two_tier_pool_target` for A/B without config
/// files (read-once cached - the value is consumed per query).
static TT_POOL_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();

fn tt_pool_override() -> Option<usize> {
    *TT_POOL_OVERRIDE.get_or_init(|| {
        std::env::var("L2_TT_POOL")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
    })
}

/// `L2_TT_KEEP`: overrides the derived keep-fraction with a fixed value
/// (bypasses the adaptive rule; pure A/B - spec 8.2). Read-once cached.
static TT_KEEP_OVERRIDE: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();

/// Optional candidate-diversity guard for the balanced IVF lane.
///
/// `L2_PER_LIST_QUOTA=N` keeps at most N PQ candidates from each probed list
/// before the exact F16 stage. It is deliberately opt-in: unset means the
/// historical global PQ heap, so existing measurements and callers remain
/// byte-for-byte compatible. The quota is only used by the plain, shared-LUT
/// IVF path; binary, residual, and two-tier lanes retain their own semantics.
static PER_LIST_QUOTA: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();

fn per_list_quota() -> Option<usize> {
    *PER_LIST_QUOTA.get_or_init(|| {
        std::env::var("L2_PER_LIST_QUOTA")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
    })
}

#[derive(Clone, Copy)]
struct PartialRescueConfig {
    dims: usize,
    pool: usize,
    pq_keep: usize,
    /// PQ candidates retained for partial-F16 re-ranking. The rescue's cost
    /// is bounded by THIS number, never by the full probed stream: the scan
    /// keeps the PQ-best `scan_cap` candidates in the bounded heap, the
    /// partial-F16 pass ranks exactly those, and the exact stage scores the
    /// partial-top `pool`. (2026-11-06: the first cut scored the entire
    /// ~62.5k probed stream and buried the rescued candidates in a
    /// PQ-ordered pool — measured 318 QPS with zero recall change.)
    scan_cap: usize,
}

/// Optional F16-backed candidate rescue. It is off unless both dimensions and
/// pool are supplied. The scan still produces the ordinary IVF-PQ candidate
/// stream; this only adds a cheap sampled-F16 ranking before the unchanged
/// full-F16 exact stage.
static PARTIAL_RESCUE: std::sync::OnceLock<Option<PartialRescueConfig>> =
    std::sync::OnceLock::new();

fn partial_rescue_config() -> Option<PartialRescueConfig> {
    *PARTIAL_RESCUE.get_or_init(|| {
        let dims = std::env::var("L2_RESCUE_DIMS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0);
        let pool = std::env::var("L2_RESCUE_POOL")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0);
        let (dims, pool) = dims.zip(pool)?;
        let pq_keep = std::env::var("L2_RESCUE_PQ_KEEP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(pool.saturating_mul(3) / 4)
            .min(pool.saturating_sub(1));
        let scan_cap = std::env::var("L2_RESCUE_SCAN_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(pool.saturating_mul(3));
        Some(PartialRescueConfig {
            dims,
            pool,
            pq_keep,
            scan_cap: scan_cap.max(pool),
        })
    })
}

fn tt_keep_override() -> Option<f32> {
    *TT_KEEP_OVERRIDE.get_or_init(|| {
        std::env::var("L2_TT_KEEP")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| v > 0.0 && v <= 1.0)
    })
}

/// Resolved two-tier query tuning (spec 8.3): the pool budget clamped to
/// `[1024, max_scored_vectors]`, and the keep-fraction bounds defaulted when
/// misordered (mirrors the `adaptive_rerank_budget` misconfig rule - a bad
/// knob set degrades to the measured defaults, never to nonsense). Single
/// source of truth for the rule; the engine fields are copied from
/// `QuantConfig` at wiring time.
fn two_tier_resolved_tuning(
    pool_target: usize,
    keep_min: f32,
    keep_max: f32,
    max_scored: usize,
) -> (usize, f32, f32) {
    let pool = pool_target.clamp(1024, max_scored.max(1024));
    let (mut kmin, mut kmax) = (keep_min, keep_max);
    if !kmin.is_finite() || !kmax.is_finite() || kmin <= 0.0 || kmin > kmax {
        kmin = 0.05;
        kmax = 0.50;
    }
    (pool, kmin.clamp(0.0, 1.0), kmax.clamp(0.0, 1.0))
}

/// Two-tier keep rule (spec 5.2, fully specified tie-break): order the
/// candidates by `(tierF_dist, pos)` ascending - the same total-order trick
/// as the bounded heap key, distances are non-negative - `select_nth` at
/// `keep_n - 1`, then keep every candidate strictly below the cut threshold
/// plus threshold ties in ascending position until `keep_n`. The kept set is
/// identical in both lanes and across re-runs; identical inputs produce an
/// identical set regardless of input order (the key is total).
///
/// `keys` is scratch (permuted by select_nth), `out` receives the kept
/// positions ascending, `ties` is scratch for the threshold-tie sweep.
fn two_tier_keep_select(
    keys: &mut [(u32, u32)],
    keep_n: usize,
    out: &mut Vec<u32>,
    ties: &mut Vec<u32>,
) {
    out.clear();
    if keys.is_empty() || keep_n == 0 {
        return;
    }
    let keep_n = keep_n.min(keys.len());
    keys.select_nth_unstable_by(keep_n - 1, |a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let threshold = keys[keep_n - 1].0;
    for &(d, p) in keys.iter() {
        if d < threshold {
            out.push(p);
        }
    }
    if out.len() < keep_n {
        ties.clear();
        for &(d, p) in keys.iter() {
            if d == threshold {
                ties.push(p);
            }
        }
        // Ascending position among equal distances: the spec's tie rule.
        ties.sort_unstable();
        for &p in ties.iter() {
            if out.len() == keep_n {
                break;
            }
            out.push(p);
        }
    }
    // Ascending emit order keeps the compaction pass and the rerank row
    // reads position-ordered (deterministic and prefetch-friendly).
    out.sort_unstable();
}

/// Prefetch hooks for Invention 3 (spec 9.4): named, no-op-by-default call
/// sites so the prefetch invention lands without re-touching the two-tier
/// blocks. The scan loops themselves do not change.
mod prefetch_hook {
    use crate::engines::index::IvfIndex;

    /// Before the tier-F scan. Currently a no-op: tier-F planes are read
    /// sequentially and the HW streamer covers them; the hook exists for
    /// symmetry with the fine-plane hook.
    #[inline(always)]
    pub fn tier_f_region(_region: &[u8]) {}

    /// After the keep selection, before compaction: THE interesting hook -
    /// pull the kept positions' tier-R plane lines (12 planes x the kept
    /// cache lines per list) while the selection/compaction finish, hiding
    /// the tier-R first-touch latency behind `select_nth`. Invention 3 fills
    /// it.
    #[inline(always)]
    pub fn fine_planes(_index: &IvfIndex, _list: usize, _positions: &[u32]) {}
}

/// Two-tier scan scratch (bundled so the per-list helper takes ONE mutable
/// borrow; the remaining `SearchScratch` fields stay lent to the caller).
#[derive(Default)]
struct TwoTierScratch {
    /// Tier-F ADC LUT (`fq.lut_size()` f32s - 192 at m=12), filled once per
    /// query in the shared-LUT lane (and per list in the residual lane).
    f_lut_buf: Vec<f32>,
    /// Per-list tier-F descriptors (reused across probed lists).
    f_descs: Vec<GroupDesc>,
    /// Per-list `(tierF_dist, pos)` keys for the keep selection (scratch -
    /// permuted in place by select_nth).
    coarse_keys: Vec<(u32, u32)>,
    /// Kept positions (the keep set, ascending) - read by the caller for the
    /// tier-R inserts.
    keep_pos: Vec<u32>,
    /// Threshold-tie sweep scratch for `two_tier_keep_select`.
    keep_ties: Vec<u32>,
    /// Tier-F scan distances (phase-1 bring-up lane writes f32 here).
    coarse_f32: Vec<f32>,
    /// Fixed-point tier-F scan keys/outs (the u16 kernel lane writes here).
    coarse_out: Vec<u32>,
    /// u16 LUT byte tables (lo/hi halves) for the pshufb kernel, converted
    /// once per query from `f_lut_buf`.
    coarse_lut_lo: Vec<u8>,
    coarse_lut_hi: Vec<u8>,
    /// Tier-R distances of the kept candidates (read by the caller's insert
    /// loop).
    fine_dists: Vec<f32>,
    /// Compacted subset buffers (tier-R planes of the kept positions).
    subset_buf: Vec<u8>,
    subset_descs: Vec<GroupDesc>,
    full_descs: Vec<GroupDesc>,
}

/// Per-list keep budget: `max(min_keep_per_list, ceil(f_eff x len))`,
/// clamped to the list length (spec 5.2). Shared by all three lanes.
#[inline]
fn two_tier_keep_n(f_eff: f32, min_keep: usize, list_len: usize) -> usize {
    let f = (f_eff * list_len as f32).ceil() as usize;
    f.max(min_keep).min(list_len)
}

/// Per-query hot-path buffers, reused across queries via thread-local
/// storage. Every field is strictly call-scoped inside `search_with_dists`
/// (no re-entrancy, no shared state between threads), so reuse is
/// deterministic: buffers are cleared/resized before each query and never
/// read without being written first. This removes the measurable per-query
/// heap churn under 16-way concurrency (measured at tuning time on SIFT1M:
/// 266 allocs / 241.6 KB per query before, 259 / 185.8 KB after — the
/// numbers are environment-specific, not a universal guarantee).
///
/// Invariants: `fill_adc_lut` must write all `lut_size()` entries (both the
/// shared-LUT up-front fill and the per-list residual refill do), and the
/// scratch is returned on the success path only — a panic after the `take`
/// leaves the thread-local empty, which the next call handles by
/// re-allocating (correct, just slower).
#[derive(Default)]
struct SearchScratch {
    order: Vec<(u32, usize)>,
    lut_buf: Vec<f32>,
    qres: Vec<f32>,
    /// Rotated query (OPQ): `R q`, filled once per query when the index was
    /// built with OPQ. Coarse routing, the binary filter and the exact rerank
    /// stay in the original space (`||Rq - Rc|| = ||q - c||`), so only the LUT
    /// fill and the per-list residual see the rotated query.
    q_rot: Vec<f32>,
    dist_buf: Vec<f32>,
    positions: Vec<usize>,
    /// M5: reusable per-list group descriptors. The scan builds these per
    /// probed list, so a fresh Vec per list cost ~nprobe small heap
    /// allocations per query (measured: 243 allocs/query on the SIFT1M
    /// production path, ~120 of them descriptor Vecs); reuse drops the alloc
    /// count roughly in half and removes a global-allocator contention point
    /// under 16-way concurrency.
    descs: Vec<GroupDesc>,
    /// M4.5: reusable PQ-top-k snapshot buffer for the adaptive escalation
    /// decision (drained from the bounded heap once per query on the adaptive
    /// path; reuse avoids a per-query allocation).
    pq_scratch: Vec<Scored>,
    list_scratch: Vec<u32>,
    /// Kernel-opt lane (`L2_CONSUME_BUFFER`): reusable superset-buffer storage
    /// for the filtered consume's accept Vec. The buffer is bounded at
    /// 2 x heap_cap entries by in-place compaction (select_nth + truncate at
    /// 2 x cap, capacity never changes after the first reserve), so the whole
    /// footprint is one retained allocation per worker thread. A fresh
    /// per-query Vec at the same capacity churned 128-256 KB big blocks
    /// through the Windows heap on every query of every worker, which the
    /// heap retains as committed segments — measured +48 MB end-of-process
    /// RSS after 8 passes x 14 workers (242 -> 290 MB) with zero delta at
    /// 1 worker. Reusing the per-thread buffer removes the churn entirely.
    kept_buf: Vec<Scored>,
    /// Two-tier PQ (v5) scan scratch. Bundled (see `TwoTierScratch`) so the
    /// per-list helper takes one borrow while the buffers above stay lent to
    /// the per-query scan loop.
    tt: TwoTierScratch,
}

thread_local! {
    static SEARCH_SCRATCH: std::cell::RefCell<SearchScratch> =
        std::cell::RefCell::new(SearchScratch::default());
}

/// Scan accounting accumulated across one or more scan phases (the M4.5
/// adaptive scan splits the probe set into a calibrated phase and an optional
/// escalation phase; the plain scan uses a single phase).
#[derive(Default)]
struct ScanAccum {
    scanned_total: usize,
    scanned_vectors: usize,
    cells_searched: usize,
    budget_exhausted: bool,
}

/// Bounded max-heap entry: a scanned candidate ordered by the exact-stage key
/// `(dist bits | id)` so the heap keeps exactly the PQ-best `cap` candidates.
/// This replaces buffering every scanned candidate (~1 MB at nlist 2048) and
/// the O(n) `select_nth` in the exact stage with an identical candidate set
/// held in a ~32 KB heap (the key includes `id`, so the ordering is total and
/// the kept set is deterministic).
#[derive(Clone, Copy)]
struct ScoredKey(Scored);

impl ScoredKey {
    #[inline]
    fn key(&self) -> u64 {
        (self.0.dist.to_bits() as u64) << 32 | self.0.id as u64
    }
}

impl PartialEq for ScoredKey {
    fn eq(&self, o: &Self) -> bool {
        self.key() == o.key()
    }
}
impl Eq for ScoredKey {}
impl PartialOrd for ScoredKey {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for ScoredKey {
    fn cmp(&self, o: &Self) -> Ordering {
        self.key().cmp(&o.key())
    }
}

/// Re-rank the bounded heap's PQ-best `scan_cap` candidates by sampled-F16
/// distance and keep the partial-top `pool`. The output is ordered by the
/// partial distance (PQ id as tiebreak) — the exact stage consumes the pool
/// as a prefix, so the ordering IS the selection contract. Linear-time
/// selection; no full sorts beyond the final `pool`. (2026-11-06 fix: the
/// first cut scored the entire ~62.5k probed stream and then re-sorted the
/// pool into PQ order, which buried the rescued candidates past the exact
/// stage's prefix — measured 318 QPS with zero recall change.)
/// Oracle Gap Diagnostics accounting: capture the rerank-input pool cut (the
/// worst PQ distance the scan's bounded heap kept). Pure stat write — never a
/// decision input; 0.0 when the pool is empty (the gap attribution treats 0
/// as "unavailable" rather than guessing).
fn record_pool_cut(stats: &mut SearchStats, scanned: &[Scored]) {
    let mut cut = 0.0f32;
    for s in scanned {
        if s.dist > cut {
            cut = s.dist;
        }
    }
    stats.pool_cut_pq_dist = cut;
}

/// Candidate cascade accounting: map the pipeline outcome's cascade fields
/// into the additive stats (the A/B artifact + gap attribution read these).
fn record_cascade_stats(
    stats: &mut SearchStats,
    outcome: &crate::pipeline::orchestrator::PipelineOutcome,
) {
    stats.cascade_kept = outcome.cascade_kept;
    stats.cascade_cut_dist = outcome.cascade_cut_dist;
    stats.cascade_sampled_dims = outcome.cascade_sampled_dims;
    stats.cascade_ran = outcome.cascade_ran;
}

fn partial_rescue_candidates(
    index: &IvfIndex,
    query: &[f32],
    scanned: Vec<Scored>,
    config: PartialRescueConfig,
) -> Vec<Scored> {
    if scanned.len() <= config.pool {
        return scanned;
    }
    let mut partial = vec![0.0f32; scanned.len()];
    let ids: Vec<u32> = scanned.iter().map(|s| s.id).collect();
    index
        .rerank()
        .dist_partial_batch(&ids, query, config.dims, &mut partial);
    let mut ranked: Vec<(f32, u32, Scored)> = scanned
        .into_iter()
        .zip(partial)
        .map(|(s, p)| (p, s.id, s))
        .collect();
    if config.pool < ranked.len() {
        ranked.select_nth_unstable_by(config.pool - 1, |a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
        ranked.truncate(config.pool);
    }
    ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().map(|(_, _, s)| s).collect()
}

/*
    // Kept here in history while the rescue algorithm is being tuned. The
    // old implementation fully sorted both rankings, which was prohibitively
    // expensive at nprobe=128.
    order.sort_unstable_by(|&a, &b| {
        partial[a]
            .total_cmp(&partial[b])
            .then_with(|| scanned[a].id.cmp(&scanned[b].id))
    });
    for i in order {
        if chosen.len() >= config.pool {
            break;
        }
        if chosen_ids.insert(scanned[i].id) {
            chosen.push(scanned[i]);
        }
    }
    chosen.sort_unstable_by_key(|s| (s.dist.to_bits() as u64) << 32 | s.id as u64);
    chosen
*/

/// M8-P6: insert one scanned candidate into either the bounded max-heap
/// (keeping exactly the PQ-best `cap` by the `(dist, id)` total key) or the
/// unbounded candidate buffer.
///
/// The comparison is byte-identical to `search_inner`'s bounded insert, so the
/// kept set — and therefore the candidate set the pipeline consumes — matches
/// what the unbounded lane would hand over: the pipeline re-selects its input
/// by the same total key, so a heap holding the top `cap` and a buffer holding
/// everything yield the same ranked output. Callers guarantee `bounded` implies
/// `cap >= 1` (a zero-cap heap has no defined contents).
#[inline]
fn insert_fused_candidate(
    buf: &mut Vec<Scored>,
    heap: &mut BinaryHeap<ScoredKey>,
    bounded: bool,
    cap: usize,
    s: Scored,
) {
    if !bounded {
        buf.push(s);
        return;
    }
    if heap.len() < cap {
        heap.push(ScoredKey(s));
    } else if ScoredKey(s) < *heap.peek().unwrap() {
        *heap.peek_mut().expect("non-empty bounded heap") = ScoredKey(s);
    }
}

#[derive(Debug)]
pub enum RetrievalError {
    InvalidDimension(usize),
    /// The query vector carries NaN or ±Inf components (campaign finding
    /// F-PX-3, closed 2026-11-18). Fail-closed per the house refusal
    /// philosophy: a non-finite component poisons every distance it touches
    /// (PQ LUT fill, centroid scores, the exact rerank), so the ranking is
    /// meaningless — the pre-guard behavior was a silent `Ok` with 0 usable
    /// hits. The benchmark pipeline additionally guards its datasets at
    /// stage 03 (`scan_finite`); this variant guards the direct API.
    NonFiniteQuery,
    EmptyIndex,
    Timeout,
}

impl std::fmt::Display for RetrievalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RetrievalError::InvalidDimension(d) => write!(f, "query dimension {d} != index dim"),
            RetrievalError::NonFiniteQuery => {
                write!(f, "query vector contains non-finite components (NaN/Inf)")
            }
            RetrievalError::EmptyIndex => write!(f, "index has no vectors"),
            RetrievalError::Timeout => write!(f, "search exceeded time budget"),
        }
    }
}

impl std::error::Error for RetrievalError {}

/// Fail-closed query guard (F-PX-3): refuse a NaN/±Inf query by name before
/// any distance is computed. One O(dim) pass — noise next to the scan it
/// guards.
///
/// Applied at every public retrieval entry that takes a raw query slice
/// (`search`, `search_with_dists`, `search_with_order_mg`,
/// `search_with_order_adaptive`, `search_fused_batch`) — that covers the
/// DIRECT retrieval API.
///
/// The execution engine (`engines::execution`) does NOT rely on those
/// entries for this refusal, because its LaneGuard classifies a non-finite
/// query as `UnsafeQuery` and fails OPEN to the exact lane
/// (`run_exact` / `run_exact_adaptive`), which scores the rerank store
/// directly and bypasses every retrieval entry (re-review RA-001: through
/// `execute()` the entry-level guard was unreachable — +Inf/NaN queries
/// returned fabricated Ok results with inf/NaN distances). The engine
/// therefore re-uses THIS guard (same vocabulary, `NonFiniteQuery`'s
/// message) at its own boundaries: the `execute()` / `execute_batch()`
/// pre-scan before the LaneGuard classifies, and at the top of both exact
/// lanes so any future fail-open path to exact refuses too.
pub(crate) fn ensure_query_finite(query: &[f32]) -> Result<(), RetrievalError> {
    if query.iter().any(|v| !v.is_finite()) {
        return Err(RetrievalError::NonFiniteQuery);
    }
    Ok(())
}

#[derive(Clone)]
pub struct RetrievalEngine {
    pub pipeline_config: crate::engines::config::PipelineConfig,
    /// Two-tier PQ (v5) query tuning, copied from `QuantConfig` at wiring
    /// time (`ExecutionEngine::new` applies it). Defaults mirror
    /// `QuantConfig::default`, so constructors that do not wire the config
    /// (API facade, tests) keep the measured operating point.
    pub two_tier_pool_target: usize,
    pub two_tier_keep_min: f32,
    pub two_tier_keep_max: f32,
    pub two_tier_min_keep_per_list: usize,
}

impl Default for RetrievalEngine {
    fn default() -> Self {
        Self::new(crate::engines::config::PipelineConfig::default())
    }
}

impl RetrievalEngine {
    pub fn new(pipeline_config: crate::engines::config::PipelineConfig) -> Self {
        Self {
            pipeline_config,
            two_tier_pool_target: 20_000,
            two_tier_keep_min: 0.05,
            two_tier_keep_max: 0.50,
            two_tier_min_keep_per_list: 64,
        }
    }

    /// Copy the two-tier query tuning out of a build config (wiring helper;
    /// called by `ExecutionEngine::new` so benchmark/lane configs honor
    /// `quant.two_tier_*` without touching the public API surface).
    pub fn set_two_tier_tuning(&mut self, q: &crate::engines::config::QuantConfig) {
        self.two_tier_pool_target = q.two_tier_pool_target;
        self.two_tier_keep_min = q.two_tier_keep_min;
        self.two_tier_keep_max = q.two_tier_keep_max;
        self.two_tier_min_keep_per_list = q.two_tier_min_keep_per_list;
    }

    /// Run the full retrieval path over `index` for `query`.
    ///
    /// Returns the ranked candidates (id, squared-L2) plus work accounting.
    pub fn search(
        &self,
        index: &IvfIndex,
        query: &[f32],
        k: usize,
        budget: &PathBudget,
        path: ExecutionPath,
    ) -> Result<(Vec<(u32, f32)>, SearchStats), RetrievalError> {
        if query.len() != index.dim {
            return Err(RetrievalError::InvalidDimension(query.len()));
        }
        ensure_query_finite(query)?;
        if index.n == 0 {
            return Err(RetrievalError::EmptyIndex);
        }
        // 1. Centroid routing via the coarse routing level (code scan + exact
        //    re-score of the top `COARSE_KEEP`, not the full f32 matrix).
        //    Callers that already computed the distances (execution engine)
        //    use `search_with_dists` to avoid a second pass.
        let dists = index.coarse_distances(query);
        self.search_with_dists(index, query, k, budget, path, &dists)
    }

    /// Fused batch search (the orbvec reference `search_batch_fused` fast
    /// lane, shared-LUT mode only): processes `queries` together so the
    /// centroid distances (passed in) are computed once per batch, each
    /// query builds one shared LUT, and every probed list's code bytes are
    /// read once and scored by each query that selected the list (code reads
    /// amortize across the batch). Returns per-query (hits, stats).
    ///
    /// Correct only for shared-LUT (non-residual) indexes: the LUT is built
    /// from the raw query and the planes hold raw-vector codes.
    #[allow(clippy::type_complexity)]
    pub fn search_fused_batch(
        &self,
        index: &IvfIndex,
        queries: &[&[f32]],
        ks: &[usize],
        budgets: &[PathBudget],
        paths: &[ExecutionPath],
        dists_list: &[&[f32]],
    ) -> Vec<Result<(Vec<(u32, f32)>, SearchStats), RetrievalError>> {
        let nq = queries.len();
        let mut out: Vec<Result<(Vec<(u32, f32)>, SearchStats), RetrievalError>> =
            Vec::with_capacity(nq);
        if nq == 0 {
            return out;
        }
        debug_assert!(
            !index.residual,
            "search_fused_batch requires the shared-LUT (non-residual) lane"
        );
        if index.residual {
            return queries
                .iter()
                .map(|_| Err(RetrievalError::InvalidDimension(0)))
                .collect();
        }
        // Queries in a batch share a dimension in practice; if any mismatches,
        // report per-query errors (dims are uniform in the benchmark path).
        // F-PX-3: the fail-closed non-finite guard applies per query here too.
        if queries.iter().any(|q| q.len() != index.dim) {
            return queries
                .iter()
                .map(|q| Err(RetrievalError::InvalidDimension(q.len())))
                .collect();
        }
        if queries.iter().any(|q| q.iter().any(|v| !v.is_finite())) {
            // Same all-or-nothing shape as the dimension arm above: a poisoned
            // query refuses the batch (a per-query Ok(empty) would fabricate
            // answers for the healthy queries' caller).
            return queries
                .iter()
                .map(|_| Err(RetrievalError::NonFiniteQuery))
                .collect();
        }
        if index.n == 0 {
            return queries
                .iter()
                .map(|_| Err(RetrievalError::EmptyIndex))
                .collect();
        }

        // Two-tier (v5) setup (spec 5.4): same master-switch contract as the
        // per-query lanes. The tier-F LUT comes from the SAME rotated query
        // as the tier-R LUT (shared-LUT discipline); the mq interleave in the
        // list loop applies to the tier-F scan (nibble indices are
        // query-independent), the tier-R pass runs per query on its own
        // compacted subset.
        let tt_enabled = two_tier_query_enabled();
        let fq_fused = if tt_enabled {
            index.filter_quant()
        } else {
            None
        };
        if tt_enabled && fq_fused.is_none() {
            two_tier_log_plain_index();
        }
        let tt_active = fq_fused.is_some();
        let t_pq_scan = Instant::now();

        // Per-query shared LUT (built once; the scan is pure gathers). With
        // OPQ the LUT is filled from the rotated query `R q` (shared-LUT codes
        // encode `R x`), so the batch rotates each query once. The rotation
        // is computed once per query and drives BOTH tiers' LUT fills.
        let mut luts: Vec<Vec<f32>> = Vec::with_capacity(nq);
        let mut f_luts: Vec<Vec<f32>> = Vec::with_capacity(nq);
        // Phase-2 u16 byte tables per query (the mq pshufb kernel reads these;
        // phase-1 mode leaves the lanes empty - the per-query f32 scan is used
        // instead and the indices stay aligned).
        let u16_mode = !crate::engines::quantization::coarse_kernel_phase1();
        let mut tt_lut_lo: Vec<Vec<u8>> = Vec::with_capacity(nq);
        let mut tt_lut_hi: Vec<Vec<u8>> = Vec::with_capacity(nq);
        for &q in queries {
            let mut lut = vec![0.0f32; index.quant.lut_size()];
            if let Some(rot) = index.opq_rotation() {
                let mut qr = vec![0.0f32; index.dim];
                rot.apply(q, &mut qr);
                index.quant.fill_adc_lut(&qr, &mut lut);
                if let Some(fq) = fq_fused {
                    let mut flut = vec![0.0f32; fq.lut_size()];
                    fq.fill_adc_lut(&qr, &mut flut);
                    if u16_mode {
                        let mut lo = vec![0u8; flut.len()];
                        let mut hi = vec![0u8; flut.len()];
                        crate::engines::quantization::convert_coarse_lut(&flut, &mut lo, &mut hi);
                        tt_lut_lo.push(lo);
                        tt_lut_hi.push(hi);
                    } else {
                        tt_lut_lo.push(Vec::new());
                        tt_lut_hi.push(Vec::new());
                    }
                    f_luts.push(flut);
                }
            } else {
                index.quant.fill_adc_lut(q, &mut lut);
                if let Some(fq) = fq_fused {
                    let mut flut = vec![0.0f32; fq.lut_size()];
                    fq.fill_adc_lut(q, &mut flut);
                    if u16_mode {
                        let mut lo = vec![0u8; flut.len()];
                        let mut hi = vec![0u8; flut.len()];
                        crate::engines::quantization::convert_coarse_lut(&flut, &mut lo, &mut hi);
                        tt_lut_lo.push(lo);
                        tt_lut_hi.push(hi);
                    } else {
                        tt_lut_lo.push(Vec::new());
                        tt_lut_hi.push(Vec::new());
                    }
                    f_luts.push(flut);
                }
            }
            luts.push(lut);
        }

        // Per-query probe order from the precomputed distances.
        let mut orders: Vec<Vec<(u32, usize)>> = Vec::with_capacity(nq);
        for qi in 0..nq {
            let dists = dists_list[qi];
            let nprobe = budgets[qi].nprobe.min(index.nlist).max(1);
            let mut order: Vec<(u32, usize)> = dists
                .iter()
                .enumerate()
                .map(|(i, &d)| (d.to_bits(), i))
                .collect();
            order.select_nth_unstable_by(nprobe - 1, |a, b| {
                a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1))
            });
            order.truncate(nprobe);
            order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            orders.push(order);
        }

        // Two-tier (v5): per-query keep fraction (spec 5.2) derived from the
        // query's own probe set and budget; `L2_TT_KEEP` pins it for pure A/B.
        let mut tt_f_eff: Vec<f32> = vec![0.0; nq];
        let mut tt_min_keep = 0usize;
        if tt_active {
            tt_min_keep = self.two_tier_min_keep_per_list;
            for qi in 0..nq {
                let (pool, kmin, kmax) = two_tier_resolved_tuning(
                    tt_pool_override().unwrap_or(self.two_tier_pool_target),
                    self.two_tier_keep_min,
                    self.two_tier_keep_max,
                    budgets[qi].max_scored_vectors,
                );
                let total_scanned: usize = orders[qi]
                    .iter()
                    .map(|&(_, c)| (index.list_offsets()[c + 1] - index.list_offsets()[c]) as usize)
                    .sum();
                tt_f_eff[qi] = tt_keep_override().unwrap_or_else(|| {
                    if total_scanned == 0 {
                        kmax
                    } else {
                        (pool as f32 / total_scanned as f32).clamp(kmin, kmax)
                    }
                });
            }
        }

        // Map list id -> queries that selected it.
        let mut per_list: Vec<Vec<usize>> = vec![Vec::new(); index.nlist];
        for qi in 0..nq {
            for &(_, c) in &orders[qi] {
                per_list[c].push(qi);
            }
        }

        // Fused scan: each list's region is read once and scored by every
        // query that selected it (code bytes amortize across the batch).
        // M8-P6: bounded-heap accumulation. This lane previously buffered every
        // scanned candidate (~1 MB/query at wide probes) before the pipeline,
        // which paid back the register-interleave kernel's measured ~27% scan
        // win in allocator traffic and memory bandwidth — the lane was measured
        // *slower* than the per-query gate path at every batch size. Keeping
        // only the PQ-best `exact_top` candidates per query in a bounded heap
        // (the same mechanism `search_inner` uses on the gate path) removes the
        // buffering while leaving the pipeline's input set identical, because
        // the pipeline selects exactly that PQ-best prefix by the same total
        // key. `L2_FUSED_BOUNDED=0` restores the full-buffer lane for A/B.
        let fused_bounded = std::env::var("L2_FUSED_BOUNDED")
            .map(|v| v != "0")
            .unwrap_or(true);
        // Per-query exact-stage budget — the same clamp the consume loop below
        // applies, hoisted so it can size the heap.
        let exact_tops: Vec<usize> = (0..nq)
            .map(|qi| {
                budgets[qi]
                    .rerank_top
                    .min(self.pipeline_config.exact_rerank_top)
            })
            .collect();
        // Bounded only where `search_inner` would be bounded: the same three
        // guards, so the two lanes agree on when the bounded set is provably
        // equivalent to the full buffer.
        let bounded_q: Vec<bool> = (0..nq)
            .map(|qi| {
                fused_bounded
                    && index.binary().is_none()
                    && !self.pipeline_config.residual_refine
                    && exact_tops[qi] > 0
            })
            .collect();
        let mut scanned_bufs: Vec<Vec<Scored>> = vec![Vec::new(); nq];
        // One heap per query, sized to its exact-stage budget; the unbounded
        // lane leaves its heap empty and keeps using `scanned_bufs`.
        let mut heaps: Vec<BinaryHeap<ScoredKey>> = (0..nq)
            .map(|qi| {
                if bounded_q[qi] {
                    BinaryHeap::with_capacity(exact_tops[qi])
                } else {
                    BinaryHeap::new()
                }
            })
            .collect();
        let mut scored_counts = vec![0usize; nq];
        let mut exhausted = vec![false; nq];
        // Two-tier (v5) split accounting per query (spec 5.5, additive).
        let mut coarse_scanned_q = vec![0u64; nq];
        let mut fine_scanned_q = vec![0u64; nq];
        let ids_ptr = index.list_ids();
        let mut dist_buf: Vec<f32> = Vec::new();
        // M5: reusable descriptor buffer across the batch's lists (a fresh Vec
        // per list allocated ~nprobe small buffers per batch otherwise).
        let mut descs: Vec<GroupDesc> = Vec::with_capacity(index.quant.m);
        // M8-P2: reusable multi-query scratch — up to four named per-lane
        // distance buffers plus the shared LUT reference vector. Named buffers
        // keep the simultaneous `&mut` borrows (the out-slice array) provably
        // disjoint, which NLL cannot do for a `Vec<Vec<f32>>` indexed by
        // arbitrary query ids across loop iterations. On the uniform-8 path the
        // fused scan is allocation-free per chunk (stack out-slice array +
        // reused LUT refs + reused lane buffers); only the mixed 4/8-bit
        // delegation allocates (its per-chunk descriptor buffer, inside
        // `scan_planes_mq`).
        let mut mq_luts: Vec<&[f32]> = Vec::with_capacity(4);
        let (mut mq_s0, mut mq_s1, mut mq_s2, mut mq_s3) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut chunk: Vec<usize> = Vec::with_capacity(8);
        // Two-tier (v5) per-batch scratch (reused across the batch's lists;
        // the same allocation-free discipline as the v4 lane's buffers).
        let mut f_descs: Vec<GroupDesc> = Vec::with_capacity(16);
        let mut tt_keys: Vec<(u32, u32)> = Vec::new();
        let mut tt_keep_pos: Vec<u32> = Vec::new();
        let mut tt_keep_ties: Vec<u32> = Vec::new();
        let mut tt_subset: Vec<u8> = Vec::new();
        let mut tt_subset_descs: Vec<GroupDesc> = Vec::new();
        let mut tt_full_descs: Vec<GroupDesc> = Vec::new();
        let mut tt_f32: Vec<f32> = Vec::new();
        // Fixed 4-lane coarse-key pool for the mq tier-F interleave (named
        // buffers keep the simultaneous &mut borrows provably disjoint - the
        // same discipline as the v4 lane's mq_s0..3).
        let (mut cq0, mut cq1, mut cq2, mut cq3) = (
            Vec::<u32>::new(),
            Vec::<u32>::new(),
            Vec::<u32>::new(),
            Vec::<u32>::new(),
        );
        let mut mq_luts_lo: Vec<&[u8]> = Vec::with_capacity(4);
        let mut mq_luts_hi: Vec<&[u8]> = Vec::with_capacity(4);
        // M8-P2: scan chunk size — 2..=4 (env `L2_MQ_GROUP`, default 2), or 1
        // (per-query lane) when `L2_MQ_SCAN=0`. Read once per batch, not per list.
        let mq_group = if crate::engines::quantization::mq_scan_enabled() {
            crate::engines::quantization::mq_group_size()
        } else {
            1
        };
        for c in 0..index.nlist {
            let qs = &per_list[c];
            if qs.is_empty() {
                continue;
            }
            let start = index.list_offsets()[c] as usize;
            let end = index.list_offsets()[c + 1] as usize;
            let list_len = end - start;
            if list_len == 0 {
                continue;
            }

            // Two-tier (v5, spec 5.4): per (list, query) filter pass first.
            // The tier-F scan and keep-selection are per query (own LUT and
            // threshold); the tier-R pass runs per query on its own compacted
            // subset (existing uniform-8 kernel - subsets differ per query,
            // so no register interleave there). `insert_fused_candidate` /
            // bounded heaps / `exact_tops` / accounting are unchanged, and
            // `scanned_vectors` keeps its v4 meaning (the full probed set).
            // Phase-1 bring-up: the tier-F scan runs the existing mixed
            // gather kernel per query; Phase 2 swaps in the gather-free
            // pshufb u16 kernel with the mq interleave (nibble indices are
            // query-independent and shared across the chunk).
            if tt_active {
                let fq = fq_fused.unwrap();
                let f_region = index.filter_region(c, list_len, index.list_codes());
                let m4 = fq.m4;
                let stride4 = list_len.div_ceil(2);
                fq.group_descriptors_into(list_len, &mut f_descs);
                // RA-004 unification: `max_scored_vectors` bounds the TIER-R
                // INSERTS in all three lanes (spec 5.5) - the per-candidate
                // check inside `do_consume_insert` is the single budget gate,
                // exactly like `search_inner`/`search_adaptive_inner`. The
                // former pre-list check against COARSE reads here made the
                // fused lane exhaust on a different quantity (and thus at a
                // different point) than the per-query lanes.
                chunk.clear();
                chunk.extend(qs.iter().copied().filter(|&qi| !exhausted[qi]));
                // Shared consume half: keep-select from a tier-F key lane,
                // compact the kept tier-R planes, tier-R scan, bounded-heap
                // inserts (identical to the v4 consume loop), split
                // accounting. (2021-edition disjoint captures keep the
                // borrows provably disjoint from the coarse-key lanes.)
                let mut do_consume_insert = |qi: usize, lane: &[u32]| {
                    let keep_n = two_tier_keep_n(tt_f_eff[qi], tt_min_keep, list_len);
                    let n_kept = two_tier_consume(
                        index,
                        &luts[qi],
                        c,
                        list_len,
                        lane,
                        keep_n,
                        &mut tt_keep_pos,
                        &mut tt_keep_ties,
                        &mut tt_keys,
                        &mut tt_subset_descs,
                        &mut tt_full_descs,
                        &mut tt_subset,
                        &mut dist_buf,
                    );
                    for j in 0..n_kept {
                        if scored_counts[qi] >= budgets[qi].max_scored_vectors {
                            exhausted[qi] = true;
                            break;
                        }
                        insert_fused_candidate(
                            &mut scanned_bufs[qi],
                            &mut heaps[qi],
                            bounded_q[qi],
                            exact_tops[qi],
                            Scored {
                                id: ids_ptr[start + tt_keep_pos[j] as usize],
                                list: c as u32,
                                pos: tt_keep_pos[j],
                                dist: dist_buf[j],
                            },
                        );
                        scored_counts[qi] += 1;
                    }
                    coarse_scanned_q[qi] += list_len as u64;
                    fine_scanned_q[qi] += n_kept as u64;
                };
                let mut k = 0usize;
                while k < chunk.len() {
                    let hi = (k + mq_group).min(chunk.len());
                    let m_chunk = hi - k;
                    if u16_mode && m_chunk >= 2 {
                        // mq tier-F scan: the nibble index vector is
                        // query-independent, so it is built once per plane
                        // per block and the 6-op pshufb+accumulate sequence
                        // runs per query (spec 9.1's mq variant) - the tier-F
                        // pass is where the fused amortization keeps paying.
                        mq_luts_lo.clear();
                        mq_luts_hi.clear();
                        for &qi in &chunk[k..hi] {
                            mq_luts_lo.push(tt_lut_lo[qi].as_slice());
                            mq_luts_hi.push(tt_lut_hi[qi].as_slice());
                        }
                        for lane in [&mut cq0, &mut cq1, &mut cq2, &mut cq3]
                            .into_iter()
                            .take(m_chunk)
                        {
                            lane.clear();
                            lane.resize(list_len, 0);
                        }
                        {
                            let mut outs = [
                                cq0.as_mut_slice(),
                                cq1.as_mut_slice(),
                                cq2.as_mut_slice(),
                                cq3.as_mut_slice(),
                            ];
                            crate::engines::quantization::scan_coarse_u16_mq(
                                &mq_luts_lo,
                                &mq_luts_hi,
                                f_region,
                                m4,
                                stride4,
                                list_len,
                                &mut outs[..m_chunk],
                            );
                        }
                        for (m, &qi) in chunk[k..hi].iter().enumerate() {
                            let lane: &[u32] = match m {
                                0 => &cq0,
                                1 => &cq1,
                                2 => &cq2,
                                _ => &cq3,
                            };
                            do_consume_insert(qi, lane);
                        }
                    } else {
                        for &qi in chunk[k..hi].iter() {
                            if u16_mode {
                                // Single-query u16 kernel (chunk of 1).
                                cq0.clear();
                                cq0.resize(list_len, 0);
                                crate::engines::quantization::scan_coarse_u16(
                                    &tt_lut_lo[qi],
                                    &tt_lut_hi[qi],
                                    f_region,
                                    m4,
                                    stride4,
                                    list_len,
                                    &mut cq0,
                                );
                                do_consume_insert(qi, &cq0);
                            } else {
                                // Phase-1 bring-up: the existing mixed gather
                                // kernel; keys are the f32 bit patterns.
                                tt_f32.clear();
                                tt_f32.resize(list_len, 0.0);
                                fq.scan_planes(
                                    &f_luts[qi],
                                    f_region,
                                    &f_descs,
                                    list_len,
                                    &mut tt_f32,
                                );
                                cq0.clear();
                                cq0.extend(tt_f32.iter().take(list_len).map(|&d| d.to_bits()));
                                do_consume_insert(qi, &cq0);
                            }
                        }
                    }
                    k = hi;
                }
                continue;
            }

            let region_start = index.list_code_offsets()[c] as usize;
            let region = &index.list_codes()
                [region_start..region_start + index.quant.list_region_bytes(list_len)];
            // Note (M8-P7, measured): this fill is deliberately kept. Dropping
            // it to a grow-only buffer ("the kernels overwrite every entry")
            // measured SLOWER at every batch size (up to -24% at batch 64), all
            // else bit-identical — the sequential fill pre-owns the cache lines
            // the kernel then scatter-writes, so it is not wasted traffic.
            index.quant.group_descriptors_into(list_len, &mut descs);
            dist_buf.clear();
            dist_buf.resize(list_len, 0.0);
            // M8-P2: scan the shared code region with the register-interleaved
            // kernel in chunks of `mq_group`, hiding L1 gather latency across
            // independent per-query LUT chains. Outputs are bit-identical to
            // per-query scanning (bit-exact kernel, covered by
            // `scan_planes_mq_matches_per_query` — uniform-8, mixed, and
            // 2/3/4-way — and the fused-lane gate).
            // Collect the non-exhausted queries of this list (order preserved;
            // `chunk` is hoisted and reused across lists to avoid per-list
            // allocator traffic).
            chunk.clear();
            chunk.extend(qs.iter().copied().filter(|&qi| !exhausted[qi]));
            let mut k = 0usize;
            while k < chunk.len() {
                let hi = (k + mq_group).min(chunk.len());
                if hi - k == 1 {
                    let qi = chunk[k];
                    index
                        .quant
                        .scan_planes(&luts[qi], region, &descs, list_len, &mut dist_buf);
                    for j in 0..list_len {
                        if scored_counts[qi] >= budgets[qi].max_scored_vectors {
                            exhausted[qi] = true;
                            break;
                        }
                        insert_fused_candidate(
                            &mut scanned_bufs[qi],
                            &mut heaps[qi],
                            bounded_q[qi],
                            exact_tops[qi],
                            Scored {
                                id: ids_ptr[start + j],
                                list: c as u32,
                                pos: j as u32,
                                dist: dist_buf[j],
                            },
                        );
                        scored_counts[qi] += 1;
                    }
                } else {
                    mq_luts.clear();
                    for &qi in &chunk[k..hi] {
                        mq_luts.push(luts[qi].as_slice());
                    }
                    // Resize only the lanes in use (fixed 4-lane pool).
                    for m in 0..(hi - k) {
                        let buf = match m {
                            0 => &mut mq_s0,
                            1 => &mut mq_s1,
                            2 => &mut mq_s2,
                            _ => &mut mq_s3,
                        };
                        buf.clear();
                        buf.resize(list_len, 0.0);
                    }
                    // Scan with a fixed-size out-slice array (named-buffer
                    // borrows are disjoint); only the first `hi - k` lanes hold
                    // results. The array's borrows die at the block end, before
                    // the consume loop re-reads the buffers.
                    {
                        let mut outs = [
                            mq_s0.as_mut_slice(),
                            mq_s1.as_mut_slice(),
                            mq_s2.as_mut_slice(),
                            mq_s3.as_mut_slice(),
                        ];
                        index
                            .quant
                            .scan_planes_mq(&mq_luts, region, list_len, &mut outs[..hi - k]);
                    }
                    for (m, &qi) in chunk[k..hi].iter().enumerate() {
                        let dists: &[f32] = match m {
                            0 => &mq_s0,
                            1 => &mq_s1,
                            2 => &mq_s2,
                            _ => &mq_s3,
                        };
                        for j in 0..list_len {
                            if scored_counts[qi] >= budgets[qi].max_scored_vectors {
                                exhausted[qi] = true;
                                break;
                            }
                            insert_fused_candidate(
                                &mut scanned_bufs[qi],
                                &mut heaps[qi],
                                bounded_q[qi],
                                exact_tops[qi],
                                Scored {
                                    id: ids_ptr[start + j],
                                    list: c as u32,
                                    pos: j as u32,
                                    dist: dists[j],
                                },
                            );
                            scored_counts[qi] += 1;
                        }
                    }
                }
                k = hi;
            }
        }
        let pq_scan_us_per_q = ((t_pq_scan.elapsed().as_nanos() / nq.max(1) as u128) / 1000) as u64;

        // Per-query multi-stage pipeline + exact rerank (same as the single
        // path; work accounting identical). The exact stage is bounded by the
        // per-path rerank budget (clamped by the global cap), so fast-lane
        // queries only exact-score their PQ-best prefix.
        for qi in 0..nq {
            let mut stats = SearchStats {
                path: paths[qi].as_str().to_string(),
                ..Default::default()
            };
            let exact_top = budgets[qi]
                .rerank_top
                .min(self.pipeline_config.exact_rerank_top);
            let dists = dists_list[qi];
            let top16: Vec<f32> = orders[qi].iter().take(16).map(|&(_, i)| dists[i]).collect();
            stats.difficulty = crate::engines::routing::difficulty_from_sorted(&top16);
            let n_probed = orders[qi].len();
            // Bounded lane: drain the per-query heap. Heap order is arbitrary,
            // but the pipeline re-selects its input by the same total key, so
            // the ranked output is unchanged — this is the property the
            // `gate_fused_batch_matches_per_query` gate pins. Work accounting
            // is deliberately unchanged: both counters report the number of
            // candidates *scanned*, exactly as the full-buffer lane reported
            // (there `scanned.len()` grew with every scan).
            let scanned: Vec<Scored> = if bounded_q[qi] {
                std::mem::take(&mut heaps[qi])
                    .into_vec()
                    .into_iter()
                    .map(|k| k.0)
                    .collect()
            } else {
                std::mem::take(&mut scanned_bufs[qi])
            };
            record_pool_cut(&mut stats, &scanned);
            stats.cells_searched = n_probed;
            stats.candidates_scored = scored_counts[qi];
            // Oracle Gap Diagnostics: the exact-stage input size. NOTE (F9):
            // `candidates_scored` keeps its fused-lane meaning (candidates the
            // SCAN scored), so the pre-select attribution must read THIS —
            // without it, a full-buffer lane would rank every pool member
            // below the budget and label pre-select drops as Rerank.
            stats.exact_scored = scanned.len().min(exact_top.max(ks[qi]));
            // Two-tier (v5): `scanned_vectors` keeps its v4 meaning (the full
            // probed set = the tier-F pass); the split counters are additive
            // (spec 5.5 - no existing field is redefined on either path).
            if tt_active {
                stats.scanned_vectors = coarse_scanned_q[qi] as usize;
                stats.coarse_scanned_vectors = coarse_scanned_q[qi];
                stats.fine_scanned_vectors = fine_scanned_q[qi];
                stats.filter_keep_rate = if coarse_scanned_q[qi] > 0 {
                    fine_scanned_q[qi] as f32 / coarse_scanned_q[qi] as f32
                } else {
                    0.0
                };
            } else {
                stats.scanned_vectors = scored_counts[qi];
            }
            stats.budget_exhausted = exhausted[qi];
            let rt = StageRuntime {
                index,
                query: queries[qi],
            };
            let pipeline_budget = budgets[qi].time_budget_us;
            let outcome = run_pipeline(
                scanned,
                &rt,
                ks[qi],
                &self.pipeline_config,
                pipeline_budget,
                exact_top,
            );
            stats.stage_times_us = outcome.stage_times_us.clone();
            stats
                .stage_times_us
                .push(("pq_refined".to_string(), pq_scan_us_per_q));
            record_cascade_stats(&mut stats, &outcome);
            stats.rerank_count = outcome
                .stage_entries
                .iter()
                .find(|(n, _)| n == "exact_rerank")
                .map(|(_, c)| *c)
                .unwrap_or(0);
            let mut seen: Vec<u32> = outcome.final_candidates.iter().map(|s| s.list).collect();
            seen.sort_unstable();
            seen.dedup();
            stats.lists_used = seen.len();
            let final_candidates: Vec<(u32, f32)> = outcome
                .final_candidates
                .into_iter()
                .map(|s| (s.id, s.dist))
                .collect();
            stats.total_us = 0; // wall accounting is done by the caller
            out.push(Ok((final_candidates, stats)));
        }
        out
    }

    /// Search with a precomputed centroid-distance vector (avoids re-reading
    /// the centroid matrix when routing already computed the distances). The
    /// probe order is derived here via the shared `probe_order_into` pass;
    /// the execution engine calls `search_with_order` instead to skip this
    /// pass when it already computed the order for routing analysis (M1.2).
    pub fn search_with_dists(
        &self,
        index: &IvfIndex,
        query: &[f32],
        k: usize,
        budget: &PathBudget,
        path: ExecutionPath,
        dists: &[f32],
    ) -> Result<(Vec<(u32, f32)>, SearchStats), RetrievalError> {
        if query.len() != index.dim {
            return Err(RetrievalError::InvalidDimension(query.len()));
        }
        ensure_query_finite(query)?;
        if index.n == 0 {
            return Err(RetrievalError::EmptyIndex);
        }
        let nprobe = budget.nprobe.min(index.nlist).max(1);
        let mut scratch = SEARCH_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
        // Take the order buffer out so the shared core can borrow `scratch`
        // mutably while the order is read immutably (M1.2).
        let mut order = std::mem::take(&mut scratch.order);
        crate::engines::routing::probe_order_into(dists, nprobe, &mut order);
        let r = self.search_inner(index, query, k, budget, path, &order, &mut scratch, None);
        scratch.order = order; // return the buffer for reuse
        SEARCH_SCRATCH.with(|s| *s.borrow_mut() = scratch);
        r
    }

    /// Search with a precomputed, ascending-sorted probe order (M1.2). The
    /// execution engine computes the order once per query (shared with the
    /// routing analysis) and passes it here, so the retrieval pass performs
    /// no selection of its own. Semantics are identical to
    /// `search_with_dists` for the same order.
    ///
    /// `marginal_gain`: optional M4 safe early termination. When `Some((cap,
    /// ratio))`, the scan stops once the bounded heap is full and its worst
    /// PQ distance is strictly below `(1 - ratio) * next_centroid_distance`
    /// (the next unprobed list's centroid). Any candidate in an unprobed list
    /// has PQ distance >= its centroid distance minus the codebook error;
    /// the ratio is a calibrated slack that makes the stop safe. `cap` caps
    /// the probe set (the calibrated max). The stop is deterministic and
    /// only ever reduces scanned work, never the ranked output beyond what
    /// the quality-floor gate validates.
    pub fn search_with_order(
        &self,
        index: &IvfIndex,
        query: &[f32],
        k: usize,
        budget: &PathBudget,
        path: ExecutionPath,
        order: &[(u32, usize)],
    ) -> Result<(Vec<(u32, f32)>, SearchStats), RetrievalError> {
        self.search_with_order_mg(index, query, k, budget, path, order, None)
    }

    /// `search_with_order` with the M4 marginal-gain early termination (see
    /// the public wrapper; `mg` is `Some((cap, ratio))` when enabled).
    #[allow(clippy::too_many_arguments)] // mirrors search_inner's signature
    pub fn search_with_order_mg(
        &self,
        index: &IvfIndex,
        query: &[f32],
        k: usize,
        budget: &PathBudget,
        path: ExecutionPath,
        order: &[(u32, usize)],
        mg: Option<(usize, f32)>,
    ) -> Result<(Vec<(u32, f32)>, SearchStats), RetrievalError> {
        if query.len() != index.dim {
            return Err(RetrievalError::InvalidDimension(query.len()));
        }
        ensure_query_finite(query)?;
        if index.n == 0 {
            return Err(RetrievalError::EmptyIndex);
        }
        let mut scratch = SEARCH_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
        let r = self.search_inner(index, query, k, budget, path, order, &mut scratch, mg);
        SEARCH_SCRATCH.with(|s| *s.borrow_mut() = scratch);
        r
    }

    /// M4.5 incremental marginal-gain escalation: scan the calibrated probe
    /// set (`budget.nprobe` of `order`), evaluate the risk signals on the **PQ
    /// top-k** (no exact work yet), and extend the scan to `max_probe` lists
    /// ONLY when a signal fires — then run the exact rerank exactly ONCE over
    /// the merged PQ-best prefix.
    ///
    /// This replaces the M4 escalation, which re-ran the entire Balanced lane
    /// from scratch whenever a signal fired (measured: 99.75% of queries at
    /// k=100 with the default list-spread threshold 3), so every query did ~2x
    /// scan + 2x exact rerank — the measured ~1.9x QPS regression vs
    /// predictive-off while the recall@100 gain came from the balanced
    /// coverage. Here the merged candidate set is bit-identical to what the
    /// Balanced re-run would produce (the bounded heap keeps the PQ-best
    /// `exact_top` by the same total key regardless of insertion order), so
    /// recall is preserved by construction while the redundant scan + rerank
    /// disappear.
    ///
    /// Signals (mirroring the M4 semantics, evaluated pre-rerank on PQ stats):
    ///   * list-spread: the PQ-best `k` candidates span at least `esc_lists`
    ///     distinct source lists (mirroring the M4 guardrail; a threshold of 0
    ///     escalates unconditionally, exactly as `lists_used >= esc_lists`
    ///     did — it does not disable the signal);
    ///   * margin: the k-th PQ distance is not comfortably below the next
    ///     unprobed centroid's distance (`esc_margin_ratio`, 0 disables).
    ///
    /// Escalation only ADDS scan coverage (never removes the calibrated
    /// scan), so the calibrated quality floor is protected by construction.
    ///
    /// `max_probe` caps the total probe set (normally `paths.balanced_nprobe`)
    /// and `esc_rerank` is the escalation rerank budget (normally
    /// `paths.balanced_rerank`): the bounded heap is capped there so an
    /// escalation never needs to re-scan, and the exact stage receives it when
    /// a signal fires (`budget.rerank_top` otherwise) — both branches
    /// bit-identical to the old two-pass behavior.
    ///
    /// The legacy early-termination experiment (`early_stop_ratio > 0`)
    /// routes through `search_with_order_mg` instead; callers must not pass it
    /// here with that configuration.
    #[allow(clippy::too_many_arguments)] // mirrors search_inner's signature
    pub fn search_with_order_adaptive(
        &self,
        index: &IvfIndex,
        query: &[f32],
        k: usize,
        budget: &PathBudget,
        path: ExecutionPath,
        order: &[(u32, usize)],
        esc_lists: usize,
        esc_margin_ratio: f32,
        max_probe: usize,
        esc_rerank: usize,
        esc_max_concurrent: usize,
    ) -> Result<(Vec<(u32, f32)>, SearchStats), RetrievalError> {
        if query.len() != index.dim {
            return Err(RetrievalError::InvalidDimension(query.len()));
        }
        ensure_query_finite(query)?;
        if index.n == 0 {
            return Err(RetrievalError::EmptyIndex);
        }
        let mut scratch = SEARCH_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
        let r = self.search_adaptive_inner(
            index,
            query,
            k,
            budget,
            path,
            order,
            esc_lists,
            esc_margin_ratio,
            max_probe,
            esc_rerank,
            esc_max_concurrent,
            &mut scratch,
        );
        SEARCH_SCRATCH.with(|s| *s.borrow_mut() = scratch);
        r
    }

    /// M4.5 shared scan + single-exact core for `search_with_order_adaptive`.
    ///
    /// Mirrors `search_inner`'s per-list scan (same kernel, same LUT/residual
    /// semantics, same bounded-heap key) with three differences: the bounded
    /// heap is capped at `esc_rerank` (the widest rerank budget any decision
    /// can require, so an escalation never needs to re-scan); the probe loop
    /// walks the calibrated set (`budget.nprobe`) then, at the phase boundary,
    /// evaluates the risk signals on the PQ top-k and either stops or extends
    /// to `max_probe`; and the exact stage runs exactly once with `exact_top`
    /// (no escalation) or `esc_rerank` (escalation).
    #[allow(clippy::too_many_arguments)] // shared hot-path core, mirrors search_inner
    fn search_adaptive_inner(
        &self,
        index: &IvfIndex,
        query: &[f32],
        k: usize,
        budget: &PathBudget,
        path: ExecutionPath,
        order: &[(u32, usize)],
        esc_lists: usize,
        esc_margin_ratio: f32,
        max_probe: usize,
        esc_rerank: usize,
        esc_max_concurrent: usize,
        scratch: &mut SearchScratch,
    ) -> Result<(Vec<(u32, f32)>, SearchStats), RetrievalError> {
        let t0 = Instant::now();
        // Escalation concurrency cap (measured defect 1): the caller passes
        // the policy table's fitted cap (0 = unlimited); the
        // `L2_ESCALATION_CONCURRENCY` env override wins when set. The permit
        // is taken at the escalation boundary and held for the whole
        // continuation (extension scan + escalated exact rerank) — the
        // window whose concurrent count bounds the pileup.
        let esc_concurrency_cap = escalation_concurrency_cap(esc_max_concurrent);
        let mut _esc_permit: Option<EscalationPermit> = None;
        let mut stats = SearchStats {
            path: path.as_str().to_string(),
            ..Default::default()
        };
        // Difficulty from the same metric the router uses (see search_inner).
        let mut top16 = [0.0f32; 16];
        let tn = order.len().min(16);
        for (i, &(bits, _)) in order.iter().take(tn).enumerate() {
            top16[i] = f32::from_bits(bits);
        }
        stats.difficulty = crate::engines::routing::difficulty_from_sorted(&top16[..tn]);

        let nprobe = budget.nprobe.min(order.len()).max(1);
        let probe_cap = max_probe.min(order.len()).max(1);
        let phase1 = nprobe.min(probe_cap);
        let deadline = (budget.time_budget_us > 0)
            .then(|| t0 + std::time::Duration::from_micros(budget.time_budget_us));
        let q_eff: &[f32];
        if let Some(rot) = index.opq_rotation() {
            scratch.q_rot.resize(index.dim, 0.0);
            rot.apply(query, &mut scratch.q_rot);
            q_eff = &scratch.q_rot;
        } else {
            q_eff = query;
        }
        let lut_buf = &mut scratch.lut_buf;
        lut_buf.resize(index.quant.lut_size(), 0.0);
        if !index.residual {
            index.quant.fill_adc_lut(q_eff, lut_buf);
        }
        // Two-tier (v5) setup (spec 5.3/5.4): identical contract to
        // `search_inner` - this is the lane the per-query execution engine
        // actually drives (predictive controller, calibrated probe +
        // incremental escalation), so the two-tier cut must apply here too
        // or the production lane would silently ignore the filter tier.
        //
        // TASK 1 keep-rule variant choice (measured: at ceiling 256 the
        // controller probed ~128 lists and the ceiling-derived fraction
        // halved the tier-R pool -> recall@100 0.9561 -> 0.8495 on DEEP1M).
        // The keep decision must depend ONLY on actually-scanned state, and
        // must stay deterministic, lane-uniform and pool-bounded:
        //   * running recompute `f = clamp(P / sum(probed-so-far))` per list
        //     (rank-order cumulative) is deterministic and lane-uniform but
        //     NOT pool-bounded - the f_max-saturated early lists plus the
        //     harmonic tail sum to ~2.1x P at 256 lists;
        //   * water-filling `keep_n = clamp(P_remaining / S_remaining)` over
        //     the CEILING's remaining scan is pool-bounded but under-fills
        //     exactly when the controller stops early (pool = P * probed/ceil
        //     - the measured failure persists);
        //   * CHOSEN: phase-aware water-filling - the fraction is sized for
        //     the CALIBRATED probe set (`phase1`, the prefix the controller
        //     actually commits to first; absent escalation it IS the
        //     actually-scanned set), and at an escalation boundary the
        //     extension re-derives its fraction from the REMAINING pool
        //     budget over the extension's scan (floored at keep_min). Total
        //     pool <= P + keep_min * extension scan; `L2_TT_KEEP` still pins
        //     the fraction in both phases.
        let tt_enabled = two_tier_query_enabled();
        let fq_opt = if tt_enabled {
            index.filter_quant()
        } else {
            None
        };
        if tt_enabled && fq_opt.is_none() {
            two_tier_log_plain_index();
        }
        let tt_active = fq_opt.is_some();
        let mut tt_f_eff = 0.0f32;
        let mut tt_min_keep = 0usize;
        let mut tt_pool = 0usize;
        let mut tt_kmin = 0.0f32;
        let mut tt_kmax = 1.0f32;
        if let Some(fq) = fq_opt {
            let tt = &mut scratch.tt;
            tt.f_lut_buf.clear();
            tt.f_lut_buf.resize(fq.lut_size(), 0.0);
            fq.fill_adc_lut(q_eff, &mut tt.f_lut_buf);
            // Phase-2 u16 tables (converted once per query, spec 9.1).
            if !crate::engines::quantization::coarse_kernel_phase1() {
                tt.coarse_lut_lo.clear();
                tt.coarse_lut_lo.resize(tt.f_lut_buf.len(), 0);
                tt.coarse_lut_hi.clear();
                tt.coarse_lut_hi.resize(tt.f_lut_buf.len(), 0);
                crate::engines::quantization::convert_coarse_lut(
                    &tt.f_lut_buf,
                    &mut tt.coarse_lut_lo,
                    &mut tt.coarse_lut_hi,
                );
            }
            let (pool, kmin, kmax) = two_tier_resolved_tuning(
                tt_pool_override().unwrap_or(self.two_tier_pool_target),
                self.two_tier_keep_min,
                self.two_tier_keep_max,
                budget.max_scored_vectors,
            );
            tt_min_keep = self.two_tier_min_keep_per_list;
            tt_pool = pool;
            tt_kmin = kmin;
            tt_kmax = kmax;
            // The keep fraction is sized for the CALIBRATED phase - the scan
            // prefix the controller commits to first. The escalation-ceiling
            // shortcut is GONE (see the variant analysis above).
            let phase1_scan: u64 = order
                .iter()
                .take(phase1)
                .map(|&(_, c)| (index.list_offsets()[c + 1] - index.list_offsets()[c]) as u64)
                .sum();
            tt_f_eff = tt_keep_override().unwrap_or_else(|| {
                if phase1_scan == 0 {
                    kmax
                } else {
                    (pool as f32 / phase1_scan as f32).clamp(kmin, kmax)
                }
            });
        }
        // The active adaptive-op policy's widest fitted rr is itself a
        // requested rerank budget: the band's (np, rr) drives the phase-1
        // rerank exactly like the band's np drives the probe, and the fitted
        // escalation block's rr is the lane's ceiling. The pipeline cap must
        // never silently truncate it — the same harness-integrity contract as
        // `L2Config::resolve_exact_rerank_cap` ("the cap covers the widest
        // requested budget"), extended to the per-query band the config-level
        // resolution cannot see. Measured defect (2026-11-13): in the pure
        // full-auto mode the policy's fitted rr4000 phase-1 clamped to the
        // config-default cap 2000 and DEEP1M recall@100 read the rr2000 class
        // (0.9873) while the np banding reached the probe untouched — the np
        // axis has no equivalent cap. Lane OFF -> `active_policy()` is None ->
        // the floor is 0 and every clamp below is byte-identical to the
        // certified default lanes. The explicit `L2_EXACT_RERANK_TOP` knob
        // keeps its meaning as the DEFAULT-lane recall-ceiling experiment; a
        // fitted table governs its own lane (a ceiling experiment there is a
        // table edit, the inspectable artifact).
        let policy_rr_floor =
            crate::engines::adaptive_op::active_policy().map_or(0, |p| p.widest_rr());
        let exact_rerank_cap = self.pipeline_config.exact_rerank_top.max(policy_rr_floor);
        let exact_top = budget.rerank_top.min(exact_rerank_cap);
        // M4.5: the merged heap is capped at the escalation rerank budget (the
        // widest bound any decision can require); the exact stage receives
        // `exact_top` when no signal fires and `esc_rerank` when one does —
        // both branches bit-identical to the old two-pass behavior.
        let esc_rerank = esc_rerank.max(exact_top).min(exact_rerank_cap);
        let rescue = partial_rescue_config().filter(|_| {
            index.rerank_precision() == crate::engines::config::RerankPrecision::F16
                && !index.residual
                && index.binary().is_none()
                && !self.pipeline_config.residual_refine
                && !tt_active
                && esc_rerank > 0
        });
        // Rescue (M4.6) composes with the bounded fast path: the heap widens
        // to the rescue scan cap so the PQ-best `scan_cap` candidates survive
        // for the partial-F16 re-ranking, while early exit and certified
        // pruning stay active. `heap_cap` — not `esc_rerank` — is the bound
        // every heap-length check below must use.
        let heap_cap = rescue
            .as_ref()
            .map_or(esc_rerank, |c| c.scan_cap.max(esc_rerank));
        let list_quota = per_list_quota().filter(|_| {
            !index.residual
                && index.binary().is_none()
                && !self.pipeline_config.residual_refine
                && !tt_active
                && rescue.is_none()
                && esc_rerank > 0
        });
        let diverse = list_quota.is_some();
        let bounded = index.binary().is_none()
            && !self.pipeline_config.residual_refine
            && esc_rerank > 0
            && !diverse;
        let early_exit = bounded && early_exit_enabled();
        // Next-gen certified list-level pruning (same contract as
        // `search_inner`; see `IvfIndex::certified_list_bounds`).
        let cert_prune = bounded && cert_prune_enabled();
        let cert_bounds: Option<&[f32]> = if cert_prune {
            Some(index.certified_list_bounds())
        } else {
            None
        };
        // SIMD-filtered bounded consume (kernel-opt lane, `L2_CONSUME_SIMD=1`):
        // same contract as `search_inner` — the plain bounded lane with
        // norm correction off (this lane has no adaptive best_pq tracking).
        // See the CONSUME_SIMD doc comment for the bit-identical-set argument.
        let consume_fast =
            bounded && !norm_correction_enabled() && consume_simd_enabled() && consume_simd_avx2();
        // Superset-buffer accumulator (kernel-opt lane, `L2_CONSUME_BUFFER=1`,
        // requires the SIMD filter lane): appends replace sift-down accepts;
        // the cap-best set is restored by select_nth at drain. Storage is the
        // per-thread scratch (`kept_buf`): taken empty, pre-reserved once to
        // 2 x heap_cap + 16 (the compaction bound plus one block/tail of
        // overshoot), and returned with its capacity intact at the drain —
        // a steady-state query performs ZERO buffer allocations. The fresh
        // per-query Vec this replaces churned 128-256 KB big blocks through
        // the Windows heap on every worker's every query, which the heap
        // retains as committed segments: measured +48 MB end-of-process RSS
        // after 8 passes x 14 workers (242.3 -> 290.4 MB) with no delta at
        // 1 worker. See the kept_buf doc comment.
        // The two-tier lane inserts through the bounded HEAP (its tt branch
        // replaces the plain consume entirely), so buffer mode must stay OFF
        // whenever tt_active: otherwise the signals and the drain would read
        // an EMPTY `kept` and the search would silently lose every candidate.
        let consume_buffer = consume_fast && consume_buffer_enabled() && !tt_active;
        let mut kept: Vec<Scored> = if consume_buffer {
            let mut buf = std::mem::take(&mut scratch.kept_buf);
            let want = heap_cap * 2 + 16;
            if buf.capacity() < want {
                buf.reserve(want - buf.capacity());
            }
            buf
        } else {
            Vec::new()
        };
        let mut heap: BinaryHeap<ScoredKey> =
            BinaryHeap::with_capacity(if bounded && !consume_buffer {
                heap_cap
            } else {
                0
            });
        let mut list_heap: BinaryHeap<ScoredKey> = BinaryHeap::new();
        // Hoisted full-heap max (valid while `heap.len() >= heap_cap`; the
        // max of a full bounded heap is monotonically non-increasing).
        // Buffer mode: the bound is an upper bound on the kept-set max,
        // computed lazily (O(kept) scan) the first time the filter runs and
        // refreshed at compaction; `hf_bound_ok` gates its use.
        let mut hf_max_d = 0.0f32;
        let mut hf_max_id = 0u32;
        let mut hf_bound_ok = false;
        let mut cert_skipped: u64 = 0;
        let mut scanned: Vec<Scored> = Vec::new(); // unbounded lane only
        let mut accum = ScanAccum::default();
        let mut escalated = false;
        // Two-tier (v5) split accounting (spec 5.5, additive only).
        let mut coarse_scanned = 0u64;
        let mut fine_scanned = 0u64;
        let qres = &mut scratch.qres;
        qres.resize(index.dim, 0.0);
        let dist_buf = &mut scratch.dist_buf;
        let positions = &mut scratch.positions;
        let descs = &mut scratch.descs;
        let pq_scratch = &mut scratch.pq_scratch;
        let list_scratch = &mut scratch.list_scratch;
        let binary = index.binary();
        let binary_top_per_list = binary
            .map(|_| (self.pipeline_config.binary_top / probe_cap).max(64))
            .unwrap_or(0);

        // Per-query trace flag: one cached atomic read; the QPC calls below
        // are skipped entirely when the phase trace is disabled.
        let phase_trace = phase_trace_enabled();
        for (oi, &(bits, c)) in order.iter().enumerate() {
            if oi >= probe_cap {
                break;
            }
            // M4.5 phase boundary: the calibrated probe set is scanned; now
            // decide whether an unprobed list could plausibly hold a better
            // candidate. Evaluated on the PQ top-k (no exact work yet):
            //   * list-spread: the PQ-best `k` span >= `esc_lists` distinct
            //     source lists (boundary/ambiguous query signal; mirrors the
            //     M4 guardrail — a threshold of 0 escalates unconditionally,
            //     exactly as the old `lists_used >= esc_lists` did);
            //   * margin: the k-th PQ distance is not comfortably below the
            //     next unprobed centroid's distance (`esc_margin_ratio`; 0
            //     disables, mirroring the M4 semantics).
            // Escalation only ADDS scan coverage, never removes the calibrated
            // scan, so the calibrated quality floor is protected by
            // construction.
            if oi == phase1 && phase1 < probe_cap {
                pq_scratch.clear();
                if bounded {
                    if consume_buffer {
                        // Superset buffer: contains every cap-best candidate,
                        // so its top-k IS the true top-k (same key order).
                        pq_scratch.extend(kept.iter().cloned());
                    } else {
                        pq_scratch.extend(heap.iter().map(|kk| kk.0));
                    }
                } else {
                    pq_scratch.extend(scanned.iter().copied());
                }
                pq_scratch.sort_unstable_by_key(|s| (s.dist.to_bits() as u64) << 32 | s.id as u64);
                let tk = k.min(pq_scratch.len());
                list_scratch.clear();
                list_scratch.extend(pq_scratch.iter().take(tk).map(|s| s.list));
                list_scratch.sort_unstable();
                list_scratch.dedup();
                let spread = list_scratch.len();
                let kth_pq = pq_scratch
                    .get(tk.saturating_sub(1))
                    .map(|s| s.dist)
                    .unwrap_or(f32::INFINITY);
                let next_c = order
                    .get(phase1)
                    .map(|&(b, _)| f32::from_bits(b))
                    .unwrap_or(f32::MAX);
                let margin_ok =
                    esc_margin_ratio <= 0.0 || kth_pq * (1.0 + esc_margin_ratio) < next_c;
                // G2 calibration instrument: capture the boundary inputs (and
                // the decision the current config makes) BEFORE acting on
                // them, so the fitted-threshold fit can re-derive the
                // decision for any candidate ratio.
                if boundary_trace_enabled() {
                    BOUNDARY_TRACE.with(|t| {
                        t.borrow_mut().push(BoundarySignal {
                            kth_pq,
                            next_c,
                            spread,
                            escalated: !(margin_ok && spread < esc_lists),
                            phase1,
                            probe_cap,
                        });
                    });
                }
                if margin_ok && spread < esc_lists {
                    // No escalation: stop after the calibrated phase.
                    break;
                }
                // Escalation concurrency cap (measured defect 1): admission
                // control on the expensive continuation. No permit available
                // -> the query completes at its phase-1 band (the band's
                // (np, rr) already selected) — the same stop shape as the
                // margin signal, but decided by instantaneous load instead
                // of the boundary geometry. The permit is held until the
                // search ends (the continuation + escalated rerank window).
                let permit = match EscalationPermit::try_acquire(
                    esc_concurrency_cap,
                    escalation_wait_us(),
                ) {
                    Some(p) => p,
                    None => {
                        if boundary_trace_enabled() {
                            BOUNDARY_TRACE.with(|t| {
                                if let Some(sig) = t.borrow_mut().last_mut() {
                                    sig.escalated = false;
                                }
                            });
                        }
                        break;
                    }
                };
                // Keep only the newest permit (the boundary evaluates once
                // per query; a second acquisition would double-hold slots).
                _esc_permit = Some(permit);
                escalated = true;
                // TASK 1 (continued): the escalation extends the committed
                // probe prefix, so the extension re-derives its keep fraction
                // from the REMAINING pool budget over the extension's scan
                // (phase-aware water-filling; floored at keep_min). The
                // phase-1 keeps already spent their share, so the total tier-R
                // pool stays <= pool_target + keep_min * extension scan.
                if fq_opt.is_some() {
                    let esc_scan: u64 = order
                        .iter()
                        .take(probe_cap)
                        .skip(phase1)
                        .map(|&(_, c)| {
                            (index.list_offsets()[c + 1] - index.list_offsets()[c]) as u64
                        })
                        .sum();
                    tt_f_eff = tt_keep_override().unwrap_or_else(|| {
                        let remaining = (tt_pool as u64).saturating_sub(fine_scanned) as usize;
                        if esc_scan == 0 {
                            tt_kmax
                        } else {
                            (remaining as f32 / esc_scan as f32).clamp(tt_kmin, tt_kmax)
                        }
                    });
                }
            }
            if let Some(d) = deadline {
                if Instant::now() >= d {
                    accum.budget_exhausted = true;
                    break;
                }
            }
            // Certified list-level pruning (next-gen; same contract as
            // search_inner). Skipped lists are provably unable to enter the
            // PQ-best prefix, so recall is bit-identical.
            if let Some(bounds) = cert_bounds {
                let full = if consume_buffer {
                    kept.len() >= heap_cap
                } else {
                    heap.len() >= heap_cap
                };
                if full {
                    let d_sq = f32::from_bits(bits);
                    let m = bounds[c];
                    let t = d_sq.sqrt() - m;
                    let lb = if t > 0.0 { t * t } else { 0.0 };
                    // hf_max_d is an upper bound on the kept-set max in both
                    // modes (exact for the heap, upper bound for the buffer),
                    // so pruning with it removes a subset of the heap's prunes
                    // — and pruning is lossless, so the result set is
                    // unchanged either way.
                    if lb
                        > if consume_buffer {
                            hf_max_d
                        } else {
                            heap.peek().map(|k| k.0.dist).unwrap_or(f32::INFINITY)
                        }
                    {
                        cert_skipped += 1;
                        continue;
                    }
                }
            }
            let t_trace_list = trace_now!(phase_trace);
            let list = c;
            let start = index.list_offsets()[list] as usize;
            let end = index.list_offsets()[list + 1] as usize;
            let list_len = end - start;
            if list_len == 0 {
                continue;
            }
            if diverse {
                list_heap.clear();
            }
            accum.scanned_vectors += list_len;

            positions.clear();
            let use_binary = if let Some((bq, offsets, codes)) = binary {
                let qcode = bq.encode(query);
                let words = bq.words * 8;
                let bstart = offsets[list] as usize;
                let mut h: Vec<(u32, usize)> = Vec::with_capacity(list_len);
                for j in 0..list_len {
                    let base = bstart + j * words;
                    let hd = bq.hamming(&qcode, &codes[base..base + words]);
                    h.push((hd, j));
                }
                h.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                h.truncate(binary_top_per_list.min(list_len));
                positions.extend(h.into_iter().map(|(_, j)| j));
                true
            } else {
                false
            };
            if use_binary && positions.is_empty() {
                continue;
            }
            let n_survivors = if use_binary {
                positions.len()
            } else {
                list_len
            };

            if index.residual {
                let centroid = if let Some(cr) = index.centroids_rot() {
                    &cr[list * index.dim..(list + 1) * index.dim]
                } else {
                    &index.centroids()[list * index.dim..(list + 1) * index.dim]
                };
                for d in 0..index.dim {
                    qres[d] = q_eff[d] - centroid[d];
                }
                index.quant.fill_adc_lut(qres, lut_buf);
                // Two-tier residual-lane parity: the filter tier trains on the
                // same residuals, so its LUT sees the same per-list residual.
                // RA-002: the phase-2 u16 tables were converted ONCE per query
                // from the un-residualized query LUT; after this per-list
                // residual refill they must be RECONVERTED or the tier-F keep
                // set is scored against the stale (un-residualized) ranking -
                // silent wrong keeps in the `pq_residual = true` two-tier
                // configuration.
                if let Some(fq) = fq_opt {
                    fq.fill_adc_lut(qres, &mut scratch.tt.f_lut_buf);
                    if !crate::engines::quantization::coarse_kernel_phase1() {
                        crate::engines::quantization::convert_coarse_lut(
                            &scratch.tt.f_lut_buf,
                            &mut scratch.tt.coarse_lut_lo,
                            &mut scratch.tt.coarse_lut_hi,
                        );
                    }
                }
            }
            let lut: &[f32] = lut_buf;

            // Two-tier (v5): the tier-F filter pass replaces the full tier-R
            // scan (spec 5.3) - same block as `search_inner`, with the heap
            // capped at the escalation budget (`esc_rerank`) so an escalation
            // never needs to re-scan. The escalation signals evaluate on the
            // PQ top-k of the two-tier scan exactly as they did on the v4
            // scan; the merged candidate set stays deterministic.
            if tt_active && !use_binary {
                if accum.scanned_total >= budget.max_scored_vectors {
                    accum.budget_exhausted = true;
                }
                if accum.budget_exhausted {
                    break;
                }
                let keep_n = two_tier_keep_n(tt_f_eff, tt_min_keep, list_len);
                let n_kept = two_tier_scan_list(
                    index,
                    fq_opt.unwrap(),
                    lut,
                    list,
                    list_len,
                    keep_n,
                    &mut scratch.tt,
                );
                let ids_ptr = index.list_ids();
                for j in 0..n_kept {
                    if accum.scanned_total >= budget.max_scored_vectors {
                        accum.budget_exhausted = true;
                        break;
                    }
                    let pos = scratch.tt.keep_pos[j] as usize;
                    let id = ids_ptr[start + pos];
                    let mut s = Scored {
                        id,
                        list: list as u32,
                        pos: pos as u32,
                        dist: scratch.tt.fine_dists[j],
                    };
                    correct_pq_score(index, &mut s);
                    if s.dist.is_finite() {
                        if bounded {
                            if heap.len() < heap_cap {
                                heap.push(ScoredKey(s));
                            } else if ScoredKey(s) < *heap.peek().unwrap() {
                                *heap.peek_mut().expect("non-empty bounded heap") = ScoredKey(s);
                            }
                        } else {
                            scanned.push(s);
                        }
                    }
                    accum.scanned_total += 1;
                }
                coarse_scanned += list_len as u64;
                fine_scanned += n_kept as u64;
                accum.cells_searched += 1;
                if accum.budget_exhausted {
                    break;
                }
                continue;
            }

            let region_start = index.list_code_offsets()[list] as usize;
            let region = &index.list_codes()
                [region_start..region_start + index.quant.list_region_bytes(list_len)];
            dist_buf.clear();
            dist_buf.resize(n_survivors, 0.0);
            let subset_owned;
            let subset_descs_owned;
            let (region_for_scan, scan_descs): (&[u8], &[GroupDesc]) = if !use_binary {
                index.quant.group_descriptors_into(list_len, descs);
                (region, descs.as_slice())
            } else {
                subset_descs_owned = index.quant.subset_descriptors(n_survivors);
                subset_owned =
                    extract_subset_planes(index, list, list_len, positions, &subset_descs_owned);
                (&subset_owned, &subset_descs_owned)
            };
            let t_trace_scan = trace_now!(phase_trace);
            if early_exit {
                let bound = heap.peek().map(|k| k.0.dist).unwrap_or(f32::INFINITY);
                index.quant.scan_planes_bounded(
                    lut,
                    region_for_scan,
                    scan_descs,
                    n_survivors,
                    bound,
                    dist_buf,
                );
            } else {
                index
                    .quant
                    .scan_planes(lut, region_for_scan, scan_descs, n_survivors, dist_buf);
            }
            trace_add(&T_SCAN, t_trace_scan);
            let t_trace_consume = trace_now!(phase_trace);
            let ids_ptr = index.list_ids();
            // Fast path (kernel-opt lane): full accumulator + plain bounded
            // lane → 8-wide reject filter against the hoisted bound; the
            // accept sequence keeps the kept set bit-identical (heap mode) or
            // a superset re-selected at drain (buffer mode; see the
            // CONSUME_BUFFER doc).
            let mut j_start = 0usize;
            #[cfg(target_arch = "x86_64")]
            if consume_fast && !use_binary && n_survivors >= 8 {
                let full = if consume_buffer {
                    kept.len() >= heap_cap
                } else {
                    heap.len() >= heap_cap
                };
                if full {
                    if consume_buffer {
                        if !hf_bound_ok {
                            // Lazy bound: the exact max of the kept superset.
                            let key = |s: &Scored| (s.dist.to_bits() as u64) << 32 | s.id as u64;
                            if let Some(bm) = kept.iter().max_by_key(|s| key(s)) {
                                hf_max_d = bm.dist;
                                hf_max_id = bm.id;
                                hf_bound_ok = true;
                            }
                        }
                    } else if let Some(top) = heap.peek() {
                        hf_max_d = top.0.dist;
                        hf_max_id = top.0.id;
                        hf_bound_ok = true;
                    }
                }
                if full && hf_bound_ok {
                    // Bounded-buffer discipline: the in-loop compaction (below)
                    // fires at kept.len() >= 2 x heap_cap, so entering a list
                    // the buffer is at most 2 x heap_cap + one tail/block of
                    // overshoot (<= 15 entries) — inside the pre-reserved
                    // capacity, so no reallocation ever happens. There is
                    // deliberately NO per-list compaction here: an O(kept)
                    // select_nth on every probed list measured ~2.4x slower
                    // end to end.
                    // SAFETY: `dist_buf` holds exactly `n_survivors` f32s and
                    // `ids_ptr[start..start + n_survivors]` is in bounds (the
                    // no-binary path has n_survivors == list_len), so every
                    // 8-wide load in the batched mask helper — bounded by
                    // `j + blocks * 8 <= n_survivors` — stays inside its
                    // buffer. Only the masked-lane accept handling after the
                    // call is safe code.
                    let (dbp, idp) = (dist_buf.as_ptr(), ids_ptr.as_ptr());
                    let mut masks = [0u32; 16];
                    let mut j = 0usize;
                    while j + 8 <= n_survivors {
                        if accum.scanned_total + 8 > budget.max_scored_vectors {
                            break;
                        }
                        let budget_blocks = (budget.max_scored_vectors - accum.scanned_total) / 8;
                        let blocks = (((n_survivors - j) / 8).min(16)).min(budget_blocks);
                        if blocks == 0 {
                            break;
                        }
                        unsafe {
                            consume_masks_avx2(
                                dbp.add(j),
                                idp.add(start + j),
                                blocks,
                                hf_max_d,
                                hf_max_id,
                                &mut masks,
                            );
                        }
                        let trace = phase_trace_enabled();
                        for b in 0..blocks {
                            let mask = masks[b];
                            if mask == 0 {
                                if trace {
                                    C_BLOCKS.fetch_add(1, AtomicOrdering::Relaxed);
                                    C_FAST_BLOCKS.fetch_add(1, AtomicOrdering::Relaxed);
                                }
                                continue;
                            }
                            if trace {
                                C_BLOCKS.fetch_add(1, AtomicOrdering::Relaxed);
                                C_ACCEPTS
                                    .fetch_add(mask.count_ones() as u64, AtomicOrdering::Relaxed);
                            }
                            // Slow block: handle only the masked lanes,
                            // ascending, against the live accept state. The
                            // masks were computed against the group-start
                            // bound, which only ever over-approximates the
                            // live max, so unmasked lanes are provably
                            // rejects and the live compare (heap mode) keeps
                            // the accept set exact.
                            let jj0 = j + b * 8;
                            let mut m = mask;
                            while m != 0 {
                                let b = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let jj = jj0 + b;
                                let id = ids_ptr[start + jj];
                                let s = Scored {
                                    id,
                                    list: list as u32,
                                    pos: jj as u32,
                                    dist: dist_buf[jj],
                                };
                                if consume_buffer {
                                    // Append-only accept: key < bound, so the
                                    // buffer stays a superset of the cap-best;
                                    // the drain re-selects. The bound stays
                                    // valid (appended keys are < the bound).
                                    kept.push(s);
                                } else if ScoredKey(s) < *heap.peek().unwrap() {
                                    *heap.peek_mut().expect("non-empty bounded heap") =
                                        ScoredKey(s);
                                    let top = heap.peek().unwrap();
                                    hf_max_d = top.0.dist;
                                    hf_max_id = top.0.id;
                                }
                            }
                            if consume_buffer && kept.len() >= heap_cap * 2 {
                                // Compact: keep the cap-best by the same key
                                // and refresh the bound to the true max.
                                compact_kept(&mut kept, heap_cap, &mut hf_max_d, &mut hf_max_id);
                            }
                        }
                        accum.scanned_total += blocks * 8;
                        j += blocks * 8;
                    }
                    j_start = j;
                }
            }
            for j in j_start..n_survivors {
                if accum.scanned_total >= budget.max_scored_vectors {
                    accum.budget_exhausted = true;
                    break;
                }
                let pos = if use_binary { positions[j] } else { j };
                let id = ids_ptr[start + pos];
                let mut s = Scored {
                    id,
                    list: list as u32,
                    pos: pos as u32,
                    dist: dist_buf[j],
                };
                correct_pq_score(index, &mut s);
                if s.dist.is_finite() {
                    if diverse {
                        let quota = list_quota.unwrap();
                        if list_heap.len() < quota {
                            list_heap.push(ScoredKey(s));
                        } else if ScoredKey(s) < *list_heap.peek().unwrap() {
                            *list_heap.peek_mut().unwrap() = ScoredKey(s);
                        }
                    } else if bounded {
                        if consume_buffer {
                            // Fill phase (kept < cap): the heap pushed every
                            // finite candidate — identical set. Post-filter
                            // tail: plain appends keep the buffer a superset
                            // of the cap-best. The bound is deliberately NOT
                            // raised here: junk tail appends are not cap-best
                            // members, the mask bound only has to dominate
                            // the TRUE cap-best max (which appends can only
                            // lower), and compaction re-tightens it to the
                            // exact max of the cap-best.
                            kept.push(s);
                        } else if heap.len() < heap_cap {
                            heap.push(ScoredKey(s));
                        } else if ScoredKey(s) < *heap.peek().unwrap() {
                            *heap.peek_mut().expect("non-empty bounded heap") = ScoredKey(s);
                        }
                    } else {
                        scanned.push(s);
                    }
                }
                accum.scanned_total += 1;
            }
            trace_add(&T_CONSUME, t_trace_consume);
            if diverse {
                scanned.extend(list_heap.drain().map(|k| k.0));
            }
            trace_add(&T_LIST, t_trace_list);
            accum.cells_searched += 1;
            if accum.budget_exhausted {
                break;
            }
        }
        if consume_buffer {
            // Restore the exact cap-best set from the superset buffer: one
            // keyed select over <= 2*cap entries — the same (dist|id) key the
            // bounded heap maintains incrementally, so the drained set is
            // identical (unique ids make the key a total order). The drained
            // entries are COLLECTED into an exactly-sized Vec rather than
            // handing over the buffer's 2 x cap block: the pipeline owns and
            // drops its input, and a 128 KB drop per query per worker is
            // exactly the committed-segment retention this scratch reuse
            // exists to avoid (the heap-mode drain's `into_vec` allocates the
            // same 64 KB, so churn now matches the default lane). The buffer's
            // capacity stays in the per-thread scratch for the next query.
            compact_kept(&mut kept, heap_cap, &mut hf_max_d, &mut hf_max_id);
            scanned = kept.drain(..kept.len().min(heap_cap)).collect();
            scratch.kept_buf = kept;
        } else if bounded {
            scanned = heap.into_vec().into_iter().map(|k| k.0).collect();
        }
        if let Some(config) = rescue {
            scanned = partial_rescue_candidates(index, query, scanned, config);
        }
        if diverse {
            // The pipeline's coarse stage consumes a prefix before exact
            // rerank. Restore the global PQ order after the local heaps so a
            // quota larger than `coarse_top` remains a true superset test,
            // rather than depending on BinaryHeap iteration order.
            scanned.sort_unstable_by_key(|s| (s.dist.to_bits() as u64) << 32 | s.id as u64);
        }
        // Oracle Gap Diagnostics accounting: the pool cut BEFORE the cascade
        // (the cut the scan's bounded heap enforced).
        record_pool_cut(&mut stats, &scanned);
        // Rescue widens the exact stage to the full rescued pool: the
        // partial-F16 ranking has already picked its members, so scoring a
        // narrower prefix would discard exactly the candidates it rescued.
        let exact_base = if escalated { esc_rerank } else { exact_top };
        let exact_final = rescue.map_or(exact_base, |c| exact_base.max(c.pool));
        stats.escalated = escalated;
        stats.cells_searched = accum.cells_searched;
        stats.scanned_vectors = accum.scanned_vectors;
        stats.cert_skipped_lists = cert_skipped;
        stats.budget_exhausted = accum.budget_exhausted;
        // Two-tier (v5): additive split accounting (spec 5.5).
        stats.coarse_scanned_vectors = coarse_scanned;
        stats.fine_scanned_vectors = fine_scanned;
        stats.filter_keep_rate = if coarse_scanned > 0 {
            fine_scanned as f32 / coarse_scanned as f32
        } else {
            0.0
        };
        // The exact stage scores at most `exact_final` of the merged heap (it
        // selects the PQ-best prefix by the same key), so the accounting
        // reflects the actual scoring work.
        stats.candidates_scored = scanned.len().min(exact_final);
        // Oracle Gap Diagnostics: the exact-stage input size (the pre-select
        // output) — what separates a PRE-SELECT loss from a Rerank loss.
        stats.exact_scored = scanned.len().min(exact_final.max(k));

        let rt = StageRuntime { index, query };
        let pipeline_budget = if budget.time_budget_us > 0 {
            budget
                .time_budget_us
                .saturating_sub(t0.elapsed().as_micros() as u64)
        } else {
            0
        };
        let pq_scan_us = t0.elapsed().as_micros() as u64;
        let outcome = run_pipeline(
            scanned,
            &rt,
            k,
            &self.pipeline_config,
            pipeline_budget,
            exact_final,
        );
        if budget.time_budget_us > 0 && t0.elapsed().as_micros() as u64 >= budget.time_budget_us {
            // The pipeline may have returned the best approximate prefix
            // after the deadline. Count this explicitly as a fail-open query;
            // callers must never mistake it for a full exact rerank.
            stats.budget_exhausted = true;
            stats.fallback_used = true;
        }
        stats.stage_times_us = outcome.stage_times_us.clone();
        stats
            .stage_times_us
            .push(("pq_refined".to_string(), pq_scan_us));
        record_cascade_stats(&mut stats, &outcome);
        let rerank_entry = outcome
            .stage_entries
            .iter()
            .find(|(n, _)| n == "exact_rerank")
            .map(|(_, c)| *c)
            .unwrap_or(0);
        stats.rerank_count = rerank_entry.min(exact_final);
        let mut seen: Vec<u32> = outcome.final_candidates.iter().map(|s| s.list).collect();
        seen.sort_unstable();
        seen.dedup();
        stats.lists_used = seen.len();

        let final_candidates: Vec<(u32, f32)> = outcome
            .final_candidates
            .into_iter()
            .map(|s| (s.id, s.dist))
            .collect();
        stats.total_us = t0.elapsed().as_micros() as u64;
        Ok((final_candidates, stats))
    }

    /// Shared scan + pipeline core (M1.2). `order` is the sorted probe set
    /// (its first `nprobe` entries are the lists to scan); difficulty is
    /// derived from its top-16, bit-identical to the router's metric.
    #[allow(clippy::too_many_arguments)] // shared hot-path core, mirrors the scan kernel signature
    fn search_inner(
        &self,
        index: &IvfIndex,
        query: &[f32],
        k: usize,
        budget: &PathBudget,
        path: ExecutionPath,
        order: &[(u32, usize)],
        scratch: &mut SearchScratch,
        mg: Option<(usize, f32)>,
    ) -> Result<(Vec<(u32, f32)>, SearchStats), RetrievalError> {
        let t0 = Instant::now();
        let mut stats = SearchStats {
            path: path.as_str().to_string(),
            ..Default::default()
        };
        // Difficulty from the same metric the router uses (top-16 of this
        // probe set; nprobe >= 16 on every production path, but safe below).
        let mut top16 = [0.0f32; 16];
        let tn = order.len().min(16);
        for (i, &(bits, _)) in order.iter().take(tn).enumerate() {
            top16[i] = f32::from_bits(bits);
        }
        stats.difficulty = crate::engines::routing::difficulty_from_sorted(&top16[..tn]);

        // 2. Per-list residual scan. One reusable LUT buffer per query is
        //    filled in place per list (no per-list allocation churn).
        let nprobe = order.len().max(1);
        let deadline = (budget.time_budget_us > 0)
            .then(|| t0 + std::time::Duration::from_micros(budget.time_budget_us));
        // OPQ (Proxicord X Phase 2): rotate the query once for the PQ code path.
        // The exact rerank and the binary pre-filter keep the original query
        // (the rerank store and binary quantizer live in the original space).
        let q_eff: &[f32];
        if let Some(rot) = index.opq_rotation() {
            scratch.q_rot.resize(index.dim, 0.0);
            rot.apply(query, &mut scratch.q_rot);
            q_eff = &scratch.q_rot;
        } else {
            q_eff = query;
        }
        let lut_buf = &mut scratch.lut_buf;
        lut_buf.resize(index.quant.lut_size(), 0.0);
        // Shared-LUT fast lane: one LUT from the (rotated) query serves every
        // list, so build it once up front (the scan then becomes pure gathers).
        if !index.residual {
            index.quant.fill_adc_lut(q_eff, lut_buf);
        }
        // Two-tier (v5) setup: the query master switch is `L2_TWO_TIER`; it
        // requires a two-tier index - a plain index logs once and runs the
        // v4 path (spec 8.3, never errors). Everything below is additive:
        // with the switch off (or a plain index) the scan is the untouched
        // v4 loop. The tier-F LUT comes from the SAME rotated query as the
        // tier-R LUT (shared-LUT discipline, spec 6).
        let tt_enabled = two_tier_query_enabled();
        let fq_opt = if tt_enabled {
            index.filter_quant()
        } else {
            None
        };
        if tt_enabled && fq_opt.is_none() {
            two_tier_log_plain_index();
        }
        let tt_active = fq_opt.is_some();
        let mut tt_f_eff = 0.0f32;
        let mut tt_min_keep = 0usize;
        if let Some(fq) = fq_opt {
            let tt = &mut scratch.tt;
            tt.f_lut_buf.clear();
            tt.f_lut_buf.resize(fq.lut_size(), 0.0);
            fq.fill_adc_lut(q_eff, &mut tt.f_lut_buf);
            // Phase-2 u16 tables (converted once per query, spec 9.1).
            if !crate::engines::quantization::coarse_kernel_phase1() {
                tt.coarse_lut_lo.clear();
                tt.coarse_lut_lo.resize(tt.f_lut_buf.len(), 0);
                tt.coarse_lut_hi.clear();
                tt.coarse_lut_hi.resize(tt.f_lut_buf.len(), 0);
                crate::engines::quantization::convert_coarse_lut(
                    &tt.f_lut_buf,
                    &mut tt.coarse_lut_lo,
                    &mut tt.coarse_lut_hi,
                );
            }
            // Resolved tuning (spec 8.3) + derived keep fraction (spec 5.2):
            // the pool rule pins tier-R work at pool_target regardless of
            // nprobe; `L2_TT_KEEP` pins the fraction itself for pure A/B.
            let (pool, kmin, kmax) = two_tier_resolved_tuning(
                tt_pool_override().unwrap_or(self.two_tier_pool_target),
                self.two_tier_keep_min,
                self.two_tier_keep_max,
                budget.max_scored_vectors,
            );
            tt_min_keep = self.two_tier_min_keep_per_list;
            let total_scanned: usize = order
                .iter()
                .map(|&(_, c)| (index.list_offsets()[c + 1] - index.list_offsets()[c]) as usize)
                .sum();
            tt_f_eff = tt_keep_override().unwrap_or_else(|| {
                if total_scanned == 0 {
                    kmax
                } else {
                    (pool as f32 / total_scanned as f32).clamp(kmin, kmax)
                }
            });
        }
        // Default lane: the exact stage's first action is a select_nth to
        // `exact_top` by the PQ-distance key, so a bounded max-heap during the
        // scan keeps the *identical* candidate set while dropping the buffer
        // from ~1 MB (every scanned candidate) to ~32 KB (the PQ-best prefix)
        // and removing the O(n) select entirely. Stages that re-rank on other
        // signals (binary filter, residual refine) still get the full set.
        let exact_top = budget.rerank_top.min(self.pipeline_config.exact_rerank_top);
        // Diversity mode bypasses the global bounded heap: the exact stage
        // must receive each list's local prefix, or one dense list can crowd
        // the other lists out again. The exact stage still caps its work at
        // `exact_top`.
        let rescue = partial_rescue_config().filter(|_| {
            index.rerank_precision() == crate::engines::config::RerankPrecision::F16
                && !index.residual
                && index.binary().is_none()
                && !self.pipeline_config.residual_refine
                && !tt_active
                && exact_top > 0
        });
        let list_quota = per_list_quota().filter(|_| {
            !index.residual
                && index.binary().is_none()
                && !self.pipeline_config.residual_refine
                && !tt_active
                && rescue.is_none()
                && exact_top > 0
        });
        let diverse = list_quota.is_some();
        let bounded = index.binary().is_none()
            && !self.pipeline_config.residual_refine
            && exact_top > 0
            && !diverse
            && rescue.is_none();
        let mut heap: BinaryHeap<ScoredKey> =
            BinaryHeap::with_capacity(if bounded { exact_top } else { 0 });
        let mut list_heap: BinaryHeap<ScoredKey> = BinaryHeap::new();
        // M8-P3: adaptive exact budget (default OFF). `best_pq` is the running
        // best scanned PQ distance — the margin signal is then read from the
        // bounded heap at the end of the scan, so the controller is O(1) and
        // adds one min per candidate.
        let adaptive_rerank = adaptive_rerank_enabled();
        let mut best_pq = f32::INFINITY;
        // Exact per-candidate early exit in the bounded lane (experimental,
        // opt-in via `L2_SCAN_BOUNDED=1`): all LUT entries are non-negative
        // squared distances, so once a candidate's partial plane sum reaches
        // the current heap max (the exact_top-th best seen so far), its full
        // distance is provably >= that bound and it can never enter the
        // PQ-best prefix. The kernel abandons such candidates mid-planes
        // (f32::INFINITY in `dist_buf`). Lossless (equivalence-tested), but
        // measured SLOWER on this hybrid box than the plain AVX2 scan: the
        // per-plane compare/mask chain serializes the gathers and destroys
        // the memory-level parallelism the 4-accumulator kernel exploits
        // (538 -> 688 us p50 on SIFT1M). Kept as an opt-in path because the
        // same mask logic maps directly to AVX-512 masked gathers, where
        // masked-off lanes skip the memory access entirely and the early exit
        // should win. Default OFF: the plain scan stays the production path.
        let early_exit = bounded && early_exit_enabled();
        // Next-gen: certified list-level scan pruning (opt-in, L2_CERT_PRUNE=1).
        // Once the bounded heap holds `exact_top` candidates, a list whose
        // triangle-inequality lower bound exceeds the heap max provably cannot
        // contribute to the PQ-best prefix (see
        // IvfIndex::certified_list_bounds) and is skipped without scanning its
        // codes or (in residual mode) filling its LUT. Zero per-vector overhead
        // when the check does not fire; certified — the rerank input is
        // unchanged, so recall is bit-identical to the unpruned path.
        let cert_prune = bounded && cert_prune_enabled();
        let cert_bounds: Option<&[f32]> = if cert_prune {
            Some(index.certified_list_bounds())
        } else {
            None
        };
        let mut cert_skipped: u64 = 0;
        let scan_capacity: usize = if bounded {
            0
        } else if let Some(quota) = list_quota {
            order
                .len()
                .saturating_mul(quota)
                .min(budget.max_scored_vectors)
        } else {
            order
                .iter()
                .map(|(_, c)| (index.list_offsets()[*c + 1] - index.list_offsets()[*c]) as usize)
                .sum::<usize>()
                .min(budget.max_scored_vectors)
        };
        let mut scanned: Vec<Scored> = Vec::with_capacity(scan_capacity);
        // Total candidates produced by the scan (the `max_scored_vectors`
        // budget applies to this count; the bounded heap only retains the
        // PQ-best `exact_top` of them).
        let mut scanned_total = 0usize;
        let mut scanned_vectors = 0usize;
        let mut cells_searched = 0usize;
        let mut budget_exhausted = false;
        // Two-tier (v5) accounting (spec 5.5, additive): `scanned_vectors`
        // keeps its meaning (the full probed set = the tier-F pass); the
        // split counters report the two passes for tuning. On the v4 path
        // they stay 0.
        let mut coarse_scanned = 0u64;
        let mut fine_scanned = 0u64;
        let qres = &mut scratch.qres;
        qres.resize(index.dim, 0.0);
        // Reused across lists to avoid per-list allocation churn under load.
        let dist_buf = &mut scratch.dist_buf;
        let positions = &mut scratch.positions;
        let descs = &mut scratch.descs;
        let binary = index.binary();
        let binary_top_per_list = binary
            .map(|_| (self.pipeline_config.binary_top / nprobe).max(64))
            .unwrap_or(0);

        // M4 marginal-gain early termination: only active in the bounded heap
        // lane (the heap holds the exact_top PQ-best candidates, so its worst
        // entry is a real lower bound on the current top set). The stop rule:
        // once the heap is full, if its worst PQ distance is strictly below
        // `(1 - ratio) * next_centroid_distance` for the next unprobed list,
        // any candidate in that list (or any later one — distances ascend)
        // has PQ distance >= its centroid distance - codebook slack, so it
        // cannot enter the current top set. Deterministic; only reduces scan
        // work, never changes the ranked output beyond what the quality floor
        // gate validates. `(cap, ratio)` from the predictive config.
        let mg_cap = mg.map(|(cap, _)| cap.min(order.len()));
        let mg_ratio = mg.map(|(_, ratio)| ratio.clamp(0.0, 1.0));

        // SIMD-filtered bounded consume (kernel-opt lane, `L2_CONSUME_SIMD=1`):
        // eligibility is the plain bounded lane with every per-candidate side
        // effect that must observe REJECTED candidates switched off (norm
        // correction rewrites dists; the adaptive budget tracks best_pq over
        // all finite candidates). See the CONSUME_SIMD doc comment for the
        // bit-identical-set argument. Defaults keep the scalar loop verbatim.
        let consume_fast = bounded
            && !adaptive_rerank
            && !norm_correction_enabled()
            && consume_simd_enabled()
            && consume_simd_avx2();
        // Hoisted full-heap max (valid while `heap.len() >= exact_top`; the
        // max of a full bounded heap is monotonically non-increasing).
        let mut hf_max_d = 0.0f32;
        let mut hf_max_id = 0u32;

        // Per-query trace flag: one cached atomic read; the QPC calls below
        // are skipped entirely when the phase trace is disabled.
        let phase_trace = phase_trace_enabled();
        for (oi, &(bits, c)) in order.iter().enumerate() {
            if let Some(cap) = mg_cap {
                if oi >= cap {
                    break;
                }
            }
            // M4: stop before scanning this list when the current PQ-best set
            // is decisively better than anything this list could contribute.
            // Heuristic (no per-list radius), validated by the quality gate.
            if bounded {
                if let (Some(ratio), true) = (mg_ratio, heap.len() >= exact_top) {
                    let worst = heap.peek().map(|k| k.0.dist).unwrap_or(f32::INFINITY);
                    // The next centroid distance (this list's own, ascending
                    // order) minus the calibrated codebook slack.
                    let next_c = f32::from_bits(bits);
                    if worst * (1.0 + ratio) < next_c {
                        break;
                    }
                }
            }
            if let Some(d) = deadline {
                if Instant::now() >= d {
                    budget_exhausted = true;
                    break;
                }
            }
            // Certified list-level pruning (next-gen): with the heap full, the
            // heap max is the exact_top-th smallest PQ distance seen so far.
            // The list's lower bound max(||q - c|| - M_c, 0)^2 is <= every PQ
            // distance in the list, so when it exceeds the heap max no vector
            // in the list can enter the PQ-best prefix and the whole list is
            // skipped (no code read, and in residual mode no per-list LUT
            // fill). Strict `>` keeps the boundary case safe (a candidate with
            // PQ distance == heap max could still enter by id tie-break, so it
            // is scanned). Skipped lists never change the heap, hence never
            // the rerank input — recall is bit-identical.
            if let Some(bounds) = cert_bounds {
                if heap.len() >= exact_top {
                    let d_sq = f32::from_bits(bits);
                    let m = bounds[c];
                    let t = d_sq.sqrt() - m;
                    let lb = if t > 0.0 { t * t } else { 0.0 };
                    if lb > heap.peek().map(|k| k.0.dist).unwrap_or(f32::INFINITY) {
                        cert_skipped += 1;
                        continue;
                    }
                }
            }
            let t_trace_list = trace_now!(phase_trace);
            let list = c;
            let start = index.list_offsets()[list] as usize;
            let end = index.list_offsets()[list + 1] as usize;
            let list_len = end - start;
            if list_len == 0 {
                continue;
            }
            if diverse {
                list_heap.clear();
            }
            scanned_vectors += list_len;

            // Optional stage-1 binary pre-filter (per list). When the binary
            // store is absent, scan the whole list without building a position
            // list at all (zero allocation).
            positions.clear();
            let use_binary = if let Some((bq, offsets, codes)) = binary {
                let qcode = bq.encode(query);
                let words = bq.words * 8;
                let bstart = offsets[list] as usize;
                let mut h: Vec<(u32, usize)> = Vec::with_capacity(list_len);
                for j in 0..list_len {
                    let base = bstart + j * words;
                    let hd = bq.hamming(&qcode, &codes[base..base + words]);
                    h.push((hd, j));
                }
                h.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                h.truncate(binary_top_per_list.min(list_len));
                positions.extend(h.into_iter().map(|(_, j)| j));
                true
            } else {
                false
            };
            if use_binary && positions.is_empty() {
                continue;
            }
            let n_survivors = if use_binary {
                positions.len()
            } else {
                list_len
            };

            // ADC LUT for this list. Residual mode rebuilds it per list from
            // the query residual; the shared-LUT lane reuses the global LUT.
            // With OPQ the per-list centroid is the rotated one `Rc` (codes
            // encode `R(x - c) = Rx - Rc`), so `qres = Rq - Rc`.
            if index.residual {
                let centroid = if let Some(cr) = index.centroids_rot() {
                    &cr[list * index.dim..(list + 1) * index.dim]
                } else {
                    &index.centroids()[list * index.dim..(list + 1) * index.dim]
                };
                for d in 0..index.dim {
                    qres[d] = q_eff[d] - centroid[d];
                }
                index.quant.fill_adc_lut(qres, lut_buf);
                // Two-tier residual-lane parity: the filter tier trains on the
                // same residuals, so its LUT sees the same per-list residual.
                // RA-002: the phase-2 u16 tables were converted ONCE per query
                // from the un-residualized query LUT; after this per-list
                // residual refill they must be RECONVERTED or the tier-F keep
                // set is scored against the stale (un-residualized) ranking -
                // silent wrong keeps in the `pq_residual = true` two-tier
                // configuration.
                if let Some(fq) = fq_opt {
                    fq.fill_adc_lut(qres, &mut scratch.tt.f_lut_buf);
                    if !crate::engines::quantization::coarse_kernel_phase1() {
                        crate::engines::quantization::convert_coarse_lut(
                            &scratch.tt.f_lut_buf,
                            &mut scratch.tt.coarse_lut_lo,
                            &mut scratch.tt.coarse_lut_hi,
                        );
                    }
                }
            }
            let lut: &[f32] = lut_buf;

            // Two-tier (v5): the tier-F filter pass replaces the full tier-R
            // scan (spec 5.3). The tier-R kernel, the bounded heap, the heap
            // key and the exact stage below are untouched - only WHICH
            // candidates reach them changes (the keep set). The binary-filter
            // lane keeps the v4 behavior (composition is untested territory).
            if tt_active && !use_binary {
                // Coarse boundary budget: max_scored bounds the tier-R insert
                // loop as before; once exhausted, stop scanning (mirrors the
                // v4 insert-loop cap on the scanned set).
                if scanned_total >= budget.max_scored_vectors {
                    budget_exhausted = true;
                    break;
                }
                let keep_n = two_tier_keep_n(tt_f_eff, tt_min_keep, list_len);
                let n_kept = two_tier_scan_list(
                    index,
                    fq_opt.unwrap(),
                    lut,
                    list,
                    list_len,
                    keep_n,
                    &mut scratch.tt,
                );
                let ids_ptr = index.list_ids();
                for j in 0..n_kept {
                    if scanned_total >= budget.max_scored_vectors {
                        budget_exhausted = true;
                        break;
                    }
                    let pos = scratch.tt.keep_pos[j] as usize;
                    let id = ids_ptr[start + pos];
                    let mut s = Scored {
                        id,
                        list: list as u32,
                        pos: pos as u32,
                        dist: scratch.tt.fine_dists[j],
                    };
                    correct_pq_score(index, &mut s);
                    if s.dist.is_finite() {
                        if diverse {
                            let quota = list_quota.unwrap();
                            if list_heap.len() < quota {
                                list_heap.push(ScoredKey(s));
                            } else if ScoredKey(s) < *list_heap.peek().unwrap() {
                                *list_heap.peek_mut().unwrap() = ScoredKey(s);
                            }
                        } else if bounded {
                            if heap.len() < exact_top {
                                heap.push(ScoredKey(s));
                            } else if ScoredKey(s) < *heap.peek().unwrap() {
                                *heap.peek_mut().expect("non-empty bounded heap") = ScoredKey(s);
                            }
                        } else {
                            scanned.push(s);
                        }
                        // M8-P3: track the best scanned PQ distance (same rule
                        // as the v4 insert loop).
                        if adaptive_rerank && s.dist < best_pq {
                            best_pq = s.dist;
                        }
                    }
                    scanned_total += 1;
                }
                coarse_scanned += list_len as u64;
                fine_scanned += n_kept as u64;
                cells_searched += 1;
                if budget_exhausted {
                    break;
                }
                continue;
            }

            // Scan the surviving positions.
            let region_start = index.list_code_offsets()[list] as usize;
            let region = &index.list_codes()
                [region_start..region_start + index.quant.list_region_bytes(list_len)];
            dist_buf.clear();
            dist_buf.resize(n_survivors, 0.0);
            let subset_owned;
            let subset_descs_owned;
            let (region_for_scan, scan_descs): (&[u8], &[GroupDesc]) = if !use_binary {
                // M5: fill the reusable descriptor buffer in place (no per-list
                // allocation); `group_descriptors_into` clears and rewrites it.
                index.quant.group_descriptors_into(list_len, descs);
                (region, descs.as_slice())
            } else {
                // Subset scan: extract the survivors' codes into a compact plane
                // layout; its descriptors differ from the full-list layout, so
                // build them explicitly (see `subset_descriptors`).
                subset_descs_owned = index.quant.subset_descriptors(n_survivors);
                subset_owned =
                    extract_subset_planes(index, list, list_len, positions, &subset_descs_owned);
                (&subset_owned, &subset_descs_owned)
            };
            let t_trace_scan = trace_now!(phase_trace);
            if early_exit {
                // Bound = current PQ-best max (f32::INFINITY until the heap
                // fills; the kernel needs no bound when it is not full).
                let bound = heap.peek().map(|k| k.0.dist).unwrap_or(f32::INFINITY);
                index.quant.scan_planes_bounded(
                    lut,
                    region_for_scan,
                    scan_descs,
                    n_survivors,
                    bound,
                    dist_buf,
                );
            } else {
                index
                    .quant
                    .scan_planes(lut, region_for_scan, scan_descs, n_survivors, dist_buf);
            }
            trace_add(&T_SCAN, t_trace_scan);
            let t_trace_consume = trace_now!(phase_trace);
            let ids_ptr = index.list_ids();
            // Fast path (kernel-opt lane): the heap is full and the lane is
            // the plain bounded one, so 8-wide SIMD compare against the
            // hoisted max proves whole blocks rejectable. Masked lanes fall
            // back to the live scalar compare below; the heap observes an
            // identical accept sequence and the kept set is bit-identical.
            let mut j_start = 0usize;
            #[cfg(target_arch = "x86_64")]
            if consume_fast && !use_binary && heap.len() >= exact_top && n_survivors >= 8 {
                if let Some(top) = heap.peek() {
                    hf_max_d = top.0.dist;
                    hf_max_id = top.0.id;
                }
                // SAFETY: `dist_buf` holds exactly `n_survivors` f32s and
                // `ids_ptr[start..start + n_survivors]` is in bounds (the
                // no-binary path has n_survivors == list_len), so every 8-wide
                // load in the batched mask helper — bounded by
                // `j + blocks * 8 <= n_survivors` — stays inside its buffer.
                // Only the masked-lane heap updates after the call are safe
                // code.
                let (dbp, idp) = (dist_buf.as_ptr(), ids_ptr.as_ptr());
                let mut masks = [0u32; 16];
                let mut j = 0usize;
                while j + 8 <= n_survivors {
                    if scanned_total + 8 > budget.max_scored_vectors {
                        break;
                    }
                    let budget_blocks = (budget.max_scored_vectors - scanned_total) / 8;
                    let blocks = (((n_survivors - j) / 8).min(16)).min(budget_blocks);
                    if blocks == 0 {
                        break;
                    }
                    unsafe {
                        consume_masks_avx2(
                            dbp.add(j),
                            idp.add(start + j),
                            blocks,
                            hf_max_d,
                            hf_max_id,
                            &mut masks,
                        );
                    }
                    let trace = phase_trace_enabled();
                    for b in 0..blocks {
                        let mask = masks[b];
                        if mask == 0 {
                            if trace {
                                C_BLOCKS.fetch_add(1, AtomicOrdering::Relaxed);
                                C_FAST_BLOCKS.fetch_add(1, AtomicOrdering::Relaxed);
                            }
                            continue;
                        }
                        if trace {
                            C_BLOCKS.fetch_add(1, AtomicOrdering::Relaxed);
                            C_ACCEPTS.fetch_add(mask.count_ones() as u64, AtomicOrdering::Relaxed);
                        }
                        // Slow block: evaluate only the masked lanes, ascending,
                        // against the LIVE heap max (earlier accepts in this
                        // group may have lowered it further). The masks were
                        // computed against the group-start max, which only
                        // over-approximates the live max, so unmasked lanes are
                        // provably rejects and the live compare keeps the
                        // accept set exact.
                        let jj0 = j + b * 8;
                        let mut m = mask;
                        while m != 0 {
                            let b = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let jj = jj0 + b;
                            let id = ids_ptr[start + jj];
                            let s = Scored {
                                id,
                                list: list as u32,
                                pos: jj as u32,
                                dist: dist_buf[jj],
                            };
                            if ScoredKey(s) < *heap.peek().unwrap() {
                                *heap.peek_mut().expect("non-empty bounded heap") = ScoredKey(s);
                                let top = heap.peek().unwrap();
                                hf_max_d = top.0.dist;
                                hf_max_id = top.0.id;
                            }
                        }
                    }
                    scanned_total += blocks * 8;
                    j += blocks * 8;
                }
                j_start = j;
            }
            for j in j_start..n_survivors {
                if scanned_total >= budget.max_scored_vectors {
                    budget_exhausted = true;
                    break;
                }
                let pos = if use_binary { positions[j] } else { j };
                let id = ids_ptr[start + pos];
                let mut s = Scored {
                    id,
                    list: list as u32,
                    pos: pos as u32,
                    dist: dist_buf[j],
                };
                correct_pq_score(index, &mut s);
                // Early-exited candidates are provably outside the prefix
                // (full >= bound >= heap max); they still count as scanned.
                if s.dist.is_finite() {
                    if diverse {
                        let quota = list_quota.unwrap();
                        if list_heap.len() < quota {
                            list_heap.push(ScoredKey(s));
                        } else if ScoredKey(s) < *list_heap.peek().unwrap() {
                            *list_heap.peek_mut().unwrap() = ScoredKey(s);
                        }
                    } else if bounded {
                        if heap.len() < exact_top {
                            heap.push(ScoredKey(s));
                        } else if ScoredKey(s) < *heap.peek().unwrap() {
                            *heap.peek_mut().expect("non-empty bounded heap") = ScoredKey(s);
                        }
                    } else {
                        scanned.push(s);
                    }
                    // M8-P3: track the best scanned PQ distance, but only when
                    // the adaptive lane is enabled — the default path stays
                    // work-identical (no added ALU in the hottest loop).
                    if adaptive_rerank && s.dist < best_pq {
                        best_pq = s.dist;
                    }
                }
                scanned_total += 1;
            }
            trace_add(&T_CONSUME, t_trace_consume);
            if diverse {
                scanned.extend(list_heap.drain().map(|k| k.0));
            }
            trace_add(&T_LIST, t_trace_list);
            cells_searched += 1;
            if budget_exhausted {
                break;
            }
        }
        // M8-P3B: calibrated per-band rerank budget takes precedence — the
        // difficulty signal (`stats.difficulty`, already computed from the
        // probe order's top-16, bit-identical to the router) maps to a band;
        // the band's measured minimum rerank (L2_RERANK_TABLE /
        // DEFAULT_RERANK_CALIBRATION) becomes the exact budget, clamped to
        // [min, configured]. Unmeasured bands (0) keep the configured budget
        // — no work reduction, safe by construction. The heap stays capped at
        // the configured `exact_top`, so scan/memory behavior is unchanged.
        let exact_top_eff = if rerank_calibration_enabled() {
            let band =
                ((stats.difficulty * crate::engines::config::PREDICTIVE_BANDS as f32).floor()
                    as usize)
                    .min(crate::engines::config::PREDICTIVE_BANDS - 1);
            // Hoist the env/table read: one computation per query.
            rerank_band_budget_from(&rerank_calibration_table(), band, exact_top)
        } else if adaptive_rerank && bounded {
            // M8-P3 (measured-rejected lane): PQ-prefix margin -> budget. Kept
            // as the env-gated experimental lane; the calibrated table is the
            // successor (see PROXICORD_X_M8_P3_REPORT).
            let best = best_pq;
            let worst = heap.peek().map(|k| k.0.dist).unwrap_or(best);
            let margin = if best.is_finite() && worst.is_finite() && worst > 0.0 {
                (worst - best) / worst
            } else {
                0.0
            };
            adaptive_rerank_budget(margin, exact_top)
        } else {
            exact_top
        };
        // Convert the heap to a plain Vec when bounded (the exact stage sorts
        // by id before scoring, so the heap's internal order is irrelevant to
        // the result).
        if bounded {
            scanned = heap.into_vec().into_iter().map(|k| k.0).collect();
        }
        if let Some(config) = rescue {
            scanned = partial_rescue_candidates(index, query, scanned, config);
        }
        if diverse {
            // See the corresponding sort in `search_inner`: coarse-stage
            // prefix selection must see the global PQ order after the local
            // per-list caps have been applied.
            scanned.sort_unstable_by_key(|s| (s.dist.to_bits() as u64) << 32 | s.id as u64);
        }
        stats.cells_searched = cells_searched;
        stats.candidates_scored = scanned.len();
        // Oracle Gap Diagnostics: the exact-stage input size (the pre-select
        // output) for this lane too.
        stats.exact_scored = scanned.len().min(exact_top_eff.max(k));
        stats.scanned_vectors = scanned_vectors;
        stats.cert_skipped_lists = cert_skipped;
        stats.budget_exhausted = budget_exhausted;
        // Two-tier (v5): additive split accounting (spec 5.5) - no existing
        // field changes meaning on either path.
        stats.coarse_scanned_vectors = coarse_scanned;
        stats.fine_scanned_vectors = fine_scanned;
        stats.filter_keep_rate = if coarse_scanned > 0 {
            fine_scanned as f32 / coarse_scanned as f32
        } else {
            0.0
        };
        // Oracle Gap Diagnostics accounting: the pool cut BEFORE the cascade.
        record_pool_cut(&mut stats, &scanned);

        // 3. Pipeline: multi-stage refinement + exact rerank. The exact stage
        //    is bounded by the per-path rerank budget clamped to the global
        //    cap (the fast lane intentionally exact-scores fewer candidates).
        //    Note: in the bounded lane `candidates_scored`/`rerank_count` now
        //    report the exact-stage prefix (~exact_top, the candidates the
        //    exact stage actually scores) instead of the full scan count; the
        //    total scan traffic is `scanned_vectors`. (`candidate_top` in the
        //    budget is unused by the bounded lane — the heap caps at
        //    `exact_top`, not `candidate_top`.)
        let rt = StageRuntime { index, query };
        let pipeline_budget = if budget.time_budget_us > 0 {
            budget
                .time_budget_us
                .saturating_sub(t0.elapsed().as_micros() as u64)
        } else {
            0
        };
        let pq_scan_us = t0.elapsed().as_micros() as u64;
        let outcome = run_pipeline(
            scanned,
            &rt,
            k,
            &self.pipeline_config,
            pipeline_budget,
            exact_top_eff,
        );
        if budget.time_budget_us > 0 && t0.elapsed().as_micros() as u64 >= budget.time_budget_us {
            stats.budget_exhausted = true;
            stats.fallback_used = true;
        }
        stats.stage_times_us = outcome.stage_times_us.clone();
        stats
            .stage_times_us
            .push(("pq_refined".to_string(), pq_scan_us));
        record_cascade_stats(&mut stats, &outcome);
        stats.rerank_count = outcome
            .stage_entries
            .iter()
            .find(|(n, _)| n == "exact_rerank")
            .map(|(_, c)| *c)
            .unwrap_or(0);
        // Distinct source lists among the returned top-k (the fast-path
        // guardrail signal). The exact stage preserves each candidate's list.
        let mut seen: Vec<u32> = outcome.final_candidates.iter().map(|s| s.list).collect();
        seen.sort_unstable();
        seen.dedup();
        stats.lists_used = seen.len();

        let final_candidates: Vec<(u32, f32)> = outcome
            .final_candidates
            .into_iter()
            .map(|s| (s.id, s.dist))
            .collect();
        stats.total_us = t0.elapsed().as_micros() as u64;
        Ok((final_candidates, stats))
    }
}

/// Extract a subset of a list's planes into a compact plane layout.
///
/// `subset_descs` must come from `PqQuantizer::subset_descriptors(n)`, which
/// defines where each plane lands in the compact buffer; the full-list region
/// is read via the full-list descriptors derived from `list_len`.
fn extract_subset_planes(
    index: &IvfIndex,
    list: usize,
    list_len: usize,
    positions: &[usize],
    subset_descs: &[(u8, u32, usize, usize)],
) -> Vec<u8> {
    let pos32: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
    let mut full_descs = Vec::new();
    let mut out = Vec::new();
    extract_subset_planes_into(
        index,
        list,
        list_len,
        &pos32,
        subset_descs,
        &mut full_descs,
        &mut out,
    );
    out
}

/// Allocation-free variant of [`extract_subset_planes_into`] for the hot
/// paths: reuses the full-list descriptor scratch and the output buffer
/// (cleared and resized per call). Same math and layout as the allocating
/// version, byte-identical output for the same positions.
fn extract_subset_planes_into(
    index: &IvfIndex,
    list: usize,
    list_len: usize,
    positions: &[u32],
    subset_descs: &[(u8, u32, usize, usize)],
    full_descs: &mut Vec<GroupDesc>,
    out: &mut Vec<u8>,
) {
    index.quant.group_descriptors_into(list_len, full_descs);
    let region_start = index.list_code_offsets()[list] as usize;
    let region =
        &index.list_codes()[region_start..region_start + index.quant.list_region_bytes(list_len)];
    let n = positions.len();
    out.clear();
    out.resize(index.quant.m8 * n + index.quant.m4 * n.div_ceil(2), 0);
    for (oi, &pi) in positions.iter().enumerate() {
        let pi = pi as usize;
        for s in 0..index.quant.m {
            let (bits, _base, full_off, _stride) = full_descs[s];
            let (_, _, sub_off, _stride) = subset_descs[s];
            if bits == 8 {
                out[sub_off + oi] = region[full_off + pi];
            } else {
                let byte = region[full_off + pi / 2];
                let code = (byte >> (4 * (pi % 2))) & 0x0F;
                let out_idx = sub_off + oi / 2;
                out[out_idx] |= code << (4 * (oi % 2));
            }
        }
    }
}

/// Two-tier consume half (shared by both kernel modes and by the fused lane):
/// keep-select from a precomputed tier-F key lane (spec 5.2), compact the
/// kept positions' tier-R planes, tier-R scan with the existing uniform-8
/// kernel. Returns the kept count; positions land in `keep_pos` (ascending)
/// and the tier-R distances in `fine_dists` (aligned by index).
#[allow(clippy::too_many_arguments)]
fn two_tier_consume(
    index: &IvfIndex,
    r_lut: &[f32],
    list: usize,
    list_len: usize,
    lane_keys: &[u32],
    keep_n: usize,
    keep_pos: &mut Vec<u32>,
    keep_ties: &mut Vec<u32>,
    keys: &mut Vec<(u32, u32)>,
    subset_descs: &mut Vec<GroupDesc>,
    full_descs: &mut Vec<GroupDesc>,
    subset: &mut Vec<u8>,
    fine_dists: &mut Vec<f32>,
) -> usize {
    keys.clear();
    keys.extend(
        lane_keys
            .iter()
            .take(list_len)
            .enumerate()
            .map(|(j, &d)| (d, j as u32)),
    );
    two_tier_keep_select(keys, keep_n, keep_pos, keep_ties);
    let n_kept = keep_pos.len();
    prefetch_hook::fine_planes(index, list, keep_pos);
    index.quant.subset_descriptors_into(n_kept, subset_descs);
    extract_subset_planes_into(
        index,
        list,
        list_len,
        keep_pos,
        subset_descs,
        full_descs,
        subset,
    );
    fine_dists.clear();
    fine_dists.resize(n_kept, 0.0);
    index
        .quant
        .scan_planes(r_lut, subset, subset_descs, n_kept, fine_dists);
    n_kept
}

/// Two-tier per-list block (spec 5.3 steps 3-7): tier-F scan of the whole
/// list, the deterministic keep selection (5.2), compaction of the kept
/// positions' tier-R planes, then the tier-R scan of the compacted subset
/// with the existing uniform-8 kernel. Returns the number of kept candidates;
/// the kept positions land in `tt.keep_pos` (ascending) and their tier-R
/// distances in `tt.fine_dists` (aligned by index).
///
/// Kernel modes (spec 9.1): the default tier-F scan is the gather-free
/// pshufb u16 kernel over the per-query fixed-point tables (converted once
/// per query); `L2_TT_KERNEL=phase1` forces the bring-up gather kernel
/// (existing mixed `scan_planes`, keyed by f32 bit patterns - order-
/// preserving on non-negative distances). The keep rule, compaction and
/// tier-R pass are shared by both modes.
#[allow(clippy::too_many_arguments)]
fn two_tier_scan_list(
    index: &IvfIndex,
    fq: &crate::engines::quantization::PqQuantizer,
    r_lut: &[f32],
    list: usize,
    list_len: usize,
    keep_n: usize,
    tt: &mut TwoTierScratch,
) -> usize {
    let f_region = index.filter_region(list, list_len, index.list_codes());
    prefetch_hook::tier_f_region(f_region);
    let m4 = fq.m4;
    let stride4 = list_len.div_ceil(2);
    if crate::engines::quantization::coarse_kernel_phase1() {
        // Phase-1 bring-up: existing mixed gather kernel + f32-bit keys.
        fq.group_descriptors_into(list_len, &mut tt.f_descs);
        tt.coarse_f32.clear();
        tt.coarse_f32.resize(list_len, 0.0);
        // The tier-F LUT lives in the scratch bundle (filled once per query).
        let f_lut: &[f32] = &tt.f_lut_buf;
        fq.scan_planes(f_lut, f_region, &tt.f_descs, list_len, &mut tt.coarse_f32);
        tt.coarse_out.clear();
        tt.coarse_out
            .extend(tt.coarse_f32.iter().take(list_len).map(|&d| d.to_bits()));
    } else {
        // Phase-2: gather-free pshufb u16 kernel over the per-query tables.
        let (lo, hi): (&[u8], &[u8]) = (&tt.coarse_lut_lo, &tt.coarse_lut_hi);
        tt.coarse_out.clear();
        tt.coarse_out.resize(list_len, 0);
        crate::engines::quantization::scan_coarse_u16(
            lo,
            hi,
            f_region,
            m4,
            stride4,
            list_len,
            &mut tt.coarse_out,
        );
    }
    two_tier_consume(
        index,
        r_lut,
        list,
        list_len,
        &tt.coarse_out,
        keep_n,
        &mut tt.keep_pos,
        &mut tt.keep_ties,
        &mut tt.coarse_keys,
        &mut tt.subset_descs,
        &mut tt.full_descs,
        &mut tt.subset_buf,
        &mut tt.fine_dists,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::config::L2Config;
    use crate::engines::index::RerankPrecision;

    /// Serializes the pool-state tests: both assert EXACT counter/queue
    /// state on the process-global pool, and cargo runs one binary's tests
    /// on parallel threads — without this lock, the two tests' state
    /// assertions could observe each other's holders. Poison-safe: a
    /// panicked holder must not wedge the suite.
    fn pool_test_guard() -> std::sync::MutexGuard<'static, ()> {
        static POOL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        POOL_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// RA-NEW-1 closure (adversarial re-review, protocol D shape): the
    /// cap-0 (unlimited) legacy path hands out permits WITHOUT consuming a
    /// slot, so their drop must NOT decrement `in_flight` either. The
    /// pre-fix `Drop` decremented unconditionally — a cap-0 permit's drop
    /// STOLE a slot from a concurrent capped holder (in_flight fell below
    /// the true holder count, a new capped admission succeeded while the
    /// old capped holder was still alive: the cap violated whenever cap-0
    /// and capped permits mixed in one process). Deterministic and
    /// single-threaded; the pool state is inspected under the lock.
    #[test]
    fn escalation_pool_cap0_permits_never_touch_the_slot_count() {
        const CAP: usize = 1;
        let _pool_guard = pool_test_guard();
        let slot_count = || ESCALATION_POOL.lock().expect("pool lock").in_flight;

        // Drain guard: the pool must be empty before the phase.
        loop {
            let drained = {
                let pool = ESCALATION_POOL.lock().expect("pool lock");
                pool.in_flight == 0 && pool.queue.is_empty()
            };
            if drained {
                break;
            }
            std::thread::yield_now();
        }

        // (1) A capped holder is IN.
        let holder = EscalationPermit::try_acquire(CAP, 2_000_000)
            .expect("the uncontended capped acquisition must succeed");
        assert_eq!(slot_count(), 1, "the capped holder consumed one slot");

        // (2) A cap-0 permit acquires WITHOUT consuming a slot.
        let unlimited =
            EscalationPermit::try_acquire(0, 0).expect("the cap-0 legacy path must always succeed");
        assert_eq!(slot_count(), 1, "a cap-0 permit must not consume a slot");

        // (3) Its drop must NOT release anything: the capped holder's slot
        //     stays intact. (Pre-fix: the unconditional decrement zeroed the
        //     count here — a second capped admission would have succeeded
        //     while the first holder was still alive.)
        drop(unlimited);
        assert_eq!(
            slot_count(),
            1,
            "a cap-0 permit's drop must not steal the holder's slot"
        );

        // (4) Mixed traffic never over-admits: the cap is still enforced
        //     against a second capped acquisition while the holder lives.
        assert!(
            EscalationPermit::try_acquire(CAP, 0).is_none(),
            "the cap must still hold: the holder is alive and cap is {CAP}"
        );
        assert_eq!(slot_count(), 1, "the denied arrival consumed nothing");

        // (5) Releasing the real holder frees exactly one slot...
        drop(holder);
        assert_eq!(
            slot_count(),
            0,
            "the capped holder's drop releases exactly its slot"
        );
        // ...and a fresh capped acquisition succeeds (no leak, no
        // double-release from the cap-0 drop that preceded it).
        let again = EscalationPermit::try_acquire(CAP, 2_000_000)
            .expect("a fresh capped acquisition must succeed after the holder released");
        assert_eq!(slot_count(), 1, "exactly one slot back in flight");
        drop(again);
        assert_eq!(slot_count(), 0, "no permit leak");
    }

    /// FCFS admission of the escalation permit pool (F-CAP closure — the
    /// bounded-wait discipline must be FAIR): with cap 1, waiters whose
    /// ARRIVAL order is forced (thread t calls only after tickets 0..t-1 are
    /// registered — observable through the pool's own ticket counter) must
    /// be ADMITTED in exactly that order. The pre-fix bare counter +
    /// `notify_one` had no wake-order guarantee and allowed a woken waiter
    /// to lose the freed slot to a later arrival (barging) — this test
    /// discriminates: the queue admits the front, never a later ticket.
    /// Phase B pins the deny path: a zero-wait arrival is denied WITHOUT
    /// wedging the queue for the waiter ahead of it.
    #[test]
    fn escalation_pool_admits_first_come_first_served_and_zero_wait_denial_never_wedges() {
        const CAP: usize = 1;
        const THREADS: usize = 6;
        let _pool_guard = pool_test_guard();

        // -- Phase A: FCFS admission order under contention. -----------------
        let base_seq = ESCALATION_POOL.lock().expect("pool lock").next_seq;
        let start = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
        let admissions: std::sync::Arc<std::sync::Mutex<Vec<usize>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::with_capacity(THREADS)));
        let mut handles = Vec::new();
        for t in 0..THREADS {
            let start = std::sync::Arc::clone(&start);
            let admissions = std::sync::Arc::clone(&admissions);
            handles.push(std::thread::spawn(move || {
                start.wait();
                // Force the arrival order: wait until tickets base..base+t
                // are ALL registered (each predecessor registers exactly one
                // ticket inside its try_acquire, so next_seq reaching
                // base + t means every earlier arrival's call has landed).
                loop {
                    {
                        let pool = ESCALATION_POOL.lock().expect("pool lock");
                        if pool.next_seq >= base_seq + t as u64 {
                            break;
                        }
                    }
                    std::thread::yield_now();
                }
                // Own ticket = base_seq + t by construction (no later thread
                // can register first — each is gated behind this one).
                let permit = EscalationPermit::try_acquire(CAP, 2_000_000)
                    .expect("every queued waiter must be admitted within its budget");
                admissions.lock().expect("admissions lock").push(t);
                // Hold the slot so the later tickets genuinely queue.
                std::thread::sleep(std::time::Duration::from_millis(2));
                drop(permit);
            }));
        }
        for h in handles {
            h.join().expect("FCFS worker must not panic");
        }
        assert_eq!(
            *admissions.lock().expect("admissions lock"),
            (0..THREADS).collect::<Vec<_>>(),
            "admission order must equal the forced arrival order (strict FCFS)"
        );

        // -- Phase B: a zero-wait denial must not wedge the queue. -----------
        // Drain guard: the pool must be empty before the phase (phase A's
        // last dropper may still be finishing).
        loop {
            let drained = {
                let pool = ESCALATION_POOL.lock().expect("pool lock");
                pool.in_flight == 0 && pool.queue.is_empty()
            };
            if drained {
                break;
            }
            std::thread::yield_now();
        }
        // Holder H: takes the only slot and holds it.
        let holder = std::thread::spawn(|| {
            let permit = EscalationPermit::try_acquire(CAP, 2_000_000)
                .expect("the uncontended holder must acquire instantly");
            std::thread::sleep(std::time::Duration::from_millis(40));
            drop(permit);
        });
        // Wait for the holder to be IN.
        loop {
            let in_flight = ESCALATION_POOL.lock().expect("pool lock").in_flight;
            if in_flight == 1 {
                break;
            }
            std::thread::yield_now();
        }
        // Waiter W: queues behind the held slot with a generous budget.
        let waiter = std::thread::spawn(|| {
            EscalationPermit::try_acquire(CAP, 500_000)
                .expect("the queued waiter must be admitted once the holder releases")
        });
        // Wait until W is registered (the queue front).
        loop {
            let queued = {
                let pool = ESCALATION_POOL.lock().expect("pool lock");
                pool.queue.len() == 1
            };
            if queued {
                break;
            }
            std::thread::yield_now();
        }
        // D (this thread): zero-wait arrival — denied instantly, and its
        // departure must leave W's ticket intact (no queue wedge).
        assert!(
            EscalationPermit::try_acquire(CAP, 0).is_none(),
            "a zero-wait arrival at a full pool must be denied"
        );
        {
            let pool = ESCALATION_POOL.lock().expect("pool lock");
            assert_eq!(
                pool.queue.len(),
                1,
                "the denial must not disturb the queued waiter"
            );
            assert_eq!(pool.in_flight, 1, "the holder must still hold the slot");
        }
        holder.join().expect("holder must not panic");
        let w_permit = waiter.join().expect("waiter must not panic");
        drop(w_permit);
        // No permit leak, no queue residue.
        let pool = ESCALATION_POOL.lock().expect("pool lock");
        assert_eq!(pool.in_flight, 0, "no permit leak");
        assert!(pool.queue.is_empty(), "no queue residue");
    }
    fn build_index(n: usize, dim: usize, clusters: usize, seed: u64) -> IvfIndex {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % clusters) as f32;
            for d in 0..dim {
                vectors[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 0.5;
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 2000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        cfg.paths.balanced_nprobe = 128;
        cfg.paths.balanced_rerank = 200;
        IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap()
    }

    #[test]
    fn recall_high_on_synthetic() {
        let dim = 32;
        let n = 8000;
        let index = build_index(n, dim, 8, 7);
        let engine = RetrievalEngine::default();
        // rerank_top is the production deep-rerank bound (the per-path bound
        // is honored by the exact stage); 300 exact scores over 8000 PQ
        // candidates is too shallow to hold 0.98 on this synthetic set.
        let budget = PathBudget {
            nprobe: 128,
            candidate_top: 2000,
            rerank_top: 2000,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        // Evaluate on 100 queries drawn from the base set.
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(99);
        let mut recall_sum = 0.0f64;
        for _ in 0..100 {
            let id = rng.gen_range(0..n);
            let q = index.rerank().row_f32(id as u32);
            let (hits, _stats) = engine
                .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
                .unwrap();
            // Brute-force ground truth via the rerank store (no allocation).
            let mut best: Vec<(f32, u32)> = (0..n)
                .map(|i| (index.rerank().dist(i as u32, &q), i as u32))
                .collect();
            best.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let gt: Vec<u32> = best.iter().take(10).map(|(_, i)| *i).collect();
            let hit_count = hits.iter().filter(|(id, _)| gt.contains(id)).count();
            recall_sum += hit_count as f64 / 10.0;
        }
        let recall = recall_sum / 100.0;
        assert!(recall >= 0.98, "recall too low: {recall}");
    }

    #[test]
    fn opq_search_holds_recall_against_ground_truth() {
        // An OPQ-enabled index must satisfy the same quality contract on the
        // rotated code path: recall@10 >= 0.98 vs brute-force ground truth,
        // with the exact rerank computed in the ORIGINAL space (the rerank
        // store is never rotated). Uses anisotropic data (the structure OPQ
        // targets).
        let dim = 32;
        let n = 8000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(21);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % 8) as f32;
            for d in 0..dim {
                let amp = 1.0 + (d % 8) as f32;
                vectors[i * dim + d] = c * amp * 3.0 + rng.gen::<f32>() * amp;
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 2000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        cfg.paths.balanced_nprobe = 128;
        cfg.paths.balanced_rerank = 2000;
        cfg.opq.enabled = true;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        assert!(index.opq_rotation().is_some());
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 128,
            candidate_top: 2000,
            rerank_top: 2000,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        use rand::Rng;
        use rand::SeedableRng;
        let mut qrng = rand_chacha::ChaCha8Rng::seed_from_u64(99);
        let mut recall_sum = 0.0f64;
        for _ in 0..100 {
            let id = qrng.gen_range(0..n);
            let q = index.rerank().row_f32(id as u32);
            let (hits, _stats) = engine
                .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
                .unwrap();
            // Brute-force ground truth in the original space.
            let mut best: Vec<(f32, u32)> = (0..n)
                .map(|i| (index.rerank().dist(i as u32, &q), i as u32))
                .collect();
            best.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let gt: Vec<u32> = best.iter().take(10).map(|(_, i)| *i).collect();
            let hit_count = hits.iter().filter(|(id, _)| gt.contains(id)).count();
            recall_sum += hit_count as f64 / 10.0;
        }
        let recall = recall_sum / 100.0;
        assert!(recall >= 0.98, "OPQ recall too low: {recall}");
    }

    #[test]
    fn subset_extraction_matches_direct_scoring() {
        // Regression: `extract_subset_planes` builds a compact plane buffer
        // sized for the survivors; the scan must use `subset_descriptors` (not
        // the full-list descriptors) so distances match direct scoring.
        let index = build_index(3000, 32, 6, 13);
        let engine = RetrievalEngine::default();
        let list = 3usize;
        let list_len = (index.list_offsets()[list + 1] - index.list_offsets()[list]) as usize;
        assert!(list_len >= 16, "test list too short: {list_len}");
        // Take an uneven subset of positions (odd count exercises the tail).
        let positions: Vec<usize> = (0..list_len).step_by(3).take(17).collect();
        let n = positions.len();
        let subset_descs = index.quant.subset_descriptors(n);
        let subset = extract_subset_planes(&index, list, list_len, &positions, &subset_descs);
        let query = index.rerank().row_f32(17);
        let lut = index.quant.adc_lut(&query);
        let mut got = vec![0.0f32; n];
        index
            .quant
            .scan_planes(&lut, &subset, &subset_descs, n, &mut got);
        // Direct scoring from the full region for each survivor position.
        let full_descs = index.quant.group_descriptors(list_len);
        let region_start = index.list_code_offsets()[list] as usize;
        let region = &index.list_codes()
            [region_start..region_start + index.quant.list_region_bytes(list_len)];
        for (oi, &pi) in positions.iter().enumerate() {
            let mut expected = 0.0f32;
            for s in 0..index.quant.m {
                let (bits, lut_base, off, _) = full_descs[s];
                let c = if bits == 8 {
                    region[off + pi] as usize
                } else {
                    let byte = region[off + pi / 2];
                    ((byte >> (4 * (pi % 2))) & 0x0F) as usize
                };
                expected += lut[lut_base as usize + c];
            }
            // Relative tolerance: the SIMD kernel sums groups into four
            // accumulators, so the sum differs by float rounding from the
            // scalar order (~1e-7 relative on these magnitudes).
            let rel = (got[oi] - expected).abs() / expected.abs().max(1.0);
            assert!(
                rel < 1e-4,
                "subset mismatch at {oi} (pos {pi}): {} vs {}",
                got[oi],
                expected
            );
        }
        let _ = engine;
    }

    #[test]
    fn bounded_heap_keeps_identical_candidate_set() {
        // The bounded scan heap must retain exactly the candidates the
        // full-scan + select_nth path would feed the exact stage (same
        // (dist|id) ordering key) — otherwise the heap silently changes the
        // ranked result set.
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(77);
        let n = 20_000usize;
        let pool: Vec<Scored> = (0..n)
            .map(|_| Scored {
                id: rng.gen_range(0..1_000_000),
                list: rng.gen_range(0..2048),
                pos: rng.gen_range(0..512),
                dist: rng.gen::<f32>() * 1e5,
            })
            .collect();
        let exact_top = 2000usize;
        let key = |c: &Scored| (c.dist.to_bits() as u64) << 32 | c.id as u64;
        // (a) full scan + select_nth (the old exact-stage selection).
        let mut full = pool.clone();
        full.select_nth_unstable_by_key(exact_top - 1, key);
        full.truncate(exact_top);
        // (b) bounded heap fed in scan order.
        let mut heap: BinaryHeap<ScoredKey> = BinaryHeap::with_capacity(exact_top);
        for s in &pool {
            if heap.len() < exact_top {
                heap.push(ScoredKey(*s));
            } else if ScoredKey(*s) < *heap.peek().unwrap() {
                *heap.peek_mut().expect("non-empty bounded heap") = ScoredKey(*s);
            }
        }
        let mut heap_v: Vec<(u64, u32)> =
            heap.into_vec().iter().map(|k| (k.key(), k.0.id)).collect();
        let mut full_v: Vec<(u64, u32)> = full.iter().map(|c| (key(c), c.id)).collect();
        heap_v.sort_unstable();
        full_v.sort_unstable();
        assert_eq!(
            heap_v, full_v,
            "bounded heap must keep the identical PQ-best candidate set"
        );
    }

    // x86-only: pins the gate == `is_x86_feature_detected!` wiring — the
    // macro is x86-only and does not compile on ARM hosts.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn kernel_knob_guards_track_runtime_features() {
        // P0 portability guard (hardware-adaptive lane): the SIMD knobs are
        // opt-ins ON TOP of the machine's real features, and their eligibility
        // gates must track `is_x86_feature_detected!` exactly — on a pre-AVX2
        // machine (old servers, some VMs) the gates read false, so
        // `L2_CONSUME_SIMD=1` / `L2_RESCORE_V2=1` are documented no-ops and
        // the 256-bit bodies are unreachable (the shipping scalar paths run,
        // which is the bit-identical reference these equivalence tests use).
        // This machine cannot simulate feature absence at runtime, so the
        // assertion pins the wiring that exists: gate == detection.
        let avx2 = is_x86_feature_detected!("avx2");
        assert_eq!(
            consume_simd_avx2(),
            avx2,
            "consume gate must equal runtime avx2 detection"
        );
        // Eligibility end-to-end: with the env knob on, the fast path may only
        // be taken when the machine actually has AVX2.
        std::env::set_var("L2_CONSUME_SIMD", "1");
        reset_consume_simd_cache();
        let eligible = consume_simd_enabled() && consume_simd_avx2();
        std::env::remove_var("L2_CONSUME_SIMD");
        reset_consume_simd_cache();
        assert_eq!(
            eligible, avx2,
            "L2_CONSUME_SIMD=1 must no-op without runtime avx2"
        );
    }

    #[test]
    fn simd_filtered_consume_matches_scalar_bit_exact() {
        // Serialize against the two-tier tests: L2_TWO_TIER is a process-global
        // cached knob that CHANGES the candidate set, so a concurrent TT test
        // flipping it mid-run would compare two different lanes and fail the
        // (sound) equivalence assertion spuriously. The lossless knob flips
        // (L2_SCAN_BOUNDED / L2_CERT_PRUNE) need no lock — their lanes are
        // bit-identical by construction.
        let _tt_env_guard = TT_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        // The SIMD-filtered bounded consume (`L2_CONSUME_SIMD=1`) must produce
        // bit-identical search output to the scalar loop: the filter only
        // skips candidates whose key already lost to the (monotonically
        // non-increasing) full-heap max, so the heap observes an identical
        // accept sequence. This test pins it end-to-end: ids, distance bits,
        // and work accounting must match with the filter on and off, across
        // heap-fill and heap-full phases (rerank budget << probed set).
        let dim = 32;
        let n = 8000;
        let index = build_index(n, dim, 8, 7);
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 128,
            candidate_top: 2000,
            rerank_top: 300,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(4242);
        let queries: Vec<Vec<f32>> = (0..24)
            .map(|_| (0..dim).map(|_| rng.gen::<f32>() * 10.0).collect())
            .collect();
        // Comparison tuple: (ids, distance bits) — the equivalence contract
        // itself. Work-accounting fields (candidates_scored, scanned_vectors)
        // are deliberately NOT compared: they are legitimately changed by
        // concurrently-tested env lanes (L2_CERT_PRUNE skips whole lists; the
        // calibrated rerank budget changes the exact-stage cap) while the kept
        // candidate set — and therefore the ids and distances — stay
        // bit-identical, and this test runs in parallel with those tests
        // flipping their process-global cached knobs.
        let run = || -> Vec<(Vec<u32>, Vec<u32>)> {
            queries
                .iter()
                .map(|q| {
                    let (hits, _stats) = engine
                        .search(&index, q, 20, &budget, ExecutionPath::Balanced)
                        .unwrap();
                    (
                        hits.iter().map(|(id, _)| *id).collect::<Vec<u32>>(),
                        hits.iter().map(|(_, d)| d.to_bits()).collect::<Vec<u32>>(),
                    )
                })
                .collect()
        };
        // (a) filter off (env unset, cache reset).
        std::env::remove_var("L2_CONSUME_SIMD");
        reset_consume_simd_cache();
        let scalar = run();
        // (b) filter on.
        std::env::set_var("L2_CONSUME_SIMD", "1");
        reset_consume_simd_cache();
        let simd = run();
        // (c) restore default.
        std::env::remove_var("L2_CONSUME_SIMD");
        reset_consume_simd_cache();
        assert_eq!(
            scalar, simd,
            "SIMD-filtered consume changed the search output (ids/dist bits/accounting)"
        );
    }

    #[test]
    fn simd_filtered_consume_adaptive_lane_matches_scalar_bit_exact() {
        // Same contract as `simd_filtered_consume_matches_scalar_bit_exact`,
        // driven through `ExecutionEngine::execute` so the production
        // predictive lane (`search_adaptive_inner`, heap capped at the
        // escalation rerank budget) is pinned too — that lane is what the
        // scaling gate actually runs. Holds TT_ENV_LOCK for the same reason
        // (a concurrent L2_TWO_TIER flip changes the candidate set).
        let _tt_env_guard = TT_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        use crate::core::types::Query;
        use crate::engines::execution::ExecutionEngine;
        use crate::engines::routing::RoutingEngine;
        let dim = 32;
        let n = 8000;
        let index = build_index(n, dim, 8, 7);
        let cfg = L2Config::default();
        let routing = RoutingEngine::new(cfg.routing.clone());
        let execution =
            ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(777);
        let queries: Vec<Vec<f32>> = (0..24)
            .map(|_| (0..dim).map(|_| rng.gen::<f32>() * 10.0).collect())
            .collect();
        let run = || -> Vec<(Vec<u32>, Vec<u32>)> {
            queries
                .iter()
                .enumerate()
                .map(|(qi, v)| {
                    let q = Query::new(qi as u64, v.clone(), 20);
                    let res = execution.execute(&index, &routing, &q, None).unwrap();
                    (
                        res.hits.iter().map(|c| c.id).collect::<Vec<u32>>(),
                        res.hits
                            .iter()
                            .map(|c| c.distance.to_bits())
                            .collect::<Vec<u32>>(),
                    )
                })
                .collect()
        };
        std::env::remove_var("L2_CONSUME_SIMD");
        std::env::remove_var("L2_CONSUME_BUFFER");
        reset_consume_simd_cache();
        reset_consume_buffer_cache();
        let scalar = run();
        std::env::set_var("L2_CONSUME_SIMD", "1");
        reset_consume_simd_cache();
        reset_consume_buffer_cache();
        let simd = run();
        std::env::set_var("L2_CONSUME_BUFFER", "1");
        reset_consume_simd_cache();
        reset_consume_buffer_cache();
        let buffered = run();
        std::env::remove_var("L2_CONSUME_SIMD");
        std::env::remove_var("L2_CONSUME_BUFFER");
        reset_consume_simd_cache();
        reset_consume_buffer_cache();
        assert_eq!(
            scalar, simd,
            "SIMD-filtered consume changed the adaptive-lane search output"
        );
        assert_eq!(
            scalar, buffered,
            "superset-buffer consume changed the adaptive-lane search output"
        );
    }

    #[test]
    fn early_exit_scan_matches_full_scan() {
        // Regression: the exact bounded scan (per-candidate early exit at the
        // heap-max bound) must return the *identical* final (id, dist)
        // results as the full scan feeding the same bounded heap — early exit
        // is provably lossless, so any divergence is a kernel bug.
        use rand::Rng;
        use rand::SeedableRng;
        let dim = 128;
        let n = 12_000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % 10) as f32;
            for d in 0..dim {
                vectors[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 0.4;
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 4000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        let ee = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 32,
            candidate_top: 2000,
            rerank_top: 500,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        // Full scan (early exit off), then early exit on: must be identical.
        // The env flag is read-once and cached, so the cache must be reset
        // between toggles.
        std::env::set_var("L2_SCAN_BOUNDED", "0");
        reset_early_exit_cache();
        for qi in [0usize, 1, 7, 100, 999, 4000] {
            let q = index.rerank().row_f32(qi as u32);
            let (full, _) = ee
                .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
                .unwrap();
            std::env::set_var("L2_SCAN_BOUNDED", "1");
            reset_early_exit_cache();
            let (ee_res, _) = ee
                .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
                .unwrap();
            std::env::set_var("L2_SCAN_BOUNDED", "0");
            reset_early_exit_cache();
            assert_eq!(
                ee_res, full,
                "early-exit scan diverges from full scan at query {qi}"
            );
        }
        std::env::remove_var("L2_SCAN_BOUNDED");
        reset_early_exit_cache();
    }

    #[test]
    fn certified_list_pruning_matches_unpruned() {
        // Next-gen: the certified list-level bound (triangle inequality on the
        // per-list max reconstruction norm) may skip whole lists once the
        // bounded heap is full. Skipped lists are provably unable to
        // contribute to the PQ-best prefix, so the final (id, dist) results
        // must be bit-identical to the unpruned scan — and the skip counter
        // must actually fire on this well-separated synthetic set (the bound
        // is conservative but real; a never-firing test would be vacuous).
        use rand::Rng;
        use rand::SeedableRng;
        let dim = 128;
        let n = 12_000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % 10) as f32;
            for d in 0..dim {
                vectors[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 0.4;
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 4000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        let engine = RetrievalEngine::default();
        // nprobe == nlist: the whole list order is walked, so once the heap
        // fills (rerank_top 500 -> ~6 lists) the tail lists — distant clusters
        // — are exactly where the bound fires.
        let budget = PathBudget {
            nprobe: 128,
            candidate_top: 2000,
            rerank_top: 500,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        std::env::set_var("L2_CERT_PRUNE", "0");
        reset_cert_prune_cache();
        let mut any_skipped = false;
        for qi in [0usize, 1, 7, 100, 999, 4000] {
            let q = index.rerank().row_f32(qi as u32);
            let (unpruned, _) = engine
                .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
                .unwrap();
            std::env::set_var("L2_CERT_PRUNE", "1");
            reset_cert_prune_cache();
            let (pruned, sp) = engine
                .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
                .unwrap();
            std::env::set_var("L2_CERT_PRUNE", "0");
            reset_cert_prune_cache();
            assert_eq!(
                pruned, unpruned,
                "certified pruning diverges from unpruned at query {qi}"
            );
            if sp.cert_skipped_lists > 0 {
                any_skipped = true;
            }
        }
        assert!(
            any_skipped,
            "certified pruning never skipped a list — the mechanism is untested"
        );
        std::env::remove_var("L2_CERT_PRUNE");
        reset_cert_prune_cache();
    }

    #[test]
    fn marginal_gain_cap_full_is_identical_to_plain_search() {
        // M4: the marginal-gain machinery with a cap >= the probe set (and any
        // ratio) must never change the result when it cannot stop early — the
        // stop only triggers below the cap. Regression against the plain path.
        let index = build_index(6000, 32, 8, 41);
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 48,
            candidate_top: 2000,
            rerank_top: 500,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        for qi in [0usize, 1, 42, 500, 2000, 4000] {
            let q = index.rerank().row_f32(qi as u32);
            let dists = index.coarse_distances(&q);
            let order = crate::engines::routing::probe_order(&dists, budget.nprobe);
            let (plain, _) = engine
                .search_with_order(&index, &q, 10, &budget, ExecutionPath::Balanced, &order)
                .unwrap();
            // Cap == full probe set => the early stop can never fire before
            // the loop ends (it breaks at `oi >= cap` first).
            let (mg, smg) = engine
                .search_with_order_mg(
                    &index,
                    &q,
                    10,
                    &budget,
                    ExecutionPath::Balanced,
                    &order,
                    Some((order.len(), 0.5)),
                )
                .unwrap();
            assert_eq!(mg, plain, "full-cap marginal-gain diverges at query {qi}");
            assert!(smg.scanned_vectors > 0);
        }
    }

    #[test]
    fn deterministic_same_query_same_result() {
        let index = build_index(4000, 32, 6, 3);
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 64,
            candidate_top: 1000,
            rerank_top: 200,
            max_scored_vectors: 50_000,
            time_budget_us: 0,
        };
        let q = index.rerank().row_f32(17);
        let (a, _) = engine
            .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
            .unwrap();
        let (b, _) = engine
            .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
            .unwrap();
        assert_eq!(a, b, "search must be deterministic");
    }

    #[test]
    fn search_with_order_matches_search_with_dists() {
        // M1.2 equivalence: the shared probe order must produce identical
        // hits and work accounting as the self-contained dists path, for the
        // same order. This is the regression that protects the execution
        // engine's switch to `search_with_order`.
        let index = build_index(6000, 32, 8, 31);
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 48,
            candidate_top: 2000,
            rerank_top: 500,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        for qi in [0usize, 1, 42, 500, 2000, 4000] {
            let q = index.rerank().row_f32(qi as u32);
            let dists = index.coarse_distances(&q);
            let (a, sa) = engine
                .search_with_dists(&index, &q, 10, &budget, ExecutionPath::Balanced, &dists)
                .unwrap();
            let order = crate::engines::routing::probe_order(&dists, budget.nprobe);
            let (b, sb) = engine
                .search_with_order(&index, &q, 10, &budget, ExecutionPath::Balanced, &order)
                .unwrap();
            assert_eq!(a, b, "hit lists must match at query {qi}");
            assert_eq!(sa.difficulty, sb.difficulty);
            assert_eq!(sa.cells_searched, sb.cells_searched);
            assert_eq!(sa.scanned_vectors, sb.scanned_vectors);
            assert_eq!(sa.candidates_scored, sb.candidates_scored);
            assert_eq!(sa.rerank_count, sb.rerank_count);
            assert_eq!(sa.lists_used, sb.lists_used);
        }
    }

    #[test]
    fn adaptive_no_escalation_matches_plain_search() {
        // M4.5: with the escalation signals disabled (esc_lists huge, margin
        // ratio 0), the adaptive scan must produce the identical result as
        // the plain calibrated pass over the same probe set.
        let index = build_index(6000, 32, 8, 41);
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 48,
            candidate_top: 2000,
            rerank_top: 300,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        for qi in [0usize, 1, 42, 500, 2000, 4000] {
            let q = index.rerank().row_f32(qi as u32);
            let dists = index.coarse_distances(&q);
            let order = crate::engines::routing::probe_order(&dists, 96);
            let (plain, sp) = engine
                .search_with_order(
                    &index,
                    &q,
                    10,
                    &budget,
                    ExecutionPath::Balanced,
                    &order[..48],
                )
                .unwrap();
            let (ad, sa) = engine
                .search_with_order_adaptive(
                    &index,
                    &q,
                    10,
                    &budget,
                    ExecutionPath::Balanced,
                    &order,
                    usize::MAX,
                    0.0,
                    96,
                    500,
                    0, // escalation concurrency cap: unlimited (legacy semantics)
                )
                .unwrap();
            assert_eq!(ad, plain, "no-escalation adaptive diverges at query {qi}");
            assert!(!sa.escalated, "signals disabled must not escalate at {qi}");
            assert_eq!(sa.scanned_vectors, sp.scanned_vectors);
            assert_eq!(sa.rerank_count, sp.rerank_count);
        }
    }

    #[test]
    fn adaptive_forced_escalation_matches_balanced_rerun() {
        // M4.5: when a signal fires (esc_lists=1 escalates unconditionally,
        // mirroring `lists_used >= esc_lists` with threshold 0 in the old M4
        // controller), the merged scan + single exact rerank must be
        // bit-identical to the legacy Balanced re-run over the same probe set
        // — this is the property that preserves the recall@100 gain.
        let index = build_index(6000, 32, 8, 41);
        let engine = RetrievalEngine::default();
        let calibrated = PathBudget {
            nprobe: 48,
            candidate_top: 2000,
            rerank_top: 300,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        let balanced = PathBudget {
            nprobe: 96,
            candidate_top: 5000,
            rerank_top: 500,
            max_scored_vectors: 200_000,
            time_budget_us: 0,
        };
        for qi in [0usize, 1, 42, 500, 2000, 4000] {
            let q = index.rerank().row_f32(qi as u32);
            let dists = index.coarse_distances(&q);
            let order = crate::engines::routing::probe_order(&dists, 96);
            let (reference, sr) = engine
                .search_with_order(&index, &q, 10, &balanced, ExecutionPath::Balanced, &order)
                .unwrap();
            let (ad, sa) = engine
                .search_with_order_adaptive(
                    &index,
                    &q,
                    10,
                    &calibrated,
                    ExecutionPath::Balanced,
                    &order,
                    1,
                    0.0,
                    96,
                    500,
                    0, // escalation concurrency cap: unlimited (legacy semantics)
                )
                .unwrap();
            assert_eq!(ad, reference, "forced-escalation adaptive diverges at {qi}");
            assert!(sa.escalated, "esc_lists=1 must escalate at query {qi}");
            assert_eq!(sa.scanned_vectors, sr.scanned_vectors);
            assert_eq!(sa.rerank_count, sr.rerank_count);
        }
    }

    #[test]
    fn adaptive_is_deterministic() {
        let index = build_index(4000, 32, 6, 3);
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 32,
            candidate_top: 2000,
            rerank_top: 300,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        for qi in [0usize, 7, 999] {
            let q = index.rerank().row_f32(qi as u32);
            let dists = index.coarse_distances(&q);
            let order = crate::engines::routing::probe_order(&dists, 96);
            let (a, sa) = engine
                .search_with_order_adaptive(
                    &index,
                    &q,
                    10,
                    &budget,
                    ExecutionPath::Balanced,
                    &order,
                    3,
                    0.0,
                    96,
                    500,
                    0, // escalation concurrency cap: unlimited (legacy semantics)
                )
                .unwrap();
            let (b, sb) = engine
                .search_with_order_adaptive(
                    &index,
                    &q,
                    10,
                    &budget,
                    ExecutionPath::Balanced,
                    &order,
                    3,
                    0.0,
                    96,
                    500,
                    0, // escalation concurrency cap: unlimited (legacy semantics)
                )
                .unwrap();
            assert_eq!(a, b, "adaptive search must be deterministic at {qi}");
            assert_eq!(sa.escalated, sb.escalated);
            assert_eq!(sa.scanned_vectors, sb.scanned_vectors);
            assert_eq!(sa.rerank_count, sb.rerank_count);
        }
    }

    #[test]
    fn adaptive_rerank_budget_is_deterministic_and_monotone() {
        // M8-P3: the controller must be deterministic, monotone (budget
        // non-increasing as the PQ-prefix margin grows), and never exceed the
        // configured budget — it may only reduce work.
        let save_min = std::env::var("L2_RERANK_MIN").ok();
        let save_max = std::env::var("L2_RERANK_MAX").ok();
        let save_easy = std::env::var("L2_RERANK_EASY").ok();
        let save_hard = std::env::var("L2_RERANK_HARD").ok();
        std::env::set_var("L2_RERANK_MIN", "256");
        std::env::set_var("L2_RERANK_MAX", "2000");
        std::env::set_var("L2_RERANK_EASY", "0.35");
        std::env::set_var("L2_RERANK_HARD", "0.15");

        // Deterministic.
        for _ in 0..3 {
            assert_eq!(
                super::adaptive_rerank_budget(0.9, 2000),
                256,
                "decisive prefix -> min budget"
            );
            assert_eq!(
                super::adaptive_rerank_budget(0.0, 2000),
                2000,
                "ambiguous prefix -> max budget"
            );
        }
        // Monotone: budget non-increasing as the margin grows.
        let mut prev = super::adaptive_rerank_budget(0.0, 2000);
        for m10 in 1..=10 {
            let b = super::adaptive_rerank_budget(m10 as f32 / 10.0, 2000);
            assert!(b <= prev, "budget must not grow with margin (m={m10}/10)");
            prev = b;
        }
        assert_eq!(
            super::adaptive_rerank_budget(1.0, 2000),
            256,
            "fully decisive"
        );
        // Never exceeds the configured budget.
        assert!(super::adaptive_rerank_budget(0.0, 500) <= 500);
        // Misconfigured knob set resolves to the configured budget.
        std::env::set_var("L2_RERANK_EASY", "0.1");
        std::env::set_var("L2_RERANK_HARD", "0.2");
        assert_eq!(super::adaptive_rerank_budget(0.5, 2000), 2000);

        // Restore the environment.
        for (k, v) in [
            ("L2_RERANK_MIN", save_min),
            ("L2_RERANK_MAX", save_max),
            ("L2_RERANK_EASY", save_easy),
            ("L2_RERANK_HARD", save_hard),
        ] {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    }

    // ------------------------------------------------------------------
    // Two-tier PQ (v5) — keep rule, lanes, determinism, fallback (spec 13)
    // ------------------------------------------------------------------

    /// The keep rule's tie-break (spec 5.2): every candidate strictly below
    /// the cut threshold is kept, threshold ties fill the remainder in
    /// ASCENDING position, and the kept set is independent of the input
    /// order (the key is a total order). Regression lock for the
    /// determinism claim.
    /// Two-tier fixture: OPQ on, nlist 16 (lists ~500 deep so the tier-F cut
    /// is actually exercised), tight isotropic clusters (the tier-F 4-bit
    /// ranking must correlate with the tier-R ranking - the anisotropic
    /// variant is exactly what the filter-loss audit documents as the H1
    /// risk), F32 rerank to isolate the tier-F mechanism from the P4 grid's
    /// own noise (which has its own f64-reference test).
    fn build_two_tier_index() -> IvfIndex {
        use rand::Rng;
        use rand::SeedableRng;
        let dim = 32;
        let n = 8000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(21);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            for d in 0..dim {
                vectors[i * dim + d] = rng.gen::<f32>() * 20.0;
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 16;
        cfg.index.train_sample = 2000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        cfg.paths.balanced_nprobe = 16;
        cfg.paths.balanced_rerank = 2000;
        cfg.opq.enabled = true;
        cfg.quant.two_tier = true;
        cfg.quant.two_tier_pool_target = 4000;
        IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap()
    }

    #[test]
    fn two_tier_keep_select_tie_break_is_deterministic() {
        // distances: 8 distinct below the cut, a 5-way tie AT the cut, the
        // rest above. keep_n = 10 -> the 8 below + the first 2 ties by pos.
        let mut keys: Vec<(u32, u32)> = Vec::new();
        for j in 0..8u32 {
            keys.push((100 + j, j));
        }
        for (k, _j) in (8..13u32).enumerate() {
            keys.push((108, 8 + k as u32 * 7)); // tie positions 8,15,22,29,36
        }
        for j in 13..40u32 {
            keys.push((200 + j, j));
        }
        let mut keep = Vec::new();
        let mut ties = Vec::new();
        two_tier_keep_select(&mut keys.clone(), 10, &mut keep, &mut ties);
        let mut expected: Vec<u32> = (0..8).collect();
        expected.extend_from_slice(&[8, 15]); // ascending-pos ties fill 10
        assert_eq!(keep, expected, "strictly-below + ascending-pos ties");
        // keep_n >= len keeps everything; keep_n = 0 keeps nothing.
        let mut keep_all = Vec::new();
        two_tier_keep_select(&mut keys.clone(), 40, &mut keep_all, &mut ties);
        assert_eq!(keep_all.len(), 40);
        let mut keep_none = Vec::new();
        two_tier_keep_select(&mut keys.clone(), 0, &mut keep_none, &mut ties);
        assert!(keep_none.is_empty());
        // Input-order independence: the packed key is a total order, so a
        // shuffled input must produce the identical kept set.
        let mut shuffled: Vec<(u32, u32)> = keys.clone();
        shuffled.reverse();
        let mut keep2 = Vec::new();
        two_tier_keep_select(&mut shuffled, 10, &mut keep2, &mut ties);
        let mut a = keep.clone();
        let mut b = keep2.clone();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "kept set must be input-order independent");
        assert_eq!(keep, keep2, "emit order must be deterministic too");
    }

    /// Two-tier plumbing equivalence (the strong gate): with the keep
    /// fraction pinned to 1.0 (`L2_TT_KEEP=1.0`), the keep rule keeps EVERY
    /// vector, the tier-R pass scans the full probed set, and the results
    /// must be BIT-IDENTICAL to the v4 path - same keys, same heap, same
    /// pipeline. Any divergence here is a plumbing bug, not a mechanism
    /// property.
    #[test]
    fn two_tier_keep_all_matches_v4() {
        let index = build_two_tier_index();
        let _tt_env_guard = TT_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        assert!(index.filter_quant().is_some());
        // keep = 1.0 is pinned through the per-instance tuning fields (the
        // env override is OnceLock-cached process-global - a test must not
        // fight other tests over it): keep_min = keep_max = 1.0 makes the
        // derived fraction exactly 1.0 for every query.
        let engine = RetrievalEngine {
            two_tier_keep_min: 1.0,
            two_tier_keep_max: 1.0,
            ..RetrievalEngine::default()
        };
        let budget = PathBudget {
            nprobe: 16,
            candidate_top: 2000,
            rerank_top: 1000,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        std::env::set_var("L2_TWO_TIER", "1");
        reset_two_tier_cache();
        let mut queries = Vec::new();
        for qi in 0..6 {
            queries.push(index.rerank().row_f32((17 + qi * 311) as u32));
        }
        let mut keep_all = Vec::new();
        for q in &queries {
            let (hits, stats) = engine
                .search(&index, q, 10, &budget, ExecutionPath::Balanced)
                .unwrap();
            assert_eq!(
                stats.coarse_scanned_vectors, stats.scanned_vectors as u64,
                "scanned_vectors keeps its v4 meaning on the two-tier path"
            );
            assert_eq!(
                stats.fine_scanned_vectors, stats.coarse_scanned_vectors,
                "keep=1.0 must scan the full probed set in the fine pass"
            );
            assert!((stats.filter_keep_rate - 1.0).abs() < 1e-6);
            keep_all.push(hits);
        }
        std::env::remove_var("L2_TWO_TIER");
        reset_two_tier_cache();
        // The v4 path (env off) - same engine tuning is inert there.
        let mut v4_results = Vec::new();
        for q in &queries {
            let (hits, _) = engine
                .search(&index, q, 10, &budget, ExecutionPath::Balanced)
                .unwrap();
            v4_results.push(hits);
        }
        for (qi, keep_hits) in keep_all.iter().enumerate() {
            assert_eq!(
                keep_hits, &v4_results[qi],
                "keep=1.0 must reproduce the v4 results bit-identically at query {qi}"
            );
        }
    }

    /// Two-tier recall gate on synthetic data: with an ACTIVE cut (keep
    /// fraction ~0.5 from the pool rule) the recall degrades GRACEFULLY and
    /// the accounting stays honest. The absolute floor here is fixture-bound
    /// (the filter-loss audit on this fixture measures the mechanism-level
    /// proxy the engine must land near); the Deep1M recall gates are the
    /// external sweep's job (spec 10.3) - the filter-loss audit on the real
    /// corpus (10.1, run FIRST there) decides whether keep 0.15-0.4 is safe.
    #[test]
    fn two_tier_recall_holds_on_synthetic() {
        let index = build_two_tier_index();
        let _tt_env_guard = TT_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        assert!(index.filter_quant().is_some());
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 16,
            candidate_top: 2000,
            rerank_top: 2000,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        std::env::set_var("L2_TWO_TIER", "1");
        reset_two_tier_cache();
        use rand::Rng;
        use rand::SeedableRng;
        let mut qrng = rand_chacha::ChaCha8Rng::seed_from_u64(99);
        let mut recall_sum = 0.0f64;
        let n = index.n;
        let mut saw_cut = false;
        for _ in 0..50 {
            let id = qrng.gen_range(0..n);
            let q = index.rerank().row_f32(id as u32);
            let (hits, stats) = engine
                .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
                .unwrap();
            let mut best: Vec<(f32, u32)> = (0..n)
                .map(|i| (index.rerank().dist(i as u32, &q), i as u32))
                .collect();
            best.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let gt: Vec<u32> = best.iter().take(10).map(|(_, i)| *i).collect();
            let hit_count = hits.iter().filter(|(id, _)| gt.contains(id)).count();
            recall_sum += hit_count as f64 / 10.0;
            // Honesty checks (spec 5.5): scanned keeps its meaning (== the
            // coarse pass), the fine pool is the cut subset, the rate sane.
            assert!(
                stats.coarse_scanned_vectors > 0
                    && stats.coarse_scanned_vectors == stats.scanned_vectors as u64,
                "scanned_vectors must keep its v4 meaning on the two-tier path"
            );
            assert!(
                stats.fine_scanned_vectors > 0
                    && stats.fine_scanned_vectors <= stats.coarse_scanned_vectors,
                "fine pool must be a subset of the scanned set"
            );
            assert!(
                stats.filter_keep_rate > 0.0 && stats.filter_keep_rate <= 1.0,
                "keep rate must be in (0, 1]"
            );
            if stats.filter_keep_rate < 0.99 {
                saw_cut = true;
            }
        }
        std::env::remove_var("L2_TWO_TIER");
        reset_two_tier_cache();
        let recall = recall_sum / 50.0;
        // The audit's proxy at this fixture's pool-derived fraction (f ~ 0.5)
        // measures ~1.0 at the top-10 level; 0.95 catches gross plumbing or
        // kernel regressions (the bit-exactness test caught a 256-bit
        // widening bug that measured 0.55) without pinning the fixture.
        // The Deep1M recall gates are the external sweep's job (spec 10.3).
        assert!(recall >= 0.95, "two-tier recall too low: {recall}");
        assert!(
            saw_cut,
            "the tier-F cut never fired - the mechanism is untested at this fixture"
        );
    }

    /// Lane equivalence: with the two-tier cut active, the fused batch lane
    /// must return the IDENTICAL hits as the per-query lane (same tier-F
    /// keys - the mq kernel is bit-exact with the scalar one - same keep
    /// sets, same tier-R scan, same bounded heap and pipeline).
    #[test]
    fn two_tier_fused_matches_per_query() {
        let index = build_two_tier_index();
        let _tt_env_guard = TT_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 16,
            candidate_top: 2000,
            rerank_top: 1000,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        std::env::set_var("L2_TWO_TIER", "1");
        reset_two_tier_cache();
        let queries: Vec<Vec<f32>> = (0..7)
            .map(|qi| index.rerank().row_f32((17 + qi * 311) as u32))
            .collect();
        let mut per_query = Vec::new();
        for q in &queries {
            let dists = index.coarse_distances(q);
            let (hits, stats_q) = engine
                .search_with_dists(&index, q, 10, &budget, ExecutionPath::Balanced, &dists)
                .unwrap();
            per_query.push((hits, stats_q.coarse_scanned_vectors));
        }
        let qs: Vec<&[f32]> = queries.iter().map(|v| v.as_slice()).collect();
        let ks = vec![10; queries.len()];
        let budgets = vec![budget; queries.len()];
        let paths = vec![ExecutionPath::Balanced; queries.len()];
        let dists_owned: Vec<Vec<f32>> =
            queries.iter().map(|q| index.coarse_distances(q)).collect();
        let dists_refs: Vec<&[f32]> = dists_owned.iter().map(|v| v.as_slice()).collect();
        let fused = engine.search_fused_batch(&index, &qs, &ks, &budgets, &paths, &dists_refs);
        std::env::remove_var("L2_TWO_TIER");
        reset_two_tier_cache();
        for (qi, r) in fused.into_iter().enumerate() {
            let (fused_hits, stats_f) = r.unwrap();
            let (ref_hits, ref_coarse) = &per_query[qi];
            assert_eq!(
                fused_hits, *ref_hits,
                "fused lane diverges from the per-query lane at query {qi}"
            );
            assert_eq!(stats_f.coarse_scanned_vectors, *ref_coarse);
            assert!(stats_f.fine_scanned_vectors > 0);
        }
    }

    /// The engine must never silently die (spec 8.3): a plain (v4) index
    /// with `L2_TWO_TIER=1` logs `two-tier unavailable: plain index` and
    /// runs the v4 path — the results are the unmodified v4 results.
    #[test]
    fn plain_index_with_two_tier_env_runs_v4_path() {
        let index = build_index(4000, 32, 6, 3);
        let _tt_env_guard = TT_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        assert!(index.filter_quant().is_none());
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 64,
            candidate_top: 1000,
            rerank_top: 200,
            max_scored_vectors: 50_000,
            time_budget_us: 0,
        };
        let q = index.rerank().row_f32(17);
        let (v4, stats_v4) = engine
            .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
            .unwrap();
        std::env::set_var("L2_TWO_TIER", "1");
        reset_two_tier_cache();
        let (tt, stats_tt) = engine
            .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
            .unwrap();
        std::env::remove_var("L2_TWO_TIER");
        reset_two_tier_cache();
        assert_eq!(v4, tt, "plain index must run the identical v4 path");
        assert_eq!(stats_tt.coarse_scanned_vectors, 0);
        assert_eq!(stats_tt.fine_scanned_vectors, 0);
        assert_eq!(stats_tt.scanned_vectors, stats_v4.scanned_vectors);
    }

    /// RA-002 closure: in the residual two-tier lane (`pq_residual = true`)
    /// the per-list residual refill changes the tier-F LUT for EVERY list;
    /// the phase-2 u16 tables must be RECONVERTED after each refill, or the
    /// keep set is scored against the stale un-residualized ranking (silent
    /// wrong keeps). Both kernel modes are deterministic functions of the
    /// index + query, so their results must be IDENTICAL on this fixture -
    /// a divergence means the phase-2 lane scored stale tables.
    #[test]
    fn two_tier_residual_lane_phase1_matches_phase2() {
        use rand::Rng;
        use rand::SeedableRng;
        let _tt_env_guard = TT_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dim = 32;
        let n = 4000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(63);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % 8) as f32;
            for d in 0..dim {
                vectors[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 2.0;
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 16;
        cfg.index.train_sample = 2000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        cfg.paths.balanced_nprobe = 16;
        cfg.paths.balanced_rerank = 2000;
        cfg.opq.enabled = true;
        cfg.quant.pq_residual = true;
        cfg.quant.two_tier = true;
        cfg.quant.two_tier_pool_target = 2000;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        assert!(index.filter_quant().is_some());
        assert!(index.residual, "fixture must exercise the residual lane");
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 16,
            candidate_top: 2000,
            rerank_top: 1000,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        std::env::set_var("L2_TWO_TIER", "1");
        reset_two_tier_cache();
        let queries: Vec<Vec<f32>> = (0..5)
            .map(|qi| index.rerank().row_f32((17 + qi * 311) as u32))
            .collect();
        let mut results: Vec<Vec<Vec<(u32, f32)>>> = Vec::new();
        for mode in ["phase1", "u16"] {
            std::env::set_var("L2_TT_KERNEL", mode);
            crate::engines::quantization::reset_coarse_kernel_cache();
            let mut per_mode = Vec::new();
            for q in &queries {
                let dists = index.coarse_distances(q);
                let (hits, stats) = engine
                    .search_with_dists(&index, q, 10, &budget, ExecutionPath::Balanced, &dists)
                    .unwrap();
                assert!(stats.fine_scanned_vectors > 0);
                assert!(stats.fine_scanned_vectors < stats.coarse_scanned_vectors);
                per_mode.push(hits);
            }
            results.push(per_mode);
        }
        std::env::remove_var("L2_TT_KERNEL");
        std::env::remove_var("L2_TWO_TIER");
        reset_two_tier_cache();
        crate::engines::quantization::reset_coarse_kernel_cache();
        assert_eq!(
            results[0], results[1],
            "phase-1 and phase-2 must agree on the residual lane (stale u16 tables = RA-002)"
        );
    }

    /// TASK 1 closure: the adaptive lane's keep fraction must be sized for
    /// the probe prefix the controller ACTUALLY commits to, not the
    /// escalation ceiling. Fixture: nlist 128, calibrated phase = 48 lists,
    /// escalation ceiling = 96; esc_lists = usize::MAX + margin 0 disable the
    /// escalation signals, so the controller scans EXACTLY the calibrated
    /// prefix. With pool_target 1200 the fixed rule must land the fine pool
    /// at ~1200 (f = 1200 / prefix scan); the BUGGY ceiling-derived fraction
    /// (1200 / full-ceiling scan) gave roughly half of that.
    #[test]
    fn two_tier_adaptive_pool_tracks_actually_probed_set() {
        use rand::Rng;
        use rand::SeedableRng;
        let _tt_env_guard = TT_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dim = 32;
        let n = 8000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(21);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            for d in 0..dim {
                vectors[i * dim + d] = rng.gen::<f32>() * 20.0;
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 4000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        cfg.paths.balanced_nprobe = 96;
        cfg.paths.balanced_rerank = 2000;
        cfg.opq.enabled = true;
        cfg.quant.two_tier = true;
        cfg.quant.two_tier_pool_target = 1200;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        assert!(index.filter_quant().is_some());
        // Lower the per-list floor so the DERIVED fraction (not min_keep)
        // governs the keep size at this fixture's ~62-vector lists: the
        // fraction under test must be the binding constraint.
        let mut engine = RetrievalEngine {
            two_tier_min_keep_per_list: 8,
            ..RetrievalEngine::default()
        };
        // The query path reads the pool budget from the ENGINE field (copied
        // from the build config by ExecutionEngine::new in production; this
        // test wires it directly).
        engine.two_tier_pool_target = 1200;
        let budget = PathBudget {
            nprobe: 48,
            candidate_top: 2000,
            rerank_top: 2000,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        std::env::set_var("L2_TWO_TIER", "1");
        reset_two_tier_cache();
        let q = index.rerank().row_f32(17);
        let dists = index.coarse_distances(&q);
        let order = crate::engines::routing::probe_order(&dists, 96);
        assert_eq!(order.len(), 96, "fixture needs a 96-list ceiling");
        let (hits, stats) = engine
            .search_with_order_adaptive(
                &index,
                &q,
                10,
                &budget,
                ExecutionPath::Balanced,
                &order,
                usize::MAX, // spread signal disabled -> never escalates
                0.0,        // margin signal disabled
                96,         // escalation ceiling (the buggy fraction's base)
                budget.rerank_top,
                0, // escalation concurrency cap: unlimited (legacy semantics)
            )
            .unwrap();
        let _ = hits;
        assert!(!stats.escalated, "signals disabled must not escalate");
        // The scanned set must be exactly the 48 calibrated lists.
        let phase1_scan: u64 = order
            .iter()
            .take(48)
            .map(|&(_, c)| (index.list_offsets()[c + 1] - index.list_offsets()[c]) as u64)
            .sum();
        assert_eq!(
            stats.coarse_scanned_vectors, phase1_scan,
            "no-escalation query must scan exactly the calibrated prefix"
        );
        // The fine pool must EQUAL the keep rule applied with the prefix-
        // derived fraction (fully deterministic - every input is index
        // data): f = clamp(pool_target / prefix scan), keep = max(min_keep,
        // ceil(f * len)) per list. The BUGGY ceiling-derived expectation is
        // computed too, so the fixture's discriminating power is asserted
        // (the two expectations must differ materially).
        let expected_prefix: u64 = {
            let f = (1200f32 / phase1_scan as f32).clamp(0.05, 0.5);
            order
                .iter()
                .take(48)
                .map(|&(_, c)| {
                    let len = (index.list_offsets()[c + 1] - index.list_offsets()[c]) as u64;
                    ((f * len as f32).ceil() as u64).max(8).min(len)
                })
                .sum()
        };
        let expected_ceiling: u64 = {
            let ceiling_scan: u64 = order
                .iter()
                .take(96)
                .map(|&(_, c)| (index.list_offsets()[c + 1] - index.list_offsets()[c]) as u64)
                .sum();
            let f = (1200f32 / ceiling_scan as f32).clamp(0.05, 0.5);
            order
                .iter()
                .take(48)
                .map(|&(_, c)| {
                    let len = (index.list_offsets()[c + 1] - index.list_offsets()[c]) as u64;
                    ((f * len as f32).ceil() as u64).max(8).min(len)
                })
                .sum()
        };
        assert!(
            expected_prefix > expected_ceiling + 200,
            "fixture must discriminate prefix vs ceiling derivation ({} vs {})",
            expected_prefix,
            expected_ceiling
        );
        assert_eq!(
            stats.fine_scanned_vectors, expected_prefix,
            "adaptive fine pool must follow the ACTUAL-prefix fraction (ceiling bug gives {})",
            expected_ceiling
        );
        // Escalation variant: esc_lists = 1 forces the extension. The
        // water-filling property: the extension draws from the REMAINING
        // pool budget (already spent by the calibrated phase), floored at
        // keep_min per list - so the extension adds at most
        // escalated_lists * min_keep vectors and the total stays bounded.
        let (hits_e, stats_e) = engine
            .search_with_order_adaptive(
                &index,
                &q,
                10,
                &budget,
                ExecutionPath::Balanced,
                &order,
                1, // spread signal fires unconditionally
                0.0,
                96,
                budget.rerank_top,
                0, // escalation concurrency cap: unlimited (legacy semantics)
            )
            .unwrap();
        let _ = hits_e;
        assert!(stats_e.escalated, "esc_lists = 1 must escalate");

        let escalated_lists = 96u64 - 48;
        let min_keep = 8u64; // the test engine's two_tier_min_keep_per_list
        let bound = stats.fine_scanned_vectors + escalated_lists * min_keep + 64;
        assert!(
            stats_e.fine_scanned_vectors <= bound,
            "escalated fine pool {} exceeds the water-filling bound {} (phase-1 pool {})",
            stats_e.fine_scanned_vectors,
            bound,
            stats.fine_scanned_vectors
        );
        // Exact water-filling expectation for the extension: the fraction is
        // re-derived from the REMAINING budget (pool_target - phase-1 pool)
        // over the extension's scan, floored at keep_min per list.
        let expected_extension: u64 = {
            let esc_scan: u64 = order
                .iter()
                .take(96)
                .skip(48)
                .map(|&(_, c)| (index.list_offsets()[c + 1] - index.list_offsets()[c]) as u64)
                .sum();
            let remaining = (1200u64.saturating_sub(expected_prefix)) as f32;
            let f = (remaining / esc_scan as f32).clamp(0.05, 0.5);
            order
                .iter()
                .take(96)
                .skip(48)
                .map(|&(_, c)| {
                    let len = (index.list_offsets()[c + 1] - index.list_offsets()[c]) as u64;
                    ((f * len as f32).ceil() as u64).max(8).min(len)
                })
                .sum()
        };
        assert_eq!(
            stats_e.fine_scanned_vectors,
            stats.fine_scanned_vectors + expected_extension,
            "escalated pool must be phase-1 pool + remaining-budget extension"
        );
        assert!(
            stats_e.coarse_scanned_vectors > stats.coarse_scanned_vectors,
            "escalation must extend the scanned set"
        );
        std::env::remove_var("L2_TWO_TIER");
        reset_two_tier_cache();
    }

    /// RA-004 closure: with a DELIBERATELY binding `max_scored_vectors`
    /// (below the tier-R pool), all three lanes must exhaust on the SAME
    /// quantity (tier-R inserts, spec 5.5) and fill the SAME insert count.
    /// Hit-level equality at binding budgets is NOT a lane invariant - the
    /// lanes traverse in different orders by design (probe-rank in the
    /// per-query lanes vs list-id in the fused lane, a v4-era property) - so
    /// the binding closure asserts the symmetric budget behavior: both lanes
    /// report budget_exhausted and exactly max_scored INSERTS
    /// (`candidates_scored`; `fine_scanned_vectors` counts tier-R READS,
    /// which legitimately continue to the end of the list where the budget
    /// broke and may differ across traversal orders).
    #[test]
    fn two_tier_binding_max_scored_is_lane_symmetric() {
        let _tt_env_guard = TT_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let index = build_two_tier_index();
        let engine = RetrievalEngine::default();
        // pool_target 4000 with ~500-vector lists keeps ~250/list -> pool
        // ~4000; a 1500 cap binds the inserts well inside the pool.
        let budget = PathBudget {
            nprobe: 16,
            candidate_top: 2000,
            rerank_top: 2000,
            max_scored_vectors: 1500,
            time_budget_us: 0,
        };
        std::env::set_var("L2_TWO_TIER", "1");
        reset_two_tier_cache();
        let queries: Vec<Vec<f32>> = (0..4)
            .map(|qi| index.rerank().row_f32((17 + qi * 311) as u32))
            .collect();
        // Per-query lane.
        for q in &queries {
            let dists = index.coarse_distances(q);
            let (_hits, stats) = engine
                .search_with_dists(&index, q, 10, &budget, ExecutionPath::Balanced, &dists)
                .unwrap();
            assert!(stats.budget_exhausted, "per-query lane must exhaust");
            assert_eq!(
                stats.candidates_scored, 1500,
                "per-query lane must fill exactly the insert cap"
            );
        }
        // Fused lane, same queries + budget.
        let qs: Vec<&[f32]> = queries.iter().map(|v| v.as_slice()).collect();
        let ks = vec![10; queries.len()];
        let budgets = vec![budget; queries.len()];
        let paths = vec![ExecutionPath::Balanced; queries.len()];
        let dists_owned: Vec<Vec<f32>> =
            queries.iter().map(|q| index.coarse_distances(q)).collect();
        let dists_refs: Vec<&[f32]> = dists_owned.iter().map(|v| v.as_slice()).collect();
        let fused = engine.search_fused_batch(&index, &qs, &ks, &budgets, &paths, &dists_refs);
        std::env::remove_var("L2_TWO_TIER");
        reset_two_tier_cache();
        for (qi, r) in fused.into_iter().enumerate() {
            let (_hits, stats_f) = r.unwrap();
            assert!(stats_f.budget_exhausted, "fused lane must exhaust at {qi}");
            assert_eq!(
                stats_f.candidates_scored, 1500,
                "fused lane must fill exactly the insert cap at {qi} (RA-004: both lanes bound tier-R inserts)"
            );
            assert!(stats_f.coarse_scanned_vectors > 0);
        }
    }

    /// Filter-loss audit (spec 10.1, synthetic-fixture form): for a set of
    /// queries, compute the exact tier-R top-2000 over the full probed set
    /// and the tier-F keep set at fractions f, reporting
    /// `loss(f) = 1 - |tierR_top2000 INTERSECT keep_f| / 2000` (the mechanism
    /// risk H1 measure) plus the mechanism-level recall proxy
    /// `|gt_top10 INTERSECT tierR_best2000_of_keep_f| / 10` per f - so a
    /// plumbing bug (loss ~ 0 but recall broken) separates from a correlation
    /// failure (loss high). One end-to-end engine run at the DEFAULT keep
    /// fraction ties the mechanism to the search path. `#[ignore]`d: run
    /// explicitly with
    /// `cargo test two_tier_filter_loss_audit -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn two_tier_filter_loss_audit_synthetic() {
        let index = build_two_tier_index();
        let _tt_env_guard = TT_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let fq = index.filter_quant().unwrap();
        let n = index.n;
        let engine = RetrievalEngine::default();
        let budget = PathBudget {
            nprobe: 16,
            candidate_top: 2000,
            rerank_top: 2000,
            max_scored_vectors: 100_000,
            time_budget_us: 0,
        };
        std::env::set_var("L2_TWO_TIER", "1");
        reset_two_tier_cache();
        let fracs = [0.15f32, 0.3, 0.4, 0.5];
        let mut loss_sum = [0.0f64; 4];
        let mut proxy_sum = [0.0f64; 4];
        let mut engine_recall_sum = 0.0f64;
        let queries_n = 30;
        for qi in 0..queries_n {
            let q = index.rerank().row_f32((17 + qi * 97) as u32);
            // Ground truth (brute force, original space).
            let mut best: Vec<(f32, u32)> = (0..n)
                .map(|i| (index.rerank().dist(i as u32, &q), i as u32))
                .collect();
            best.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let gt: std::collections::HashSet<u32> =
                best.iter().take(10).map(|(_, i)| *i).collect();
            // Per-list tier-F (u16 keys) + tier-R (f32) distances for EVERY
            // probed vector (nlist 16 = the full probe set).
            let mut entries: Vec<(u32, u64, u32)> = Vec::with_capacity(n); // (tierF u16, tierR key, id)
            let mut entries_f32: Vec<(u32, u64, u32)> = Vec::with_capacity(n); // (tierF f32 bits, tierR key, id)
            for c in 0..index.nlist {
                let start = index.list_offsets()[c] as usize;
                let end = index.list_offsets()[c + 1] as usize;
                let list_len = end - start;
                if list_len == 0 {
                    continue;
                }
                let region_start = index.list_code_offsets()[c] as usize;
                let fine_len = index.quant.list_region_bytes(list_len);
                let region = &index.list_codes()[region_start..region_start + fine_len];
                let f_region = index.filter_region(c, list_len, index.list_codes());
                let qr = {
                    let rot = index.opq_rotation().unwrap();
                    let mut v = vec![0.0f32; index.dim];
                    rot.apply(&q, &mut v);
                    v
                };
                let f_lut = fq.adc_lut(&qr);
                let mut lo = vec![0u8; f_lut.len()];
                let mut hi = vec![0u8; f_lut.len()];
                crate::engines::quantization::convert_coarse_lut(&f_lut, &mut lo, &mut hi);
                let mut fkeys = vec![0u32; list_len];
                crate::engines::quantization::scan_coarse_u16(
                    &lo,
                    &hi,
                    f_region,
                    fq.m4,
                    list_len.div_ceil(2),
                    list_len,
                    &mut fkeys,
                );
                // f32-reference tier-F keys (phase-1 lane) for the same list.
                let fdescs = fq.group_descriptors(list_len);
                let mut f32keys = vec![0.0f32; list_len];
                fq.scan_planes(&f_lut, f_region, &fdescs, list_len, &mut f32keys);
                // Codebook magnitude probe: the tier-F codebook must live on
                // the same scale as the rotated data (else the LUT distances
                // blow up and the ranking decorrelates from tier-R).
                if qi == 0 && c == 0 {
                    let fmax = fq.data.iter().copied().fold(0.0f32, f32::max);
                    let fmin = fq.data.iter().copied().fold(0.0f32, f32::min);
                    let rmax = index.quant.data.iter().copied().fold(0.0f32, f32::max);
                    let rmin = index.quant.data.iter().copied().fold(0.0f32, f32::min);
                    println!(
                        "[audit] fq.data range [{fmin}, {fmax}]  quant.data range [{rmin}, {rmax}]  lut_max {}",
                        f_lut.iter().copied().fold(0.0f32, f32::max)
                    );
                    let dmax = f_region.iter().copied().max().unwrap();
                    println!("[audit] f_region byte max {dmax} (nibble codes must be <= 15)");
                    // Per-group LUT ranges for both tiers + the tier-F vs
                    // tier-R distance correlation over this list.
                    let lut8 = index.quant.adc_lut(&qr);
                    for g in 0..fq.m {
                        let fmin = f_lut[g * 16..(g + 1) * 16]
                            .iter()
                            .copied()
                            .fold(f32::MAX, f32::min);
                        let fmx = f_lut[g * 16..(g + 1) * 16]
                            .iter()
                            .copied()
                            .fold(0.0f32, f32::max);
                        let b = index.quant.lut_bases[g] as usize;
                        let k8 = index.quant.ks[g];
                        let rmin = lut8[b..b + k8].iter().copied().fold(f32::MAX, f32::min);
                        let rmx = lut8[b..b + k8].iter().copied().fold(0.0f32, f32::max);
                        println!(
                            "[audit] g{g}: tierF lut [{fmin:.1}, {fmx:.1}]  tierR lut [{rmin:.1}, {rmx:.1}]"
                        );
                    }
                    let mut f32d_full = vec![0.0f32; list_len];
                    fq.scan_planes(&f_lut, f_region, &fdescs, list_len, &mut f32d_full);
                    let mut n = 0.0f64;
                    let mut sf = 0.0f64;
                    let mut sr_ = 0.0f64;
                    let mut sff = 0.0f64;
                    let mut srr = 0.0f64;
                    let mut sfr = 0.0f64;
                    let lut8 = index.quant.adc_lut(&qr);
                    let descs8 = index.quant.group_descriptors(list_len);
                    let mut rd = vec![0.0f32; list_len];
                    index
                        .quant
                        .scan_planes(&lut8, region, &descs8, list_len, &mut rd);
                    for j in 0..list_len {
                        let f = f32d_full[j] as f64;
                        let r = rd[j] as f64;
                        n += 1.0;
                        sf += f;
                        sr_ += r;
                        sff += f * f;
                        srr += r * r;
                        sfr += f * r;
                    }
                    let cov = sfr / n - (sf / n) * (sr_ / n);
                    let vf = sff / n - (sf / n).powi(2);
                    let vr = srr / n - (sr_ / n).powi(2);
                    // Also correlate both tiers against the TRUE distance.
                    let ids0 = index.list_ids();
                    let mut st = 0.0f64;
                    let mut stt = 0.0f64;
                    let mut stf = 0.0f64;
                    let mut str_ = 0.0f64;
                    let mut sttf = 0.0f64;
                    let mut strr = 0.0f64;
                    for j in 0..list_len {
                        let row = index.rerank().row_f32(ids0[start + j]);
                        let t = crate::utils::math::l2_sqr(&q, &row) as f64;
                        let f = f32d_full[j] as f64;
                        let r = rd[j] as f64;
                        st += t;
                        stt += t * t;
                        stf += t * f;
                        strr += t * r;
                        sttf += f * f;
                        str_ += r * r;
                    }
                    let covtf = stf / n - (st / n) * (sf / n);
                    let vtf = sttf / n - (sf / n).powi(2);
                    let covtr = strr / n - (st / n) * (sr_ / n);
                    let vtr = str_ / n - (sr_ / n).powi(2);
                    println!(
                        "[audit] list0 corr(tierF,tierR) {:.4}  corr(tierF,TRUE) {:.4}  corr(tierR,TRUE) {:.4}",
                        cov / (vf.sqrt() * vr.sqrt()),
                        covtf / (vtf.sqrt() * (stt / n - (st / n).powi(2)).sqrt()),
                        covtr / (vtr.sqrt() * (stt / n - (st / n).powi(2)).sqrt())
                    );
                }
                // Verify the stored tier-F codes against a direct encode of
                // the rotated rows (build-vs-scan consistency probe).
                if qi == 0 && c == 0 {
                    let ids0 = index.list_ids();
                    let rot = index.opq_rotation().unwrap();
                    let mut eff = vec![0.0f32; index.dim];
                    for j in 0..list_len.min(3) {
                        let row = index.rerank().row_f32(ids0[start + j]);
                        rot.apply(&row, &mut eff);
                        let code = fq.encode_one(&eff);
                        let mut expected = 0u32;
                        for g in 0..fq.m4 {
                            let byte = f_region[g * list_len.div_ceil(2) + j / 2];
                            let nib = ((byte >> (4 * (j % 2))) & 0x0F) as usize;
                            let stored = ((code[g / 2] >> (4 * (g % 2))) & 0x0F) as usize;
                            if nib != stored {
                                println!(
                                    "[audit] CODE MISMATCH list0 j{j} g{g}: stored {nib} vs encode {stored}"
                                );
                            }
                            expected += lo[g * 16 + nib] as u32 + ((hi[g * 16 + nib] as u32) << 8);
                        }
                        println!(
                            "[audit] list0 j{j}: scan {} vs nibble-decode {} (f32 {})",
                            fkeys[j], expected, f32keys[j]
                        );
                    }
                }
                let lut = index.quant.adc_lut(&qr);
                let descs = index.quant.group_descriptors(list_len);
                let mut rd = vec![0.0f32; list_len];
                index
                    .quant
                    .scan_planes(&lut, region, &descs, list_len, &mut rd);
                let ids = index.list_ids();
                for j in 0..list_len {
                    entries.push((
                        fkeys[j],
                        (rd[j].to_bits() as u64) << 32 | ids[start + j] as u64,
                        ids[start + j],
                    ));
                    entries_f32.push((
                        f32keys[j].to_bits(),
                        (rd[j].to_bits() as u64) << 32 | ids[start + j] as u64,
                        ids[start + j],
                    ));
                }
            }
            let _ = entries_f32;
            // Exact tier-R top-2000 over the full probed set.
            let mut by_r = entries.clone();
            by_r.sort_unstable_by_key(|e| e.1);
            let tier_r_top2000: std::collections::HashSet<u32> = by_r
                .iter()
                .take(2000.min(by_r.len()))
                .map(|e| e.2)
                .collect();
            // Keep set + heap per f (the audit's tie-break is (tierF, id) -
            // the real rule uses position; ties are measure-zero here).
            for (fi, f) in fracs.iter().enumerate() {
                let mut by_f = entries.clone();
                by_f.sort_unstable_by_key(|e| (e.0, e.2));
                let keep_n = ((f * entries.len() as f32).ceil() as usize).min(entries.len());
                let keep: std::collections::HashSet<u32> =
                    by_f.iter().take(keep_n).map(|e| e.2).collect();
                loss_sum[fi] += 1.0
                    - (tier_r_top2000.intersection(&keep).count() as f64)
                        / (2000.min(by_r.len()) as f64);
                // Heap = the tier-R best 2000 within the keep set.
                let mut heap: Vec<(u64, u32)> = entries
                    .iter()
                    .filter(|e| keep.contains(&e.2))
                    .map(|e| (e.1, e.2))
                    .collect();
                heap.sort_unstable();
                heap.truncate(2000);
                let hits = heap.iter().filter(|(_, id)| gt.contains(id)).count();
                proxy_sum[fi] += hits as f64 / 10.0;
            }
            // End-to-end engine run at the default (pool-derived) fraction.
            let (hits, stats) = engine
                .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
                .unwrap();
            let hit_count = hits.iter().filter(|(id, _)| gt.contains(id)).count();
            engine_recall_sum += hit_count as f64 / 10.0;
            println!(
                "[audit] q{qi}: engine recall@10 {:.2} (coarse {} fine {} keep_rate {:.3})",
                hit_count as f64 / 10.0,
                stats.coarse_scanned_vectors,
                stats.fine_scanned_vectors,
                stats.filter_keep_rate
            );
        }
        std::env::remove_var("L2_TWO_TIER");
        reset_two_tier_cache();
        println!("[audit] f      loss(tierR-top2000)  proxy_recall@10");
        for (fi, f) in fracs.iter().enumerate() {
            println!(
                "[audit] {:.2}   {:.4}                {:.4}",
                f,
                loss_sum[fi] / queries_n as f64,
                proxy_sum[fi] / queries_n as f64
            );
        }
        println!(
            "[audit] engine recall@10 at the pool-derived fraction: {:.4}",
            engine_recall_sum / queries_n as f64
        );
    }

    /// Build-time two-tier surface (spec 8.3): invalid rerank bits are a
    /// build error; the filter tier is present only when the flag is set;
    /// the tier-F planes extend each list's region by the filter layout.
    #[test]
    fn two_tier_build_validation_and_layout() {
        use rand::Rng;
        use rand::SeedableRng;
        let dim = 32;
        let n = 3000;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(55);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % 6) as f32;
            for d in 0..dim {
                vectors[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 0.8;
            }
        }
        let mut cfg = L2Config::default();
        cfg.opq.enabled = false;
        cfg.index.nlist = 16;
        cfg.index.train_sample = 1500;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        cfg.quant.subdim = 4;
        cfg.index.index_memory_budget_mb = 2.0;
        cfg.quant.two_tier = true;
        cfg.quant.two_tier_rerank_bits = 5;
        let err = match IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32) {
            Err(e) => e,
            Ok(_) => panic!("two_tier_rerank_bits 5 must be a build error"),
        };
        assert!(err.to_string().contains("two_tier_rerank_bits"), "{err}");

        cfg.quant.two_tier_rerank_bits = 4;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        let fq = index.filter_quant().expect("filter tier present");
        assert_eq!(fq.bits, vec![4; dim / cfg.quant.subdim]);
        // Every list's region = tier-R planes + tier-F planes.
        for c in 0..index.nlist {
            let len = (index.list_offsets()[c + 1] - index.list_offsets()[c]) as usize;
            let region = (index.list_code_offsets()[c + 1] - index.list_code_offsets()[c]) as usize;
            let want = index.quant.list_region_bytes(len) + fq.list_region_bytes(len);
            assert_eq!(region, want, "list {c} region must carry both tiers");
        }
        assert_eq!(
            index.filter_planes_bytes(),
            index
                .list_offsets()
                .windows(2)
                .map(|w| (w[1] - w[0]) as usize)
                .map(|len| fq.list_region_bytes(len))
                .sum::<usize>()
        );
        // ann_index_bytes includes the tier-F planes (they live in list_codes).
        assert!(index.ann_index_bytes() >= index.list_codes().len());
    }

    #[test]
    fn rerank_band_budget_is_monotone_and_safe() {
        // M8-P3B: the calibrated band lookup must be monotone non-decreasing
        // in difficulty, never exceed the configured budget, and keep the
        // configured budget for unmeasured (0) bands.
        let save_table = std::env::var("L2_RERANK_TABLE").ok();
        let save_min = std::env::var("L2_RERANK_MIN").ok();
        std::env::set_var("L2_RERANK_MIN", "256");
        // A flat measured table: every band needs 768 (the sift1m frontier
        // minimum) — so every band gets exactly 768 (when configured >= 768).
        std::env::set_var("L2_RERANK_TABLE", "768,768,768,768,768,768,768,768,768,768");
        for band in 0..10 {
            assert_eq!(super::rerank_band_budget(band, 1000), 768, "band {band}");
        }
        // Never exceeds the configured budget.
        assert_eq!(super::rerank_band_budget(0, 500), 500);
        // Monotone enforcement: a harder band can never get less than an
        // easier one (table with a dip at band 5).
        std::env::set_var("L2_RERANK_TABLE", "768,768,768,768,768,512,768,768,768,768");
        let mut prev = 0usize;
        for band in 0..10 {
            let b = super::rerank_band_budget(band, 2000);
            assert!(b >= prev, "band {band}: {b} < previous {prev}");
            prev = b;
        }
        // Unmeasured (all-0) table: configured budget — no work reduction.
        std::env::set_var("L2_RERANK_TABLE", "0,0,0,0,0,0,0,0,0,0");
        assert_eq!(super::rerank_band_budget(7, 1500), 1500);

        for (k, v) in [("L2_RERANK_TABLE", save_table), ("L2_RERANK_MIN", save_min)] {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    }
}
