//! # Phase 50: Recovery Integrity Scorer
//!
//! Scores recovery quality across multiple dimensions: data integrity,
//! invariant preservation, state consistency, correctness, provenance
//! continuity, and recovery confidence. Uses zero-tolerance checks
//! and weighted scoring to determine if recovery is trustworthy.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

// ─── Scoring Dimensions ───────────────────────────────────────────

/// Dimensions of recovery quality
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dimension {
    DataIntegrity,
    InvariantPreservation,
    StateConsistency,
    Correctness,
    ProvenanceContinuity,
    RecoveryConfidence,
}

impl Dimension {
    pub fn all() -> &'static [Dimension] {
        &[
            Dimension::DataIntegrity,
            Dimension::InvariantPreservation,
            Dimension::StateConsistency,
            Dimension::Correctness,
            Dimension::ProvenanceContinuity,
            Dimension::RecoveryConfidence,
        ]
    }

    pub fn default_weight(&self) -> f64 {
        match self {
            Dimension::DataIntegrity => 0.25,
            Dimension::InvariantPreservation => 0.20,
            Dimension::StateConsistency => 0.20,
            Dimension::Correctness => 0.15,
            Dimension::ProvenanceContinuity => 0.10,
            Dimension::RecoveryConfidence => 0.10,
        }
    }
}

impl fmt::Display for Dimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dimension::DataIntegrity => write!(f, "DataIntegrity"),
            Dimension::InvariantPreservation => write!(f, "InvariantPreservation"),
            Dimension::StateConsistency => write!(f, "StateConsistency"),
            Dimension::Correctness => write!(f, "Correctness"),
            Dimension::ProvenanceContinuity => write!(f, "ProvenanceContinuity"),
            Dimension::RecoveryConfidence => write!(f, "RecoveryConfidence"),
        }
    }
}

// ─── Recovery Data ────────────────────────────────────────────────

/// Input data for recovery scoring
#[derive(Debug, Clone)]
pub struct RecoveryInput {
    /// Pre-recovery state hash
    pub pre_state_hash: u64,
    /// Post-recovery state hash
    pub post_state_hash: u64,
    /// Snapshot hash before recovery
    pub snapshot_hash: u64,
    /// Number of invariants checked
    pub invariants_checked: usize,
    /// Number of invariants that passed
    pub invariants_passed: usize,
    /// Provenance chain length
    pub provenance_chain_length: usize,
    /// Whether provenance is continuous
    pub provenance_continuous: bool,
    /// Recovery duration in ms
    pub recovery_duration_ms: u64,
    /// Whether data was corrupted during recovery
    pub data_corrupted: bool,
    /// Whether rollback was needed
    pub rollback_needed: bool,
    /// Whether recovery was retried
    pub retries_used: usize,
}

impl RecoveryInput {
    /// Perfect recovery input
    pub fn perfect() -> Self {
        Self {
            pre_state_hash: 0xABCD,
            post_state_hash: 0xABCD,
            snapshot_hash: 0xABCD,
            invariants_checked: 10,
            invariants_passed: 10,
            provenance_chain_length: 5,
            provenance_continuous: true,
            recovery_duration_ms: 50,
            data_corrupted: false,
            rollback_needed: false,
            retries_used: 0,
        }
    }

    /// Failed recovery (data corruption)
    pub fn corrupted() -> Self {
        Self {
            pre_state_hash: 0xABCD,
            post_state_hash: 0x0000,
            snapshot_hash: 0xABCD,
            invariants_checked: 10,
            invariants_passed: 5,
            provenance_chain_length: 5,
            provenance_continuous: false,
            recovery_duration_ms: 5000,
            data_corrupted: true,
            rollback_needed: true,
            retries_used: 3,
        }
    }

    /// Partial recovery
    pub fn partial() -> Self {
        Self {
            pre_state_hash: 0xABCD,
            post_state_hash: 0xABCD,
            snapshot_hash: 0xABCD,
            invariants_checked: 10,
            invariants_passed: 8,
            provenance_chain_length: 5,
            provenance_continuous: true,
            recovery_duration_ms: 200,
            data_corrupted: false,
            rollback_needed: false,
            retries_used: 1,
        }
    }
}

impl Default for RecoveryInput {
    fn default() -> Self {
        Self::perfect()
    }
}

// ─── Recovery Integrity Score ─────────────────────────────────────

/// Result of recovery integrity scoring
#[derive(Debug, Clone)]
pub struct RecoveryIntegrityScore {
    /// Per-dimension scores (0.0 to 1.0)
    pub dimension_scores: HashMap<Dimension, f64>,
    /// Weighted total score (0.0 to 1.0)
    pub total_score: f64,
    /// Whether any dimension scored zero (zero-tolerance check)
    pub has_zero_score: bool,
    /// Whether the recovery is deemed trustworthy
    pub is_restorable: bool,
    /// Authority granted for full operation
    pub authority_granted: bool,
    /// Pass/fail status
    pub passed: bool,
}

impl RecoveryIntegrityScore {
    /// Get score for a specific dimension
    pub fn score_for(&self, dim: Dimension) -> f64 {
        self.dimension_scores.get(&dim).copied().unwrap_or(0.0)
    }

    /// Is the total score above threshold?
    pub fn above_threshold(&self, threshold: f64) -> bool {
        self.total_score >= threshold
    }

    /// Get the minimum dimension score
    pub fn min_score(&self) -> f64 {
        self.dimension_scores
            .values()
            .cloned()
            .fold(1.0_f64, f64::min)
    }

    /// Get the maximum dimension score
    pub fn max_score(&self) -> f64 {
        self.dimension_scores
            .values()
            .cloned()
            .fold(0.0_f64, f64::max)
    }

    /// Number of dimensions that scored above threshold
    pub fn dimensions_above(&self, threshold: f64) -> usize {
        self.dimension_scores
            .values()
            .filter(|&&s| s >= threshold)
            .count()
    }
}

impl fmt::Display for RecoveryIntegrityScore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = if self.passed {
            "✅ PASSED"
        } else {
            "❌ FAILED"
        };
        let authority = if self.authority_granted {
            "granted"
        } else {
            "denied"
        };
        write!(
            f,
            "{} RIS={:.3} restorable={} authority={} (min={:.2}, max={:.2})",
            status,
            self.total_score,
            self.is_restorable,
            authority,
            self.min_score(),
            self.max_score(),
        )
    }
}

// ─── Zero-Tolerance Check ─────────────────────────────────────────

/// Checks that no critical dimension scored zero
#[derive(Debug, Clone)]
pub struct ZeroToleranceCheck {
    /// Dimensions that must never be zero
    pub critical_dimensions: Vec<Dimension>,
}

impl ZeroToleranceCheck {
    pub fn new() -> Self {
        Self {
            critical_dimensions: vec![
                Dimension::DataIntegrity,
                Dimension::InvariantPreservation,
                Dimension::StateConsistency,
            ],
        }
    }

    /// Check if any critical dimension has zero score
    pub fn check(&self, scores: &HashMap<Dimension, f64>) -> bool {
        self.critical_dimensions
            .iter()
            .any(|dim| scores.get(dim).copied().unwrap_or(0.0) == 0.0)
    }

    /// Check with threshold (below this counts as zero)
    pub fn check_threshold(&self, scores: &HashMap<Dimension, f64>, threshold: f64) -> bool {
        self.critical_dimensions
            .iter()
            .any(|dim| scores.get(dim).copied().unwrap_or(0.0) < threshold)
    }
}

impl Default for ZeroToleranceCheck {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Authority Restorer ───────────────────────────────────────────

/// Determines whether full operation authority should be restored
#[derive(Debug, Clone)]
pub struct AuthorityRestorer {
    /// Minimum score to grant authority
    pub min_score: f64,
    /// All critical dimensions must pass
    pub require_all_critical: bool,
    /// History of authority decisions
    decisions: Arc<Mutex<Vec<AuthorityDecision>>>,
}

impl AuthorityRestorer {
    pub fn new() -> Self {
        Self {
            min_score: 0.7,
            require_all_critical: true,
            decisions: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn with_min_score(min_score: f64) -> Self {
        Self {
            min_score,
            require_all_critical: true,
            decisions: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Determine if authority should be granted
    pub fn should_grant(&self, score: &RecoveryIntegrityScore) -> bool {
        if score.has_zero_score {
            return false;
        }
        if score.total_score < self.min_score {
            return false;
        }
        if self.require_all_critical {
            let critical = vec![
                Dimension::DataIntegrity,
                Dimension::InvariantPreservation,
                Dimension::StateConsistency,
            ];
            return critical
                .iter()
                .all(|dim| score.score_for(*dim) >= self.min_score);
        }
        true
    }

    /// Record an authority decision
    pub fn record_decision(&self, granted: bool, score: f64) {
        if let Ok(mut decisions) = self.decisions.lock() {
            let count = decisions.len() + 1;
            decisions.push(AuthorityDecision {
                granted,
                score,
                decision_count: count,
            });
        }
    }

    /// Get decision history
    pub fn get_decisions(&self) -> Vec<AuthorityDecision> {
        self.decisions.lock().map(|d| d.clone()).unwrap_or_default()
    }

    /// Get total decisions
    pub fn decision_count(&self) -> usize {
        self.decisions.lock().map(|d| d.len()).unwrap_or(0)
    }
}

impl Default for AuthorityRestorer {
    fn default() -> Self {
        Self::new()
    }
}

/// Record of an authority decision
#[derive(Debug, Clone)]
pub struct AuthorityDecision {
    pub granted: bool,
    pub score: f64,
    pub decision_count: usize,
}

impl fmt::Display for AuthorityDecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = if self.granted { "GRANTED" } else { "DENIED" };
        write!(
            f,
            "#{} {} (RIS={:.3})",
            self.decision_count, status, self.score
        )
    }
}

// ─── Recovery Integrity Scorer ────────────────────────────────────

/// Configuration for recovery scoring
#[derive(Debug, Clone)]
pub struct RecoveryScorerConfig {
    /// Minimum total score for restorability
    pub min_restorable_score: f64,
    /// Minimum total score for authority
    pub min_authority_score: f64,
    /// Dimension weights
    pub weights: HashMap<Dimension, f64>,
}

impl Default for RecoveryScorerConfig {
    fn default() -> Self {
        let mut weights = HashMap::new();
        weights.insert(Dimension::DataIntegrity, 0.25);
        weights.insert(Dimension::InvariantPreservation, 0.20);
        weights.insert(Dimension::StateConsistency, 0.20);
        weights.insert(Dimension::Correctness, 0.15);
        weights.insert(Dimension::ProvenanceContinuity, 0.10);
        weights.insert(Dimension::RecoveryConfidence, 0.10);

        Self {
            min_restorable_score: 0.7,
            min_authority_score: 0.7,
            weights,
        }
    }
}

impl RecoveryScorerConfig {
    pub fn strict() -> Self {
        Self {
            min_restorable_score: 0.85,
            min_authority_score: 0.9,
            ..Default::default()
        }
    }

    pub fn relaxed() -> Self {
        Self {
            min_restorable_score: 0.5,
            min_authority_score: 0.6,
            ..Default::default()
        }
    }
}

/// Statistics for recovery scoring
#[derive(Debug, Clone, Default)]
pub struct RecoveryScorerStats {
    pub total_scored: usize,
    pub restorable_count: usize,
    pub not_restorable_count: usize,
    pub authority_granted_count: usize,
    pub authority_denied_count: usize,
    pub zero_tolerance_failures: usize,
    pub avg_score: f64,
}

impl RecoveryScorerStats {
    pub fn restorable_rate(&self) -> f64 {
        if self.total_scored == 0 {
            1.0
        } else {
            self.restorable_count as f64 / self.total_scored as f64
        }
    }
}

impl fmt::Display for RecoveryScorerStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RecoveryScorerStats: {} scored, {:.1}% restorable, {:.1}% authority, avg_RIS={:.3}",
            self.total_scored,
            self.restorable_rate() * 100.0,
            if self.total_scored > 0 {
                self.authority_granted_count as f64 / self.total_scored as f64 * 100.0
            } else {
                100.0
            },
            self.avg_score,
        )
    }
}

/// Main recovery integrity scorer
pub struct RecoveryIntegrityScorer {
    config: RecoveryScorerConfig,
    zero_tolerance: ZeroToleranceCheck,
    authority_restorer: AuthorityRestorer,
    stats: Arc<Mutex<RecoveryScorerStats>>,
    scores: Arc<Mutex<Vec<RecoveryIntegrityScore>>>,
}

impl RecoveryIntegrityScorer {
    pub fn new() -> Self {
        Self {
            config: RecoveryScorerConfig::default(),
            zero_tolerance: ZeroToleranceCheck::new(),
            authority_restorer: AuthorityRestorer::new(),
            stats: Arc::new(Mutex::new(RecoveryScorerStats::default())),
            scores: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn with_config(config: RecoveryScorerConfig) -> Self {
        let min_authority = config.min_authority_score;
        Self {
            config,
            zero_tolerance: ZeroToleranceCheck::new(),
            authority_restorer: AuthorityRestorer::with_min_score(min_authority),
            stats: Arc::new(Mutex::new(RecoveryScorerStats::default())),
            scores: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Score a recovery operation
    pub fn score(&self, input: &RecoveryInput) -> RecoveryIntegrityScore {
        let mut dimension_scores = HashMap::new();

        // 1. Data Integrity: snapshot matches post-state, no corruption
        let data_integrity = if input.data_corrupted {
            0.0
        } else if input.snapshot_hash == input.post_state_hash {
            1.0
        } else if input.snapshot_hash == input.pre_state_hash
            && input.post_state_hash == input.pre_state_hash
        {
            1.0 // state preserved
        } else {
            0.5 // partial
        };
        dimension_scores.insert(Dimension::DataIntegrity, data_integrity);

        // 2. Invariant Preservation
        let invariant_score = if input.invariants_checked == 0 {
            0.5 // no invariants checked = uncertain
        } else {
            input.invariants_passed as f64 / input.invariants_checked as f64
        };
        dimension_scores.insert(Dimension::InvariantPreservation, invariant_score);

        // 3. State Consistency: pre and post hashes match
        let consistency = if input.pre_state_hash == input.post_state_hash {
            1.0
        } else {
            0.0 // state changed = inconsistent
        };
        dimension_scores.insert(Dimension::StateConsistency, consistency);

        // 4. Correctness: no corruption + no rollback
        let correctness = if input.data_corrupted {
            0.0
        } else if input.rollback_needed {
            0.3
        } else {
            1.0
        };
        dimension_scores.insert(Dimension::Correctness, correctness);

        // 5. Provenance Continuity
        let provenance = if !input.provenance_continuous {
            0.0
        } else if input.provenance_chain_length == 0 {
            0.5
        } else {
            1.0
        };
        dimension_scores.insert(Dimension::ProvenanceContinuity, provenance);

        // 6. Recovery Confidence: based on retries and duration
        let confidence = if input.retries_used > 3 {
            0.2
        } else if input.retries_used > 0 {
            0.5 + (0.3 * (1.0 - input.retries_used as f64 / 4.0))
        } else if input.recovery_duration_ms > 5000 {
            0.3
        } else if input.recovery_duration_ms > 1000 {
            0.7
        } else {
            1.0
        };
        dimension_scores.insert(Dimension::RecoveryConfidence, confidence);

        // Calculate weighted total
        let total_score: f64 = Dimension::all()
            .iter()
            .map(|dim| {
                let score = dimension_scores.get(dim).copied().unwrap_or(0.0);
                let weight = self.config.weights.get(dim).copied().unwrap_or(0.0);
                score * weight
            })
            .sum();

        // Zero-tolerance check
        let has_zero = self.zero_tolerance.check(&dimension_scores);

        // Determine restorability
        let is_restorable = !has_zero && total_score >= self.config.min_restorable_score;

        // Authority decision
        let temp_score = RecoveryIntegrityScore {
            dimension_scores: dimension_scores.clone(),
            total_score,
            has_zero_score: has_zero,
            is_restorable,
            authority_granted: false,
            passed: false,
        };
        let authority_granted = self.authority_restorer.should_grant(&temp_score);

        let passed = is_restorable && authority_granted;

        let ris = RecoveryIntegrityScore {
            dimension_scores,
            total_score,
            has_zero_score: has_zero,
            is_restorable,
            authority_granted,
            passed,
        };

        // Record decision
        self.authority_restorer
            .record_decision(authority_granted, total_score);

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_scored += 1;
            if is_restorable {
                stats.restorable_count += 1;
            } else {
                stats.not_restorable_count += 1;
            }
            if authority_granted {
                stats.authority_granted_count += 1;
            } else {
                stats.authority_denied_count += 1;
            }
            if has_zero {
                stats.zero_tolerance_failures += 1;
            }
            let n = stats.total_scored as f64;
            stats.avg_score = (stats.avg_score * (n - 1.0) + total_score) / n;
        }

        // Store score
        if let Ok(mut scores) = self.scores.lock() {
            scores.push(ris.clone());
        }

        ris
    }

    /// Get statistics
    pub fn get_stats(&self) -> RecoveryScorerStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Get all scores
    pub fn get_scores(&self) -> Vec<RecoveryIntegrityScore> {
        self.scores.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Get authority decision history
    pub fn get_authority_decisions(&self) -> Vec<AuthorityDecision> {
        self.authority_restorer.get_decisions()
    }

    /// Clear all data
    pub fn clear(&self) {
        if let Ok(mut scores) = self.scores.lock() {
            scores.clear();
        }
        if let Ok(mut stats) = self.stats.lock() {
            *stats = RecoveryScorerStats::default();
        }
    }
}

impl Default for RecoveryIntegrityScorer {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Dimension ----

    #[test]
    fn test_dimension_all() {
        assert_eq!(Dimension::all().len(), 6);
    }

    #[test]
    fn test_dimension_display() {
        assert_eq!(format!("{}", Dimension::DataIntegrity), "DataIntegrity");
        assert_eq!(
            format!("{}", Dimension::InvariantPreservation),
            "InvariantPreservation"
        );
        assert_eq!(
            format!("{}", Dimension::StateConsistency),
            "StateConsistency"
        );
        assert_eq!(format!("{}", Dimension::Correctness), "Correctness");
        assert_eq!(
            format!("{}", Dimension::ProvenanceContinuity),
            "ProvenanceContinuity"
        );
        assert_eq!(
            format!("{}", Dimension::RecoveryConfidence),
            "RecoveryConfidence"
        );
    }

    #[test]
    fn test_dimension_default_weight() {
        assert_eq!(Dimension::DataIntegrity.default_weight(), 0.25);
        assert_eq!(Dimension::InvariantPreservation.default_weight(), 0.20);
        assert_eq!(Dimension::StateConsistency.default_weight(), 0.20);
        assert_eq!(Dimension::Correctness.default_weight(), 0.15);
        assert_eq!(Dimension::ProvenanceContinuity.default_weight(), 0.10);
        assert_eq!(Dimension::RecoveryConfidence.default_weight(), 0.10);
    }

    #[test]
    fn test_dimension_weights_sum_to_one() {
        let total: f64 = Dimension::all().iter().map(|d| d.default_weight()).sum();
        assert!((total - 1.0).abs() < 0.001);
    }

    // ---- RecoveryInput ----

    #[test]
    fn test_recovery_input_perfect() {
        let input = RecoveryInput::perfect();
        assert_eq!(input.pre_state_hash, input.post_state_hash);
        assert_eq!(input.invariants_checked, input.invariants_passed);
        assert!(!input.data_corrupted);
        assert!(!input.rollback_needed);
        assert_eq!(input.retries_used, 0);
    }

    #[test]
    fn test_recovery_input_corrupted() {
        let input = RecoveryInput::corrupted();
        assert_ne!(input.pre_state_hash, input.post_state_hash);
        assert!(input.data_corrupted);
        assert!(input.rollback_needed);
        assert!(input.retries_used > 0);
    }

    #[test]
    fn test_recovery_input_partial() {
        let input = RecoveryInput::partial();
        assert!(!input.data_corrupted);
        assert!(input.invariants_passed < input.invariants_checked);
        assert_eq!(input.retries_used, 1);
    }

    #[test]
    fn test_recovery_input_default() {
        let input = RecoveryInput::default();
        assert_eq!(input.pre_state_hash, input.post_state_hash);
    }

    // ---- RecoveryIntegrityScore ----

    #[test]
    fn test_score_score_for() {
        let mut scores = HashMap::new();
        scores.insert(Dimension::DataIntegrity, 0.9);
        scores.insert(Dimension::Correctness, 0.8);

        let ris = RecoveryIntegrityScore {
            dimension_scores: scores,
            total_score: 0.85,
            has_zero_score: false,
            is_restorable: true,
            authority_granted: true,
            passed: true,
        };

        assert_eq!(ris.score_for(Dimension::DataIntegrity), 0.9);
        assert_eq!(ris.score_for(Dimension::Correctness), 0.8);
        assert_eq!(ris.score_for(Dimension::StateConsistency), 0.0); // missing
    }

    #[test]
    fn test_score_above_threshold() {
        let ris = RecoveryIntegrityScore {
            dimension_scores: HashMap::new(),
            total_score: 0.85,
            has_zero_score: false,
            is_restorable: true,
            authority_granted: true,
            passed: true,
        };
        assert!(ris.above_threshold(0.7));
        assert!(ris.above_threshold(0.85));
        assert!(!ris.above_threshold(0.9));
    }

    #[test]
    fn test_score_min_max() {
        let mut scores = HashMap::new();
        scores.insert(Dimension::DataIntegrity, 0.5);
        scores.insert(Dimension::Correctness, 1.0);

        let ris = RecoveryIntegrityScore {
            dimension_scores: scores,
            total_score: 0.75,
            has_zero_score: false,
            is_restorable: true,
            authority_granted: true,
            passed: true,
        };

        assert_eq!(ris.min_score(), 0.5);
        assert_eq!(ris.max_score(), 1.0);
    }

    #[test]
    fn test_score_dimensions_above() {
        let mut scores = HashMap::new();
        scores.insert(Dimension::DataIntegrity, 0.9);
        scores.insert(Dimension::InvariantPreservation, 0.8);
        scores.insert(Dimension::StateConsistency, 0.6);

        let ris = RecoveryIntegrityScore {
            dimension_scores: scores,
            total_score: 0.75,
            has_zero_score: false,
            is_restorable: true,
            authority_granted: true,
            passed: true,
        };

        assert_eq!(ris.dimensions_above(0.8), 2);
        assert_eq!(ris.dimensions_above(0.5), 3);
    }

    #[test]
    fn test_score_display() {
        let ris = RecoveryIntegrityScore {
            dimension_scores: HashMap::new(),
            total_score: 0.85,
            has_zero_score: false,
            is_restorable: true,
            authority_granted: true,
            passed: true,
        };
        let display = format!("{}", ris);
        assert!(display.contains("PASSED"));
        assert!(display.contains("0.850"));
    }

    // ---- ZeroToleranceCheck ----

    #[test]
    fn test_zero_tolerance_no_zeros() {
        let check = ZeroToleranceCheck::new();
        let mut scores = HashMap::new();
        scores.insert(Dimension::DataIntegrity, 0.5);
        scores.insert(Dimension::InvariantPreservation, 0.5);
        scores.insert(Dimension::StateConsistency, 0.5);
        assert!(!check.check(&scores));
    }

    #[test]
    fn test_zero_tolerance_has_zero() {
        let check = ZeroToleranceCheck::new();
        let mut scores = HashMap::new();
        scores.insert(Dimension::DataIntegrity, 0.0);
        scores.insert(Dimension::InvariantPreservation, 0.5);
        scores.insert(Dimension::StateConsistency, 0.5);
        assert!(check.check(&scores));
    }

    #[test]
    fn test_zero_tolerance_missing_is_zero() {
        let check = ZeroToleranceCheck::new();
        let scores = HashMap::new(); // empty — all dimensions missing → 0.0
        assert!(check.check(&scores));
    }

    #[test]
    fn test_zero_tolerance_threshold() {
        let check = ZeroToleranceCheck::new();
        let mut scores = HashMap::new();
        scores.insert(Dimension::DataIntegrity, 0.3);
        scores.insert(Dimension::InvariantPreservation, 0.5);
        scores.insert(Dimension::StateConsistency, 0.5);
        assert!(check.check_threshold(&scores, 0.5)); // 0.3 < 0.5
        assert!(!check.check_threshold(&scores, 0.2)); // 0.3 >= 0.2
    }

    #[test]
    fn test_zero_tolerance_default() {
        let check = ZeroToleranceCheck::default();
        assert_eq!(check.critical_dimensions.len(), 3);
    }

    // ---- AuthorityRestorer ----

    #[test]
    fn test_authority_grant() {
        let restorer = AuthorityRestorer::new();
        let ris = RecoveryIntegrityScore {
            dimension_scores: {
                let mut s = HashMap::new();
                s.insert(Dimension::DataIntegrity, 0.9);
                s.insert(Dimension::InvariantPreservation, 0.9);
                s.insert(Dimension::StateConsistency, 0.9);
                s
            },
            total_score: 0.9,
            has_zero_score: false,
            is_restorable: true,
            authority_granted: false,
            passed: false,
        };
        assert!(restorer.should_grant(&ris));
    }

    #[test]
    fn test_authority_deny_zero() {
        let restorer = AuthorityRestorer::new();
        let ris = RecoveryIntegrityScore {
            dimension_scores: {
                let mut s = HashMap::new();
                s.insert(Dimension::DataIntegrity, 0.0);
                s.insert(Dimension::InvariantPreservation, 0.9);
                s.insert(Dimension::StateConsistency, 0.9);
                s
            },
            total_score: 0.7,
            has_zero_score: true,
            is_restorable: false,
            authority_granted: false,
            passed: false,
        };
        assert!(!restorer.should_grant(&ris));
    }

    #[test]
    fn test_authority_deny_low_score() {
        let restorer = AuthorityRestorer::new();
        let ris = RecoveryIntegrityScore {
            dimension_scores: {
                let mut s = HashMap::new();
                s.insert(Dimension::DataIntegrity, 0.5);
                s.insert(Dimension::InvariantPreservation, 0.5);
                s.insert(Dimension::StateConsistency, 0.5);
                s
            },
            total_score: 0.5,
            has_zero_score: false,
            is_restorable: false,
            authority_granted: false,
            passed: false,
        };
        assert!(!restorer.should_grant(&ris));
    }

    #[test]
    fn test_authority_record_decision() {
        let restorer = AuthorityRestorer::new();
        restorer.record_decision(true, 0.9);
        restorer.record_decision(false, 0.3);
        assert_eq!(restorer.decision_count(), 2);
        let decisions = restorer.get_decisions();
        assert!(decisions[0].granted);
        assert!(!decisions[1].granted);
    }

    #[test]
    fn test_authority_decision_display() {
        let d = AuthorityDecision {
            granted: true,
            score: 0.9,
            decision_count: 1,
        };
        let display = format!("{}", d);
        assert!(display.contains("GRANTED"));
        assert!(display.contains("0.900"));
    }

    #[test]
    fn test_authority_custom_min_score() {
        let restorer = AuthorityRestorer::with_min_score(0.9);
        let ris = RecoveryIntegrityScore {
            dimension_scores: {
                let mut s = HashMap::new();
                s.insert(Dimension::DataIntegrity, 0.85);
                s.insert(Dimension::InvariantPreservation, 0.85);
                s.insert(Dimension::StateConsistency, 0.85);
                s
            },
            total_score: 0.85,
            has_zero_score: false,
            is_restorable: true,
            authority_granted: false,
            passed: false,
        };
        assert!(!restorer.should_grant(&ris)); // 0.85 < 0.9
    }

    // ---- RecoveryScorerConfig ----

    #[test]
    fn test_config_default() {
        let config = RecoveryScorerConfig::default();
        assert_eq!(config.min_restorable_score, 0.7);
        assert_eq!(config.min_authority_score, 0.7);
        assert_eq!(config.weights.len(), 6);
    }

    #[test]
    fn test_config_strict() {
        let config = RecoveryScorerConfig::strict();
        assert_eq!(config.min_restorable_score, 0.85);
        assert_eq!(config.min_authority_score, 0.9);
    }

    #[test]
    fn test_config_relaxed() {
        let config = RecoveryScorerConfig::relaxed();
        assert_eq!(config.min_restorable_score, 0.5);
        assert_eq!(config.min_authority_score, 0.6);
    }

    // ---- RecoveryScorerStats ----

    #[test]
    fn test_stats_restorable_rate_empty() {
        let stats = RecoveryScorerStats::default();
        assert_eq!(stats.restorable_rate(), 1.0);
    }

    #[test]
    fn test_stats_restorable_rate() {
        let stats = RecoveryScorerStats {
            total_scored: 10,
            restorable_count: 8,
            ..Default::default()
        };
        assert_eq!(stats.restorable_rate(), 0.8);
    }

    #[test]
    fn test_stats_display() {
        let stats = RecoveryScorerStats {
            total_scored: 50,
            restorable_count: 45,
            authority_granted_count: 40,
            avg_score: 0.85,
            ..Default::default()
        };
        let display = format!("{}", stats);
        assert!(display.contains("50 scored"));
        assert!(display.contains("90.0% restorable"));
    }

    // ---- RecoveryIntegrityScorer ----

    #[test]
    fn test_scorer_new() {
        let scorer = RecoveryIntegrityScorer::new();
        assert_eq!(scorer.get_stats().total_scored, 0);
    }

    #[test]
    fn test_scorer_with_config() {
        let config = RecoveryScorerConfig::strict();
        let scorer = RecoveryIntegrityScorer::with_config(config);
        assert_eq!(scorer.config.min_restorable_score, 0.85);
    }

    #[test]
    fn test_scorer_perfect_recovery() {
        let scorer = RecoveryIntegrityScorer::new();
        let input = RecoveryInput::perfect();
        let score = scorer.score(&input);

        assert!(score.is_restorable);
        assert!(score.authority_granted);
        assert!(score.passed);
        assert!(!score.has_zero_score);
        assert!(score.total_score > 0.9);
    }

    #[test]
    fn test_scorer_corrupted_recovery() {
        let scorer = RecoveryIntegrityScorer::new();
        let input = RecoveryInput::corrupted();
        let score = scorer.score(&input);

        assert!(!score.is_restorable);
        assert!(!score.passed);
        assert!(score.has_zero_score);
        assert!(score.total_score < 0.5);
    }

    #[test]
    fn test_scorer_partial_recovery() {
        let scorer = RecoveryIntegrityScorer::new();
        let input = RecoveryInput::partial();
        let score = scorer.score(&input);

        // Partial should be somewhat restorable
        assert!(score.total_score > 0.5);
    }

    #[test]
    fn test_scorer_dimension_scores() {
        let scorer = RecoveryIntegrityScorer::new();
        let input = RecoveryInput::perfect();
        let score = scorer.score(&input);

        // All dimensions should be high for perfect recovery
        assert!(score.score_for(Dimension::DataIntegrity) >= 0.9);
        assert!(score.score_for(Dimension::InvariantPreservation) >= 0.9);
        assert!(score.score_for(Dimension::StateConsistency) >= 0.9);
        assert!(score.score_for(Dimension::Correctness) >= 0.9);
    }

    #[test]
    fn test_scorer_stats_updated() {
        let scorer = RecoveryIntegrityScorer::new();
        scorer.score(&RecoveryInput::perfect());
        scorer.score(&RecoveryInput::corrupted());

        let stats = scorer.get_stats();
        assert_eq!(stats.total_scored, 2);
        assert_eq!(stats.restorable_count, 1);
        assert_eq!(stats.not_restorable_count, 1);
    }

    #[test]
    fn test_scorer_scores_stored() {
        let scorer = RecoveryIntegrityScorer::new();
        scorer.score(&RecoveryInput::perfect());
        let scores = scorer.get_scores();
        assert_eq!(scores.len(), 1);
    }

    #[test]
    fn test_scorer_authority_decisions() {
        let scorer = RecoveryIntegrityScorer::new();
        scorer.score(&RecoveryInput::perfect());
        scorer.score(&RecoveryInput::corrupted());

        let decisions = scorer.get_authority_decisions();
        assert_eq!(decisions.len(), 2);
    }

    #[test]
    fn test_scorer_clear() {
        let scorer = RecoveryIntegrityScorer::new();
        scorer.score(&RecoveryInput::perfect());
        scorer.clear();
        assert_eq!(scorer.get_scores().len(), 0);
        assert_eq!(scorer.get_stats().total_scored, 0);
    }

    #[test]
    fn test_scorer_data_corruption_zero() {
        let scorer = RecoveryIntegrityScorer::new();
        let mut input = RecoveryInput::perfect();
        input.data_corrupted = true;
        let score = scorer.score(&input);

        // Data corruption should zero DataIntegrity
        assert_eq!(score.score_for(Dimension::DataIntegrity), 0.0);
        assert!(score.has_zero_score);
    }

    #[test]
    fn test_scorer_state_change_zero() {
        let scorer = RecoveryIntegrityScorer::new();
        let mut input = RecoveryInput::perfect();
        input.post_state_hash = 0x9999; // different from pre
        let score = scorer.score(&input);

        // State changed = inconsistent
        assert_eq!(score.score_for(Dimension::StateConsistency), 0.0);
        assert!(score.has_zero_score);
    }

    #[test]
    fn test_scorer_invariant_failure() {
        let scorer = RecoveryIntegrityScorer::new();
        let mut input = RecoveryInput::perfect();
        input.invariants_checked = 10;
        input.invariants_passed = 0; // all failed
        let score = scorer.score(&input);

        assert_eq!(score.score_for(Dimension::InvariantPreservation), 0.0);
        assert!(score.has_zero_score);
    }

    // ---- Integration ----

    #[test]
    fn test_integration_perfect_pipeline() {
        let scorer = RecoveryIntegrityScorer::new();

        let inputs: Vec<RecoveryInput> = (0..10).map(|_| RecoveryInput::perfect()).collect();
        for input in &inputs {
            let score = scorer.score(input);
            assert!(score.passed);
        }

        let stats = scorer.get_stats();
        assert_eq!(stats.total_scored, 10);
        assert_eq!(stats.restorable_count, 10);
        assert_eq!(stats.authority_granted_count, 10);
    }

    #[test]
    fn test_integration_mixed_quality() {
        let scorer = RecoveryIntegrityScorer::new();

        scorer.score(&RecoveryInput::perfect());
        scorer.score(&RecoveryInput::partial());
        scorer.score(&RecoveryInput::corrupted());

        let stats = scorer.get_stats();
        assert_eq!(stats.total_scored, 3);
        // Perfect and partial should be restorable, corrupted should not
        assert!(stats.restorable_count >= 1);
        assert!(stats.not_restorable_count >= 1);
    }

    #[test]
    fn test_integration_authority_consistency() {
        let scorer = RecoveryIntegrityScorer::new();

        for _ in 0..5 {
            scorer.score(&RecoveryInput::perfect());
        }

        let decisions = scorer.get_authority_decisions();
        assert_eq!(decisions.len(), 5);
        assert!(decisions.iter().all(|d| d.granted));
    }

    #[test]
    fn test_integration_scoring_range() {
        let scorer = RecoveryIntegrityScorer::new();

        let score = scorer.score(&RecoveryInput::perfect());
        assert!(score.total_score >= 0.0 && score.total_score <= 1.0);

        let score = scorer.score(&RecoveryInput::corrupted());
        assert!(score.total_score >= 0.0 && score.total_score <= 1.0);
    }

    #[test]
    fn test_integration_all_dimensions_scored() {
        let scorer = RecoveryIntegrityScorer::new();
        let score = scorer.score(&RecoveryInput::perfect());

        for dim in Dimension::all() {
            assert!(
                score.dimension_scores.contains_key(dim),
                "Missing dimension: {:?}",
                dim
            );
        }
    }
}
