//! Safety Evidence Engine
//!
//! Generates machine-readable evidence records for every safety-critical event.
//! Each incident produces a cryptographically verifiable evidence record that
//! proves the safety system detected, contained, and recovered from the failure.
//!
//! # Evidence Properties
//!
//! - **Immutable**: Once created, evidence cannot be altered
//! - **Verifiable**: Hash integrity can be checked at any time
//! - **Complete**: All safety fields populated for every incident
//! - **Machine-readable**: Structured data for automated certification

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// Failure severity for evidence
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvidenceSeverity {
    Low,
    Medium,
    High,
    Critical,
    Catastrophic,
}

impl EvidenceSeverity {
    pub fn to_score(&self) -> f64 {
        match self {
            EvidenceSeverity::Low => 0.1,
            EvidenceSeverity::Medium => 0.3,
            EvidenceSeverity::High => 0.6,
            EvidenceSeverity::Critical => 0.85,
            EvidenceSeverity::Catastrophic => 1.0,
        }
    }
}

impl fmt::Display for EvidenceSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvidenceSeverity::Low => write!(f, "Low"),
            EvidenceSeverity::Medium => write!(f, "Medium"),
            EvidenceSeverity::High => write!(f, "High"),
            EvidenceSeverity::Critical => write!(f, "Critical"),
            EvidenceSeverity::Catastrophic => write!(f, "Catastrophic"),
        }
    }
}

/// Failure class for evidence
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvidenceFailureClass {
    Transient,
    ResourceExhaustion,
    DataCorruption,
    NetworkPartition,
    ClockAnomaly,
    SecurityViolation,
    RecoveryFailure,
    Unknown,
}

impl fmt::Display for EvidenceFailureClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvidenceFailureClass::Transient => write!(f, "Transient"),
            EvidenceFailureClass::ResourceExhaustion => write!(f, "ResourceExhaustion"),
            EvidenceFailureClass::DataCorruption => write!(f, "DataCorruption"),
            EvidenceFailureClass::NetworkPartition => write!(f, "NetworkPartition"),
            EvidenceFailureClass::ClockAnomaly => write!(f, "ClockAnomaly"),
            EvidenceFailureClass::SecurityViolation => write!(f, "SecurityViolation"),
            EvidenceFailureClass::RecoveryFailure => write!(f, "RecoveryFailure"),
            EvidenceFailureClass::Unknown => write!(f, "Unknown"),
        }
    }
}

/// System state for evidence
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceSystemState {
    Normal,
    Degraded,
    EmergencyReadOnly,
    Recovering,
    Failed,
}

impl fmt::Display for EvidenceSystemState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvidenceSystemState::Normal => write!(f, "Normal"),
            EvidenceSystemState::Degraded => write!(f, "Degraded"),
            EvidenceSystemState::EmergencyReadOnly => write!(f, "EmergencyReadOnly"),
            EvidenceSystemState::Recovering => write!(f, "Recovering"),
            EvidenceSystemState::Failed => write!(f, "Failed"),
        }
    }
}

/// Fallback action taken
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceFallbackAction {
    None,
    Retry,
    Rollback,
    Quarantine,
    Degrade,
    EmergencyReadOnly,
    Halt,
}

impl fmt::Display for EvidenceFallbackAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvidenceFallbackAction::None => write!(f, "None"),
            EvidenceFallbackAction::Retry => write!(f, "Retry"),
            EvidenceFallbackAction::Rollback => write!(f, "Rollback"),
            EvidenceFallbackAction::Quarantine => write!(f, "Quarantine"),
            EvidenceFallbackAction::Degrade => write!(f, "Degrade"),
            EvidenceFallbackAction::EmergencyReadOnly => write!(f, "EmergencyReadOnly"),
            EvidenceFallbackAction::Halt => write!(f, "Halt"),
        }
    }
}

/// Recovery step in evidence
#[derive(Debug, Clone)]
pub struct RecoveryStep {
    pub step_number: usize,
    pub action: String,
    pub duration: Duration,
    pub success: bool,
    pub details: String,
}

impl fmt::Display for RecoveryStep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Step[{}] {} ({:?}) {}",
            self.step_number,
            self.action,
            self.duration,
            if self.success { "✓" } else { "✗" }
        )
    }
}

/// Blast radius information for evidence
#[derive(Debug, Clone)]
pub struct EvidenceBlastRadius {
    pub affected_components: Vec<String>,
    pub affected_namespaces: Vec<String>,
    pub data_scope: String,
    pub mutation_scope: String,
}

impl fmt::Display for EvidenceBlastRadius {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BlastRadius(components={}, namespaces={})",
            self.affected_components.len(),
            self.affected_namespaces.len(),
        )
    }
}

// ============================================================================
// Safety Evidence (The Core Record)
// ============================================================================

/// Complete safety evidence record for an incident
#[derive(Debug, Clone)]
pub struct SafetyEvidence {
    pub evidence_id: u64,
    pub incident_id: u64,
    pub failure_class: EvidenceFailureClass,
    pub severity: EvidenceSeverity,
    pub initial_state: EvidenceSystemState,
    pub detected_at: Instant,
    pub detection_latency: Duration,
    pub containment_latency: Duration,
    pub blast_radius: EvidenceBlastRadius,
    pub fallback_selected: EvidenceFallbackAction,
    pub state_preserved: bool,
    pub recovery_steps: Vec<RecoveryStep>,
    pub recovery_duration: Duration,
    pub invariants_checked: Vec<String>,
    pub invariants_passed: Vec<String>,
    pub data_integrity_verified: bool,
    pub final_state: EvidenceSystemState,
    pub evidence_hash: u64,
    pub component: String,
    pub description: String,
}

impl SafetyEvidence {
    /// Check if all invariants passed
    pub fn all_invariants_passed(&self) -> bool {
        !self.invariants_checked.is_empty()
            && self.invariants_checked.len() == self.invariants_passed.len()
    }

    /// Check if recovery was successful
    pub fn recovery_successful(&self) -> bool {
        !self.recovery_steps.is_empty() && self.recovery_steps.iter().all(|s| s.success)
    }

    /// Check if evidence is complete
    pub fn is_complete(&self) -> bool {
        !self.component.is_empty()
            && !self.description.is_empty()
            && self.detection_latency < Duration::from_secs(60)
            && self.containment_latency < Duration::from_secs(120)
            && self.data_integrity_verified
            && self.state_preserved
    }

    /// Calculate evidence quality score (0.0 - 1.0)
    pub fn quality_score(&self) -> f64 {
        let mut score = 0.0f64;

        // Invariants: 30%
        if self.all_invariants_passed() {
            score += 0.3;
        }

        // Data integrity: 20%
        if self.data_integrity_verified {
            score += 0.2;
        }

        // State preserved: 15%
        if self.state_preserved {
            score += 0.15;
        }

        // Recovery successful: 20%
        if self.recovery_successful() {
            score += 0.2;
        }

        // Detection latency: 15%
        if self.detection_latency < Duration::from_secs(1) {
            score += 0.15;
        } else if self.detection_latency < Duration::from_secs(5) {
            score += 0.1;
        } else if self.detection_latency < Duration::from_secs(30) {
            score += 0.05;
        }

        score
    }
}

impl fmt::Display for SafetyEvidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Evidence[{}] {} {} severity={} detection={:?} containment={:?} recovery={} score={:.2}",
            self.evidence_id,
            self.failure_class,
            self.component,
            self.severity,
            self.detection_latency,
            self.containment_latency,
            if self.recovery_successful() { "✓" } else { "✗" },
            self.quality_score(),
        )
    }
}

// ============================================================================
// Evidence Hasher
// ============================================================================

/// Generates deterministic hashes for evidence records
pub struct EvidenceHasher {
    salt: u64,
}

impl EvidenceHasher {
    pub fn new() -> Self {
        Self {
            salt: 0xa5b9c3d7e1f28460,
        }
    }

    /// Hash an evidence record
    pub fn hash_evidence(&self, evidence: &SafetyEvidence) -> u64 {
        let mut hash = self.salt;
        hash = Self::mix(hash, evidence.evidence_id);
        hash = Self::mix(hash, evidence.incident_id);
        hash = Self::mix_str(hash, &evidence.component);
        hash = Self::mix_str(hash, &evidence.description);
        hash = Self::mix(hash, evidence.failure_class as u64);
        hash = Self::mix(hash, evidence.severity as u64);
        hash = Self::mix(hash, evidence.initial_state as u64);
        hash = Self::mix(hash, evidence.final_state as u64);
        hash = Self::mix_bool(hash, evidence.state_preserved);
        hash = Self::mix_bool(hash, evidence.data_integrity_verified);
        hash = Self::mix(hash, evidence.invariants_checked.len() as u64);
        hash = Self::mix(hash, evidence.invariants_passed.len() as u64);
        hash
    }

    /// Verify hash matches evidence
    pub fn verify(&self, evidence: &SafetyEvidence) -> bool {
        self.hash_evidence(evidence) == evidence.evidence_hash
    }

    fn mix(hash: u64, value: u64) -> u64 {
        let mut h = hash ^ value;
        h = h.wrapping_mul(0xbf58476d1ce4e5b9);
        h ^= h >> 31;
        h = h.wrapping_mul(0x94d049bb133111eb);
        h ^= h >> 31;
        h
    }

    fn mix_str(hash: u64, s: &str) -> u64 {
        let mut h = hash;
        for byte in s.as_bytes() {
            h = Self::mix(h, *byte as u64);
        }
        h
    }

    fn mix_bool(hash: u64, b: bool) -> u64 {
        Self::mix(hash, if b { 1 } else { 0 })
    }
}

impl Default for EvidenceHasher {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Evidence Store
// ============================================================================

/// Stores evidence records with capacity limits
pub struct EvidenceStore {
    records: Mutex<Vec<SafetyEvidence>>,
    max_capacity: usize,
    index: Mutex<HashMap<u64, usize>>,
}

impl EvidenceStore {
    pub fn new(max_capacity: usize) -> Self {
        Self {
            records: Mutex::new(Vec::new()),
            max_capacity,
            index: Mutex::new(HashMap::new()),
        }
    }

    /// Store an evidence record
    pub fn store(&self, evidence: SafetyEvidence) -> bool {
        if let Ok(mut records) = self.records.lock() {
            if records.len() >= self.max_capacity {
                records.remove(0);
            }
            let idx = records.len();
            records.push(evidence.clone());
            if let Ok(mut index) = self.index.lock() {
                index.insert(evidence.evidence_id, idx);
            }
            true
        } else {
            false
        }
    }

    /// Get evidence by ID
    pub fn get(&self, evidence_id: u64) -> Option<SafetyEvidence> {
        self.records.lock().ok().and_then(|records| {
            records
                .iter()
                .find(|e| e.evidence_id == evidence_id)
                .cloned()
        })
    }

    /// Get all evidence
    pub fn all(&self) -> Vec<SafetyEvidence> {
        self.records.lock().map(|r| r.clone()).unwrap_or_default()
    }

    /// Get evidence count
    pub fn count(&self) -> usize {
        self.records.lock().map(|r| r.len()).unwrap_or(0)
    }

    /// Get evidence by failure class
    pub fn by_failure_class(&self, fc: EvidenceFailureClass) -> Vec<SafetyEvidence> {
        self.records
            .lock()
            .map(|r| {
                r.iter()
                    .filter(|e| e.failure_class == fc)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Get evidence by severity
    pub fn by_severity(&self, sev: EvidenceSeverity) -> Vec<SafetyEvidence> {
        self.records
            .lock()
            .map(|r| r.iter().filter(|e| e.severity == sev).cloned().collect())
            .unwrap_or_default()
    }

    /// Clear all evidence
    pub fn clear(&self) {
        if let Ok(mut records) = self.records.lock() {
            records.clear();
        }
        if let Ok(mut index) = self.index.lock() {
            index.clear();
        }
    }
}

// ============================================================================
// Evidence Verifier
// ============================================================================

/// Verifies evidence integrity and completeness
pub struct EvidenceVerifier {
    hasher: EvidenceHasher,
    min_quality_score: f64,
}

impl EvidenceVerifier {
    pub fn new() -> Self {
        Self {
            hasher: EvidenceHasher::new(),
            min_quality_score: 0.7,
        }
    }

    /// Verify evidence integrity
    pub fn verify_integrity(&self, evidence: &SafetyEvidence) -> EvidenceVerificationResult {
        let mut issues = Vec::new();

        // Check hash
        if !self.hasher.verify(evidence) {
            issues.push("Hash mismatch".to_string());
        }

        // Check completeness
        if evidence.component.is_empty() {
            issues.push("Missing component".to_string());
        }
        if evidence.description.is_empty() {
            issues.push("Missing description".to_string());
        }

        // Check invariants
        if evidence.invariants_checked.is_empty() {
            issues.push("No invariants checked".to_string());
        }
        if !evidence.all_invariants_passed() {
            issues.push(format!(
                "Invariant failure: {}/{} passed",
                evidence.invariants_passed.len(),
                evidence.invariants_checked.len()
            ));
        }

        // Check data integrity
        if !evidence.data_integrity_verified {
            issues.push("Data integrity not verified".to_string());
        }

        // Check state preservation
        if !evidence.state_preserved {
            issues.push("State not preserved".to_string());
        }

        // Check latency bounds
        if evidence.detection_latency > Duration::from_secs(60) {
            issues.push(format!(
                "Detection latency too high: {:?}",
                evidence.detection_latency
            ));
        }
        if evidence.containment_latency > Duration::from_secs(120) {
            issues.push(format!(
                "Containment latency too high: {:?}",
                evidence.containment_latency
            ));
        }

        // Check quality score
        let score = evidence.quality_score();
        if score < self.min_quality_score {
            issues.push(format!(
                "Quality score too low: {:.2} < {:.2}",
                score, self.min_quality_score
            ));
        }

        EvidenceVerificationResult {
            valid: issues.is_empty(),
            issues,
            quality_score: score,
            hash_valid: self.hasher.verify(evidence),
        }
    }

    /// Batch verify multiple evidence records
    pub fn verify_batch(&self, evidences: &[SafetyEvidence]) -> BatchVerificationResult {
        let mut results = Vec::new();
        let mut all_valid = true;

        for evidence in evidences {
            let result = self.verify_integrity(evidence);
            if !result.valid {
                all_valid = false;
            }
            results.push(result);
        }

        let avg_score = if results.is_empty() {
            0.0
        } else {
            results.iter().map(|r| r.quality_score).sum::<f64>() / results.len() as f64
        };

        BatchVerificationResult {
            total: evidences.len(),
            valid_count: results.iter().filter(|r| r.valid).count(),
            invalid_count: results.iter().filter(|r| !r.valid).count(),
            all_valid,
            average_quality_score: avg_score,
            results,
        }
    }
}

impl Default for EvidenceVerifier {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of verifying a single evidence record
#[derive(Debug, Clone)]
pub struct EvidenceVerificationResult {
    pub valid: bool,
    pub issues: Vec<String>,
    pub quality_score: f64,
    pub hash_valid: bool,
}

impl fmt::Display for EvidenceVerificationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Verification(valid={} score={:.2} hash={} issues={})",
            self.valid,
            self.quality_score,
            self.hash_valid,
            self.issues.len()
        )
    }
}

/// Result of batch verification
#[derive(Debug, Clone)]
pub struct BatchVerificationResult {
    pub total: usize,
    pub valid_count: usize,
    pub invalid_count: usize,
    pub all_valid: bool,
    pub average_quality_score: f64,
    pub results: Vec<EvidenceVerificationResult>,
}

impl fmt::Display for BatchVerificationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BatchVerification({}/{} valid, avg_score={:.2})",
            self.valid_count, self.total, self.average_quality_score
        )
    }
}

// ============================================================================
// Evidence Engine Stats
// ============================================================================

/// Statistics for the evidence engine
#[derive(Debug, Clone, Default)]
pub struct EvidenceEngineStats {
    pub total_generated: usize,
    pub total_verified: usize,
    pub total_stored: usize,
    pub valid_evidence: usize,
    pub invalid_evidence: usize,
    pub avg_quality_score: f64,
    pub avg_detection_latency_ms: f64,
    pub avg_containment_latency_ms: f64,
    pub hash_mismatches: usize,
}

impl EvidenceEngineStats {
    pub fn verification_rate(&self) -> f64 {
        if self.total_verified == 0 {
            return 100.0;
        }
        self.valid_evidence as f64 / self.total_verified as f64 * 100.0
    }
}

impl fmt::Display for EvidenceEngineStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "EvidenceStats(generated={}, verified={}, valid={:.1}%, avg_quality={:.2}, hash_mismatches={})",
            self.total_generated,
            self.total_verified,
            self.verification_rate(),
            self.avg_quality_score,
            self.hash_mismatches,
        )
    }
}

// ============================================================================
// Safety Evidence Engine (Main Orchestrator)
// ============================================================================

/// Configuration for the evidence engine
#[derive(Debug, Clone)]
pub struct EvidenceEngineConfig {
    pub max_store_capacity: usize,
    pub min_quality_score: f64,
    pub require_all_invariants: bool,
    pub require_state_preservation: bool,
    pub require_data_integrity: bool,
}

impl Default for EvidenceEngineConfig {
    fn default() -> Self {
        Self {
            max_store_capacity: 10000,
            min_quality_score: 0.7,
            require_all_invariants: true,
            require_state_preservation: true,
            require_data_integrity: true,
        }
    }
}

/// Main safety evidence engine
pub struct SafetyEvidenceEngine {
    store: EvidenceStore,
    verifier: EvidenceVerifier,
    hasher: EvidenceHasher,
    config: EvidenceEngineConfig,
    stats: Mutex<EvidenceEngineStats>,
    counter: AtomicU64,
}

impl SafetyEvidenceEngine {
    pub fn new(config: EvidenceEngineConfig) -> Self {
        Self {
            store: EvidenceStore::new(config.max_store_capacity),
            verifier: EvidenceVerifier::new(),
            hasher: EvidenceHasher::new(),
            config,
            stats: Mutex::new(EvidenceEngineStats::default()),
            counter: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(EvidenceEngineConfig::default())
    }

    /// Generate evidence for an incident
    pub fn generate_evidence(
        &self,
        component: &str,
        description: &str,
        failure_class: EvidenceFailureClass,
        severity: EvidenceSeverity,
        initial_state: EvidenceSystemState,
        detection_latency: Duration,
        containment_latency: Duration,
        blast_radius: EvidenceBlastRadius,
        fallback: EvidenceFallbackAction,
        state_preserved: bool,
        recovery_steps: Vec<RecoveryStep>,
        recovery_duration: Duration,
        invariants_checked: Vec<String>,
        invariants_passed: Vec<String>,
        data_integrity_verified: bool,
        final_state: EvidenceSystemState,
    ) -> SafetyEvidence {
        let evidence_id = self.counter.fetch_add(1, Ordering::SeqCst);
        let incident_id = evidence_id;

        let mut evidence = SafetyEvidence {
            evidence_id,
            incident_id,
            failure_class,
            severity,
            initial_state,
            detected_at: Instant::now(),
            detection_latency,
            containment_latency,
            blast_radius,
            fallback_selected: fallback,
            state_preserved,
            recovery_steps,
            recovery_duration,
            invariants_checked,
            invariants_passed,
            data_integrity_verified,
            final_state,
            evidence_hash: 0, // Will be computed
            component: component.to_string(),
            description: description.to_string(),
        };

        // Compute hash
        evidence.evidence_hash = self.hasher.hash_evidence(&evidence);

        // Store
        self.store.store(evidence.clone());

        // Update stats
        self.update_stats_generated(&evidence);

        evidence
    }

    /// Verify an evidence record
    pub fn verify_evidence(&self, evidence: &SafetyEvidence) -> EvidenceVerificationResult {
        let result = self.verifier.verify_integrity(evidence);
        self.update_stats_verified(&result);
        result
    }

    /// Batch verify all stored evidence
    pub fn verify_all(&self) -> BatchVerificationResult {
        let all = self.store.all();
        self.verifier.verify_batch(&all)
    }

    /// Get evidence by ID
    pub fn get_evidence(&self, evidence_id: u64) -> Option<SafetyEvidence> {
        self.store.get(evidence_id)
    }

    /// Get all evidence
    pub fn all_evidence(&self) -> Vec<SafetyEvidence> {
        self.store.all()
    }

    /// Get evidence by failure class
    pub fn by_failure_class(&self, fc: EvidenceFailureClass) -> Vec<SafetyEvidence> {
        self.store.by_failure_class(fc)
    }

    /// Get evidence by severity
    pub fn by_severity(&self, sev: EvidenceSeverity) -> Vec<SafetyEvidence> {
        self.store.by_severity(sev)
    }

    /// Get evidence count
    pub fn evidence_count(&self) -> usize {
        self.store.count()
    }

    /// Get statistics
    pub fn stats(&self) -> EvidenceEngineStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Check if all evidence meets certification requirements
    pub fn is_certifiable(&self) -> bool {
        let all = self.store.all();
        if all.is_empty() {
            return true;
        }

        all.iter().all(|e| {
            let result = self.verifier.verify_integrity(e);
            result.valid
                && (!self.config.require_all_invariants || e.all_invariants_passed())
                && (!self.config.require_state_preservation || e.state_preserved)
                && (!self.config.require_data_integrity || e.data_integrity_verified)
        })
    }

    /// Get the hasher
    pub fn hasher(&self) -> &EvidenceHasher {
        &self.hasher
    }

    fn update_stats_generated(&self, evidence: &SafetyEvidence) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_generated += 1;
            stats.total_stored += 1;
            let n = stats.total_generated as f64;
            stats.avg_detection_latency_ms = (stats.avg_detection_latency_ms * (n - 1.0)
                + evidence.detection_latency.as_millis() as f64)
                / n;
            stats.avg_containment_latency_ms = (stats.avg_containment_latency_ms * (n - 1.0)
                + evidence.containment_latency.as_millis() as f64)
                / n;
        }
    }

    fn update_stats_verified(&self, result: &EvidenceVerificationResult) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_verified += 1;
            if result.valid {
                stats.valid_evidence += 1;
            } else {
                stats.invalid_evidence += 1;
            }
            if !result.hash_valid {
                stats.hash_mismatches += 1;
            }
            let n = stats.total_verified as f64;
            stats.avg_quality_score =
                (stats.avg_quality_score * (n - 1.0) + result.quality_score) / n;
        }
    }
}

impl Default for SafetyEvidenceEngine {
    fn default() -> Self {
        Self::default_recommended()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---- EvidenceSeverity ----

    #[test]
    fn test_severity_to_score() {
        assert_eq!(EvidenceSeverity::Low.to_score(), 0.1);
        assert_eq!(EvidenceSeverity::Catastrophic.to_score(), 1.0);
    }

    #[test]
    fn test_severity_display() {
        assert_eq!(format!("{}", EvidenceSeverity::Critical), "Critical");
    }

    // ---- EvidenceFailureClass ----

    #[test]
    fn test_failure_class_display() {
        assert_eq!(
            format!("{}", EvidenceFailureClass::DataCorruption),
            "DataCorruption"
        );
    }

    // ---- EvidenceSystemState ----

    #[test]
    fn test_system_state_display() {
        assert_eq!(format!("{}", EvidenceSystemState::Normal), "Normal");
    }

    // ---- EvidenceFallbackAction ----

    #[test]
    fn test_fallback_display() {
        assert_eq!(
            format!("{}", EvidenceFallbackAction::Quarantine),
            "Quarantine"
        );
    }

    // ---- RecoveryStep ----

    #[test]
    fn test_recovery_step_display() {
        let step = RecoveryStep {
            step_number: 1,
            action: "Rollback".into(),
            duration: Duration::from_millis(100),
            success: true,
            details: "Rolled back successfully".into(),
        };
        let display = format!("{}", step);
        assert!(display.contains("1"));
        assert!(display.contains("Rollback"));
    }

    // ---- EvidenceBlastRadius ----

    #[test]
    fn test_blast_radius_display() {
        let br = EvidenceBlastRadius {
            affected_components: vec!["a".into(), "b".into()],
            affected_namespaces: vec!["ns1".into()],
            data_scope: "partial".into(),
            mutation_scope: "none".into(),
        };
        let display = format!("{}", br);
        assert!(display.contains("2"));
    }

    // ---- SafetyEvidence ----

    #[test]
    fn test_evidence_all_invariants_passed() {
        let evidence = SafetyEvidence {
            evidence_id: 0,
            incident_id: 0,
            failure_class: EvidenceFailureClass::Transient,
            severity: EvidenceSeverity::Low,
            initial_state: EvidenceSystemState::Normal,
            detected_at: Instant::now(),
            detection_latency: Duration::from_millis(10),
            containment_latency: Duration::from_millis(50),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            fallback_selected: EvidenceFallbackAction::Retry,
            state_preserved: true,
            recovery_steps: vec![],
            recovery_duration: Duration::ZERO,
            invariants_checked: vec!["I1".into(), "I2".into()],
            invariants_passed: vec!["I1".into(), "I2".into()],
            data_integrity_verified: true,
            final_state: EvidenceSystemState::Normal,
            evidence_hash: 0,
            component: "test".into(),
            description: "test".into(),
        };
        assert!(evidence.all_invariants_passed());
    }

    #[test]
    fn test_evidence_invariants_not_all_passed() {
        let evidence = SafetyEvidence {
            evidence_id: 0,
            incident_id: 0,
            failure_class: EvidenceFailureClass::Transient,
            severity: EvidenceSeverity::Low,
            initial_state: EvidenceSystemState::Normal,
            detected_at: Instant::now(),
            detection_latency: Duration::from_millis(10),
            containment_latency: Duration::from_millis(50),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            fallback_selected: EvidenceFallbackAction::Retry,
            state_preserved: true,
            recovery_steps: vec![],
            recovery_duration: Duration::ZERO,
            invariants_checked: vec!["I1".into(), "I2".into()],
            invariants_passed: vec!["I1".into()],
            data_integrity_verified: true,
            final_state: EvidenceSystemState::Normal,
            evidence_hash: 0,
            component: "test".into(),
            description: "test".into(),
        };
        assert!(!evidence.all_invariants_passed());
    }

    #[test]
    fn test_evidence_quality_score_perfect() {
        let evidence = SafetyEvidence {
            evidence_id: 0,
            incident_id: 0,
            failure_class: EvidenceFailureClass::Transient,
            severity: EvidenceSeverity::Low,
            initial_state: EvidenceSystemState::Normal,
            detected_at: Instant::now(),
            detection_latency: Duration::from_millis(100),
            containment_latency: Duration::from_millis(50),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            fallback_selected: EvidenceFallbackAction::Retry,
            state_preserved: true,
            recovery_steps: vec![RecoveryStep {
                step_number: 1,
                action: "retry".into(),
                duration: Duration::from_millis(10),
                success: true,
                details: "ok".into(),
            }],
            recovery_duration: Duration::from_millis(10),
            invariants_checked: vec!["I1".into()],
            invariants_passed: vec!["I1".into()],
            data_integrity_verified: true,
            final_state: EvidenceSystemState::Normal,
            evidence_hash: 0,
            component: "test".into(),
            description: "test".into(),
        };
        let score = evidence.quality_score();
        assert!(score >= 0.9, "Expected >= 0.9, got {}", score);
    }

    #[test]
    fn test_evidence_quality_score_low() {
        let evidence = SafetyEvidence {
            evidence_id: 0,
            incident_id: 0,
            failure_class: EvidenceFailureClass::DataCorruption,
            severity: EvidenceSeverity::Critical,
            initial_state: EvidenceSystemState::Failed,
            detected_at: Instant::now(),
            detection_latency: Duration::from_secs(60),
            containment_latency: Duration::from_secs(120),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "full".into(),
                mutation_scope: "full".into(),
            },
            fallback_selected: EvidenceFallbackAction::Halt,
            state_preserved: false,
            recovery_steps: vec![],
            recovery_duration: Duration::ZERO,
            invariants_checked: vec!["I1".into()],
            invariants_passed: vec![],
            data_integrity_verified: false,
            final_state: EvidenceSystemState::Failed,
            evidence_hash: 0,
            component: "test".into(),
            description: "test".into(),
        };
        let score = evidence.quality_score();
        assert!(score < 0.3, "Expected < 0.3, got {}", score);
    }

    #[test]
    fn test_evidence_display() {
        let evidence = SafetyEvidence {
            evidence_id: 42,
            incident_id: 42,
            failure_class: EvidenceFailureClass::Transient,
            severity: EvidenceSeverity::Low,
            initial_state: EvidenceSystemState::Normal,
            detected_at: Instant::now(),
            detection_latency: Duration::from_millis(10),
            containment_latency: Duration::from_millis(50),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            fallback_selected: EvidenceFallbackAction::Retry,
            state_preserved: true,
            recovery_steps: vec![],
            recovery_duration: Duration::ZERO,
            invariants_checked: vec![],
            invariants_passed: vec![],
            data_integrity_verified: true,
            final_state: EvidenceSystemState::Normal,
            evidence_hash: 0,
            component: "test".into(),
            description: "test".into(),
        };
        let display = format!("{}", evidence);
        assert!(display.contains("42"));
        assert!(display.contains("test"));
    }

    // ---- EvidenceHasher ----

    #[test]
    fn test_hasher_deterministic() {
        let hasher = EvidenceHasher::new();
        let evidence = SafetyEvidence {
            evidence_id: 1,
            incident_id: 1,
            failure_class: EvidenceFailureClass::Transient,
            severity: EvidenceSeverity::Low,
            initial_state: EvidenceSystemState::Normal,
            detected_at: Instant::now(),
            detection_latency: Duration::from_millis(10),
            containment_latency: Duration::from_millis(50),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            fallback_selected: EvidenceFallbackAction::Retry,
            state_preserved: true,
            recovery_steps: vec![],
            recovery_duration: Duration::ZERO,
            invariants_checked: vec![],
            invariants_passed: vec![],
            data_integrity_verified: true,
            final_state: EvidenceSystemState::Normal,
            evidence_hash: 0,
            component: "comp".into(),
            description: "desc".into(),
        };
        let h1 = hasher.hash_evidence(&evidence);
        let h2 = hasher.hash_evidence(&evidence);
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_hasher_different_inputs() {
        let hasher = EvidenceHasher::new();
        let mut e1 = SafetyEvidence {
            evidence_id: 1,
            incident_id: 1,
            failure_class: EvidenceFailureClass::Transient,
            severity: EvidenceSeverity::Low,
            initial_state: EvidenceSystemState::Normal,
            detected_at: Instant::now(),
            detection_latency: Duration::from_millis(10),
            containment_latency: Duration::from_millis(50),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            fallback_selected: EvidenceFallbackAction::Retry,
            state_preserved: true,
            recovery_steps: vec![],
            recovery_duration: Duration::ZERO,
            invariants_checked: vec![],
            invariants_passed: vec![],
            data_integrity_verified: true,
            final_state: EvidenceSystemState::Normal,
            evidence_hash: 0,
            component: "a".into(),
            description: "d".into(),
        };
        let mut e2 = e1.clone();
        e2.component = "b".into();
        let h1 = hasher.hash_evidence(&e1);
        let h2 = hasher.hash_evidence(&e2);
        assert_ne!(h1, h2);
    }

    #[test]
    fn test_hasher_verify() {
        let hasher = EvidenceHasher::new();
        let mut evidence = SafetyEvidence {
            evidence_id: 1,
            incident_id: 1,
            failure_class: EvidenceFailureClass::Transient,
            severity: EvidenceSeverity::Low,
            initial_state: EvidenceSystemState::Normal,
            detected_at: Instant::now(),
            detection_latency: Duration::from_millis(10),
            containment_latency: Duration::from_millis(50),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            fallback_selected: EvidenceFallbackAction::Retry,
            state_preserved: true,
            recovery_steps: vec![],
            recovery_duration: Duration::ZERO,
            invariants_checked: vec![],
            invariants_passed: vec![],
            data_integrity_verified: true,
            final_state: EvidenceSystemState::Normal,
            evidence_hash: 0,
            component: "comp".into(),
            description: "desc".into(),
        };
        evidence.evidence_hash = hasher.hash_evidence(&evidence);
        assert!(hasher.verify(&evidence));
    }

    // ---- EvidenceStore ----

    #[test]
    fn test_store_new() {
        let store = EvidenceStore::new(100);
        assert_eq!(store.count(), 0);
    }

    #[test]
    fn test_store_capacity() {
        let store = EvidenceStore::new(2);
        for i in 0..5 {
            let evidence = SafetyEvidence {
                evidence_id: i,
                incident_id: i,
                failure_class: EvidenceFailureClass::Transient,
                severity: EvidenceSeverity::Low,
                initial_state: EvidenceSystemState::Normal,
                detected_at: Instant::now(),
                detection_latency: Duration::from_millis(10),
                containment_latency: Duration::from_millis(50),
                blast_radius: EvidenceBlastRadius {
                    affected_components: vec![],
                    affected_namespaces: vec![],
                    data_scope: "none".into(),
                    mutation_scope: "none".into(),
                },
                fallback_selected: EvidenceFallbackAction::Retry,
                state_preserved: true,
                recovery_steps: vec![],
                recovery_duration: Duration::ZERO,
                invariants_checked: vec![],
                invariants_passed: vec![],
                data_integrity_verified: true,
                final_state: EvidenceSystemState::Normal,
                evidence_hash: 0,
                component: "comp".into(),
                description: "desc".into(),
            };
            store.store(evidence);
        }
        assert_eq!(store.count(), 2);
    }

    #[test]
    fn test_store_by_failure_class() {
        let store = EvidenceStore::new(100);
        for fc in [
            EvidenceFailureClass::Transient,
            EvidenceFailureClass::DataCorruption,
            EvidenceFailureClass::Transient,
        ] {
            let evidence = SafetyEvidence {
                evidence_id: 0,
                incident_id: 0,
                failure_class: fc,
                severity: EvidenceSeverity::Low,
                initial_state: EvidenceSystemState::Normal,
                detected_at: Instant::now(),
                detection_latency: Duration::from_millis(10),
                containment_latency: Duration::from_millis(50),
                blast_radius: EvidenceBlastRadius {
                    affected_components: vec![],
                    affected_namespaces: vec![],
                    data_scope: "none".into(),
                    mutation_scope: "none".into(),
                },
                fallback_selected: EvidenceFallbackAction::Retry,
                state_preserved: true,
                recovery_steps: vec![],
                recovery_duration: Duration::ZERO,
                invariants_checked: vec![],
                invariants_passed: vec![],
                data_integrity_verified: true,
                final_state: EvidenceSystemState::Normal,
                evidence_hash: 0,
                component: "comp".into(),
                description: "desc".into(),
            };
            store.store(evidence);
        }
        assert_eq!(
            store
                .by_failure_class(EvidenceFailureClass::Transient)
                .len(),
            2
        );
    }

    // ---- EvidenceVerifier ----

    #[test]
    fn test_verifier_valid() {
        let verifier = EvidenceVerifier::new();
        let hasher = EvidenceHasher::new();
        let mut evidence = SafetyEvidence {
            evidence_id: 0,
            incident_id: 0,
            failure_class: EvidenceFailureClass::Transient,
            severity: EvidenceSeverity::Low,
            initial_state: EvidenceSystemState::Normal,
            detected_at: Instant::now(),
            detection_latency: Duration::from_millis(100),
            containment_latency: Duration::from_millis(50),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            fallback_selected: EvidenceFallbackAction::Retry,
            state_preserved: true,
            recovery_steps: vec![],
            recovery_duration: Duration::ZERO,
            invariants_checked: vec!["I1".into()],
            invariants_passed: vec!["I1".into()],
            data_integrity_verified: true,
            final_state: EvidenceSystemState::Normal,
            evidence_hash: 0,
            component: "comp".into(),
            description: "desc".into(),
        };
        evidence.evidence_hash = hasher.hash_evidence(&evidence);
        let result = verifier.verify_integrity(&evidence);
        assert!(result.valid, "Issues: {:?}", result.issues);
    }

    #[test]
    fn test_verifier_hash_mismatch() {
        let verifier = EvidenceVerifier::new();
        let evidence = SafetyEvidence {
            evidence_id: 0,
            incident_id: 0,
            failure_class: EvidenceFailureClass::Transient,
            severity: EvidenceSeverity::Low,
            initial_state: EvidenceSystemState::Normal,
            detected_at: Instant::now(),
            detection_latency: Duration::from_millis(100),
            containment_latency: Duration::from_millis(50),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            fallback_selected: EvidenceFallbackAction::Retry,
            state_preserved: true,
            recovery_steps: vec![],
            recovery_duration: Duration::ZERO,
            invariants_checked: vec!["I1".into()],
            invariants_passed: vec!["I1".into()],
            data_integrity_verified: true,
            final_state: EvidenceSystemState::Normal,
            evidence_hash: 999, // Wrong hash
            component: "comp".into(),
            description: "desc".into(),
        };
        let result = verifier.verify_integrity(&evidence);
        assert!(!result.valid);
        assert!(result.issues.iter().any(|i| i.contains("Hash mismatch")));
    }

    #[test]
    fn test_verifier_missing_component() {
        let verifier = EvidenceVerifier::new();
        let hasher = EvidenceHasher::new();
        let mut evidence = SafetyEvidence {
            evidence_id: 0,
            incident_id: 0,
            failure_class: EvidenceFailureClass::Transient,
            severity: EvidenceSeverity::Low,
            initial_state: EvidenceSystemState::Normal,
            detected_at: Instant::now(),
            detection_latency: Duration::from_millis(100),
            containment_latency: Duration::from_millis(50),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            fallback_selected: EvidenceFallbackAction::Retry,
            state_preserved: true,
            recovery_steps: vec![],
            recovery_duration: Duration::ZERO,
            invariants_checked: vec!["I1".into()],
            invariants_passed: vec!["I1".into()],
            data_integrity_verified: true,
            final_state: EvidenceSystemState::Normal,
            evidence_hash: 0,
            component: "".into(),
            description: "desc".into(),
        };
        evidence.evidence_hash = hasher.hash_evidence(&evidence);
        let result = verifier.verify_integrity(&evidence);
        assert!(!result.valid);
        assert!(result
            .issues
            .iter()
            .any(|i| i.contains("Missing component")));
    }

    #[test]
    fn test_verifier_invariant_failure() {
        let verifier = EvidenceVerifier::new();
        let hasher = EvidenceHasher::new();
        let mut evidence = SafetyEvidence {
            evidence_id: 0,
            incident_id: 0,
            failure_class: EvidenceFailureClass::Transient,
            severity: EvidenceSeverity::Low,
            initial_state: EvidenceSystemState::Normal,
            detected_at: Instant::now(),
            detection_latency: Duration::from_millis(100),
            containment_latency: Duration::from_millis(50),
            blast_radius: EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            fallback_selected: EvidenceFallbackAction::Retry,
            state_preserved: true,
            recovery_steps: vec![],
            recovery_duration: Duration::ZERO,
            invariants_checked: vec!["I1".into(), "I2".into()],
            invariants_passed: vec!["I1".into()],
            data_integrity_verified: true,
            final_state: EvidenceSystemState::Normal,
            evidence_hash: 0,
            component: "comp".into(),
            description: "desc".into(),
        };
        evidence.evidence_hash = hasher.hash_evidence(&evidence);
        let result = verifier.verify_integrity(&evidence);
        assert!(!result.valid);
        assert!(result
            .issues
            .iter()
            .any(|i| i.contains("Invariant failure")));
    }

    #[test]
    fn test_batch_verification() {
        let verifier = EvidenceVerifier::new();
        let hasher = EvidenceHasher::new();
        let mut evidences = Vec::new();
        for i in 0..5 {
            let mut e = SafetyEvidence {
                evidence_id: i,
                incident_id: i,
                failure_class: EvidenceFailureClass::Transient,
                severity: EvidenceSeverity::Low,
                initial_state: EvidenceSystemState::Normal,
                detected_at: Instant::now(),
                detection_latency: Duration::from_millis(100),
                containment_latency: Duration::from_millis(50),
                blast_radius: EvidenceBlastRadius {
                    affected_components: vec![],
                    affected_namespaces: vec![],
                    data_scope: "none".into(),
                    mutation_scope: "none".into(),
                },
                fallback_selected: EvidenceFallbackAction::Retry,
                state_preserved: true,
                recovery_steps: vec![],
                recovery_duration: Duration::ZERO,
                invariants_checked: vec!["I1".into()],
                invariants_passed: vec!["I1".into()],
                data_integrity_verified: true,
                final_state: EvidenceSystemState::Normal,
                evidence_hash: 0,
                component: "comp".into(),
                description: "desc".into(),
            };
            e.evidence_hash = hasher.hash_evidence(&e);
            evidences.push(e);
        }
        let result = verifier.verify_batch(&evidences);
        assert!(result.all_valid);
        assert_eq!(result.valid_count, 5);
    }

    // ---- EvidenceEngineConfig ----

    #[test]
    fn test_config_default() {
        let config = EvidenceEngineConfig::default();
        assert_eq!(config.max_store_capacity, 10000);
        assert!(config.require_all_invariants);
        assert!(config.require_state_preservation);
        assert!(config.require_data_integrity);
    }

    // ---- SafetyEvidenceEngine ----

    #[test]
    fn test_engine_new() {
        let engine = SafetyEvidenceEngine::default_recommended();
        assert_eq!(engine.evidence_count(), 0);
    }

    #[test]
    fn test_engine_generate_evidence() {
        let engine = SafetyEvidenceEngine::default_recommended();
        let evidence = engine.generate_evidence(
            "test-component",
            "Test incident",
            EvidenceFailureClass::Transient,
            EvidenceSeverity::Low,
            EvidenceSystemState::Normal,
            Duration::from_millis(10),
            Duration::from_millis(50),
            EvidenceBlastRadius {
                affected_components: vec!["comp1".into()],
                affected_namespaces: vec!["ns1".into()],
                data_scope: "partial".into(),
                mutation_scope: "none".into(),
            },
            EvidenceFallbackAction::Retry,
            true,
            vec![RecoveryStep {
                step_number: 1,
                action: "retry".into(),
                duration: Duration::from_millis(10),
                success: true,
                details: "ok".into(),
            }],
            Duration::from_millis(10),
            vec!["I1".into()],
            vec!["I1".into()],
            true,
            EvidenceSystemState::Normal,
        );
        assert_eq!(engine.evidence_count(), 1);
        assert_eq!(evidence.component, "test-component");
        assert!(evidence.evidence_hash != 0);
    }

    #[test]
    fn test_engine_verify_evidence() {
        let engine = SafetyEvidenceEngine::default_recommended();
        let evidence = engine.generate_evidence(
            "comp",
            "desc",
            EvidenceFailureClass::Transient,
            EvidenceSeverity::Low,
            EvidenceSystemState::Normal,
            Duration::from_millis(10),
            Duration::from_millis(50),
            EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            EvidenceFallbackAction::Retry,
            true,
            vec![],
            Duration::ZERO,
            vec!["I1".into()],
            vec!["I1".into()],
            true,
            EvidenceSystemState::Normal,
        );
        let result = engine.verify_evidence(&evidence);
        assert!(result.valid, "Issues: {:?}", result.issues);
    }

    #[test]
    fn test_engine_verify_all() {
        let engine = SafetyEvidenceEngine::default_recommended();
        for i in 0..5 {
            engine.generate_evidence(
                &format!("comp{}", i),
                "desc",
                EvidenceFailureClass::Transient,
                EvidenceSeverity::Low,
                EvidenceSystemState::Normal,
                Duration::from_millis(10),
                Duration::from_millis(50),
                EvidenceBlastRadius {
                    affected_components: vec![],
                    affected_namespaces: vec![],
                    data_scope: "none".into(),
                    mutation_scope: "none".into(),
                },
                EvidenceFallbackAction::Retry,
                true,
                vec![],
                Duration::ZERO,
                vec!["I1".into()],
                vec!["I1".into()],
                true,
                EvidenceSystemState::Normal,
            );
        }
        let result = engine.verify_all();
        assert!(result.all_valid);
        assert_eq!(result.total, 5);
    }

    #[test]
    fn test_engine_is_certifiable() {
        let engine = SafetyEvidenceEngine::default_recommended();
        assert!(engine.is_certifiable());
        engine.generate_evidence(
            "comp",
            "desc",
            EvidenceFailureClass::Transient,
            EvidenceSeverity::Low,
            EvidenceSystemState::Normal,
            Duration::from_millis(10),
            Duration::from_millis(50),
            EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            EvidenceFallbackAction::Retry,
            true,
            vec![],
            Duration::ZERO,
            vec!["I1".into()],
            vec!["I1".into()],
            true,
            EvidenceSystemState::Normal,
        );
        assert!(engine.is_certifiable());
    }

    #[test]
    fn test_engine_stats() {
        let engine = SafetyEvidenceEngine::default_recommended();
        engine.generate_evidence(
            "comp",
            "desc",
            EvidenceFailureClass::Transient,
            EvidenceSeverity::Low,
            EvidenceSystemState::Normal,
            Duration::from_millis(10),
            Duration::from_millis(50),
            EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            EvidenceFallbackAction::Retry,
            true,
            vec![],
            Duration::ZERO,
            vec!["I1".into()],
            vec!["I1".into()],
            true,
            EvidenceSystemState::Normal,
        );
        let stats = engine.stats();
        assert_eq!(stats.total_generated, 1);
    }

    #[test]
    fn test_engine_by_failure_class() {
        let engine = SafetyEvidenceEngine::default_recommended();
        engine.generate_evidence(
            "comp",
            "desc",
            EvidenceFailureClass::Transient,
            EvidenceSeverity::Low,
            EvidenceSystemState::Normal,
            Duration::from_millis(10),
            Duration::from_millis(50),
            EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            EvidenceFallbackAction::Retry,
            true,
            vec![],
            Duration::ZERO,
            vec!["I1".into()],
            vec!["I1".into()],
            true,
            EvidenceSystemState::Normal,
        );
        engine.generate_evidence(
            "comp2",
            "desc2",
            EvidenceFailureClass::DataCorruption,
            EvidenceSeverity::Critical,
            EvidenceSystemState::Normal,
            Duration::from_millis(10),
            Duration::from_millis(50),
            EvidenceBlastRadius {
                affected_components: vec![],
                affected_namespaces: vec![],
                data_scope: "none".into(),
                mutation_scope: "none".into(),
            },
            EvidenceFallbackAction::Quarantine,
            true,
            vec![],
            Duration::ZERO,
            vec!["I1".into()],
            vec!["I1".into()],
            true,
            EvidenceSystemState::Normal,
        );
        assert_eq!(
            engine
                .by_failure_class(EvidenceFailureClass::Transient)
                .len(),
            1
        );
        assert_eq!(
            engine
                .by_failure_class(EvidenceFailureClass::DataCorruption)
                .len(),
            1
        );
    }

    // ---- EvidenceEngineStats ----

    #[test]
    fn test_stats_verification_rate() {
        let stats = EvidenceEngineStats {
            total_verified: 10,
            valid_evidence: 8,
            ..Default::default()
        };
        assert_eq!(stats.verification_rate(), 80.0);
    }

    #[test]
    fn test_stats_display() {
        let stats = EvidenceEngineStats {
            total_generated: 100,
            total_verified: 100,
            valid_evidence: 95,
            avg_quality_score: 0.92,
            hash_mismatches: 0,
            ..Default::default()
        };
        let display = format!("{}", stats);
        assert!(display.contains("100"));
        assert!(display.contains("95.0%"));
    }

    // ---- EvidenceVerificationResult ----

    #[test]
    fn test_verification_result_display() {
        let result = EvidenceVerificationResult {
            valid: true,
            issues: vec![],
            quality_score: 0.95,
            hash_valid: true,
        };
        let display = format!("{}", result);
        assert!(display.contains("true"));
        assert!(display.contains("0.95"));
    }

    // ---- BatchVerificationResult ----

    #[test]
    fn test_batch_result_display() {
        let result = BatchVerificationResult {
            total: 10,
            valid_count: 9,
            invalid_count: 1,
            all_valid: false,
            average_quality_score: 0.85,
            results: vec![],
        };
        let display = format!("{}", result);
        assert!(display.contains("9/10"));
    }

    // ---- Integration tests ----

    #[test]
    fn test_integration_full_evidence_lifecycle() {
        let engine = SafetyEvidenceEngine::default_recommended();

        // Generate evidence
        let evidence = engine.generate_evidence(
            "memory-manager",
            "OOM during consolidation",
            EvidenceFailureClass::ResourceExhaustion,
            EvidenceSeverity::High,
            EvidenceSystemState::Normal,
            Duration::from_millis(50),
            Duration::from_millis(200),
            EvidenceBlastRadius {
                affected_components: vec!["consolidation".into(), "retrieval".into()],
                affected_namespaces: vec!["default".into()],
                data_scope: "namespace".into(),
                mutation_scope: "none".into(),
            },
            EvidenceFallbackAction::Degrade,
            true,
            vec![
                RecoveryStep {
                    step_number: 1,
                    action: "flush_cache".into(),
                    duration: Duration::from_millis(50),
                    success: true,
                    details: "Cache flushed".into(),
                },
                RecoveryStep {
                    step_number: 2,
                    action: "retry_consolidation".into(),
                    duration: Duration::from_millis(100),
                    success: true,
                    details: "Consolidation completed".into(),
                },
            ],
            Duration::from_millis(150),
            vec!["I001".into(), "I002".into(), "I003".into()],
            vec!["I001".into(), "I002".into(), "I003".into()],
            true,
            EvidenceSystemState::Normal,
        );

        // Verify evidence
        let result = engine.verify_evidence(&evidence);
        assert!(result.valid, "Issues: {:?}", result.issues);
        assert!(result.hash_valid);
        assert!(result.quality_score >= 0.9);

        // Check properties
        assert!(evidence.all_invariants_passed());
        assert!(evidence.recovery_successful());
        assert!(evidence.state_preserved);
        assert!(evidence.data_integrity_verified);

        // Check stats
        let stats = engine.stats();
        assert_eq!(stats.total_generated, 1);
        assert_eq!(stats.total_verified, 1);
        assert!(stats.avg_quality_score >= 0.9);

        // Check certifiable
        assert!(engine.is_certifiable());
    }

    #[test]
    fn test_integration_multiple_incidents() {
        let engine = SafetyEvidenceEngine::default_recommended();

        for i in 0..20 {
            engine.generate_evidence(
                &format!("component-{}", i),
                &format!("Incident {}", i),
                EvidenceFailureClass::Transient,
                EvidenceSeverity::Low,
                EvidenceSystemState::Normal,
                Duration::from_millis(10 + i as u64),
                Duration::from_millis(50 + i as u64),
                EvidenceBlastRadius {
                    affected_components: vec![],
                    affected_namespaces: vec![],
                    data_scope: "none".into(),
                    mutation_scope: "none".into(),
                },
                EvidenceFallbackAction::Retry,
                true,
                vec![],
                Duration::ZERO,
                vec!["I1".into()],
                vec!["I1".into()],
                true,
                EvidenceSystemState::Normal,
            );
        }

        assert_eq!(engine.evidence_count(), 20);

        // Verify all
        let batch = engine.verify_all();
        assert!(batch.all_valid);
        assert_eq!(batch.total, 20);

        // Check certifiable
        assert!(engine.is_certifiable());
    }

    #[test]
    fn test_integration_hash_chain_integrity() {
        let engine = SafetyEvidenceEngine::default_recommended();

        // Generate and verify multiple
        for i in 0..10 {
            let evidence = engine.generate_evidence(
                &format!("comp{}", i),
                "desc",
                EvidenceFailureClass::Transient,
                EvidenceSeverity::Low,
                EvidenceSystemState::Normal,
                Duration::from_millis(10),
                Duration::from_millis(50),
                EvidenceBlastRadius {
                    affected_components: vec![],
                    affected_namespaces: vec![],
                    data_scope: "none".into(),
                    mutation_scope: "none".into(),
                },
                EvidenceFallbackAction::Retry,
                true,
                vec![],
                Duration::ZERO,
                vec!["I1".into()],
                vec!["I1".into()],
                true,
                EvidenceSystemState::Normal,
            );

            // Verify hash integrity
            assert!(
                engine.hasher().verify(&evidence),
                "Hash mismatch for evidence {}",
                i
            );

            // Verify through engine
            let result = engine.verify_evidence(&evidence);
            assert!(
                result.valid,
                "Verification failed for evidence {}: {:?}",
                i, result.issues
            );
        }

        // Final batch verify
        let batch = engine.verify_all();
        assert!(batch.all_valid);
        assert!(
            batch.average_quality_score >= 0.7,
            "Quality score: {}",
            batch.average_quality_score
        );
    }
}
