//! # Phase 51: Independent Safety Verifier
//!
//! Fail-Safe must never trust its own success blindly. This module provides
//! independent verification of recovery claims, evidence, state, invariants,
//! and safety kernel consistency. Authority is only granted after all checks pass.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

// ─── Verification Dimensions ──────────────────────────────────────

/// What is being verified
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VerificationDimension {
    EvidenceIntegrity,
    StateCorrectness,
    InvariantPreservation,
    SafetyKernelConsistency,
    DataIntegrity,
    ProvenanceChain,
}

impl VerificationDimension {
    pub fn all() -> &'static [VerificationDimension] {
        &[
            VerificationDimension::EvidenceIntegrity,
            VerificationDimension::StateCorrectness,
            VerificationDimension::InvariantPreservation,
            VerificationDimension::SafetyKernelConsistency,
            VerificationDimension::DataIntegrity,
            VerificationDimension::ProvenanceChain,
        ]
    }

    /// Whether failure in this dimension is critical (blocks authorization)
    pub fn is_critical(&self) -> bool {
        matches!(
            self,
            VerificationDimension::EvidenceIntegrity
                | VerificationDimension::StateCorrectness
                | VerificationDimension::InvariantPreservation
                | VerificationDimension::SafetyKernelConsistency
        )
    }
}

impl fmt::Display for VerificationDimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VerificationDimension::EvidenceIntegrity => write!(f, "EvidenceIntegrity"),
            VerificationDimension::StateCorrectness => write!(f, "StateCorrectness"),
            VerificationDimension::InvariantPreservation => write!(f, "InvariantPreservation"),
            VerificationDimension::SafetyKernelConsistency => write!(f, "SafetyKernelConsistency"),
            VerificationDimension::DataIntegrity => write!(f, "DataIntegrity"),
            VerificationDimension::ProvenanceChain => write!(f, "ProvenanceChain"),
        }
    }
}

// ─── Recovery Claim ───────────────────────────────────────────────

/// A claim made by the recovery system about its success
#[derive(Debug, Clone)]
pub struct RecoveryClaim {
    pub claim_id: u64,
    pub claimed_success: bool,
    pub state_hash: u64,
    pub invariants_checked: usize,
    pub invariants_passed: usize,
    pub evidence_hash: u64,
    pub provenance_valid: bool,
    pub recovery_duration_ms: u64,
    pub metadata: HashMap<String, String>,
}

impl RecoveryClaim {
    pub fn success(state_hash: u64) -> Self {
        Self {
            claim_id: 0,
            claimed_success: true,
            state_hash,
            invariants_checked: 10,
            invariants_passed: 10,
            evidence_hash: 0xBEEF,
            provenance_valid: true,
            recovery_duration_ms: 100,
            metadata: HashMap::new(),
        }
    }

    pub fn failure(state_hash: u64) -> Self {
        Self {
            claim_id: 0,
            claimed_success: false,
            state_hash,
            invariants_checked: 10,
            invariants_passed: 3,
            evidence_hash: 0x0000,
            provenance_valid: false,
            recovery_duration_ms: 5000,
            metadata: HashMap::new(),
        }
    }

    pub fn with_invalid_evidence(state_hash: u64) -> Self {
        Self {
            claim_id: 0,
            claimed_success: true,
            state_hash,
            invariants_checked: 10,
            invariants_passed: 10,
            evidence_hash: 0x0000, // invalid
            provenance_valid: true,
            recovery_duration_ms: 100,
            metadata: HashMap::new(),
        }
    }

    pub fn with_invariant_failure(state_hash: u64) -> Self {
        Self {
            claim_id: 0,
            claimed_success: true,
            state_hash,
            invariants_checked: 10,
            invariants_passed: 5, // some failed
            evidence_hash: 0xBEEF,
            provenance_valid: true,
            recovery_duration_ms: 100,
            metadata: HashMap::new(),
        }
    }
}

impl Default for RecoveryClaim {
    fn default() -> Self {
        Self::success(0xABCD)
    }
}

// ─── Verification Result ──────────────────────────────────────────

/// Result of independent verification
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndepVerificationResult {
    Authorized,
    Denied {
        evidence_valid: bool,
        state_valid: bool,
        invariants_valid: bool,
        kernel_valid: bool,
        failed_dimensions: Vec<VerificationDimension>,
    },
}

impl IndepVerificationResult {
    pub fn is_authorized(&self) -> bool {
        matches!(self, IndepVerificationResult::Authorized)
    }

    pub fn is_denied(&self) -> bool {
        !self.is_authorized()
    }

    pub fn failed_count(&self) -> usize {
        match self {
            IndepVerificationResult::Authorized => 0,
            IndepVerificationResult::Denied {
                failed_dimensions, ..
            } => failed_dimensions.len(),
        }
    }
}

impl fmt::Display for IndepVerificationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndepVerificationResult::Authorized => write!(f, "✅ AUTHORIZED"),
            IndepVerificationResult::Denied {
                failed_dimensions, ..
            } => {
                write!(
                    f,
                    "❌ DENIED ({} failed: [{}])",
                    failed_dimensions.len(),
                    failed_dimensions
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join(", "),
                )
            }
        }
    }
}

// ─── Dimension Result ─────────────────────────────────────────────

/// Result of checking a single verification dimension
#[derive(Debug, Clone)]
pub struct DimensionResult {
    pub dimension: VerificationDimension,
    pub passed: bool,
    pub score: f64,
    pub detail: String,
}

impl fmt::Display for DimensionResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = if self.passed { "✅" } else { "❌" };
        write!(
            f,
            "{} {}: {:.2} - {}",
            status, self.dimension, self.score, self.detail
        )
    }
}

// ─── Verification Engine ──────────────────────────────────────────

/// Core verification engine that checks each dimension
#[derive(Debug, Clone)]
pub struct IndepVerificationEngine {
    /// Known valid state hashes (simulates state store)
    valid_state_hashes: Arc<Mutex<Vec<u64>>>,
    /// Known valid evidence hashes
    valid_evidence_hashes: Arc<Mutex<Vec<u64>>>,
    /// Expected invariant count
    _expected_invariants: usize,
}

impl IndepVerificationEngine {
    pub fn new() -> Self {
        Self {
            valid_state_hashes: Arc::new(Mutex::new(Vec::new())),
            valid_evidence_hashes: Arc::new(Mutex::new(Vec::new())),
            _expected_invariants: 10,
        }
    }

    /// Register a valid state hash
    pub fn register_valid_state(&self, hash: u64) {
        if let Ok(mut hashes) = self.valid_state_hashes.lock() {
            hashes.push(hash);
        }
    }

    /// Register a valid evidence hash
    pub fn register_valid_evidence(&self, hash: u64) {
        if let Ok(mut hashes) = self.valid_evidence_hashes.lock() {
            hashes.push(hash);
        }
    }

    /// Verify evidence integrity
    pub fn verify_evidence(&self, claim: &RecoveryClaim) -> DimensionResult {
        let valid = self
            .valid_evidence_hashes
            .lock()
            .map_or(false, |hashes| hashes.contains(&claim.evidence_hash));

        DimensionResult {
            dimension: VerificationDimension::EvidenceIntegrity,
            passed: valid,
            score: if valid { 1.0 } else { 0.0 },
            detail: if valid {
                "Evidence hash verified".to_string()
            } else {
                format!(
                    "Evidence hash {:#018x} not in valid store",
                    claim.evidence_hash
                )
            },
        }
    }

    /// Verify state correctness
    pub fn verify_state(&self, claim: &RecoveryClaim) -> DimensionResult {
        let valid = self
            .valid_state_hashes
            .lock()
            .map_or(false, |hashes| hashes.contains(&claim.state_hash));

        DimensionResult {
            dimension: VerificationDimension::StateCorrectness,
            passed: valid,
            score: if valid { 1.0 } else { 0.0 },
            detail: if valid {
                "State hash verified".to_string()
            } else {
                format!("State hash {:#018x} not in valid store", claim.state_hash)
            },
        }
    }

    /// Verify invariant preservation
    pub fn verify_invariants(&self, claim: &RecoveryClaim) -> DimensionResult {
        let all_passed =
            claim.invariants_checked > 0 && claim.invariants_passed == claim.invariants_checked;

        let score = if claim.invariants_checked == 0 {
            0.5
        } else {
            claim.invariants_passed as f64 / claim.invariants_checked as f64
        };

        DimensionResult {
            dimension: VerificationDimension::InvariantPreservation,
            passed: all_passed,
            score,
            detail: if all_passed {
                format!(
                    "{}/{} invariants passed",
                    claim.invariants_passed, claim.invariants_checked
                )
            } else {
                format!(
                    "Only {}/{} invariants passed",
                    claim.invariants_passed, claim.invariants_checked
                )
            },
        }
    }

    /// Verify data integrity (no corruption)
    pub fn verify_data_integrity(&self, claim: &RecoveryClaim) -> DimensionResult {
        // In a real system, this would verify checksums/signatures
        let passed = claim.provenance_valid && claim.evidence_hash != 0;
        DimensionResult {
            dimension: VerificationDimension::DataIntegrity,
            passed,
            score: if passed { 1.0 } else { 0.0 },
            detail: if passed {
                "Data integrity verified".to_string()
            } else {
                "Data integrity check failed".to_string()
            },
        }
    }

    /// Verify provenance chain continuity
    pub fn verify_provenance(&self, claim: &RecoveryClaim) -> DimensionResult {
        DimensionResult {
            dimension: VerificationDimension::ProvenanceChain,
            passed: claim.provenance_valid,
            score: if claim.provenance_valid { 1.0 } else { 0.0 },
            detail: if claim.provenance_valid {
                "Provenance chain continuous".to_string()
            } else {
                "Provenance chain broken".to_string()
            },
        }
    }
}

impl Default for IndepVerificationEngine {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Safety Kernel Connector ──────────────────────────────────────

/// Connects to the Safety Kernel for independent state verification
#[derive(Debug, Clone)]
pub struct SafetyKernelConnector {
    /// Known trusted state hashes
    trusted_hashes: Arc<Mutex<Vec<u64>>>,
    /// Kernel verification history
    history: Arc<Mutex<Vec<KernelVerification>>>,
}

impl SafetyKernelConnector {
    pub fn new() -> Self {
        Self {
            trusted_hashes: Arc::new(Mutex::new(Vec::new())),
            history: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Register a trusted state hash with the kernel
    pub fn register_trusted_state(&self, hash: u64) {
        if let Ok(mut hashes) = self.trusted_hashes.lock() {
            hashes.push(hash);
        }
    }

    /// Verify state with the Safety Kernel (independent check)
    pub fn verify_state(&self, claim: &RecoveryClaim) -> DimensionResult {
        let valid = self
            .trusted_hashes
            .lock()
            .map_or(false, |hashes| hashes.contains(&claim.state_hash));

        let result = DimensionResult {
            dimension: VerificationDimension::SafetyKernelConsistency,
            passed: valid,
            score: if valid { 1.0 } else { 0.0 },
            detail: if valid {
                "Safety Kernel confirms state".to_string()
            } else {
                format!("Safety Kernel rejects state {:#018x}", claim.state_hash)
            },
        };

        // Record verification
        if let Ok(mut history) = self.history.lock() {
            history.push(KernelVerification {
                state_hash: claim.state_hash,
                verified: valid,
            });
        }

        result
    }

    /// Get verification history
    pub fn get_history(&self) -> Vec<KernelVerification> {
        self.history.lock().map(|h| h.clone()).unwrap_or_default()
    }
}

impl Default for SafetyKernelConnector {
    fn default() -> Self {
        Self::new()
    }
}

/// Record of a kernel verification
#[derive(Debug, Clone)]
pub struct KernelVerification {
    pub state_hash: u64,
    pub verified: bool,
}

// ─── Authority Restorer ───────────────────────────────────────────

/// Grants or denies full operation authority based on verification
#[derive(Debug, Clone)]
pub struct IndependentAuthorityRestorer {
    /// Minimum dimensions that must pass for authorization
    pub min_dimensions_required: usize,
    /// Whether all critical dimensions must pass
    pub require_all_critical: bool,
    /// Decision history
    decisions: Arc<Mutex<Vec<AuthorityRecord>>>,
}

impl IndependentAuthorityRestorer {
    pub fn new() -> Self {
        Self {
            min_dimensions_required: 4,
            require_all_critical: true,
            decisions: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Determine if authority should be granted
    pub fn should_grant(&self, results: &[DimensionResult]) -> bool {
        let passed_count = results.iter().filter(|r| r.passed).count();

        if passed_count < self.min_dimensions_required {
            return false;
        }

        if self.require_all_critical {
            let critical: Vec<VerificationDimension> = VerificationDimension::all()
                .iter()
                .filter(|d| d.is_critical())
                .copied()
                .collect();
            return critical
                .iter()
                .all(|dim| results.iter().any(|r| r.dimension == *dim && r.passed));
        }

        true
    }

    /// Record an authority decision
    pub fn record(&self, granted: bool, results: &[DimensionResult]) {
        if let Ok(mut decisions) = self.decisions.lock() {
            let passed = results.iter().filter(|r| r.passed).count();
            let total = results.len();
            let num = decisions.len() + 1;
            decisions.push(AuthorityRecord {
                granted,
                passed_dimensions: passed,
                total_dimensions: total,
                decision_number: num,
            });
        }
    }

    /// Get decision history
    pub fn get_decisions(&self) -> Vec<AuthorityRecord> {
        self.decisions.lock().map(|d| d.clone()).unwrap_or_default()
    }
}

impl Default for IndependentAuthorityRestorer {
    fn default() -> Self {
        Self::new()
    }
}

/// Record of an authority decision
#[derive(Debug, Clone)]
pub struct AuthorityRecord {
    pub granted: bool,
    pub passed_dimensions: usize,
    pub total_dimensions: usize,
    pub decision_number: usize,
}

impl fmt::Display for AuthorityRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = if self.granted { "GRANTED" } else { "DENIED" };
        write!(
            f,
            "#{} {} ({}/{})",
            self.decision_number, status, self.passed_dimensions, self.total_dimensions
        )
    }
}

// ─── Independent Safety Verifier Stats ────────────────────────────

/// Statistics for independent verification
#[derive(Debug, Clone, Default)]
pub struct VerifierStats {
    pub total_verifications: usize,
    pub authorized: usize,
    pub denied: usize,
    pub avg_dimensions_passed: f64,
}

impl VerifierStats {
    pub fn authorization_rate(&self) -> f64 {
        if self.total_verifications == 0 {
            1.0
        } else {
            self.authorized as f64 / self.total_verifications as f64
        }
    }
}

impl fmt::Display for VerifierStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "VerifierStats: {} verifications, {:.1}% authorized, avg {:.1} dimensions passed",
            self.total_verifications,
            self.authorization_rate() * 100.0,
            self.avg_dimensions_passed,
        )
    }
}

// ─── Independent Safety Verifier ──────────────────────────────────

/// Main independent safety verifier
pub struct IndependentSafetyVerifier {
    verification_engine: IndepVerificationEngine,
    kernel_connector: SafetyKernelConnector,
    authority_restorer: IndependentAuthorityRestorer,
    stats: Arc<Mutex<VerifierStats>>,
    results: Arc<Mutex<Vec<(RecoveryClaim, IndepVerificationResult)>>>,
}

impl IndependentSafetyVerifier {
    pub fn new() -> Self {
        Self {
            verification_engine: IndepVerificationEngine::new(),
            kernel_connector: SafetyKernelConnector::new(),
            authority_restorer: IndependentAuthorityRestorer::new(),
            stats: Arc::new(Mutex::new(VerifierStats::default())),
            results: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Get the verification engine (for registering valid states/evidence)
    pub fn verification_engine(&self) -> &IndepVerificationEngine {
        &self.verification_engine
    }

    /// Get the kernel connector (for registering trusted states)
    pub fn kernel_connector(&self) -> &SafetyKernelConnector {
        &self.kernel_connector
    }

    /// Verify a recovery claim independently
    pub fn verify_claim(&self, claim: &RecoveryClaim) -> IndepVerificationResult {
        // 1. Verify evidence
        let evidence = self.verification_engine.verify_evidence(claim);

        // 2. Verify state
        let state = self.verification_engine.verify_state(claim);

        // 3. Verify invariants
        let invariants = self.verification_engine.verify_invariants(claim);

        // 4. Verify with Safety Kernel
        let kernel = self.kernel_connector.verify_state(claim);

        // 5. Verify data integrity
        let data = self.verification_engine.verify_data_integrity(claim);

        // 6. Verify provenance
        let provenance = self.verification_engine.verify_provenance(claim);

        let all_results = vec![evidence, state, invariants, kernel, data, provenance];

        // Determine authorization
        let authorized = self.authority_restorer.should_grant(&all_results);

        let result = if authorized {
            IndepVerificationResult::Authorized
        } else {
            let failed_dimensions = all_results
                .iter()
                .filter(|r| !r.passed)
                .map(|r| r.dimension)
                .collect();
            IndepVerificationResult::Denied {
                evidence_valid: all_results[0].passed,
                state_valid: all_results[1].passed,
                invariants_valid: all_results[2].passed,
                kernel_valid: all_results[3].passed,
                failed_dimensions,
            }
        };

        // Record authority decision
        self.authority_restorer.record(authorized, &all_results);

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_verifications += 1;
            if authorized {
                stats.authorized += 1;
            } else {
                stats.denied += 1;
            }
            let passed = all_results.iter().filter(|r| r.passed).count() as f64;
            let n = stats.total_verifications as f64;
            stats.avg_dimensions_passed = (stats.avg_dimensions_passed * (n - 1.0) + passed) / n;
        }

        // Store result
        if let Ok(mut results) = self.results.lock() {
            results.push((claim.clone(), result.clone()));
        }

        result
    }

    /// Get statistics
    pub fn get_stats(&self) -> VerifierStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Get all verification results
    pub fn get_results(&self) -> Vec<(RecoveryClaim, IndepVerificationResult)> {
        self.results.lock().map(|r| r.clone()).unwrap_or_default()
    }

    /// Get authority decision history
    pub fn get_authority_decisions(&self) -> Vec<AuthorityRecord> {
        self.authority_restorer.get_decisions()
    }

    /// Clear all data
    pub fn clear(&self) {
        if let Ok(mut results) = self.results.lock() {
            results.clear();
        }
        if let Ok(mut stats) = self.stats.lock() {
            *stats = VerifierStats::default();
        }
    }
}

impl Default for IndependentSafetyVerifier {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ---- VerificationDimension ----

    #[test]
    fn test_dimension_all() {
        assert_eq!(VerificationDimension::all().len(), 6);
    }

    #[test]
    fn test_dimension_display() {
        assert_eq!(
            format!("{}", VerificationDimension::EvidenceIntegrity),
            "EvidenceIntegrity"
        );
        assert_eq!(
            format!("{}", VerificationDimension::StateCorrectness),
            "StateCorrectness"
        );
        assert_eq!(
            format!("{}", VerificationDimension::InvariantPreservation),
            "InvariantPreservation"
        );
        assert_eq!(
            format!("{}", VerificationDimension::SafetyKernelConsistency),
            "SafetyKernelConsistency"
        );
        assert_eq!(
            format!("{}", VerificationDimension::DataIntegrity),
            "DataIntegrity"
        );
        assert_eq!(
            format!("{}", VerificationDimension::ProvenanceChain),
            "ProvenanceChain"
        );
    }

    #[test]
    fn test_dimension_critical() {
        assert!(VerificationDimension::EvidenceIntegrity.is_critical());
        assert!(VerificationDimension::StateCorrectness.is_critical());
        assert!(VerificationDimension::InvariantPreservation.is_critical());
        assert!(VerificationDimension::SafetyKernelConsistency.is_critical());
        assert!(!VerificationDimension::DataIntegrity.is_critical());
        assert!(!VerificationDimension::ProvenanceChain.is_critical());
    }

    // ---- RecoveryClaim ----

    #[test]
    fn test_claim_success() {
        let claim = RecoveryClaim::success(0xABCD);
        assert!(claim.claimed_success);
        assert_eq!(claim.state_hash, 0xABCD);
        assert_eq!(claim.invariants_checked, claim.invariants_passed);
    }

    #[test]
    fn test_claim_failure() {
        let claim = RecoveryClaim::failure(0xABCD);
        assert!(!claim.claimed_success);
        assert!(claim.invariants_passed < claim.invariants_checked);
    }

    #[test]
    fn test_claim_invalid_evidence() {
        let claim = RecoveryClaim::with_invalid_evidence(0xABCD);
        assert_eq!(claim.evidence_hash, 0x0000);
    }

    #[test]
    fn test_claim_invariant_failure() {
        let claim = RecoveryClaim::with_invariant_failure(0xABCD);
        assert!(claim.invariants_passed < claim.invariants_checked);
    }

    #[test]
    fn test_claim_default() {
        let claim = RecoveryClaim::default();
        assert!(claim.claimed_success);
    }

    // ---- IndepVerificationResult ----

    #[test]
    fn test_result_authorized() {
        let r = IndepVerificationResult::Authorized;
        assert!(r.is_authorized());
        assert!(!r.is_denied());
        assert_eq!(r.failed_count(), 0);
    }

    #[test]
    fn test_result_denied() {
        let r = IndepVerificationResult::Denied {
            evidence_valid: false,
            state_valid: true,
            invariants_valid: true,
            kernel_valid: true,
            failed_dimensions: vec![VerificationDimension::EvidenceIntegrity],
        };
        assert!(!r.is_authorized());
        assert!(r.is_denied());
        assert_eq!(r.failed_count(), 1);
    }

    #[test]
    fn test_result_display() {
        let r = IndepVerificationResult::Authorized;
        assert!(format!("{}", r).contains("AUTHORIZED"));

        let r = IndepVerificationResult::Denied {
            evidence_valid: false,
            state_valid: false,
            invariants_valid: true,
            kernel_valid: true,
            failed_dimensions: vec![
                VerificationDimension::EvidenceIntegrity,
                VerificationDimension::StateCorrectness,
            ],
        };
        let display = format!("{}", r);
        assert!(display.contains("DENIED"));
        assert!(display.contains("2 failed"));
    }

    // ---- DimensionResult ----

    #[test]
    fn test_dimension_result_display() {
        let r = DimensionResult {
            dimension: VerificationDimension::DataIntegrity,
            passed: true,
            score: 1.0,
            detail: "OK".to_string(),
        };
        assert!(format!("{}", r).contains("✅"));
    }

    #[test]
    fn test_dimension_result_failed() {
        let r = DimensionResult {
            dimension: VerificationDimension::EvidenceIntegrity,
            passed: false,
            score: 0.0,
            detail: "Failed".to_string(),
        };
        assert!(format!("{}", r).contains("❌"));
    }

    // ---- IndepVerificationEngine ----

    #[test]
    fn test_engine_new() {
        let engine = IndepVerificationEngine::new();
        assert!(engine.valid_state_hashes.lock().unwrap().is_empty());
    }

    #[test]
    fn test_engine_register_and_verify_state() {
        let engine = IndepVerificationEngine::new();
        engine.register_valid_state(0xABCD);

        let claim = RecoveryClaim::success(0xABCD);
        let result = engine.verify_state(&claim);
        assert!(result.passed);
        assert_eq!(result.score, 1.0);
    }

    #[test]
    fn test_engine_verify_state_invalid() {
        let engine = IndepVerificationEngine::new();
        engine.register_valid_state(0xABCD);

        let claim = RecoveryClaim::success(0x9999);
        let result = engine.verify_state(&claim);
        assert!(!result.passed);
        assert_eq!(result.score, 0.0);
    }

    #[test]
    fn test_engine_register_and_verify_evidence() {
        let engine = IndepVerificationEngine::new();
        engine.register_valid_evidence(0xBEEF);

        let claim = RecoveryClaim::success(0xABCD);
        let result = engine.verify_evidence(&claim);
        assert!(result.passed);
    }

    #[test]
    fn test_engine_verify_evidence_invalid() {
        let engine = IndepVerificationEngine::new();
        engine.register_valid_evidence(0xBEEF);

        let claim = RecoveryClaim::with_invalid_evidence(0xABCD);
        let result = engine.verify_evidence(&claim);
        assert!(!result.passed);
    }

    #[test]
    fn test_engine_verify_invariants_all_pass() {
        let engine = IndepVerificationEngine::new();
        let claim = RecoveryClaim::success(0xABCD);
        let result = engine.verify_invariants(&claim);
        assert!(result.passed);
        assert_eq!(result.score, 1.0);
    }

    #[test]
    fn test_engine_verify_invariants_partial() {
        let engine = IndepVerificationEngine::new();
        let claim = RecoveryClaim::with_invariant_failure(0xABCD);
        let result = engine.verify_invariants(&claim);
        assert!(!result.passed);
        assert!(result.score < 1.0);
    }

    #[test]
    fn test_engine_verify_data_integrity() {
        let engine = IndepVerificationEngine::new();
        let claim = RecoveryClaim::success(0xABCD);
        let result = engine.verify_data_integrity(&claim);
        assert!(result.passed);
    }

    #[test]
    fn test_engine_verify_provenance() {
        let engine = IndepVerificationEngine::new();
        let claim = RecoveryClaim::success(0xABCD);
        let result = engine.verify_provenance(&claim);
        assert!(result.passed);
    }

    #[test]
    fn test_engine_verify_provenance_broken() {
        let engine = IndepVerificationEngine::new();
        let mut claim = RecoveryClaim::success(0xABCD);
        claim.provenance_valid = false;
        let result = engine.verify_provenance(&claim);
        assert!(!result.passed);
    }

    // ---- SafetyKernelConnector ----

    #[test]
    fn test_kernel_new() {
        let kernel = SafetyKernelConnector::new();
        assert!(kernel.trusted_hashes.lock().unwrap().is_empty());
    }

    #[test]
    fn test_kernel_register_and_verify() {
        let kernel = SafetyKernelConnector::new();
        kernel.register_trusted_state(0xABCD);

        let claim = RecoveryClaim::success(0xABCD);
        let result = kernel.verify_state(&claim);
        assert!(result.passed);
    }

    #[test]
    fn test_kernel_verify_untrusted() {
        let kernel = SafetyKernelConnector::new();
        kernel.register_trusted_state(0xABCD);

        let claim = RecoveryClaim::success(0x9999);
        let result = kernel.verify_state(&claim);
        assert!(!result.passed);
    }

    #[test]
    fn test_kernel_history() {
        let kernel = SafetyKernelConnector::new();
        kernel.register_trusted_state(0xABCD);
        kernel.verify_state(&RecoveryClaim::success(0xABCD));
        kernel.verify_state(&RecoveryClaim::success(0x9999));

        let history = kernel.get_history();
        assert_eq!(history.len(), 2);
        assert!(history[0].verified);
        assert!(!history[1].verified);
    }

    // ---- IndependentAuthorityRestorer ----

    #[test]
    fn test_authority_grant() {
        let restorer = IndependentAuthorityRestorer::new();
        let results = vec![
            DimensionResult {
                dimension: VerificationDimension::EvidenceIntegrity,
                passed: true,
                score: 1.0,
                detail: "ok".into(),
            },
            DimensionResult {
                dimension: VerificationDimension::StateCorrectness,
                passed: true,
                score: 1.0,
                detail: "ok".into(),
            },
            DimensionResult {
                dimension: VerificationDimension::InvariantPreservation,
                passed: true,
                score: 1.0,
                detail: "ok".into(),
            },
            DimensionResult {
                dimension: VerificationDimension::SafetyKernelConsistency,
                passed: true,
                score: 1.0,
                detail: "ok".into(),
            },
            DimensionResult {
                dimension: VerificationDimension::DataIntegrity,
                passed: true,
                score: 1.0,
                detail: "ok".into(),
            },
            DimensionResult {
                dimension: VerificationDimension::ProvenanceChain,
                passed: true,
                score: 1.0,
                detail: "ok".into(),
            },
        ];
        assert!(restorer.should_grant(&results));
    }

    #[test]
    fn test_authority_deny_critical_failure() {
        let restorer = IndependentAuthorityRestorer::new();
        let results = vec![
            DimensionResult {
                dimension: VerificationDimension::EvidenceIntegrity,
                passed: false,
                score: 0.0,
                detail: "fail".into(),
            },
            DimensionResult {
                dimension: VerificationDimension::StateCorrectness,
                passed: true,
                score: 1.0,
                detail: "ok".into(),
            },
            DimensionResult {
                dimension: VerificationDimension::InvariantPreservation,
                passed: true,
                score: 1.0,
                detail: "ok".into(),
            },
            DimensionResult {
                dimension: VerificationDimension::SafetyKernelConsistency,
                passed: true,
                score: 1.0,
                detail: "ok".into(),
            },
        ];
        assert!(!restorer.should_grant(&results)); // critical dim failed
    }

    #[test]
    fn test_authority_record() {
        let restorer = IndependentAuthorityRestorer::new();
        let results = vec![DimensionResult {
            dimension: VerificationDimension::EvidenceIntegrity,
            passed: true,
            score: 1.0,
            detail: "ok".into(),
        }];
        restorer.record(true, &results);
        restorer.record(false, &results);
        assert_eq!(restorer.get_decisions().len(), 2);
    }

    #[test]
    fn test_authority_record_display() {
        let r = AuthorityRecord {
            granted: true,
            passed_dimensions: 6,
            total_dimensions: 6,
            decision_number: 1,
        };
        assert!(format!("{}", r).contains("GRANTED"));
        assert!(format!("{}", r).contains("6/6"));
    }

    // ---- VerifierStats ----

    #[test]
    fn test_stats_empty() {
        let stats = VerifierStats::default();
        assert_eq!(stats.authorization_rate(), 1.0);
    }

    #[test]
    fn test_stats_rate() {
        let stats = VerifierStats {
            total_verifications: 10,
            authorized: 8,
            denied: 2,
            avg_dimensions_passed: 5.5,
        };
        assert_eq!(stats.authorization_rate(), 0.8);
    }

    #[test]
    fn test_stats_display() {
        let stats = VerifierStats {
            total_verifications: 20,
            authorized: 18,
            denied: 2,
            avg_dimensions_passed: 5.8,
        };
        let display = format!("{}", stats);
        assert!(display.contains("20 verifications"));
        assert!(display.contains("90.0% authorized"));
    }

    // ---- IndependentSafetyVerifier ----

    #[test]
    fn test_verifier_new() {
        let verifier = IndependentSafetyVerifier::new();
        assert_eq!(verifier.get_stats().total_verifications, 0);
    }

    #[test]
    fn test_verifier_authorized() {
        let verifier = IndependentSafetyVerifier::new();
        // Register valid state and evidence
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        verifier.kernel_connector().register_trusted_state(0xABCD);

        let claim = RecoveryClaim::success(0xABCD);
        let result = verifier.verify_claim(&claim);
        assert!(result.is_authorized());
    }

    #[test]
    fn test_verifier_denied_invalid_evidence() {
        let verifier = IndependentSafetyVerifier::new();
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier.kernel_connector().register_trusted_state(0xABCD);
        // Don't register invalid evidence hash

        let claim = RecoveryClaim::with_invalid_evidence(0xABCD);
        let result = verifier.verify_claim(&claim);
        assert!(result.is_denied());
    }

    #[test]
    fn test_verifier_denied_invalid_state() {
        let verifier = IndependentSafetyVerifier::new();
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        verifier.kernel_connector().register_trusted_state(0xABCD);
        // Don't register 0x9999 as valid state

        let claim = RecoveryClaim::success(0x9999);
        let result = verifier.verify_claim(&claim);
        assert!(result.is_denied());
    }

    #[test]
    fn test_verifier_denied_kernel_rejects() {
        let verifier = IndependentSafetyVerifier::new();
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        // Don't register 0xABCD with kernel

        let claim = RecoveryClaim::success(0xABCD);
        let result = verifier.verify_claim(&claim);
        assert!(result.is_denied());
    }

    #[test]
    fn test_verifier_denied_invariant_failure() {
        let verifier = IndependentSafetyVerifier::new();
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        verifier.kernel_connector().register_trusted_state(0xABCD);

        let claim = RecoveryClaim::with_invariant_failure(0xABCD);
        let result = verifier.verify_claim(&claim);
        assert!(result.is_denied());
    }

    #[test]
    fn test_verifier_stats_updated() {
        let verifier = IndependentSafetyVerifier::new();
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        verifier.kernel_connector().register_trusted_state(0xABCD);

        verifier.verify_claim(&RecoveryClaim::success(0xABCD));
        verifier.verify_claim(&RecoveryClaim::with_invalid_evidence(0xABCD));

        let stats = verifier.get_stats();
        assert_eq!(stats.total_verifications, 2);
        assert_eq!(stats.authorized, 1);
        assert_eq!(stats.denied, 1);
    }

    #[test]
    fn test_verifier_results_stored() {
        let verifier = IndependentSafetyVerifier::new();
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        verifier.kernel_connector().register_trusted_state(0xABCD);

        verifier.verify_claim(&RecoveryClaim::success(0xABCD));
        let results = verifier.get_results();
        assert_eq!(results.len(), 1);
        assert!(results[0].1.is_authorized());
    }

    #[test]
    fn test_verifier_authority_decisions() {
        let verifier = IndependentSafetyVerifier::new();
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        verifier.kernel_connector().register_trusted_state(0xABCD);

        verifier.verify_claim(&RecoveryClaim::success(0xABCD));
        verifier.verify_claim(&RecoveryClaim::with_invalid_evidence(0xABCD));

        let decisions = verifier.get_authority_decisions();
        assert_eq!(decisions.len(), 2);
        assert!(decisions[0].granted);
        assert!(!decisions[1].granted);
    }

    #[test]
    fn test_verifier_clear() {
        let verifier = IndependentSafetyVerifier::new();
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        verifier.kernel_connector().register_trusted_state(0xABCD);

        verifier.verify_claim(&RecoveryClaim::success(0xABCD));
        verifier.clear();
        assert_eq!(verifier.get_results().len(), 0);
        assert_eq!(verifier.get_stats().total_verifications, 0);
    }

    // ---- Integration ----

    #[test]
    fn test_integration_no_blind_trust() {
        let verifier = IndependentSafetyVerifier::new();

        // Recovery claims success but evidence is invalid
        let claim = RecoveryClaim::with_invalid_evidence(0xABCD);
        let result = verifier.verify_claim(&claim);

        // Must be denied — no blind trust
        assert!(result.is_denied());
    }

    #[test]
    fn test_integration_authorized_recovery() {
        let verifier = IndependentSafetyVerifier::new();
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        verifier.kernel_connector().register_trusted_state(0xABCD);

        let claim = RecoveryClaim::success(0xABCD);
        let result = verifier.verify_claim(&claim);

        assert!(result.is_authorized());
    }

    #[test]
    fn test_integration_multiple_verifications() {
        let verifier = IndependentSafetyVerifier::new();
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        verifier.kernel_connector().register_trusted_state(0xABCD);

        // 5 good claims
        for _ in 0..5 {
            let result = verifier.verify_claim(&RecoveryClaim::success(0xABCD));
            assert!(result.is_authorized());
        }

        // 3 bad claims
        for _ in 0..3 {
            let result = verifier.verify_claim(&RecoveryClaim::with_invalid_evidence(0xABCD));
            assert!(result.is_denied());
        }

        let stats = verifier.get_stats();
        assert_eq!(stats.total_verifications, 8);
        assert_eq!(stats.authorized, 5);
        assert_eq!(stats.denied, 3);
        assert_eq!(stats.authorization_rate(), 0.625);
    }

    #[test]
    fn test_integration_kernel_independence() {
        let verifier = IndependentSafetyVerifier::new();
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        // Kernel does NOT have 0xABCD

        let claim = RecoveryClaim::success(0xABCD);
        let result = verifier.verify_claim(&claim);

        // Denied because kernel doesn't trust the state
        assert!(result.is_denied());
    }

    #[test]
    fn test_integration_all_dimensions_checked() {
        let verifier = IndependentSafetyVerifier::new();
        verifier.verification_engine().register_valid_state(0xABCD);
        verifier
            .verification_engine()
            .register_valid_evidence(0xBEEF);
        verifier.kernel_connector().register_trusted_state(0xABCD);

        let claim = RecoveryClaim::success(0xABCD);
        let result = verifier.verify_claim(&claim);

        // All 6 dimensions should be checked
        match &result {
            IndepVerificationResult::Authorized => {} // all passed
            IndepVerificationResult::Denied { .. } => panic!("Should be authorized"),
        }
    }
}
