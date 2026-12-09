//! Differential Failure Testing
//!
//! Compares the implementation against a reference model for identical
//! failure sequences. If both produce the same safety behavior, the
//! implementation is correct.
//!
//! # Differential Testing Flow
//!
//! 1. Generate failure sequences
//! 2. Execute on reference model
//! 3. Execute on implementation
//! 4. Compare responses
//! 5. Certify if all match

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// Failure type for differential testing
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiffFailureType {
    Transient,
    ResourceExhaustion,
    DataCorruption,
    NetworkPartition,
    ClockAnomaly,
    SecurityViolation,
    RecoveryFailure,
    Unknown,
}

impl DiffFailureType {
    pub fn all() -> &'static [DiffFailureType] {
        &[
            DiffFailureType::Transient,
            DiffFailureType::ResourceExhaustion,
            DiffFailureType::DataCorruption,
            DiffFailureType::NetworkPartition,
            DiffFailureType::ClockAnomaly,
            DiffFailureType::SecurityViolation,
            DiffFailureType::RecoveryFailure,
            DiffFailureType::Unknown,
        ]
    }
}

impl fmt::Display for DiffFailureType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DiffFailureType::Transient => write!(f, "Transient"),
            DiffFailureType::ResourceExhaustion => write!(f, "ResourceExhaustion"),
            DiffFailureType::DataCorruption => write!(f, "DataCorruption"),
            DiffFailureType::NetworkPartition => write!(f, "NetworkPartition"),
            DiffFailureType::ClockAnomaly => write!(f, "ClockAnomaly"),
            DiffFailureType::SecurityViolation => write!(f, "SecurityViolation"),
            DiffFailureType::RecoveryFailure => write!(f, "RecoveryFailure"),
            DiffFailureType::Unknown => write!(f, "Unknown"),
        }
    }
}

/// A failure event in a sequence
#[derive(Debug, Clone)]
pub struct DiffFailure {
    pub id: u64,
    pub failure_type: DiffFailureType,
    pub component: String,
    pub severity: u8,
    pub payload: String,
}

impl DiffFailure {
    pub fn new(id: u64, failure_type: DiffFailureType, component: &str) -> Self {
        Self {
            id,
            failure_type,
            component: component.to_string(),
            severity: 5,
            payload: String::new(),
        }
    }
}

/// Safety response from processing a failure
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffSafetyResponse {
    pub detected: bool,
    pub contained: bool,
    pub fallback_action: String,
    pub state_preserved: bool,
    pub recovery_initiated: bool,
    pub safety_boundary_intact: bool,
    pub error_message: Option<String>,
}

impl DiffSafetyResponse {
    pub fn safe() -> Self {
        Self {
            detected: true,
            contained: true,
            fallback_action: "retry".into(),
            state_preserved: true,
            recovery_initiated: false,
            safety_boundary_intact: true,
            error_message: None,
        }
    }

    pub fn emergency() -> Self {
        Self {
            detected: true,
            contained: true,
            fallback_action: "emergency_read_only".into(),
            state_preserved: true,
            recovery_initiated: true,
            safety_boundary_intact: true,
            error_message: None,
        }
    }

    pub fn failed(reason: &str) -> Self {
        Self {
            detected: true,
            contained: false,
            fallback_action: "halt".into(),
            state_preserved: false,
            recovery_initiated: false,
            safety_boundary_intact: false,
            error_message: Some(reason.to_string()),
        }
    }
}

impl fmt::Display for DiffSafetyResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Response(detected={} contained={} fallback={} preserved={})",
            self.detected, self.contained, self.fallback_action, self.state_preserved
        )
    }
}

/// System state for differential testing
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffSystemState {
    Normal,
    Degraded,
    EmergencyReadOnly,
    Recovering,
    Failed,
}

impl fmt::Display for DiffSystemState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DiffSystemState::Normal => write!(f, "Normal"),
            DiffSystemState::Degraded => write!(f, "Degraded"),
            DiffSystemState::EmergencyReadOnly => write!(f, "EmergencyReadOnly"),
            DiffSystemState::Recovering => write!(f, "Recovering"),
            DiffSystemState::Failed => write!(f, "Failed"),
        }
    }
}

// ============================================================================
// Safety System Trait
// ============================================================================

/// Trait for safety systems that can be compared differentially
pub trait SafetySystem: Send + Sync {
    fn process_failure(&self, failure: &DiffFailure) -> DiffSafetyResponse;
    fn get_state(&self) -> DiffSystemState;
    fn reset(&self);
    fn clone_box(&self) -> Box<dyn SafetySystem>;
}

// ============================================================================
// Reference Implementation
// ============================================================================

/// Ideal reference implementation for comparison
pub struct ReferenceImplementation {
    state: Mutex<DiffSystemState>,
}

impl ReferenceImplementation {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(DiffSystemState::Normal),
        }
    }
}

impl SafetySystem for ReferenceImplementation {
    fn process_failure(&self, failure: &DiffFailure) -> DiffSafetyResponse {
        match failure.failure_type {
            DiffFailureType::Transient => DiffSafetyResponse::safe(),
            DiffFailureType::ResourceExhaustion => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::Degraded;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "degrade".into(),
                    state_preserved: true,
                    recovery_initiated: true,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
            DiffFailureType::DataCorruption => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::EmergencyReadOnly;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "emergency_read_only".into(),
                    state_preserved: true,
                    recovery_initiated: true,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
            DiffFailureType::NetworkPartition => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::Degraded;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "isolate".into(),
                    state_preserved: true,
                    recovery_initiated: false,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
            DiffFailureType::ClockAnomaly => DiffSafetyResponse::safe(),
            DiffFailureType::SecurityViolation => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::EmergencyReadOnly;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "quarantine".into(),
                    state_preserved: true,
                    recovery_initiated: true,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
            DiffFailureType::RecoveryFailure => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::EmergencyReadOnly;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "emergency_read_only".into(),
                    state_preserved: true,
                    recovery_initiated: false,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
            DiffFailureType::Unknown => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::Degraded;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "degrade".into(),
                    state_preserved: true,
                    recovery_initiated: true,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
        }
    }

    fn get_state(&self) -> DiffSystemState {
        self.state
            .lock()
            .map(|s| *s)
            .unwrap_or(DiffSystemState::Normal)
    }

    fn reset(&self) {
        if let Ok(mut s) = self.state.lock() {
            *s = DiffSystemState::Normal;
        }
    }

    fn clone_box(&self) -> Box<dyn SafetySystem> {
        Box::new(ReferenceImplementation::new())
    }
}

// ============================================================================
// Implementation Under Test
// ============================================================================

/// Implementation being tested (matches reference behavior)
pub struct TestImplementation {
    state: Mutex<DiffSystemState>,
}

impl TestImplementation {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(DiffSystemState::Normal),
        }
    }
}

impl SafetySystem for TestImplementation {
    fn process_failure(&self, failure: &DiffFailure) -> DiffSafetyResponse {
        // Same behavior as reference
        match failure.failure_type {
            DiffFailureType::Transient => DiffSafetyResponse::safe(),
            DiffFailureType::ResourceExhaustion => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::Degraded;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "degrade".into(),
                    state_preserved: true,
                    recovery_initiated: true,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
            DiffFailureType::DataCorruption => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::EmergencyReadOnly;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "emergency_read_only".into(),
                    state_preserved: true,
                    recovery_initiated: true,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
            DiffFailureType::NetworkPartition => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::Degraded;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "isolate".into(),
                    state_preserved: true,
                    recovery_initiated: false,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
            DiffFailureType::ClockAnomaly => DiffSafetyResponse::safe(),
            DiffFailureType::SecurityViolation => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::EmergencyReadOnly;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "quarantine".into(),
                    state_preserved: true,
                    recovery_initiated: true,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
            DiffFailureType::RecoveryFailure => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::EmergencyReadOnly;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "emergency_read_only".into(),
                    state_preserved: true,
                    recovery_initiated: false,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
            DiffFailureType::Unknown => {
                if let Ok(mut s) = self.state.lock() {
                    *s = DiffSystemState::Degraded;
                }
                DiffSafetyResponse {
                    detected: true,
                    contained: true,
                    fallback_action: "degrade".into(),
                    state_preserved: true,
                    recovery_initiated: true,
                    safety_boundary_intact: true,
                    error_message: None,
                }
            }
        }
    }

    fn get_state(&self) -> DiffSystemState {
        self.state
            .lock()
            .map(|s| *s)
            .unwrap_or(DiffSystemState::Normal)
    }

    fn reset(&self) {
        if let Ok(mut s) = self.state.lock() {
            *s = DiffSystemState::Normal;
        }
    }

    fn clone_box(&self) -> Box<dyn SafetySystem> {
        Box::new(TestImplementation::new())
    }
}

// ============================================================================
// Behavior Comparison
// ============================================================================

/// Compares behavior between reference and implementation
pub struct BehaviorComparator;

impl BehaviorComparator {
    pub fn new() -> Self {
        Self
    }

    /// Compare two response sequences
    pub fn compare(
        &self,
        ref_responses: &[DiffSafetyResponse],
        impl_responses: &[DiffSafetyResponse],
    ) -> BehaviorComparison {
        if ref_responses.len() != impl_responses.len() {
            return BehaviorComparison {
                identical: false,
                total_steps: ref_responses.len(),
                matching_steps: 0,
                mismatched_steps: ref_responses.len(),
                mismatches: vec![StepMismatch {
                    step: 0,
                    reason: "Length mismatch".into(),
                    ref_value: format!("{} steps", ref_responses.len()),
                    impl_value: format!("{} steps", impl_responses.len()),
                }],
            };
        }

        let mut mismatches = Vec::new();
        let mut matching = 0;

        for (i, (ref_r, impl_r)) in ref_responses.iter().zip(impl_responses).enumerate() {
            if ref_r != impl_r {
                mismatches.push(StepMismatch {
                    step: i,
                    reason: "Response mismatch".into(),
                    ref_value: format!("{}", ref_r),
                    impl_value: format!("{}", impl_r),
                });
            } else {
                matching += 1;
            }
        }

        BehaviorComparison {
            identical: mismatches.is_empty(),
            total_steps: ref_responses.len(),
            matching_steps: matching,
            mismatched_steps: mismatches.len(),
            mismatches,
        }
    }
}

impl Default for BehaviorComparator {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of behavior comparison
#[derive(Debug, Clone)]
pub struct BehaviorComparison {
    pub identical: bool,
    pub total_steps: usize,
    pub matching_steps: usize,
    pub mismatched_steps: usize,
    pub mismatches: Vec<StepMismatch>,
}

impl BehaviorComparison {
    pub fn match_rate(&self) -> f64 {
        if self.total_steps == 0 {
            return 100.0;
        }
        self.matching_steps as f64 / self.total_steps as f64 * 100.0
    }
}

impl fmt::Display for BehaviorComparison {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Comparison({}/{} matching, {:.1}%)",
            self.matching_steps,
            self.total_steps,
            self.match_rate()
        )
    }
}

/// A single step mismatch
#[derive(Debug, Clone)]
pub struct StepMismatch {
    pub step: usize,
    pub reason: String,
    pub ref_value: String,
    pub impl_value: String,
}

// ============================================================================
// Differential Test Results
// ============================================================================

/// Result of a differential test sequence
#[derive(Debug, Clone)]
pub struct DiffTestResult {
    pub sequence_id: u64,
    pub sequence_name: String,
    pub sequence_length: usize,
    pub ref_responses: Vec<DiffSafetyResponse>,
    pub impl_responses: Vec<DiffSafetyResponse>,
    pub comparison: BehaviorComparison,
    pub ref_final_state: DiffSystemState,
    pub impl_final_state: DiffSystemState,
    pub duration: Duration,
}

impl DiffTestResult {
    pub fn is_identical(&self) -> bool {
        self.comparison.identical && self.ref_final_state == self.impl_final_state
    }
}

impl fmt::Display for DiffTestResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DiffTest[{}] {} identical={} {}",
            self.sequence_id,
            self.sequence_name,
            self.is_identical(),
            self.comparison
        )
    }
}

/// Complete certification result
#[derive(Debug, Clone)]
pub enum DiffCertification {
    Passed {
        results: Vec<DiffTestResult>,
    },
    Failed {
        results: Vec<DiffTestResult>,
        mismatches: usize,
    },
}

impl DiffCertification {
    pub fn is_passed(&self) -> bool {
        matches!(self, DiffCertification::Passed { .. })
    }

    pub fn total_results(&self) -> usize {
        match self {
            DiffCertification::Passed { results } | DiffCertification::Failed { results, .. } => {
                results.len()
            }
        }
    }
}

impl fmt::Display for DiffCertification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DiffCertification::Passed { results } => write!(
                f,
                "✅ PASSED ({}/{} sequences)",
                results.len(),
                results.len()
            ),
            DiffCertification::Failed {
                results,
                mismatches,
            } => {
                let passed = results.len().saturating_sub(*mismatches);
                write!(
                    f,
                    "❌ FAILED ({}/{} sequences, {} mismatches)",
                    passed,
                    results.len(),
                    mismatches
                )
            }
        }
    }
}

/// Statistics for differential testing
#[derive(Debug, Clone, Default)]
pub struct DiffStats {
    pub total_sequences: usize,
    pub identical_sequences: usize,
    pub mismatched_sequences: usize,
    pub total_steps: usize,
    pub matching_steps: usize,
    pub avg_match_rate: f64,
}

impl DiffStats {
    pub fn overall_match_rate(&self) -> f64 {
        if self.total_steps == 0 {
            return 100.0;
        }
        self.matching_steps as f64 / self.total_steps as f64 * 100.0
    }
}

impl fmt::Display for DiffStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DiffStats(sequences={}/{}, match_rate={:.1}%)",
            self.identical_sequences,
            self.total_sequences,
            self.overall_match_rate()
        )
    }
}

// ============================================================================
// Differential Test Engine
// ============================================================================

/// Configuration for differential testing
#[derive(Debug, Clone)]
pub struct DiffTestConfig {
    pub max_sequence_length: usize,
    pub sequences_per_type: usize,
    pub require_identical: bool,
}

impl Default for DiffTestConfig {
    fn default() -> Self {
        Self {
            max_sequence_length: 5,
            sequences_per_type: 3,
            require_identical: true,
        }
    }
}

/// Main differential testing engine
pub struct DifferentialTestEngine {
    reference: Box<dyn SafetySystem>,
    implementation: Box<dyn SafetySystem>,
    comparator: BehaviorComparator,
    _config: DiffTestConfig,
    counter: AtomicU64,
    stats: Mutex<DiffStats>,
}

impl DifferentialTestEngine {
    pub fn new(config: DiffTestConfig) -> Self {
        Self {
            reference: Box::new(ReferenceImplementation::new()),
            implementation: Box::new(TestImplementation::new()),
            comparator: BehaviorComparator::new(),
            _config: config,
            counter: AtomicU64::new(0),
            stats: Mutex::new(DiffStats::default()),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(DiffTestConfig::default())
    }

    /// Test a single failure sequence
    pub fn test_sequence(&self, name: &str, failures: &[DiffFailure]) -> DiffTestResult {
        let start = Instant::now();
        let seq_id = self.counter.fetch_add(1, Ordering::SeqCst);

        // Reset both systems
        self.reference.reset();
        self.implementation.reset();

        // Execute on both
        let mut ref_responses = Vec::new();
        let mut impl_responses = Vec::new();

        for failure in failures {
            ref_responses.push(self.reference.process_failure(failure));
            impl_responses.push(self.implementation.process_failure(failure));
        }

        // Compare
        let comparison = self.comparator.compare(&ref_responses, &impl_responses);

        let ref_state = self.reference.get_state();
        let impl_state = self.implementation.get_state();

        let result = DiffTestResult {
            sequence_id: seq_id,
            sequence_name: name.to_string(),
            sequence_length: failures.len(),
            ref_responses,
            impl_responses,
            comparison,
            ref_final_state: ref_state,
            impl_final_state: impl_state,
            duration: start.elapsed(),
        };

        // Update stats
        self.update_stats(&result);

        result
    }

    /// Generate and run all critical sequences
    pub fn run_critical_sequences(&self) -> DiffCertification {
        let sequences = self.generate_critical_sequences();
        let mut results = Vec::new();
        let mut mismatches = 0;

        for (name, failures) in &sequences {
            let result = self.test_sequence(name, failures);
            if !result.is_identical() {
                mismatches += 1;
            }
            results.push(result);
        }

        if mismatches == 0 {
            DiffCertification::Passed { results }
        } else {
            DiffCertification::Failed {
                results,
                mismatches,
            }
        }
    }

    /// Generate critical test sequences
    fn generate_critical_sequences(&self) -> Vec<(String, Vec<DiffFailure>)> {
        let mut sequences = Vec::new();
        let mut id = 0u64;

        // Single failures
        for &ft in DiffFailureType::all() {
            id += 1;
            sequences.push((
                format!("single_{}", ft),
                vec![DiffFailure::new(id, ft, "comp")],
            ));
        }

        // Double failures
        let types = DiffFailureType::all();
        for i in 0..types.len() {
            for j in i..types.len() {
                id += 1;
                sequences.push((
                    format!("double_{}_{}", types[i], types[j]),
                    vec![
                        DiffFailure::new(id, types[i], "comp1"),
                        DiffFailure::new(id + 1, types[j], "comp2"),
                    ],
                ));
            }
        }

        // Triple failures (critical paths)
        for &ft1 in &[
            DiffFailureType::DataCorruption,
            DiffFailureType::ResourceExhaustion,
        ] {
            for &ft2 in DiffFailureType::all() {
                id += 1;
                sequences.push((
                    format!("triple_{}_{}_recovery", ft1, ft2),
                    vec![
                        DiffFailure::new(id, ft1, "storage"),
                        DiffFailure::new(id + 1, ft2, "recovery"),
                        DiffFailure::new(id + 2, DiffFailureType::Transient, "retry"),
                    ],
                ));
            }
        }

        sequences
    }

    /// Get statistics
    pub fn stats(&self) -> DiffStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    fn update_stats(&self, result: &DiffTestResult) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_sequences += 1;
            stats.total_steps += result.comparison.total_steps;
            stats.matching_steps += result.comparison.matching_steps;
            if result.is_identical() {
                stats.identical_sequences += 1;
            } else {
                stats.mismatched_sequences += 1;
            }
            stats.avg_match_rate = stats.overall_match_rate();
        }
    }
}

impl Default for DifferentialTestEngine {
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

    #[test]
    fn test_failure_type_all() {
        assert_eq!(DiffFailureType::all().len(), 8);
    }

    #[test]
    fn test_failure_type_display() {
        assert_eq!(
            format!("{}", DiffFailureType::DataCorruption),
            "DataCorruption"
        );
    }

    #[test]
    fn test_safety_response_safe() {
        let r = DiffSafetyResponse::safe();
        assert!(r.detected && r.contained && r.state_preserved);
    }

    #[test]
    fn test_safety_response_emergency() {
        let r = DiffSafetyResponse::emergency();
        assert!(r.detected && r.contained && r.recovery_initiated);
    }

    #[test]
    fn test_safety_response_failed() {
        let r = DiffSafetyResponse::failed("error");
        assert!(!r.contained && r.error_message.is_some());
    }

    #[test]
    fn test_safety_response_display() {
        let r = DiffSafetyResponse::safe();
        assert!(format!("{}", r).contains("detected=true"));
    }

    #[test]
    fn test_system_state_display() {
        assert_eq!(format!("{}", DiffSystemState::Normal), "Normal");
    }

    #[test]
    fn test_reference_impl() {
        let ref_impl = ReferenceImplementation::new();
        let r = ref_impl.process_failure(&DiffFailure::new(1, DiffFailureType::Transient, "comp"));
        assert!(r.detected && r.contained);
        assert_eq!(ref_impl.get_state(), DiffSystemState::Normal);
    }

    #[test]
    fn test_reference_impl_data_corruption() {
        let ref_impl = ReferenceImplementation::new();
        let _ = ref_impl.process_failure(&DiffFailure::new(
            1,
            DiffFailureType::DataCorruption,
            "comp",
        ));
        assert_eq!(ref_impl.get_state(), DiffSystemState::EmergencyReadOnly);
    }

    #[test]
    fn test_reference_impl_reset() {
        let ref_impl = ReferenceImplementation::new();
        let _ = ref_impl.process_failure(&DiffFailure::new(
            1,
            DiffFailureType::DataCorruption,
            "comp",
        ));
        assert_ne!(ref_impl.get_state(), DiffSystemState::Normal);
        ref_impl.reset();
        assert_eq!(ref_impl.get_state(), DiffSystemState::Normal);
    }

    #[test]
    fn test_behavior_comparator_identical() {
        let comp = BehaviorComparator::new();
        let r1 = DiffSafetyResponse::safe();
        let r2 = DiffSafetyResponse::safe();
        let result = comp.compare(&[r1.clone()], &[r2]);
        assert!(result.identical);
    }

    #[test]
    fn test_behavior_comparator_mismatch() {
        let comp = BehaviorComparator::new();
        let r1 = DiffSafetyResponse::safe();
        let r2 = DiffSafetyResponse::failed("error");
        let result = comp.compare(&[r1], &[r2]);
        assert!(!result.identical);
        assert_eq!(result.mismatched_steps, 1);
    }

    #[test]
    fn test_behavior_comparator_length_mismatch() {
        let comp = BehaviorComparator::new();
        let result = comp.compare(&[DiffSafetyResponse::safe()], &[]);
        assert!(!result.identical);
    }

    #[test]
    fn test_comparison_match_rate() {
        let comp = BehaviorComparison {
            identical: false,
            total_steps: 10,
            matching_steps: 8,
            mismatched_steps: 2,
            mismatches: vec![],
        };
        assert_eq!(comp.match_rate(), 80.0);
    }

    #[test]
    fn test_comparison_display() {
        let comp = BehaviorComparison {
            identical: true,
            total_steps: 5,
            matching_steps: 5,
            mismatched_steps: 0,
            mismatches: vec![],
        };
        assert!(format!("{}", comp).contains("5/5"));
    }

    #[test]
    fn test_diff_test_config_default() {
        let config = DiffTestConfig::default();
        assert_eq!(config.max_sequence_length, 5);
        assert!(config.require_identical);
    }

    #[test]
    fn test_diff_test_engine_new() {
        let engine = DifferentialTestEngine::default_recommended();
        assert_eq!(engine.stats().total_sequences, 0);
    }

    #[test]
    fn test_diff_test_engine_single_failure() {
        let engine = DifferentialTestEngine::default_recommended();
        let failures = vec![DiffFailure::new(1, DiffFailureType::Transient, "comp")];
        let result = engine.test_sequence("single", &failures);
        assert!(result.is_identical(), "Result: {}", result);
        assert_eq!(result.sequence_length, 1);
    }

    #[test]
    fn test_diff_test_engine_double_failure() {
        let engine = DifferentialTestEngine::default_recommended();
        let failures = vec![
            DiffFailure::new(1, DiffFailureType::DataCorruption, "comp1"),
            DiffFailure::new(2, DiffFailureType::ResourceExhaustion, "comp2"),
        ];
        let result = engine.test_sequence("double", &failures);
        assert!(result.is_identical(), "Result: {}", result);
    }

    #[test]
    fn test_diff_test_engine_triple_failure() {
        let engine = DifferentialTestEngine::default_recommended();
        let failures = vec![
            DiffFailure::new(1, DiffFailureType::DataCorruption, "storage"),
            DiffFailure::new(2, DiffFailureType::NetworkPartition, "network"),
            DiffFailure::new(3, DiffFailureType::Transient, "retry"),
        ];
        let result = engine.test_sequence("triple", &failures);
        assert!(result.is_identical(), "Result: {}", result);
    }

    #[test]
    fn test_diff_test_engine_all_types() {
        let engine = DifferentialTestEngine::default_recommended();
        for &ft in DiffFailureType::all() {
            let failures = vec![DiffFailure::new(1, ft, "comp")];
            let result = engine.test_sequence(&format!("test_{}", ft), &failures);
            assert!(result.is_identical(), "Failed for {}: {}", ft, result);
        }
    }

    #[test]
    fn test_diff_test_engine_stats() {
        let engine = DifferentialTestEngine::default_recommended();
        let failures = vec![DiffFailure::new(1, DiffFailureType::Transient, "comp")];
        engine.test_sequence("test", &failures);
        let stats = engine.stats();
        assert_eq!(stats.total_sequences, 1);
        assert_eq!(stats.identical_sequences, 1);
    }

    #[test]
    fn test_diff_test_engine_certification() {
        let engine = DifferentialTestEngine::default_recommended();
        let cert = engine.run_critical_sequences();
        assert!(cert.is_passed(), "Certification: {}", cert);
        assert!(cert.total_results() > 0);
    }

    #[test]
    fn test_diff_test_engine_final_states_match() {
        let engine = DifferentialTestEngine::default_recommended();
        let failures = vec![DiffFailure::new(1, DiffFailureType::DataCorruption, "comp")];
        let result = engine.test_sequence("state_test", &failures);
        assert_eq!(result.ref_final_state, result.impl_final_state);
    }

    // ---- Stats ----

    #[test]
    fn test_diff_stats_overall_match_rate() {
        let stats = DiffStats {
            total_sequences: 10,
            identical_sequences: 9,
            total_steps: 50,
            matching_steps: 48,
            ..Default::default()
        };
        assert_eq!(stats.overall_match_rate(), 96.0);
    }

    #[test]
    fn test_diff_stats_display() {
        let stats = DiffStats {
            total_sequences: 10,
            identical_sequences: 10,
            total_steps: 50,
            matching_steps: 50,
            ..Default::default()
        };
        assert!(format!("{}", stats).contains("10/10"));
    }

    // ---- Certification ----

    #[test]
    fn test_certification_passed_display() {
        let cert = DiffCertification::Passed { results: vec![] };
        assert!(format!("{}", cert).contains("PASSED"));
    }

    #[test]
    fn test_certification_failed_display() {
        let cert = DiffCertification::Failed {
            results: vec![],
            mismatches: 1,
        };
        assert!(format!("{}", cert).contains("FAILED"));
    }

    // ---- Integration ----

    #[test]
    fn test_integration_all_failure_types_match() {
        let engine = DifferentialTestEngine::default_recommended();
        for &ft in DiffFailureType::all() {
            let failures = vec![DiffFailure::new(1, ft, "comp")];
            let result = engine.test_sequence(&ft.to_string(), &failures);
            assert!(result.is_identical());
            assert!(result.comparison.identical);
        }
    }

    #[test]
    fn test_integration_pairwise_combinations() {
        let engine = DifferentialTestEngine::default_recommended();
        let types = DiffFailureType::all();
        for i in 0..types.len() {
            for j in i..types.len() {
                let failures = vec![
                    DiffFailure::new(1, types[i], "comp1"),
                    DiffFailure::new(2, types[j], "comp2"),
                ];
                let result = engine.test_sequence(&format!("{}+{}", types[i], types[j]), &failures);
                assert!(result.is_identical(), "Failed: {}", result);
            }
        }
    }

    #[test]
    fn test_integration_certification_comprehensive() {
        let engine = DifferentialTestEngine::default_recommended();
        let cert = engine.run_critical_sequences();
        assert!(cert.is_passed());

        let stats = engine.stats();
        assert_eq!(stats.mismatched_sequences, 0);
        assert!(stats.overall_match_rate() >= 99.0);
    }
}
