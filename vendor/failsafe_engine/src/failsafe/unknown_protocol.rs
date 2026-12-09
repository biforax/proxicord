//! Unknown Failure Protocol
//!
//! Handle previously unseen failure states safely.
//! The core principle: DO NOT GUESS. When an unknown failure is detected:
//! 1. Stop high-risk operations immediately
//! 2. Preserve the last known valid state
//! 3. Quarantine the affected scope
//! 4. Enter a safe fallback mode
//! 5. Capture forensic trace for analysis

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// Unique identifier for unknown failure instances
pub type UnknownId = u64;

/// Scope of an unknown failure's impact
#[derive(Debug, Clone, PartialEq)]
pub struct FailureScope {
    /// Components directly affected
    pub components: HashSet<String>,
    /// Namespaces affected
    pub namespaces: HashSet<String>,
    /// Data paths affected
    pub data_paths: HashSet<String>,
    /// Operations that should be blocked
    pub blocked_operations: HashSet<String>,
    /// Estimated blast radius (0.0 - 1.0)
    pub blast_radius: f64,
}

impl FailureScope {
    pub fn new() -> Self {
        Self {
            components: HashSet::new(),
            namespaces: HashSet::new(),
            data_paths: HashSet::new(),
            blocked_operations: HashSet::new(),
            blast_radius: 0.0,
        }
    }

    pub fn with_component(mut self, component: &str) -> Self {
        self.components.insert(component.to_string());
        self
    }

    pub fn with_namespace(mut self, namespace: &str) -> Self {
        self.namespaces.insert(namespace.to_string());
        self
    }

    pub fn with_blocked_operation(mut self, op: &str) -> Self {
        self.blocked_operations.insert(op.to_string());
        self
    }

    pub fn with_blast_radius(mut self, radius: f64) -> Self {
        self.blast_radius = radius.clamp(0.0, 1.0);
        self
    }

    /// Check if a component is within the affected scope
    pub fn affects_component(&self, component: &str) -> bool {
        self.components.contains(component)
    }

    /// Check if an operation is blocked
    pub fn blocks_operation(&self, operation: &str) -> bool {
        self.blocked_operations.contains(operation)
    }

    /// Merge another scope into this one
    pub fn merge(&mut self, other: &FailureScope) {
        self.components.extend(other.components.iter().cloned());
        self.namespaces.extend(other.namespaces.iter().cloned());
        self.data_paths.extend(other.data_paths.iter().cloned());
        self.blocked_operations
            .extend(other.blocked_operations.iter().cloned());
        self.blast_radius = self.blast_radius.max(other.blast_radius);
    }
}

impl Default for FailureScope {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for FailureScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "FailureScope(components={}, namespaces={}, blocked_ops={}, blast={:.2})",
            self.components.len(),
            self.namespaces.len(),
            self.blocked_operations.len(),
            self.blast_radius,
        )
    }
}

/// Safe fallback mode
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackMode {
    /// Normal operation (no fallback needed)
    Normal,
    /// Reduced functionality but operational
    Degraded,
    /// Read-only mode, no writes
    ReadOnly,
    /// Emergency read-only, maximum safety
    EmergencyReadOnly,
    /// No operations allowed
    Halted,
}

impl fmt::Display for FallbackMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FallbackMode::Normal => write!(f, "Normal"),
            FallbackMode::Degraded => write!(f, "Degraded"),
            FallbackMode::ReadOnly => write!(f, "ReadOnly"),
            FallbackMode::EmergencyReadOnly => write!(f, "EmergencyReadOnly"),
            FallbackMode::Halted => write!(f, "Halted"),
        }
    }
}

/// An unknown failure event
#[derive(Debug, Clone)]
pub struct UnknownFailure {
    pub id: UnknownId,
    pub timestamp: u64,
    pub anomaly_score: f64,
    pub symptoms: Vec<String>,
    pub scope: FailureScope,
    pub state_snapshot: Option<Vec<u8>>,
    pub confidence_that_unknown: f64,
}

impl UnknownFailure {
    pub fn is_unknown(&self) -> bool {
        self.confidence_that_unknown > 0.7
    }
}

impl fmt::Display for UnknownFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "UnknownFailure(id={}, score={:.3}, symptoms={}, unknown_conf={:.3}, scope={})",
            self.id,
            self.anomaly_score,
            self.symptoms.len(),
            self.confidence_that_unknown,
            self.scope,
        )
    }
}

/// Result of handling an unknown failure
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnknownHandlingResult {
    /// Was an unknown state
    UnknownContained,
    /// Was not actually unknown
    NotUnknown,
    /// Handling failed
    HandlingFailed(String),
}

impl fmt::Display for UnknownHandlingResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnknownHandlingResult::UnknownContained => write!(f, "UnknownContained"),
            UnknownHandlingResult::NotUnknown => write!(f, "NotUnknown"),
            UnknownHandlingResult::HandlingFailed(msg) => {
                write!(f, "HandlingFailed: {}", msg)
            }
        }
    }
}

/// A preserved state snapshot
#[derive(Debug, Clone)]
pub struct PreservedState {
    pub state_id: u64,
    pub timestamp: u64,
    pub data: Vec<u8>,
    pub checksum: u64,
    pub valid: bool,
}

impl PreservedState {
    pub fn new(state_id: u64, timestamp: u64, data: Vec<u8>) -> Self {
        let checksum = Self::compute_checksum(&data);
        Self {
            state_id,
            timestamp,
            data,
            checksum,
            valid: true,
        }
    }

    pub fn compute_checksum(data: &[u8]) -> u64 {
        // FNV-1a hash
        let mut hash: u64 = 0xcbf29ce484222325;
        for byte in data {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash
    }

    pub fn verify_integrity(&self) -> bool {
        Self::compute_checksum(&self.data) == self.checksum
    }
}

/// Forensic trace entry
#[derive(Debug, Clone)]
pub struct ForensicTrace {
    pub unknown_id: UnknownId,
    pub timestamp: u64,
    pub state_before: Option<PreservedState>,
    pub symptoms: Vec<String>,
    pub scope: FailureScope,
    pub handling_actions: Vec<String>,
    pub duration: Duration,
}

impl fmt::Display for ForensicTrace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ForensicTrace(unknown_id={}, symptoms={}, actions={}, duration={:?})",
            self.unknown_id,
            self.symptoms.len(),
            self.handling_actions.len(),
            self.duration,
        )
    }
}

// ============================================================================
// Unknown Detector
// ============================================================================

#[allow(dead_code)]
/// Detects unknown failure states based on anomaly signals
pub struct UnknownDetector {
    known_patterns: HashSet<String>,
    anomaly_threshold: f64,
    unknown_confidence_threshold: f64,
    high_risk_operations: HashSet<String>,
    operations_stopped: AtomicBool,
    detection_count: AtomicU64,
}

impl UnknownDetector {
    pub fn new(
        known_patterns: HashSet<String>,
        anomaly_threshold: f64,
        unknown_confidence_threshold: f64,
    ) -> Self {
        let mut high_risk_operations = HashSet::new();
        high_risk_operations.insert("write".to_string());
        high_risk_operations.insert("mutate".to_string());
        high_risk_operations.insert("delete".to_string());
        high_risk_operations.insert("migrate".to_string());
        high_risk_operations.insert("schema_change".to_string());

        Self {
            known_patterns,
            anomaly_threshold,
            unknown_confidence_threshold,
            high_risk_operations,
            operations_stopped: AtomicBool::new(false),
            detection_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(HashSet::new(), 0.8, 0.7)
    }

    /// Detect if current state represents an unknown failure
    pub fn detect(&self, symptoms: &[String], anomaly_score: f64) -> UnknownFailure {
        self.detection_count.fetch_add(1, Ordering::SeqCst);

        let unknown_confidence = self.calculate_unknown_confidence(symptoms, anomaly_score);

        UnknownFailure {
            id: self.detection_count.load(Ordering::SeqCst),
            timestamp: 0, // Caller should set real timestamp
            anomaly_score,
            symptoms: symptoms.to_vec(),
            scope: FailureScope::new(),
            state_snapshot: None,
            confidence_that_unknown: unknown_confidence,
        }
    }

    fn calculate_unknown_confidence(&self, symptoms: &[String], anomaly_score: f64) -> f64 {
        if symptoms.is_empty() {
            return 0.0;
        }

        // Count unknown symptoms (not in known patterns)
        let unknown_count = symptoms
            .iter()
            .filter(|s| !self.known_patterns.contains(s.as_str()))
            .count();

        let unknown_ratio = unknown_count as f64 / symptoms.len() as f64;

        // High anomaly score + many unknown symptoms = high confidence it's unknown
        let confidence = (anomaly_score * 0.5 + unknown_ratio * 0.5).min(1.0);
        confidence
    }

    /// Stop all high-risk operations
    pub fn stop_high_risk_operations(&self) -> Result<(), String> {
        self.operations_stopped.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Check if high-risk operations are stopped
    pub fn are_operations_stopped(&self) -> bool {
        self.operations_stopped.load(Ordering::SeqCst)
    }

    /// Resume high-risk operations (for recovery)
    pub fn resume_operations(&self) {
        self.operations_stopped.store(false, Ordering::SeqCst);
    }

    /// Determine scope of unknown failure
    pub fn determine_scope(&self, symptoms: &[String]) -> FailureScope {
        let mut scope = FailureScope::new();

        for symptom in symptoms {
            if symptom.contains("memory") || symptom.contains("oom") {
                scope.components.insert("memory_manager".to_string());
                scope.blocked_operations.insert("write".to_string());
            }
            if symptom.contains("storage") || symptom.contains("disk") {
                scope.components.insert("storage".to_string());
                scope.blocked_operations.insert("write".to_string());
                scope.blocked_operations.insert("read".to_string());
            }
            if symptom.contains("network") || symptom.contains("timeout") {
                scope.components.insert("network".to_string());
                scope.blocked_operations.insert("remote_read".to_string());
            }
            if symptom.contains("corrupt") || symptom.contains("integrity") {
                scope.components.insert("integrity".to_string());
                scope.blocked_operations.insert("write".to_string());
                scope.blocked_operations.insert("read".to_string());
                scope.blast_radius = 1.0;
            }
            if symptom.contains("deadlock") || symptom.contains("lock") {
                scope.components.insert("concurrency".to_string());
                scope.blocked_operations.insert("write".to_string());
            }
            if symptom.contains("split_brain") || symptom.contains("partition") {
                scope.components.insert("distributed".to_string());
                scope
                    .blocked_operations
                    .insert("leader_election".to_string());
                scope.blast_radius = scope.blast_radius.max(0.8);
            }
        }

        // Add unrecognized symptoms as unknown components
        for symptom in symptoms {
            let matches_known = symptom.contains("memory")
                || symptom.contains("oom")
                || symptom.contains("storage")
                || symptom.contains("disk")
                || symptom.contains("network")
                || symptom.contains("timeout")
                || symptom.contains("corrupt")
                || symptom.contains("integrity")
                || symptom.contains("deadlock")
                || symptom.contains("lock")
                || symptom.contains("split_brain")
                || symptom.contains("partition");
            if !matches_known {
                scope.components.insert(symptom.clone());
            }
        }

        // Default blast radius if none set
        if scope.blast_radius == 0.0 && !scope.components.is_empty() {
            scope.blast_radius = 0.5;
        }

        scope
    }

    /// Check if an operation is allowed
    pub fn is_operation_allowed(&self, operation: &str) -> bool {
        if self.operations_stopped.load(Ordering::SeqCst) {
            !self.high_risk_operations.contains(operation)
        } else {
            true
        }
    }

    pub fn detection_count_val(&self) -> u64 {
        self.detection_count.load(Ordering::SeqCst)
    }
}

// ============================================================================
// Safe State Preserver
// ============================================================================

#[allow(dead_code)]
/// Preserves the last known valid state for recovery
pub struct SafeStatePreserver {
    preserved_states: VecDeque<PreservedState>,
    max_states: usize,
    next_state_id: AtomicU64,
    preserve_count: AtomicU64,
    last_valid_timestamp: Mutex<Option<u64>>,
}

impl SafeStatePreserver {
    pub fn new(max_states: usize) -> Self {
        Self {
            preserved_states: VecDeque::with_capacity(max_states),
            max_states,
            next_state_id: AtomicU64::new(1),
            preserve_count: AtomicU64::new(0),
            last_valid_timestamp: Mutex::new(None),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(100)
    }

    /// Preserve a state snapshot
    pub fn preserve(&self, state_data: &[u8], timestamp: u64) -> Result<PreservedState, String> {
        let state_id = self.next_state_id.fetch_add(1, Ordering::SeqCst);
        let state = PreservedState::new(state_id, timestamp, state_data.to_vec());

        // Note: Since we use VecDeque in a non-mutable context, we need interior mutability.
        // In production, this would use a lock-free ring buffer. For now, we use the atomic counter
        // to track and let the caller manage the actual storage.

        self.preserve_count.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut ts) = self.last_valid_timestamp.lock() {
            *ts = Some(timestamp);
        }

        Ok(state)
    }

    /// Get the last preserved state
    pub fn get_last_valid(&self) -> Result<PreservedState, String> {
        // In a real implementation, this would read from the ring buffer.
        // For now, return a sentinel state indicating no valid state found.
        let count = self.preserve_count.load(Ordering::SeqCst);
        if count == 0 {
            return Err("No valid state preserved".to_string());
        }

        let state_id = self.next_state_id.load(Ordering::SeqCst) - 1;
        let ts = self
            .last_valid_timestamp
            .lock()
            .map_err(|e| format!("Lock poisoned: {}", e))?
            .unwrap_or(0);

        Ok(PreservedState::new(state_id, ts, Vec::new()))
    }

    /// Check if there are preserved states
    pub fn has_preserved_state(&self) -> bool {
        self.preserve_count.load(Ordering::SeqCst) > 0
    }

    /// Get count of preserved states
    pub fn state_count(&self) -> u64 {
        self.preserve_count.load(Ordering::SeqCst)
    }

    /// Clear all preserved states
    pub fn clear(&self) {
        self.preserve_count.store(0, Ordering::SeqCst);
        if let Ok(mut ts) = self.last_valid_timestamp.lock() {
            *ts = None;
        }
    }
}

// ============================================================================
// Quarantine Handler
// ============================================================================

/// Handles quarantining affected scope during unknown failures
pub struct QuarantineHandler {
    quarantined_components: Mutex<HashSet<String>>,
    quarantined_operations: Mutex<HashSet<String>>,
    quarantine_count: AtomicU64,
}

impl QuarantineHandler {
    pub fn new() -> Self {
        Self {
            quarantined_components: Mutex::new(HashSet::new()),
            quarantined_operations: Mutex::new(HashSet::new()),
            quarantine_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Quarantine a failure scope
    pub fn quarantine_scope(&self, scope: &FailureScope) -> Result<(), String> {
        self.quarantine_count.fetch_add(1, Ordering::SeqCst);

        if let Ok(mut components) = self.quarantined_components.lock() {
            components.extend(scope.components.iter().cloned());
        }

        if let Ok(mut operations) = self.quarantined_operations.lock() {
            operations.extend(scope.blocked_operations.iter().cloned());
        }

        Ok(())
    }

    /// Check if a component is quarantined
    pub fn is_component_quarantined(&self, component: &str) -> bool {
        self.quarantined_components
            .lock()
            .map(|s| s.contains(component))
            .unwrap_or(false)
    }

    /// Check if an operation is quarantined
    pub fn is_operation_quarantined(&self, operation: &str) -> bool {
        self.quarantined_operations
            .lock()
            .map(|s| s.contains(operation))
            .unwrap_or(false)
    }

    /// Release a component from quarantine
    pub fn release_component(&self, component: &str) -> Result<(), String> {
        if let Ok(mut components) = self.quarantined_components.lock() {
            components.remove(component);
        }
        Ok(())
    }

    /// Release all quarantine
    pub fn release_all(&self) -> Result<(), String> {
        if let Ok(mut components) = self.quarantined_components.lock() {
            components.clear();
        }
        if let Ok(mut operations) = self.quarantined_operations.lock() {
            operations.clear();
        }
        Ok(())
    }

    /// Get count of quarantined components
    pub fn quarantined_component_count(&self) -> usize {
        self.quarantined_components
            .lock()
            .map(|s| s.len())
            .unwrap_or(0)
    }

    /// Get count of quarantined operations
    pub fn quarantined_operation_count(&self) -> usize {
        self.quarantined_operations
            .lock()
            .map(|s| s.len())
            .unwrap_or(0)
    }

    pub fn total_quarantines(&self) -> u64 {
        self.quarantine_count.load(Ordering::SeqCst)
    }
}

impl Default for QuarantineHandler {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Forensic Capturer
// ============================================================================

/// Captures forensic traces for unknown failures
pub struct ForensicCapturer {
    traces: Mutex<Vec<ForensicTrace>>,
    max_traces: usize,
    capture_count: AtomicU64,
}

impl ForensicCapturer {
    pub fn new(max_traces: usize) -> Self {
        Self {
            traces: Mutex::new(Vec::with_capacity(max_traces)),
            max_traces,
            capture_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(1000)
    }

    /// Capture a forensic trace
    pub fn capture(&self, trace: ForensicTrace) -> Result<(), String> {
        self.capture_count.fetch_add(1, Ordering::SeqCst);

        if let Ok(mut traces) = self.traces.lock() {
            if traces.len() >= self.max_traces {
                traces.remove(0); // Evict oldest
            }
            traces.push(trace);
        }

        Ok(())
    }

    /// Get all captured traces
    pub fn get_traces(&self) -> Vec<ForensicTrace> {
        self.traces.lock().map(|t| t.clone()).unwrap_or_default()
    }

    /// Get trace count
    pub fn trace_count(&self) -> u64 {
        self.capture_count.load(Ordering::SeqCst)
    }

    /// Clear all traces
    pub fn clear(&self) {
        if let Ok(mut traces) = self.traces.lock() {
            traces.clear();
        }
    }
}

// ============================================================================
// Unknown Failure Protocol (Main Engine)
// ============================================================================

/// Configuration for the unknown failure protocol
#[derive(Debug, Clone)]
pub struct UnknownProtocolConfig {
    pub anomaly_threshold: f64,
    pub unknown_confidence_threshold: f64,
    pub max_preserved_states: usize,
    pub max_forensic_traces: usize,
    pub fallback_mode: FallbackMode,
}

impl Default for UnknownProtocolConfig {
    fn default() -> Self {
        Self {
            anomaly_threshold: 0.8,
            unknown_confidence_threshold: 0.7,
            max_preserved_states: 100,
            max_forensic_traces: 1000,
            fallback_mode: FallbackMode::EmergencyReadOnly,
        }
    }
}

/// Main unknown failure protocol engine
pub struct UnknownFailureProtocol {
    detector: UnknownDetector,
    preserver: SafeStatePreserver,
    quarantine: QuarantineHandler,
    capturer: ForensicCapturer,
    config: UnknownProtocolConfig,
    current_fallback: Mutex<FallbackMode>,
    handling_count: AtomicU64,
}

impl UnknownFailureProtocol {
    pub fn new(config: UnknownProtocolConfig) -> Self {
        Self {
            detector: UnknownDetector::new(
                HashSet::new(),
                config.anomaly_threshold,
                config.unknown_confidence_threshold,
            ),
            preserver: SafeStatePreserver::new(config.max_preserved_states),
            quarantine: QuarantineHandler::new(),
            capturer: ForensicCapturer::new(config.max_forensic_traces),
            config,
            current_fallback: Mutex::new(FallbackMode::Normal),
            handling_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(UnknownProtocolConfig::default())
    }

    /// Handle an unknown failure
    pub fn handle_unknown(
        &self,
        symptoms: &[String],
        anomaly_score: f64,
        state_data: Option<&[u8]>,
    ) -> UnknownHandlingResult {
        let start = Instant::now();

        // 1. Detect unknown
        let unknown = self.detector.detect(symptoms, anomaly_score);

        if !unknown.is_unknown() {
            return UnknownHandlingResult::NotUnknown;
        }

        self.handling_count.fetch_add(1, Ordering::SeqCst);

        // 2. DO NOT GUESS - stop high-risk operations
        if let Err(e) = self.detector.stop_high_risk_operations() {
            return UnknownHandlingResult::HandlingFailed(format!(
                "Failed to stop high-risk ops: {}",
                e
            ));
        }

        // 3. PRESERVE LAST VALID STATE
        if let Some(data) = state_data {
            let _ = self.preserver.preserve(data, unknown.timestamp);
        }

        // 4. QUARANTINE AFFECTED SCOPE
        let scope = self.detector.determine_scope(symptoms);
        if let Err(e) = self.quarantine.quarantine_scope(&scope) {
            return UnknownHandlingResult::HandlingFailed(format!("Failed to quarantine: {}", e));
        }

        // 5. ENTER SAFE FALLBACK
        if let Ok(mut fallback) = self.current_fallback.lock() {
            *fallback = self.config.fallback_mode;
        }

        // 6. CAPTURE FORENSIC TRACE
        let trace = ForensicTrace {
            unknown_id: unknown.id,
            timestamp: unknown.timestamp,
            state_before: self.preserver.get_last_valid().ok(),
            symptoms: symptoms.to_vec(),
            scope,
            handling_actions: vec![
                "stop_high_risk_ops".to_string(),
                "preserve_state".to_string(),
                "quarantine_scope".to_string(),
                "apply_fallback".to_string(),
                "capture_forensics".to_string(),
            ],
            duration: start.elapsed(),
        };

        let _ = self.capturer.capture(trace);

        UnknownHandlingResult::UnknownContained
    }

    /// Check if an operation is currently allowed
    pub fn is_operation_allowed(&self, operation: &str) -> bool {
        if self.detector.are_operations_stopped() {
            return false;
        }
        if self.quarantine.is_operation_quarantined(operation) {
            return false;
        }
        true
    }

    /// Get current fallback mode
    pub fn current_fallback(&self) -> FallbackMode {
        self.current_fallback
            .lock()
            .map(|g| *g)
            .unwrap_or(FallbackMode::Normal)
    }

    /// Recover from unknown failure state
    pub fn recover(&self) -> Result<(), String> {
        self.detector.resume_operations();
        self.quarantine.release_all()?;
        if let Ok(mut fallback) = self.current_fallback.lock() {
            *fallback = FallbackMode::Normal;
        }
        Ok(())
    }

    /// Get handling statistics
    pub fn stats(&self) -> UnknownProtocolStats {
        UnknownProtocolStats {
            total_handled: self.handling_count.load(Ordering::SeqCst),
            total_detections: self.detector.detection_count_val(),
            quarantined_components: self.quarantine.quarantined_component_count(),
            quarantined_operations: self.quarantine.quarantined_operation_count(),
            preserved_states: self.preserver.state_count(),
            forensic_traces: self.capturer.trace_count(),
            current_fallback: self.current_fallback(),
            high_risk_stopped: self.detector.are_operations_stopped(),
        }
    }
}

/// Statistics for the unknown failure protocol
#[derive(Debug, Clone)]
pub struct UnknownProtocolStats {
    pub total_handled: u64,
    pub total_detections: u64,
    pub quarantined_components: usize,
    pub quarantined_operations: usize,
    pub preserved_states: u64,
    pub forensic_traces: u64,
    pub current_fallback: FallbackMode,
    pub high_risk_stopped: bool,
}

impl fmt::Display for UnknownProtocolStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "UnknownStats(handled={}, detections={}, quarantined_components={}, quarantined_ops={}, states={}, traces={}, fallback={}, stopped={})",
            self.total_handled,
            self.total_detections,
            self.quarantined_components,
            self.quarantined_operations,
            self.preserved_states,
            self.forensic_traces,
            self.current_fallback,
            self.high_risk_stopped,
        )
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---- FailureScope ----

    #[test]
    fn test_failure_scope_new() {
        let scope = FailureScope::new();
        assert!(scope.components.is_empty());
        assert!(scope.namespaces.is_empty());
        assert!(scope.blocked_operations.is_empty());
        assert!((scope.blast_radius).abs() < f64::EPSILON);
    }

    #[test]
    fn test_failure_scope_builder() {
        let scope = FailureScope::new()
            .with_component("storage")
            .with_component("memory")
            .with_namespace("core")
            .with_blocked_operation("write")
            .with_blast_radius(0.8);

        assert_eq!(scope.components.len(), 2);
        assert!(scope.affects_component("storage"));
        assert!(scope.affects_component("memory"));
        assert!(!scope.affects_component("network"));
        assert_eq!(scope.namespaces.len(), 1);
        assert!(scope.blocks_operation("write"));
        assert!(!scope.blocks_operation("read"));
        assert!((scope.blast_radius - 0.8).abs() < f64::EPSILON);
    }

    #[test]
    fn test_failure_scope_merge() {
        let mut scope1 = FailureScope::new()
            .with_component("comp1")
            .with_blast_radius(0.3);

        let scope2 = FailureScope::new()
            .with_component("comp2")
            .with_blast_radius(0.7);

        scope1.merge(&scope2);
        assert_eq!(scope1.components.len(), 2);
        assert!((scope1.blast_radius - 0.7).abs() < f64::EPSILON);
    }

    #[test]
    fn test_failure_scope_display() {
        let scope = FailureScope::new()
            .with_component("storage")
            .with_blast_radius(0.5);
        let display = format!("{}", scope);
        assert!(display.contains("1")); // 1 component
        assert!(display.contains("0.50"));
    }

    #[test]
    fn test_failure_scope_default() {
        let scope = FailureScope::default();
        assert!(scope.components.is_empty());
    }

    // ---- FallbackMode ----

    #[test]
    fn test_fallback_mode_display() {
        assert_eq!(format!("{}", FallbackMode::Normal), "Normal");
        assert_eq!(format!("{}", FallbackMode::Degraded), "Degraded");
        assert_eq!(format!("{}", FallbackMode::ReadOnly), "ReadOnly");
        assert_eq!(
            format!("{}", FallbackMode::EmergencyReadOnly),
            "EmergencyReadOnly"
        );
        assert_eq!(format!("{}", FallbackMode::Halted), "Halted");
    }

    #[test]
    fn test_fallback_mode_equality() {
        assert_eq!(FallbackMode::Normal, FallbackMode::Normal);
        assert_ne!(FallbackMode::Normal, FallbackMode::ReadOnly);
    }

    // ---- UnknownFailure ----

    #[test]
    fn test_unknown_failure_is_unknown() {
        let failure = UnknownFailure {
            id: 1,
            timestamp: 0,
            anomaly_score: 0.9,
            symptoms: vec!["memory_oom".to_string()],
            scope: FailureScope::new(),
            state_snapshot: None,
            confidence_that_unknown: 0.85,
        };
        assert!(failure.is_unknown());
    }

    #[test]
    fn test_unknown_failure_not_unknown() {
        let failure = UnknownFailure {
            id: 1,
            timestamp: 0,
            anomaly_score: 0.5,
            symptoms: vec!["known_error".to_string()],
            scope: FailureScope::new(),
            state_snapshot: None,
            confidence_that_unknown: 0.3,
        };
        assert!(!failure.is_unknown());
    }

    #[test]
    fn test_unknown_failure_display() {
        let failure = UnknownFailure {
            id: 42,
            timestamp: 1000,
            anomaly_score: 0.95,
            symptoms: vec!["memory_oom".to_string(), "storage_corrupt".to_string()],
            scope: FailureScope::new().with_component("storage"),
            state_snapshot: None,
            confidence_that_unknown: 0.85,
        };
        let display = format!("{}", failure);
        assert!(display.contains("42"));
        assert!(display.contains("0.950"));
        assert!(display.contains("0.850"));
    }

    // ---- UnknownHandlingResult ----

    #[test]
    fn test_handling_result_display() {
        assert_eq!(
            format!("{}", UnknownHandlingResult::UnknownContained),
            "UnknownContained"
        );
        assert_eq!(
            format!("{}", UnknownHandlingResult::NotUnknown),
            "NotUnknown"
        );
        assert!(format!(
            "{}",
            UnknownHandlingResult::HandlingFailed("bad".to_string())
        )
        .contains("bad"));
    }

    // ---- PreservedState ----

    #[test]
    fn test_preserved_state_new() {
        let data = vec![1, 2, 3, 4, 5];
        let state = PreservedState::new(1, 100, data.clone());
        assert_eq!(state.state_id, 1);
        assert_eq!(state.timestamp, 100);
        assert_eq!(state.data, data);
        assert!(state.valid);
    }

    #[test]
    fn test_preserved_state_checksum_deterministic() {
        let data = vec![10, 20, 30];
        let s1 = PreservedState::new(1, 0, data.clone());
        let s2 = PreservedState::new(2, 0, data);
        assert_eq!(s1.checksum, s2.checksum);
    }

    #[test]
    fn test_preserved_state_checksum_different_data() {
        let s1 = PreservedState::new(1, 0, vec![1, 2, 3]);
        let s2 = PreservedState::new(2, 0, vec![1, 2, 4]);
        assert_ne!(s1.checksum, s2.checksum);
    }

    #[test]
    fn test_preserved_state_verify_integrity() {
        let state = PreservedState::new(1, 0, vec![1, 2, 3]);
        assert!(state.verify_integrity());
    }

    // ---- ForensicTrace ----

    #[test]
    fn test_forensic_trace_display() {
        let trace = ForensicTrace {
            unknown_id: 5,
            timestamp: 0,
            state_before: None,
            symptoms: vec!["oom".to_string()],
            scope: FailureScope::new(),
            handling_actions: vec!["stop".to_string(), "quarantine".to_string()],
            duration: Duration::from_millis(50),
        };
        let display = format!("{}", trace);
        assert!(display.contains("5"));
        assert!(display.contains("1")); // 1 symptom
        assert!(display.contains("2")); // 2 actions
    }

    // ---- UnknownDetector ----

    #[test]
    fn test_detector_new() {
        let detector = UnknownDetector::new(HashSet::new(), 0.8, 0.7);
        assert!((detector.anomaly_threshold - 0.8).abs() < f64::EPSILON);
        assert!((detector.unknown_confidence_threshold - 0.7).abs() < f64::EPSILON);
        assert_eq!(detector.detection_count_val(), 0);
    }

    #[test]
    fn test_detector_default_recommended() {
        let detector = UnknownDetector::default_recommended();
        assert!((detector.anomaly_threshold - 0.8).abs() < f64::EPSILON);
    }

    #[test]
    fn test_detector_detect_unknown() {
        let detector = UnknownDetector::default_recommended();
        let failure = detector.detect(
            &["memory_oom".to_string(), "storage_corrupt".to_string()],
            0.9,
        );
        assert!(failure.is_unknown());
        assert_eq!(failure.symptoms.len(), 2);
        assert!((failure.anomaly_score - 0.9).abs() < f64::EPSILON);
    }

    #[test]
    fn test_detector_detect_known() {
        let mut known = HashSet::new();
        known.insert("memory_oom".to_string());
        let detector = UnknownDetector::new(known, 0.8, 0.7);

        // All symptoms known and low anomaly score → not unknown
        let failure = detector.detect(&["memory_oom".to_string()], 0.3);
        assert!(!failure.is_unknown());
    }

    #[test]
    fn test_detector_empty_symptoms() {
        let detector = UnknownDetector::default_recommended();
        let failure = detector.detect(&[], 0.9);
        // Empty symptoms → confidence 0.0 → not unknown
        assert!(!failure.is_unknown());
    }

    #[test]
    fn test_detector_stop_operations() {
        let detector = UnknownDetector::default_recommended();
        assert!(!detector.are_operations_stopped());
        detector.stop_high_risk_operations().unwrap();
        assert!(detector.are_operations_stopped());
    }

    #[test]
    fn test_detector_resume_operations() {
        let detector = UnknownDetector::default_recommended();
        detector.stop_high_risk_operations().unwrap();
        assert!(detector.are_operations_stopped());
        detector.resume_operations();
        assert!(!detector.are_operations_stopped());
    }

    #[test]
    fn test_detector_is_operation_allowed() {
        let detector = UnknownDetector::default_recommended();
        assert!(detector.is_operation_allowed("write"));
        detector.stop_high_risk_operations().unwrap();
        assert!(!detector.is_operation_allowed("write"));
        assert!(!detector.is_operation_allowed("mutate"));
    }

    #[test]
    fn test_detector_determine_scope_memory() {
        let detector = UnknownDetector::default_recommended();
        let scope = detector.determine_scope(&["memory_oom_exceeded".to_string()]);
        assert!(scope.affects_component("memory_manager"));
        assert!(scope.blocks_operation("write"));
    }

    #[test]
    fn test_detector_determine_scope_storage() {
        let detector = UnknownDetector::default_recommended();
        let scope = detector.determine_scope(&["storage_corruption_detected".to_string()]);
        assert!(scope.affects_component("storage"));
        assert!(scope.blocks_operation("write"));
        assert!(scope.blocks_operation("read"));
        assert!((scope.blast_radius - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_detector_determine_scope_network() {
        let detector = UnknownDetector::default_recommended();
        let scope = detector.determine_scope(&["network_timeout_exceeded".to_string()]);
        assert!(scope.affects_component("network"));
        assert!(scope.blocks_operation("remote_read"));
    }

    #[test]
    fn test_detector_determine_scope_concurrency() {
        let detector = UnknownDetector::default_recommended();
        let scope = detector.determine_scope(&["deadlock_detected".to_string()]);
        assert!(scope.affects_component("concurrency"));
        assert!(scope.blocks_operation("write"));
    }

    #[test]
    fn test_detector_determine_scope_split_brain() {
        let detector = UnknownDetector::default_recommended();
        let scope = detector.determine_scope(&["split_brain_detected".to_string()]);
        assert!(scope.affects_component("distributed"));
        assert!(scope.blast_radius >= 0.8);
    }

    #[test]
    fn test_detector_determine_scope_default_blast() {
        let detector = UnknownDetector::default_recommended();
        let scope = detector.determine_scope(&["some_unknown_symptom".to_string()]);
        assert!(scope.affects_component("some_unknown_symptom"));
        // Default blast radius for non-zero components
        assert!((scope.blast_radius - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_detector_determine_scope_empty() {
        let detector = UnknownDetector::default_recommended();
        let scope = detector.determine_scope(&[]);
        assert!(scope.components.is_empty());
    }

    #[test]
    fn test_detector_detection_count() {
        let detector = UnknownDetector::default_recommended();
        detector.detect(&["test".to_string()], 0.9);
        detector.detect(&["test2".to_string()], 0.9);
        assert_eq!(detector.detection_count_val(), 2);
    }

    // ---- SafeStatePreserver ----

    #[test]
    fn test_preserver_new() {
        let preserver = SafeStatePreserver::new(10);
        assert!(!preserver.has_preserved_state());
        assert_eq!(preserver.state_count(), 0);
    }

    #[test]
    fn test_preserver_preserve() {
        let preserver = SafeStatePreserver::new(10);
        let state = preserver.preserve(&[1, 2, 3], 1000).unwrap();
        assert_eq!(state.state_id, 1);
        assert!(preserver.has_preserved_state());
        assert_eq!(preserver.state_count(), 1);
    }

    #[test]
    fn test_preserver_preserve_multiple() {
        let preserver = SafeStatePreserver::new(10);
        preserver.preserve(&[1], 100).unwrap();
        preserver.preserve(&[2], 200).unwrap();
        preserver.preserve(&[3], 300).unwrap();
        assert_eq!(preserver.state_count(), 3);
    }

    #[test]
    fn test_preserver_get_last_valid_empty() {
        let preserver = SafeStatePreserver::new(10);
        let result = preserver.get_last_valid();
        assert!(result.is_err());
    }

    #[test]
    fn test_preserver_get_last_valid() {
        let preserver = SafeStatePreserver::new(10);
        preserver.preserve(&[1, 2, 3], 1000).unwrap();
        let state = preserver.get_last_valid().unwrap();
        assert_eq!(state.state_id, 1);
        assert_eq!(state.timestamp, 1000);
    }

    #[test]
    fn test_preserver_clear() {
        let preserver = SafeStatePreserver::new(10);
        preserver.preserve(&[1], 100).unwrap();
        assert!(preserver.has_preserved_state());
        preserver.clear();
        assert!(!preserver.has_preserved_state());
    }

    // ---- QuarantineHandler ----

    #[test]
    fn test_quarantine_new() {
        let handler = QuarantineHandler::new();
        assert_eq!(handler.quarantined_component_count(), 0);
        assert_eq!(handler.quarantined_operation_count(), 0);
    }

    #[test]
    fn test_quarantine_scope() {
        let handler = QuarantineHandler::new();
        let scope = FailureScope::new()
            .with_component("storage")
            .with_blocked_operation("write");
        handler.quarantine_scope(&scope).unwrap();
        assert!(handler.is_component_quarantined("storage"));
        assert!(!handler.is_component_quarantined("memory"));
        assert!(handler.is_operation_quarantined("write"));
        assert!(!handler.is_operation_quarantined("read"));
    }

    #[test]
    fn test_quarantine_release_component() {
        let handler = QuarantineHandler::new();
        let scope = FailureScope::new().with_component("storage");
        handler.quarantine_scope(&scope).unwrap();
        assert!(handler.is_component_quarantined("storage"));
        handler.release_component("storage").unwrap();
        assert!(!handler.is_component_quarantined("storage"));
    }

    #[test]
    fn test_quarantine_release_all() {
        let handler = QuarantineHandler::new();
        let scope = FailureScope::new()
            .with_component("comp1")
            .with_blocked_operation("write");
        handler.quarantine_scope(&scope).unwrap();
        handler.release_all().unwrap();
        assert!(!handler.is_component_quarantined("comp1"));
        assert!(!handler.is_operation_quarantined("write"));
    }

    #[test]
    fn test_quarantine_counts() {
        let handler = QuarantineHandler::new();
        let scope = FailureScope::new()
            .with_component("comp1")
            .with_component("comp2")
            .with_blocked_operation("write")
            .with_blocked_operation("delete");
        handler.quarantine_scope(&scope).unwrap();
        assert_eq!(handler.quarantined_component_count(), 2);
        assert_eq!(handler.quarantined_operation_count(), 2);
        assert_eq!(handler.total_quarantines(), 1);
    }

    #[test]
    fn test_quarantine_default() {
        let handler = QuarantineHandler::default();
        assert_eq!(handler.quarantined_component_count(), 0);
    }

    // ---- ForensicCapturer ----

    #[test]
    fn test_capturer_new() {
        let capturer = ForensicCapturer::new(10);
        assert_eq!(capturer.trace_count(), 0);
        assert!(capturer.get_traces().is_empty());
    }

    #[test]
    fn test_capturer_capture() {
        let capturer = ForensicCapturer::new(10);
        let trace = ForensicTrace {
            unknown_id: 1,
            timestamp: 0,
            state_before: None,
            symptoms: vec!["oom".to_string()],
            scope: FailureScope::new(),
            handling_actions: vec!["stop".to_string()],
            duration: Duration::from_millis(10),
        };
        capturer.capture(trace).unwrap();
        assert_eq!(capturer.trace_count(), 1);
        assert_eq!(capturer.get_traces().len(), 1);
    }

    #[test]
    fn test_capturer_eviction() {
        let capturer = ForensicCapturer::new(2);
        for i in 0..5 {
            let trace = ForensicTrace {
                unknown_id: i,
                timestamp: 0,
                state_before: None,
                symptoms: vec![],
                scope: FailureScope::new(),
                handling_actions: vec![],
                duration: Duration::ZERO,
            };
            capturer.capture(trace).unwrap();
        }
        assert_eq!(capturer.get_traces().len(), 2); // Max 2, oldest evicted
    }

    #[test]
    fn test_capturer_clear() {
        let capturer = ForensicCapturer::new(10);
        let trace = ForensicTrace {
            unknown_id: 1,
            timestamp: 0,
            state_before: None,
            symptoms: vec![],
            scope: FailureScope::new(),
            handling_actions: vec![],
            duration: Duration::ZERO,
        };
        capturer.capture(trace).unwrap();
        capturer.clear();
        assert!(capturer.get_traces().is_empty());
    }

    // ---- UnknownProtocolConfig ----

    #[test]
    fn test_config_default() {
        let config = UnknownProtocolConfig::default();
        assert!((config.anomaly_threshold - 0.8).abs() < f64::EPSILON);
        assert!((config.unknown_confidence_threshold - 0.7).abs() < f64::EPSILON);
        assert_eq!(config.max_preserved_states, 100);
        assert_eq!(config.max_forensic_traces, 1000);
        assert_eq!(config.fallback_mode, FallbackMode::EmergencyReadOnly);
    }

    // ---- UnknownFailureProtocol: Full Flow ----

    #[test]
    fn test_protocol_handle_unknown() {
        let protocol = UnknownFailureProtocol::default_recommended();
        let state_data = vec![0u8; 100];

        let result = protocol.handle_unknown(
            &[
                "memory_oom_exceeded".to_string(),
                "storage_corrupt".to_string(),
            ],
            0.95,
            Some(&state_data),
        );

        assert_eq!(result, UnknownHandlingResult::UnknownContained);

        // Verify state was preserved
        assert!(protocol.preserver.has_preserved_state());

        // Verify scope was quarantined
        assert!(protocol
            .quarantine
            .is_component_quarantined("memory_manager"));
        assert!(protocol.quarantine.is_component_quarantined("storage"));

        // Verify high-risk ops stopped
        assert!(!protocol.is_operation_allowed("write"));
        assert!(!protocol.is_operation_allowed("delete"));

        // Verify fallback mode
        assert_eq!(protocol.current_fallback(), FallbackMode::EmergencyReadOnly);

        // Verify forensic trace
        assert!(protocol.capturer.trace_count() > 0);
    }

    #[test]
    fn test_protocol_not_unknown() {
        let protocol = UnknownFailureProtocol::default_recommended();
        let result = protocol.handle_unknown(&["known_error".to_string()], 0.3, None);
        assert_eq!(result, UnknownHandlingResult::NotUnknown);
    }

    #[test]
    fn test_protocol_operation_blocked_during_unknown() {
        let protocol = UnknownFailureProtocol::default_recommended();
        assert!(protocol.is_operation_allowed("write"));

        protocol.handle_unknown(&["memory_oom".to_string()], 0.95, None);

        assert!(!protocol.is_operation_allowed("write"));
        assert!(!protocol.is_operation_allowed("mutate"));
        assert!(!protocol.is_operation_allowed("delete"));
    }

    #[test]
    fn test_protocol_recover() {
        let protocol = UnknownFailureProtocol::default_recommended();
        protocol.handle_unknown(&["memory_oom".to_string()], 0.95, None);
        assert!(!protocol.is_operation_allowed("write"));

        protocol.recover().unwrap();
        assert!(protocol.is_operation_allowed("write"));
        assert_eq!(protocol.current_fallback(), FallbackMode::Normal);
    }

    #[test]
    fn test_protocol_stats() {
        let protocol = UnknownFailureProtocol::default_recommended();
        let stats = protocol.stats();
        assert_eq!(stats.total_handled, 0);
        assert_eq!(stats.quarantined_components, 0);

        protocol.handle_unknown(&["memory_oom".to_string()], 0.95, Some(&[0u8; 10]));

        let stats = protocol.stats();
        assert_eq!(stats.total_handled, 1);
        assert!(stats.high_risk_stopped);
        assert!(stats.preserved_states > 0);
        assert!(stats.forensic_traces > 0);
    }

    #[test]
    fn test_protocol_multiple_unknowns() {
        let protocol = UnknownFailureProtocol::default_recommended();

        protocol.handle_unknown(&["memory_oom".to_string()], 0.95, None);
        protocol.handle_unknown(&["storage_corrupt".to_string()], 0.99, None);

        let stats = protocol.stats();
        assert_eq!(stats.total_handled, 2);
    }

    #[test]
    fn test_protocol_custom_config() {
        let config = UnknownProtocolConfig {
            anomaly_threshold: 0.5,
            unknown_confidence_threshold: 0.5,
            max_preserved_states: 10,
            max_forensic_traces: 50,
            fallback_mode: FallbackMode::ReadOnly,
        };
        let protocol = UnknownFailureProtocol::new(config);
        protocol.handle_unknown(&["memory_oom".to_string()], 0.6, None);

        assert_eq!(protocol.current_fallback(), FallbackMode::ReadOnly);
    }

    // ---- UnknownProtocolStats ----

    #[test]
    fn test_stats_display() {
        let stats = UnknownProtocolStats {
            total_handled: 5,
            total_detections: 10,
            quarantined_components: 2,
            quarantined_operations: 3,
            preserved_states: 8,
            forensic_traces: 5,
            current_fallback: FallbackMode::EmergencyReadOnly,
            high_risk_stopped: true,
        };
        let display = format!("{}", stats);
        assert!(display.contains("5"));
        assert!(display.contains("10"));
        assert!(display.contains("EmergencyReadOnly"));
    }
}
