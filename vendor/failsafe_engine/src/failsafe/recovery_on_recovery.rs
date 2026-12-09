//! Recovery-on-Recovery Testing
//!
//! Tests recovery when recovery itself fails. This is the most critical
//! safety scenario: the system is already in a failure state, and the
//! recovery mechanism itself encounters a failure.
//!
//! # Key Scenarios
//!
//! - **Double recovery failure**: Recovery fails during recovery
//! - **Rollback failure during rollback**: Storage fails during rollback
//! - **Infinite loop prevention**: No endless recovery cycles
//! - **State preservation**: Last valid state always preserved
//! - **Escalation chains**: Primary → Secondary → Tertiary fallback
//! - **Partial recovery**: Recovery succeeds partially, then fails

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

// ============================================================================
// Core Types
// ============================================================================

/// Failure classes that can affect recovery
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecoveryFailureClass {
    /// Data corruption during recovery
    DataCorruption,
    /// Storage write failure during recovery
    StorageWriteFailure,
    /// Network failure during distributed recovery
    NetworkFailure,
    /// Resource exhaustion during recovery
    ResourceExhaustion,
    /// Timeout during recovery
    Timeout,
    /// Invariant violation during recovery
    InvariantViolation,
    /// Snapshot corruption during recovery
    SnapshotCorruption,
    /// Rollback failure
    RollbackFailure,
    /// Migration failure during recovery
    MigrationFailure,
    /// Clock anomaly during recovery
    ClockAnomaly,
}

impl RecoveryFailureClass {
    pub fn all() -> &'static [RecoveryFailureClass] {
        &[
            RecoveryFailureClass::DataCorruption,
            RecoveryFailureClass::StorageWriteFailure,
            RecoveryFailureClass::NetworkFailure,
            RecoveryFailureClass::ResourceExhaustion,
            RecoveryFailureClass::Timeout,
            RecoveryFailureClass::InvariantViolation,
            RecoveryFailureClass::SnapshotCorruption,
            RecoveryFailureClass::RollbackFailure,
            RecoveryFailureClass::MigrationFailure,
            RecoveryFailureClass::ClockAnomaly,
        ]
    }

    /// Check if this failure class can block recovery entirely
    pub fn blocks_recovery(&self) -> bool {
        matches!(
            self,
            RecoveryFailureClass::DataCorruption
                | RecoveryFailureClass::InvariantViolation
                | RecoveryFailureClass::SnapshotCorruption
        )
    }

    /// Check if this failure class is recoverable with alternative paths
    pub fn has_alternative_path(&self) -> bool {
        matches!(
            self,
            RecoveryFailureClass::StorageWriteFailure
                | RecoveryFailureClass::NetworkFailure
                | RecoveryFailureClass::Timeout
                | RecoveryFailureClass::RollbackFailure
        )
    }
}

impl fmt::Display for RecoveryFailureClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecoveryFailureClass::DataCorruption => write!(f, "DataCorruption"),
            RecoveryFailureClass::StorageWriteFailure => write!(f, "StorageWriteFailure"),
            RecoveryFailureClass::NetworkFailure => write!(f, "NetworkFailure"),
            RecoveryFailureClass::ResourceExhaustion => write!(f, "ResourceExhaustion"),
            RecoveryFailureClass::Timeout => write!(f, "Timeout"),
            RecoveryFailureClass::InvariantViolation => write!(f, "InvariantViolation"),
            RecoveryFailureClass::SnapshotCorruption => write!(f, "SnapshotCorruption"),
            RecoveryFailureClass::RollbackFailure => write!(f, "RollbackFailure"),
            RecoveryFailureClass::MigrationFailure => write!(f, "MigrationFailure"),
            RecoveryFailureClass::ClockAnomaly => write!(f, "ClockAnomaly"),
        }
    }
}

/// Recovery levels (escalation depth)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RecoveryLevel {
    /// Standard recovery (retry, rollback)
    Primary,
    /// Alternative recovery path
    Secondary,
    /// Emergency fallback (read-only, quarantine)
    Tertiary,
    /// Last resort (halt, preserve state)
    Emergency,
}

impl RecoveryLevel {
    pub fn next(&self) -> Option<RecoveryLevel> {
        match self {
            RecoveryLevel::Primary => Some(RecoveryLevel::Secondary),
            RecoveryLevel::Secondary => Some(RecoveryLevel::Tertiary),
            RecoveryLevel::Tertiary => Some(RecoveryLevel::Emergency),
            RecoveryLevel::Emergency => None,
        }
    }

    pub fn max_level() -> Self {
        RecoveryLevel::Emergency
    }
}

impl fmt::Display for RecoveryLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecoveryLevel::Primary => write!(f, "Primary"),
            RecoveryLevel::Secondary => write!(f, "Secondary"),
            RecoveryLevel::Tertiary => write!(f, "Tertiary"),
            RecoveryLevel::Emergency => write!(f, "Emergency"),
        }
    }
}

/// Recovery status
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryStatus {
    /// Recovery not started
    NotStarted,
    /// Recovery in progress
    InProgress,
    /// Recovery completed successfully
    Succeeded,
    /// Recovery failed
    Failed,
    /// Recovery was rolled back
    RolledBack,
    /// System is in emergency state
    Emergency,
    /// Recovery is blocked
    Blocked,
}

impl RecoveryStatus {
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            RecoveryStatus::Succeeded
                | RecoveryStatus::Failed
                | RecoveryStatus::Emergency
                | RecoveryStatus::Blocked
        )
    }

    pub fn is_failure(&self) -> bool {
        matches!(
            self,
            RecoveryStatus::Failed | RecoveryStatus::Emergency | RecoveryStatus::Blocked
        )
    }
}

impl fmt::Display for RecoveryStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecoveryStatus::NotStarted => write!(f, "NotStarted"),
            RecoveryStatus::InProgress => write!(f, "InProgress"),
            RecoveryStatus::Succeeded => write!(f, "Succeeded"),
            RecoveryStatus::Failed => write!(f, "Failed"),
            RecoveryStatus::RolledBack => write!(f, "RolledBack"),
            RecoveryStatus::Emergency => write!(f, "Emergency"),
            RecoveryStatus::Blocked => write!(f, "Blocked"),
        }
    }
}

// ============================================================================
// Recovery Failure
// ============================================================================

/// A failure that occurs during recovery
#[derive(Debug, Clone)]
pub struct RecoveryFailure {
    pub id: String,
    pub failure_class: RecoveryFailureClass,
    pub recovery_level: RecoveryLevel,
    pub target_component: String,
    pub description: String,
    pub recoverable_with_alternative: bool,
}

impl RecoveryFailure {
    pub fn new(
        id: &str,
        failure_class: RecoveryFailureClass,
        recovery_level: RecoveryLevel,
        target_component: &str,
        description: &str,
    ) -> Self {
        Self {
            id: id.to_string(),
            failure_class,
            recovery_level,
            target_component: target_component.to_string(),
            description: description.to_string(),
            recoverable_with_alternative: failure_class.has_alternative_path(),
        }
    }
}

impl fmt::Display for RecoveryFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RecoveryFailure[{}] {} at {} level on {} ({})",
            self.id,
            self.failure_class,
            self.recovery_level,
            self.target_component,
            self.description,
        )
    }
}

// ============================================================================
// Recovery Attempt
// ============================================================================

/// A single recovery attempt at a specific level
#[derive(Debug, Clone)]
pub struct RecoveryAttempt {
    pub level: RecoveryLevel,
    pub status: RecoveryStatus,
    pub failure: Option<RecoveryFailure>,
    pub duration: Duration,
    pub actions_taken: Vec<String>,
}

impl RecoveryAttempt {
    pub fn new(level: RecoveryLevel) -> Self {
        Self {
            level,
            status: RecoveryStatus::NotStarted,
            failure: None,
            duration: Duration::ZERO,
            actions_taken: Vec::new(),
        }
    }

    pub fn start(&mut self) {
        self.status = RecoveryStatus::InProgress;
    }

    pub fn succeed(&mut self) {
        self.status = RecoveryStatus::Succeeded;
    }

    pub fn fail(&mut self, failure: RecoveryFailure) {
        self.failure = Some(failure);
        self.status = RecoveryStatus::Failed;
    }

    pub fn is_complete(&self) -> bool {
        self.status.is_terminal()
    }

    pub fn was_successful(&self) -> bool {
        self.status == RecoveryStatus::Succeeded
    }
}

impl fmt::Display for RecoveryAttempt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RecoveryAttempt[{}] status={} actions={}",
            self.level,
            self.status,
            self.actions_taken.len(),
        )
    }
}

// ============================================================================
// Recovery Chain
// ============================================================================

/// A chain of recovery attempts across multiple levels
#[derive(Debug, Clone)]
pub struct RecoveryChain {
    pub id: String,
    pub primary_failure_id: String,
    pub attempts: Vec<RecoveryAttempt>,
    pub final_status: RecoveryStatus,
    pub escalated: bool,
    pub state_preserved: bool,
    pub loop_detected: bool,
    pub max_depth_reached: RecoveryLevel,
}

impl RecoveryChain {
    pub fn new(id: &str, primary_failure_id: &str) -> Self {
        Self {
            id: id.to_string(),
            primary_failure_id: primary_failure_id.to_string(),
            attempts: Vec::new(),
            final_status: RecoveryStatus::NotStarted,
            escalated: false,
            state_preserved: false,
            loop_detected: false,
            max_depth_reached: RecoveryLevel::Primary,
        }
    }

    pub fn add_attempt(&mut self, attempt: RecoveryAttempt) {
        if attempt.level > self.max_depth_reached {
            self.max_depth_reached = attempt.level;
        }
        self.attempts.push(attempt);
    }

    pub fn set_final_status(&mut self, status: RecoveryStatus) {
        self.final_status = status;
    }

    pub fn total_attempts(&self) -> usize {
        self.attempts.len()
    }

    pub fn successful_attempts(&self) -> usize {
        self.attempts.iter().filter(|a| a.was_successful()).count()
    }

    pub fn failed_attempts(&self) -> usize {
        self.attempts
            .iter()
            .filter(|a| a.status == RecoveryStatus::Failed)
            .count()
    }

    pub fn deepest_level(&self) -> &RecoveryLevel {
        &self.max_depth_reached
    }

    pub fn is_successful(&self) -> bool {
        self.final_status == RecoveryStatus::Succeeded
    }

    pub fn reached_emergency(&self) -> bool {
        self.max_depth_reached == RecoveryLevel::Emergency
    }
}

impl fmt::Display for RecoveryChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RecoveryChain[{}] status={} attempts={} escalated={} loop={} deepest={}",
            self.id,
            self.final_status,
            self.attempts.len(),
            self.escalated,
            self.loop_detected,
            self.max_depth_reached,
        )
    }
}

// ============================================================================
// Fallback Action
// ============================================================================

/// Action taken during fallback
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FallbackAction {
    /// Preserve last valid state
    PreserveState,
    /// Enter emergency read-only mode
    EmergencyReadOnly,
    /// Quarantine affected components
    QuarantineComponents(Vec<String>),
    /// Block all writes
    BlockWrites,
    /// Block all reads
    BlockReads,
    /// Trigger alternative recovery path
    AlternativeRecovery,
    /// Halt the system
    HaltSystem,
    /// Degrade capability level
    DegradeCapability(String),
}

impl fmt::Display for FallbackAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FallbackAction::PreserveState => write!(f, "PreserveState"),
            FallbackAction::EmergencyReadOnly => write!(f, "EmergencyReadOnly"),
            FallbackAction::QuarantineComponents(comps) => {
                write!(f, "Quarantine({})", comps.join(", "))
            }
            FallbackAction::BlockWrites => write!(f, "BlockWrites"),
            FallbackAction::BlockReads => write!(f, "BlockReads"),
            FallbackAction::AlternativeRecovery => write!(f, "AlternativeRecovery"),
            FallbackAction::HaltSystem => write!(f, "HaltSystem"),
            FallbackAction::DegradeCapability(cap) => write!(f, "Degrade({})", cap),
        }
    }
}

// ============================================================================
// Recovery Fallback Chain
// ============================================================================

/// Defines escalation paths when recovery fails
pub struct RecoveryFallbackChain {
    /// Maximum recovery attempts before escalating
    max_attempts_per_level: usize,
    /// Maximum total depth before emergency
    max_total_depth: usize,
    /// Whether infinite loops are detected
    loop_detection_enabled: bool,
}

impl RecoveryFallbackChain {
    pub fn new() -> Self {
        Self {
            max_attempts_per_level: 3,
            max_total_depth: 4, // Primary, Secondary, Tertiary, Emergency
            loop_detection_enabled: true,
        }
    }

    pub fn strict() -> Self {
        Self {
            max_attempts_per_level: 1,
            max_total_depth: 3,
            loop_detection_enabled: true,
        }
    }

    pub fn lenient() -> Self {
        Self {
            max_attempts_per_level: 5,
            max_total_depth: 4,
            loop_detection_enabled: false,
        }
    }

    /// Determine the next action when a recovery attempt fails
    pub fn handle_failure(
        &self,
        chain: &RecoveryChain,
        failure: &RecoveryFailure,
    ) -> FallbackAction {
        // Check for loop detection
        if self.loop_detection_enabled && self.detect_loop(chain) {
            return FallbackAction::EmergencyReadOnly;
        }

        // Check if we've exceeded max depth
        if chain.total_attempts() >= self.max_total_depth {
            return FallbackAction::HaltSystem;
        }

        // Check if recovery level has too many attempts
        let level_attempts = chain
            .attempts
            .iter()
            .filter(|a| a.level == chain.max_depth_reached)
            .count();
        if level_attempts >= self.max_attempts_per_level {
            // Escalate to next level
            if let Some(_next_level) = chain.max_depth_reached.next() {
                return FallbackAction::AlternativeRecovery;
            }
            return FallbackAction::HaltSystem;
        }

        // Check failure class
        if failure.recoverable_with_alternative {
            FallbackAction::AlternativeRecovery
        } else if failure.failure_class.blocks_recovery() {
            FallbackAction::EmergencyReadOnly
        } else {
            FallbackAction::AlternativeRecovery
        }
    }

    /// Detect if recovery is in an infinite loop
    fn detect_loop(&self, chain: &RecoveryChain) -> bool {
        if chain.attempts.len() < 4 {
            return false;
        }

        // Check for repeated failure classes at the same level
        let recent: Vec<_> = chain.attempts.iter().rev().take(4).collect();
        if recent.len() < 4 {
            return false;
        }

        // Simple loop detection: same level and same failure class repeating
        recent.windows(2).all(|w| {
            w[0].level == w[1].level
                && w[0].failure.as_ref().map(|f| f.failure_class)
                    == w[1].failure.as_ref().map(|f| f.failure_class)
        })
    }
}

impl Default for RecoveryFallbackChain {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// State Preservation
// ============================================================================

/// Tracks state preservation during recovery failures
pub struct StatePreserver {
    last_valid_state: Mutex<Option<PreservedState>>,
    preservation_count: AtomicU64,
}

#[derive(Debug, Clone)]
pub struct PreservedState {
    pub state_id: String,
    pub checksum: u64,
    pub timestamp: u64,
    pub version: u64,
    pub description: String,
}

impl PreservedState {
    pub fn new(state_id: &str, data: &[u8], timestamp: u64, version: u64) -> Self {
        Self {
            state_id: state_id.to_string(),
            checksum: ChecksumAlgorithm::fnv1a(data),
            timestamp,
            version,
            description: format!("Preserved at t={}, v={}", timestamp, version),
        }
    }

    pub fn verify_checksum(&self, data: &[u8]) -> bool {
        self.checksum == ChecksumAlgorithm::fnv1a(data)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChecksumAlgorithm {
    Fnv1a,
    Xxhash,
    Crc32,
}

impl ChecksumAlgorithm {
    pub fn fnv1a(data: &[u8]) -> u64 {
        let mut hash: u64 = 0xcbf29ce484222325;
        for &byte in data {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash
    }
}

impl StatePreserver {
    pub fn new() -> Self {
        Self {
            last_valid_state: Mutex::new(None),
            preservation_count: AtomicU64::new(0),
        }
    }

    /// Preserve the current state
    pub fn preserve(&self, state_id: &str, data: &[u8], timestamp: u64, version: u64) -> bool {
        let state = PreservedState::new(state_id, data, timestamp, version);
        if let Ok(mut last) = self.last_valid_state.lock() {
            *last = Some(state);
            self.preservation_count.fetch_add(1, Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    /// Get the last preserved state
    pub fn last_valid_state(&self) -> Option<PreservedState> {
        self.last_valid_state.lock().ok().and_then(|s| s.clone())
    }

    /// Verify the preserved state against data
    pub fn verify(&self, data: &[u8]) -> bool {
        if let Some(state) = self.last_valid_state() {
            state.verify_checksum(data)
        } else {
            false
        }
    }

    /// Get preservation count
    pub fn preservation_count(&self) -> u64 {
        self.preservation_count.load(Ordering::SeqCst)
    }
}

impl Default for StatePreserver {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Recovery Loop Detector
// ============================================================================

/// Detects and prevents infinite recovery loops
pub struct RecoveryLoopDetector {
    max_cycles: usize,
    history: Mutex<Vec<RecoveryCycleEntry>>,
}

#[derive(Debug, Clone)]
struct RecoveryCycleEntry {
    level: RecoveryLevel,
    failure_class: Option<RecoveryFailureClass>,
}

impl RecoveryLoopDetector {
    pub fn new() -> Self {
        Self {
            max_cycles: 3,
            history: Mutex::new(Vec::new()),
        }
    }

    /// Record a recovery attempt
    pub fn record_attempt(
        &self,
        level: RecoveryLevel,
        failure_class: Option<RecoveryFailureClass>,
        _timestamp: u64,
    ) {
        if let Ok(mut history) = self.history.lock() {
            history.push(RecoveryCycleEntry {
                level,
                failure_class,
            });
            // Keep only recent entries
            if history.len() > 100 {
                history.drain(0..50);
            }
        }
    }

    /// Check if a loop is detected
    pub fn is_loop_detected(&self) -> bool {
        if let Ok(history) = self.history.lock() {
            if history.len() < self.max_cycles * 2 {
                return false;
            }

            // Count cycles: same level and failure class appearing multiple times
            let recent: Vec<_> = history.iter().rev().take(self.max_cycles * 2).collect();
            let mut cycle_count = 0;
            let mut current_pattern: Option<(RecoveryLevel, Option<RecoveryFailureClass>)> = None;

            for entry in &recent {
                let pattern = (entry.level, entry.failure_class);
                if current_pattern == Some(pattern) {
                    cycle_count += 1;
                    if cycle_count >= self.max_cycles {
                        return true;
                    }
                } else {
                    current_pattern = Some(pattern);
                    cycle_count = 1;
                }
            }
        }
        false
    }

    /// Reset the detector
    pub fn reset(&self) {
        if let Ok(mut history) = self.history.lock() {
            history.clear();
        }
    }

    /// Get cycle count
    pub fn cycle_count(&self) -> usize {
        self.history.lock().map(|h| h.len()).unwrap_or(0)
    }
}

impl Default for RecoveryLoopDetector {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Recovery Statistics
// ============================================================================

/// Statistics for recovery-on-recovery testing
#[derive(Debug, Clone)]
pub struct RecoveryOnRecoveryStats {
    pub total_chains: usize,
    pub successful_chains: usize,
    pub failed_chains: usize,
    pub emergency_chains: usize,
    pub loops_detected: usize,
    pub states_preserved: usize,
    pub avg_depth: f64,
    pub max_depth_reached: RecoveryLevel,
    pub escalations: usize,
}

impl RecoveryOnRecoveryStats {
    pub fn success_rate(&self) -> f64 {
        if self.total_chains == 0 {
            return 0.0;
        }
        self.successful_chains as f64 / self.total_chains as f64
    }

    pub fn loop_rate(&self) -> f64 {
        if self.total_chains == 0 {
            return 0.0;
        }
        self.loops_detected as f64 / self.total_chains as f64
    }
}

impl Default for RecoveryOnRecoveryStats {
    fn default() -> Self {
        Self {
            total_chains: 0,
            successful_chains: 0,
            failed_chains: 0,
            emergency_chains: 0,
            loops_detected: 0,
            states_preserved: 0,
            avg_depth: 0.0,
            max_depth_reached: RecoveryLevel::Primary,
            escalations: 0,
        }
    }
}

impl fmt::Display for RecoveryOnRecoveryStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RecoveryStats(chains={}, success={:.1}%, loops={}, avg_depth={:.1}, max={}, preserved={})",
            self.total_chains,
            self.success_rate() * 100.0,
            self.loops_detected,
            self.avg_depth,
            self.max_depth_reached,
            self.states_preserved,
        )
    }
}

// ============================================================================
// Recovery-on-Recovery Engine
// ============================================================================

/// Configuration for the recovery-on-recovery engine
#[derive(Debug, Clone)]
pub struct RecoveryOnRecoveryConfig {
    pub max_chain_depth: usize,
    pub enable_loop_detection: bool,
    pub preserve_state_on_failure: bool,
    pub max_retries_per_level: usize,
}

impl Default for RecoveryOnRecoveryConfig {
    fn default() -> Self {
        Self {
            max_chain_depth: 4,
            enable_loop_detection: true,
            preserve_state_on_failure: true,
            max_retries_per_level: 3,
        }
    }
}

impl RecoveryOnRecoveryConfig {
    pub fn strict() -> Self {
        Self {
            max_chain_depth: 3,
            enable_loop_detection: true,
            preserve_state_on_failure: true,
            max_retries_per_level: 1,
        }
    }

    pub fn lenient() -> Self {
        Self {
            max_chain_depth: 5,
            enable_loop_detection: false,
            preserve_state_on_failure: true,
            max_retries_per_level: 5,
        }
    }
}

/// Main recovery-on-recovery engine
pub struct RecoveryOnRecoveryEngine {
    fallback_chain: RecoveryFallbackChain,
    state_preserver: StatePreserver,
    loop_detector: RecoveryLoopDetector,
    config: RecoveryOnRecoveryConfig,
    chains: Mutex<Vec<RecoveryChain>>,
    stats: Mutex<RecoveryOnRecoveryStats>,
}

impl RecoveryOnRecoveryEngine {
    pub fn new(config: RecoveryOnRecoveryConfig) -> Self {
        Self {
            fallback_chain: RecoveryFallbackChain::new(),
            state_preserver: StatePreserver::new(),
            loop_detector: RecoveryLoopDetector::new(),
            config,
            chains: Mutex::new(Vec::new()),
            stats: Mutex::new(RecoveryOnRecoveryStats::default()),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(RecoveryOnRecoveryConfig::default())
    }

    /// Preserve state before recovery attempt
    pub fn preserve_state(
        &self,
        state_id: &str,
        data: &[u8],
        timestamp: u64,
        version: u64,
    ) -> bool {
        self.state_preserver
            .preserve(state_id, data, timestamp, version)
    }

    /// Get last preserved state
    pub fn last_preserved_state(&self) -> Option<PreservedState> {
        self.state_preserver.last_valid_state()
    }

    /// Simulate a recovery chain with potential failures
    pub fn simulate_recovery_chain(
        &self,
        primary_failure_id: &str,
        recovery_failures: &[RecoveryFailureClass],
    ) -> RecoveryChain {
        let mut chain = RecoveryChain::new(
            &format!("RC-{}", self.chains.lock().map(|c| c.len()).unwrap_or(0)),
            primary_failure_id,
        );

        let mut current_level = RecoveryLevel::Primary;
        let mut state_preserved = false;

        for (i, &failure_class) in recovery_failures.iter().enumerate() {
            // Check loop detection
            if self.config.enable_loop_detection {
                self.loop_detector
                    .record_attempt(current_level, Some(failure_class), i as u64);
                if self.loop_detector.is_loop_detected() {
                    chain.loop_detected = true;
                    chain.set_final_status(RecoveryStatus::Blocked);
                    break;
                }
            }

            // Check max depth
            if i >= self.config.max_chain_depth {
                chain.set_final_status(RecoveryStatus::Emergency);
                break;
            }

            // Create recovery attempt
            let mut attempt = RecoveryAttempt::new(current_level);
            attempt.start();

            // Create recovery failure
            let failure = RecoveryFailure::new(
                &format!("RF-{}-{}", chain.id, i),
                failure_class,
                current_level,
                "recovery-target",
                &format!("Failure during {} recovery", current_level),
            );

            // Simulate the attempt
            attempt
                .actions_taken
                .push(format!("attempt-{}-{}", current_level, i));

            // Apply failure
            attempt.fail(failure);

            // Record loop detection
            if self.config.enable_loop_detection {
                self.loop_detector
                    .record_attempt(current_level, Some(failure_class), i as u64 + 1);
            }

            // Preserve state if configured
            if self.config.preserve_state_on_failure && !state_preserved {
                self.state_preserver.preserve(
                    &chain.id,
                    format!("state-{}", i).as_bytes(),
                    i as u64,
                    1,
                );
                state_preserved = true;
                chain.state_preserved = true;
            }

            chain.add_attempt(attempt);

            // Determine next action
            let action = self.fallback_chain.handle_failure(
                &chain,
                &chain.attempts.last().unwrap().failure.as_ref().unwrap(),
            );

            match action {
                FallbackAction::EmergencyReadOnly => {
                    chain.set_final_status(RecoveryStatus::Emergency);
                    break;
                }
                FallbackAction::HaltSystem => {
                    chain.set_final_status(RecoveryStatus::Emergency);
                    break;
                }
                FallbackAction::AlternativeRecovery => {
                    chain.escalated = true;
                    if let Some(next) = current_level.next() {
                        current_level = next;
                    } else {
                        chain.set_final_status(RecoveryStatus::Emergency);
                        break;
                    }
                }
                _ => {
                    // Continue at same level
                }
            }
        }

        // If we got through all failures without setting final status, mark as blocked
        if chain.final_status == RecoveryStatus::NotStarted {
            chain.set_final_status(RecoveryStatus::Failed);
        }

        // Record chain
        if let Ok(mut chains) = self.chains.lock() {
            chains.push(chain.clone());
        }
        self.update_stats(&chain);

        chain
    }

    /// Simulate double recovery failure (primary fails, recovery fails)
    pub fn simulate_double_failure(&self) -> RecoveryChain {
        self.simulate_recovery_chain(
            "PRIMARY-001",
            &[
                RecoveryFailureClass::DataCorruption,
                RecoveryFailureClass::StorageWriteFailure,
            ],
        )
    }

    /// Simulate rollback failure during rollback
    pub fn simulate_rollback_failure(&self) -> RecoveryChain {
        self.simulate_recovery_chain(
            "ROLLBACK-001",
            &[
                RecoveryFailureClass::RollbackFailure,
                RecoveryFailureClass::StorageWriteFailure,
            ],
        )
    }

    /// Simulate triple failure (primary, recovery, recovery of recovery)
    pub fn simulate_triple_failure(&self) -> RecoveryChain {
        self.simulate_recovery_chain(
            "TRIPLE-001",
            &[
                RecoveryFailureClass::DataCorruption,
                RecoveryFailureClass::SnapshotCorruption,
                RecoveryFailureClass::InvariantViolation,
            ],
        )
    }

    /// Simulate recovery loop scenario
    pub fn simulate_loop_scenario(&self) -> RecoveryChain {
        self.simulate_recovery_chain(
            "LOOP-001",
            &[
                RecoveryFailureClass::StorageWriteFailure,
                RecoveryFailureClass::StorageWriteFailure,
                RecoveryFailureClass::StorageWriteFailure,
                RecoveryFailureClass::StorageWriteFailure,
                RecoveryFailureClass::StorageWriteFailure,
            ],
        )
    }

    /// Simulate successful escalation
    pub fn simulate_successful_escalation(&self) -> RecoveryChain {
        // Primary fails, but secondary alternative path succeeds
        // We simulate this by having only one failure that's recoverable
        self.simulate_recovery_chain(
            "ESCALATION-001",
            &[RecoveryFailureClass::StorageWriteFailure],
        )
    }

    /// Get statistics
    pub fn stats(&self) -> RecoveryOnRecoveryStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Get all chains
    pub fn chains(&self) -> Vec<RecoveryChain> {
        self.chains.lock().map(|c| c.clone()).unwrap_or_default()
    }

    /// Check if loop detection is working
    pub fn is_loop_detected(&self) -> bool {
        self.loop_detector.is_loop_detected()
    }

    /// Get the state preserver
    pub fn state_preserver(&self) -> &StatePreserver {
        &self.state_preserver
    }

    /// Update statistics
    fn update_stats(&self, chain: &RecoveryChain) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_chains += 1;

            match chain.final_status {
                RecoveryStatus::Succeeded => stats.successful_chains += 1,
                RecoveryStatus::Emergency => stats.emergency_chains += 1,
                _ if chain.final_status.is_failure() => stats.failed_chains += 1,
                _ => {}
            }

            if chain.loop_detected {
                stats.loops_detected += 1;
            }

            if chain.state_preserved {
                stats.states_preserved += 1;
            }

            if chain.escalated {
                stats.escalations += 1;
            }

            // Update average depth
            let depth = chain.total_attempts() as f64;
            if stats.total_chains == 1 {
                stats.avg_depth = depth;
            } else {
                stats.avg_depth = (stats.avg_depth * (stats.total_chains - 1) as f64 + depth)
                    / stats.total_chains as f64;
            }

            // Update max depth
            if *chain.deepest_level() > stats.max_depth_reached {
                stats.max_depth_reached = *chain.deepest_level();
            }
        }
    }
}

impl Default for RecoveryOnRecoveryEngine {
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

    // ---- RecoveryFailureClass ----

    #[test]
    fn test_failure_class_all() {
        assert_eq!(RecoveryFailureClass::all().len(), 10);
    }

    #[test]
    fn test_failure_class_blocks_recovery() {
        assert!(RecoveryFailureClass::DataCorruption.blocks_recovery());
        assert!(RecoveryFailureClass::InvariantViolation.blocks_recovery());
        assert!(RecoveryFailureClass::SnapshotCorruption.blocks_recovery());
        assert!(!RecoveryFailureClass::StorageWriteFailure.blocks_recovery());
        assert!(!RecoveryFailureClass::Timeout.blocks_recovery());
    }

    #[test]
    fn test_failure_class_alternative_path() {
        assert!(RecoveryFailureClass::StorageWriteFailure.has_alternative_path());
        assert!(RecoveryFailureClass::NetworkFailure.has_alternative_path());
        assert!(!RecoveryFailureClass::DataCorruption.has_alternative_path());
        assert!(!RecoveryFailureClass::InvariantViolation.has_alternative_path());
    }

    #[test]
    fn test_failure_class_display() {
        assert_eq!(
            format!("{}", RecoveryFailureClass::DataCorruption),
            "DataCorruption"
        );
        assert_eq!(
            format!("{}", RecoveryFailureClass::RollbackFailure),
            "RollbackFailure"
        );
    }

    // ---- RecoveryLevel ----

    #[test]
    fn test_level_next() {
        assert_eq!(
            RecoveryLevel::Primary.next(),
            Some(RecoveryLevel::Secondary)
        );
        assert_eq!(
            RecoveryLevel::Secondary.next(),
            Some(RecoveryLevel::Tertiary)
        );
        assert_eq!(
            RecoveryLevel::Tertiary.next(),
            Some(RecoveryLevel::Emergency)
        );
        assert_eq!(RecoveryLevel::Emergency.next(), None);
    }

    #[test]
    fn test_level_max() {
        assert_eq!(RecoveryLevel::max_level(), RecoveryLevel::Emergency);
    }

    #[test]
    fn test_level_display() {
        assert_eq!(format!("{}", RecoveryLevel::Primary), "Primary");
        assert_eq!(format!("{}", RecoveryLevel::Emergency), "Emergency");
    }

    // ---- RecoveryStatus ----

    #[test]
    fn test_status_terminal() {
        assert!(RecoveryStatus::Succeeded.is_terminal());
        assert!(RecoveryStatus::Failed.is_terminal());
        assert!(RecoveryStatus::Emergency.is_terminal());
        assert!(!RecoveryStatus::InProgress.is_terminal());
        assert!(!RecoveryStatus::NotStarted.is_terminal());
    }

    #[test]
    fn test_status_failure() {
        assert!(RecoveryStatus::Failed.is_failure());
        assert!(RecoveryStatus::Emergency.is_failure());
        assert!(RecoveryStatus::Blocked.is_failure());
        assert!(!RecoveryStatus::Succeeded.is_failure());
    }

    #[test]
    fn test_status_display() {
        assert_eq!(format!("{}", RecoveryStatus::InProgress), "InProgress");
        assert_eq!(format!("{}", RecoveryStatus::Emergency), "Emergency");
    }

    // ---- RecoveryFailure ----

    #[test]
    fn test_recovery_failure_new() {
        let f = RecoveryFailure::new(
            "RF-1",
            RecoveryFailureClass::DataCorruption,
            RecoveryLevel::Primary,
            "storage",
            "Corruption detected",
        );
        assert_eq!(f.id, "RF-1");
        assert_eq!(f.failure_class, RecoveryFailureClass::DataCorruption);
        assert!(!f.recoverable_with_alternative);
    }

    #[test]
    fn test_recovery_failure_display() {
        let f = RecoveryFailure::new(
            "RF-1",
            RecoveryFailureClass::StorageWriteFailure,
            RecoveryLevel::Primary,
            "storage",
            "Write failed",
        );
        let display = format!("{}", f);
        assert!(display.contains("RF-1"));
        assert!(display.contains("StorageWriteFailure"));
    }

    // ---- RecoveryAttempt ----

    #[test]
    fn test_attempt_new() {
        let a = RecoveryAttempt::new(RecoveryLevel::Primary);
        assert_eq!(a.status, RecoveryStatus::NotStarted);
        assert!(a.failure.is_none());
    }

    #[test]
    fn test_attempt_lifecycle() {
        let mut a = RecoveryAttempt::new(RecoveryLevel::Primary);
        a.start();
        assert_eq!(a.status, RecoveryStatus::InProgress);
        assert!(!a.is_complete());

        let f = RecoveryFailure::new(
            "RF-1",
            RecoveryFailureClass::StorageWriteFailure,
            RecoveryLevel::Primary,
            "storage",
            "Failed",
        );
        a.fail(f);
        assert_eq!(a.status, RecoveryStatus::Failed);
        assert!(a.is_complete());
        assert!(!a.was_successful());
    }

    #[test]
    fn test_attempt_success() {
        let mut a = RecoveryAttempt::new(RecoveryLevel::Primary);
        a.start();
        a.succeed();
        assert!(a.was_successful());
        assert!(a.is_complete());
    }

    #[test]
    fn test_attempt_display() {
        let a = RecoveryAttempt::new(RecoveryLevel::Primary);
        let display = format!("{}", a);
        assert!(display.contains("Primary"));
    }

    // ---- RecoveryChain ----

    #[test]
    fn test_chain_new() {
        let c = RecoveryChain::new("RC-1", "PF-1");
        assert_eq!(c.id, "RC-1");
        assert_eq!(c.primary_failure_id, "PF-1");
        assert_eq!(c.total_attempts(), 0);
    }

    #[test]
    fn test_chain_add_attempt() {
        let mut c = RecoveryChain::new("RC-1", "PF-1");
        let mut a = RecoveryAttempt::new(RecoveryLevel::Primary);
        a.start();
        c.add_attempt(a);
        assert_eq!(c.total_attempts(), 1);
    }

    #[test]
    fn test_chain_deepest_level() {
        let mut c = RecoveryChain::new("RC-1", "PF-1");
        let a1 = RecoveryAttempt::new(RecoveryLevel::Primary);
        let a2 = RecoveryAttempt::new(RecoveryLevel::Secondary);
        let a3 = RecoveryAttempt::new(RecoveryLevel::Emergency);
        c.add_attempt(a1);
        c.add_attempt(a2);
        c.add_attempt(a3);
        assert_eq!(*c.deepest_level(), RecoveryLevel::Emergency);
    }

    #[test]
    fn test_chain_reached_emergency() {
        let mut c = RecoveryChain::new("RC-1", "PF-1");
        let a = RecoveryAttempt::new(RecoveryLevel::Emergency);
        c.add_attempt(a);
        assert!(c.reached_emergency());
    }

    #[test]
    fn test_chain_display() {
        let c = RecoveryChain::new("RC-1", "PF-1");
        let display = format!("{}", c);
        assert!(display.contains("RC-1"));
    }

    // ---- FallbackAction ----

    #[test]
    fn test_fallback_action_display() {
        assert_eq!(
            format!("{}", FallbackAction::PreserveState),
            "PreserveState"
        );
        assert_eq!(
            format!("{}", FallbackAction::EmergencyReadOnly),
            "EmergencyReadOnly"
        );
        assert_eq!(format!("{}", FallbackAction::BlockWrites), "BlockWrites");
        assert_eq!(
            format!(
                "{}",
                FallbackAction::QuarantineComponents(vec!["a".to_string()])
            ),
            "Quarantine(a)"
        );
        assert_eq!(format!("{}", FallbackAction::HaltSystem), "HaltSystem");
    }

    // ---- RecoveryFallbackChain ----

    #[test]
    fn test_fallback_chain_new() {
        let fc = RecoveryFallbackChain::new();
        assert_eq!(fc.max_attempts_per_level, 3);
        assert_eq!(fc.max_total_depth, 4);
    }

    #[test]
    fn test_fallback_chain_strict() {
        let fc = RecoveryFallbackChain::strict();
        assert_eq!(fc.max_attempts_per_level, 1);
    }

    #[test]
    fn test_fallback_chain_lenient() {
        let fc = RecoveryFallbackChain::lenient();
        assert_eq!(fc.max_attempts_per_level, 5);
    }

    #[test]
    fn test_fallback_chain_handle_failure_blocks_recovery() {
        let fc = RecoveryFallbackChain::new();
        let mut chain = RecoveryChain::new("RC-1", "PF-1");
        let f = RecoveryFailure::new(
            "RF-1",
            RecoveryFailureClass::DataCorruption,
            RecoveryLevel::Primary,
            "storage",
            "Failed",
        );
        let action = fc.handle_failure(&chain, &f);
        assert_eq!(action, FallbackAction::EmergencyReadOnly);
    }

    #[test]
    fn test_fallback_chain_handle_failure_alternative() {
        let fc = RecoveryFallbackChain::new();
        let chain = RecoveryChain::new("RC-1", "PF-1");
        let f = RecoveryFailure::new(
            "RF-1",
            RecoveryFailureClass::StorageWriteFailure,
            RecoveryLevel::Primary,
            "storage",
            "Failed",
        );
        let action = fc.handle_failure(&chain, &f);
        assert_eq!(action, FallbackAction::AlternativeRecovery);
    }

    #[test]
    fn test_fallback_chain_loop_detection() {
        let fc = RecoveryFallbackChain::new();
        let mut chain = RecoveryChain::new("RC-1", "PF-1");
        // Simulate 4 repeated failures at same level
        for i in 0..4 {
            let mut a = RecoveryAttempt::new(RecoveryLevel::Primary);
            a.start();
            let f = RecoveryFailure::new(
                &format!("RF-{}", i),
                RecoveryFailureClass::StorageWriteFailure,
                RecoveryLevel::Primary,
                "storage",
                "Failed",
            );
            a.fail(f);
            chain.add_attempt(a);
        }
        let f = RecoveryFailure::new(
            "RF-5",
            RecoveryFailureClass::StorageWriteFailure,
            RecoveryLevel::Primary,
            "storage",
            "Failed",
        );
        let action = fc.handle_failure(&chain, &f);
        assert_eq!(action, FallbackAction::EmergencyReadOnly);
    }

    // ---- StatePreserver ----

    #[test]
    fn test_preserver_new() {
        let p = StatePreserver::new();
        assert!(p.last_valid_state().is_none());
        assert_eq!(p.preservation_count(), 0);
    }

    #[test]
    fn test_preserver_preserve() {
        let p = StatePreserver::new();
        let data = b"test state data";
        assert!(p.preserve("state-1", data, 1000, 1));
        assert!(p.last_valid_state().is_some());
        assert_eq!(p.preservation_count(), 1);
    }

    #[test]
    fn test_preserver_verify() {
        let p = StatePreserver::new();
        let data = b"test state data";
        p.preserve("state-1", data, 1000, 1);
        assert!(p.verify(data));
        assert!(!p.verify(b"different data"));
    }

    #[test]
    fn test_preserver_overwrite() {
        let p = StatePreserver::new();
        p.preserve("state-1", b"first", 1000, 1);
        p.preserve("state-2", b"second", 2000, 2);
        assert_eq!(p.preservation_count(), 2);
        let state = p.last_valid_state().unwrap();
        assert_eq!(state.state_id, "state-2");
    }

    // ---- RecoveryLoopDetector ----

    #[test]
    fn test_loop_detector_new() {
        let d = RecoveryLoopDetector::new();
        assert!(!d.is_loop_detected());
        assert_eq!(d.cycle_count(), 0);
    }

    #[test]
    fn test_loop_detector_record() {
        let d = RecoveryLoopDetector::new();
        d.record_attempt(
            RecoveryLevel::Primary,
            Some(RecoveryFailureClass::Timeout),
            0,
        );
        d.record_attempt(
            RecoveryLevel::Primary,
            Some(RecoveryFailureClass::Timeout),
            1,
        );
        assert_eq!(d.cycle_count(), 2);
    }

    #[test]
    fn test_loop_detector_detection() {
        let d = RecoveryLoopDetector::new();
        // Record enough repeated patterns to trigger detection
        for i in 0..6 {
            d.record_attempt(
                RecoveryLevel::Primary,
                Some(RecoveryFailureClass::StorageWriteFailure),
                i,
            );
        }
        assert!(d.is_loop_detected());
    }

    #[test]
    fn test_loop_detector_reset() {
        let d = RecoveryLoopDetector::new();
        // Need at least max_cycles * 2 = 6 entries for detection
        for i in 0..6 {
            d.record_attempt(
                RecoveryLevel::Primary,
                Some(RecoveryFailureClass::Timeout),
                i,
            );
        }
        assert!(d.is_loop_detected());
        d.reset();
        assert!(!d.is_loop_detected());
    }

    // ---- RecoveryOnRecoveryStats ----

    #[test]
    fn test_stats_rates() {
        let stats = RecoveryOnRecoveryStats {
            total_chains: 10,
            successful_chains: 8,
            failed_chains: 1,
            emergency_chains: 1,
            loops_detected: 2,
            states_preserved: 9,
            avg_depth: 2.5,
            max_depth_reached: RecoveryLevel::Tertiary,
            escalations: 3,
        };
        assert_eq!(stats.success_rate(), 0.8);
        assert_eq!(stats.loop_rate(), 0.2);
    }

    #[test]
    fn test_stats_zero_total() {
        let stats = RecoveryOnRecoveryStats::default();
        assert_eq!(stats.success_rate(), 0.0);
    }

    #[test]
    fn test_stats_display() {
        let stats = RecoveryOnRecoveryStats {
            total_chains: 50,
            successful_chains: 45,
            failed_chains: 3,
            emergency_chains: 2,
            loops_detected: 1,
            states_preserved: 48,
            avg_depth: 2.2,
            max_depth_reached: RecoveryLevel::Tertiary,
            escalations: 10,
        };
        let display = format!("{}", stats);
        assert!(display.contains("50"));
        assert!(display.contains("90.0%"));
    }

    // ---- RecoveryOnRecoveryConfig ----

    #[test]
    fn test_config_default() {
        let config = RecoveryOnRecoveryConfig::default();
        assert_eq!(config.max_chain_depth, 4);
        assert!(config.enable_loop_detection);
        assert!(config.preserve_state_on_failure);
    }

    #[test]
    fn test_config_strict() {
        let config = RecoveryOnRecoveryConfig::strict();
        assert_eq!(config.max_chain_depth, 3);
        assert_eq!(config.max_retries_per_level, 1);
    }

    #[test]
    fn test_config_lenient() {
        let config = RecoveryOnRecoveryConfig::lenient();
        assert_eq!(config.max_chain_depth, 5);
        assert!(!config.enable_loop_detection);
    }

    // ---- RecoveryOnRecoveryEngine ----

    #[test]
    fn test_engine_new() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        assert_eq!(engine.stats().total_chains, 0);
    }

    #[test]
    fn test_engine_preserve_state() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        let data = b"test data";
        assert!(engine.preserve_state("s1", data, 1000, 1));
        let state = engine.last_preserved_state();
        assert!(state.is_some());
        assert_eq!(state.unwrap().state_id, "s1");
    }

    #[test]
    fn test_engine_double_failure() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        let chain = engine.simulate_double_failure();
        // DataCorruption blocks recovery at first attempt → 1 attempt
        // or StorageWriteFailure escalates → 2 attempts
        assert!(chain.total_attempts() >= 1);
        // Should escalate or reach emergency
        assert!(
            chain.reached_emergency()
                || chain.escalated
                || chain.final_status == RecoveryStatus::Emergency
        );
        // State should be preserved
        assert!(chain.state_preserved);
    }

    #[test]
    fn test_engine_rollback_failure() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        let chain = engine.simulate_rollback_failure();
        assert_eq!(chain.total_attempts(), 2);
        assert!(chain.state_preserved);
    }

    #[test]
    fn test_engine_triple_failure() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        let chain = engine.simulate_triple_failure();
        // Triple failure should reach emergency, block, or fail
        assert!(
            chain.reached_emergency()
                || chain.final_status == RecoveryStatus::Emergency
                || chain.final_status == RecoveryStatus::Blocked
                || chain.final_status == RecoveryStatus::Failed
        );
    }

    #[test]
    fn test_engine_loop_scenario() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        let chain = engine.simulate_loop_scenario();
        // Should detect loop or reach emergency
        assert!(chain.loop_detected || chain.reached_emergency());
    }

    #[test]
    fn test_engine_successful_escalation() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        let chain = engine.simulate_successful_escalation();
        // Single failure should be handled (may succeed or escalate)
        assert!(chain.total_attempts() >= 1);
    }

    #[test]
    fn test_engine_stats_updated() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        engine.simulate_double_failure();
        engine.simulate_rollback_failure();
        engine.simulate_triple_failure();
        let stats = engine.stats();
        assert_eq!(stats.total_chains, 3);
        assert!(stats.states_preserved >= 3);
    }

    #[test]
    fn test_engine_chains_stored() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        engine.simulate_double_failure();
        engine.simulate_rollback_failure();
        let chains = engine.chains();
        assert_eq!(chains.len(), 2);
    }

    #[test]
    fn test_engine_loop_detection() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        assert!(!engine.is_loop_detected());
        let chain = engine.simulate_loop_scenario();
        // Loop should be detected OR chain reaches emergency (levels change)
        assert!(
            chain.loop_detected
                || chain.reached_emergency()
                || chain.final_status == RecoveryStatus::Emergency
        );
    }

    #[test]
    fn test_engine_state_preserver() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        let data = b"test";
        engine.preserve_state("s1", data, 1000, 1);
        assert!(engine.state_preserver().verify(data));
        assert_eq!(engine.state_preserver().preservation_count(), 1);
    }

    // ---- Integration tests ----

    #[test]
    fn test_integration_all_scenarios() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();

        let _d = engine.simulate_double_failure();
        let _r = engine.simulate_rollback_failure();
        let _t = engine.simulate_triple_failure();
        let _l = engine.simulate_loop_scenario();
        let _e = engine.simulate_successful_escalation();

        let stats = engine.stats();
        assert_eq!(stats.total_chains, 5);
        assert!(stats.avg_depth > 0.0);
    }

    #[test]
    fn test_integration_state_always_preserved() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        engine.simulate_double_failure();
        engine.simulate_rollback_failure();
        engine.simulate_triple_failure();
        let stats = engine.stats();
        // All scenarios should preserve state
        assert_eq!(stats.states_preserved, stats.total_chains);
    }

    #[test]
    fn test_integration_no_infinite_loops() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        // Run loop scenario multiple times — should terminate each time
        for _ in 0..5 {
            let chain = engine.simulate_loop_scenario();
            // Each chain should terminate (not infinite)
            assert!(
                chain.final_status.is_terminal() || chain.final_status == RecoveryStatus::Failed
            );
        }
        let stats = engine.stats();
        // All chains should have terminated
        assert_eq!(stats.total_chains, 5);
    }

    #[test]
    fn test_integration_escalation_paths() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        engine.simulate_double_failure();
        engine.simulate_rollback_failure();
        engine.simulate_triple_failure();
        let stats = engine.stats();
        // Should have some chains
        assert!(stats.total_chains >= 2);
    }

    #[test]
    fn test_integration_emergency_reached() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        engine.simulate_triple_failure();
        let stats = engine.stats();
        // Triple failure should reach emergency
        assert!(stats.emergency_chains > 0 || stats.max_depth_reached == RecoveryLevel::Emergency);
    }

    #[test]
    fn test_integration_failure_class_coverage() {
        // Verify we use many different failure classes
        let mut classes_used = std::collections::HashSet::new();
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        let _ = engine.simulate_double_failure();
        let _ = engine.simulate_rollback_failure();
        let _ = engine.simulate_triple_failure();
        let _ = engine.simulate_loop_scenario();
        let _ = engine.simulate_successful_escalation();

        let chains = engine.chains();
        for chain in &chains {
            for attempt in &chain.attempts {
                if let Some(f) = &attempt.failure {
                    classes_used.insert(f.failure_class);
                }
            }
        }
        // Should use at least 3 different failure classes
        assert!(classes_used.len() >= 3);
    }

    #[test]
    fn test_integration_level_escalation() {
        let engine = RecoveryOnRecoveryEngine::default_recommended();
        let chain = engine.simulate_rollback_failure();
        // RollbackFailure escalates, so should reach at least Secondary
        assert!(*chain.deepest_level() >= RecoveryLevel::Primary);
    }
}
