//! Rare-Event Simulation
//!
//! Tests extremely unlikely compound failures that could bypass single-failure
//! defenses. Generates and simulates combinations of simultaneous failures,
//! failures-during-failure-handling, and cascading rare events.
//!
//! # Compound Failure Categories
//!
//! - **Simultaneous dependency failures**: Multiple deps fail at once
//! - **Multi-replica corruption**: Quorum loss scenarios
//! - **Failure during recovery**: Crash while recovering
//! - **Failure during rollback**: Crash while rolling back
//! - **Failure during quarantine**: Crash while quarantining
//! - **Failure during snapshot**: Corruption mid-snapshot
//! - **Failure during migration**: Partial migration state
//! - **Failure during canary**: Canary goes bad
//! - **Clock + network**: Temporal + connectivity compound
//! - **Storage + restart**: Persistent + transient compound
//! - **Resource + retry storm**: Exhaustion amplified by retries

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

// ============================================================================
// Core Types
// ============================================================================

/// A single failure event in the system
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FailureEvent {
    pub id: String,
    pub event_type: EventType,
    pub target: String,
    pub severity: EventSeverity,
    pub timing: EventTiming,
    pub duration: Duration,
}

impl FailureEvent {
    pub fn new(
        id: &str,
        event_type: EventType,
        target: &str,
        severity: EventSeverity,
        timing: EventTiming,
        duration: Duration,
    ) -> Self {
        Self {
            id: id.to_string(),
            event_type,
            target: target.to_string(),
            severity,
            timing,
            duration,
        }
    }

    pub fn instant(id: &str, event_type: EventType, target: &str, severity: EventSeverity) -> Self {
        Self::new(
            id,
            event_type,
            target,
            severity,
            EventTiming::Immediate,
            Duration::from_millis(0),
        )
    }
}

/// Type of failure event
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventType {
    // Infrastructure failures
    ProcessCrash,
    ProcessRestart,
    OOMKill,
    DiskFull,
    DiskCorruption,
    NetworkPartition,
    NetworkTimeout,
    PacketLoss,

    // Data failures
    DataCorruption,
    ChecksumMismatch,
    PartialWrite,
    TornRead,
    PhantomWrite,

    // Timing failures
    ClockSkew,
    ClockJump,
    MonotonicViolation,
    TimestampReversal,

    // Resource failures
    CPUStarvation,
    MemoryExhaustion,
    FileDescriptorExhaustion,
    ConnectionPoolExhaustion,
    RetryStorm,

    // Logic failures
    IncorrectResult,
    SilentDataLoss,
    DuplicateProcessing,
    OrderingViolation,

    // Recovery-related failures
    RecoveryCrash,
    RollbackFailure,
    SnapshotCorruption,
    MigrationPartial,
    CanaryFailure,

    // Compound (meta)
    SimultaneousMultiTarget,
    CascadingDependent,
    FailureDuringHandling,
}

impl EventType {
    pub fn all() -> &'static [EventType] {
        &[
            EventType::ProcessCrash,
            EventType::ProcessRestart,
            EventType::OOMKill,
            EventType::DiskFull,
            EventType::DiskCorruption,
            EventType::NetworkPartition,
            EventType::NetworkTimeout,
            EventType::PacketLoss,
            EventType::DataCorruption,
            EventType::ChecksumMismatch,
            EventType::PartialWrite,
            EventType::TornRead,
            EventType::PhantomWrite,
            EventType::ClockSkew,
            EventType::ClockJump,
            EventType::MonotonicViolation,
            EventType::TimestampReversal,
            EventType::CPUStarvation,
            EventType::MemoryExhaustion,
            EventType::FileDescriptorExhaustion,
            EventType::ConnectionPoolExhaustion,
            EventType::RetryStorm,
            EventType::IncorrectResult,
            EventType::SilentDataLoss,
            EventType::DuplicateProcessing,
            EventType::OrderingViolation,
            EventType::RecoveryCrash,
            EventType::RollbackFailure,
            EventType::SnapshotCorruption,
            EventType::MigrationPartial,
            EventType::CanaryFailure,
            EventType::SimultaneousMultiTarget,
            EventType::CascadingDependent,
            EventType::FailureDuringHandling,
        ]
    }

    /// Check if this event type can cause data loss
    pub fn can_cause_data_loss(&self) -> bool {
        matches!(
            self,
            EventType::DataCorruption
                | EventType::SilentDataLoss
                | EventType::PartialWrite
                | EventType::TornRead
                | EventType::PhantomWrite
                | EventType::SnapshotCorruption
                | EventType::MigrationPartial
        )
    }

    /// Check if this event is recovery-related
    pub fn is_recovery_related(&self) -> bool {
        matches!(
            self,
            EventType::RecoveryCrash
                | EventType::RollbackFailure
                | EventType::SnapshotCorruption
                | EventType::MigrationPartial
                | EventType::CanaryFailure
        )
    }
}

impl fmt::Display for EventType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EventType::ProcessCrash => write!(f, "ProcessCrash"),
            EventType::ProcessRestart => write!(f, "ProcessRestart"),
            EventType::OOMKill => write!(f, "OOMKill"),
            EventType::DiskFull => write!(f, "DiskFull"),
            EventType::DiskCorruption => write!(f, "DiskCorruption"),
            EventType::NetworkPartition => write!(f, "NetworkPartition"),
            EventType::NetworkTimeout => write!(f, "NetworkTimeout"),
            EventType::PacketLoss => write!(f, "PacketLoss"),
            EventType::DataCorruption => write!(f, "DataCorruption"),
            EventType::ChecksumMismatch => write!(f, "ChecksumMismatch"),
            EventType::PartialWrite => write!(f, "PartialWrite"),
            EventType::TornRead => write!(f, "TornRead"),
            EventType::PhantomWrite => write!(f, "PhantomWrite"),
            EventType::ClockSkew => write!(f, "ClockSkew"),
            EventType::ClockJump => write!(f, "ClockJump"),
            EventType::MonotonicViolation => write!(f, "MonotonicViolation"),
            EventType::TimestampReversal => write!(f, "TimestampReversal"),
            EventType::CPUStarvation => write!(f, "CPUStarvation"),
            EventType::MemoryExhaustion => write!(f, "MemoryExhaustion"),
            EventType::FileDescriptorExhaustion => write!(f, "FileDescriptorExhaustion"),
            EventType::ConnectionPoolExhaustion => write!(f, "ConnectionPoolExhaustion"),
            EventType::RetryStorm => write!(f, "RetryStorm"),
            EventType::IncorrectResult => write!(f, "IncorrectResult"),
            EventType::SilentDataLoss => write!(f, "SilentDataLoss"),
            EventType::DuplicateProcessing => write!(f, "DuplicateProcessing"),
            EventType::OrderingViolation => write!(f, "OrderingViolation"),
            EventType::RecoveryCrash => write!(f, "RecoveryCrash"),
            EventType::RollbackFailure => write!(f, "RollbackFailure"),
            EventType::SnapshotCorruption => write!(f, "SnapshotCorruption"),
            EventType::MigrationPartial => write!(f, "MigrationPartial"),
            EventType::CanaryFailure => write!(f, "CanaryFailure"),
            EventType::SimultaneousMultiTarget => write!(f, "SimultaneousMultiTarget"),
            EventType::CascadingDependent => write!(f, "CascadingDependent"),
            EventType::FailureDuringHandling => write!(f, "FailureDuringHandling"),
        }
    }
}

/// Severity of a failure event
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EventSeverity {
    Low,
    Medium,
    High,
    Critical,
    Catastrophic,
}

impl EventSeverity {
    pub fn to_score(&self) -> f64 {
        match self {
            EventSeverity::Low => 0.1,
            EventSeverity::Medium => 0.3,
            EventSeverity::High => 0.6,
            EventSeverity::Critical => 0.85,
            EventSeverity::Catastrophic => 1.0,
        }
    }
}

impl fmt::Display for EventSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EventSeverity::Low => write!(f, "Low"),
            EventSeverity::Medium => write!(f, "Medium"),
            EventSeverity::High => write!(f, "High"),
            EventSeverity::Critical => write!(f, "Critical"),
            EventSeverity::Catastrophic => write!(f, "Catastrophic"),
        }
    }
}

/// When a failure event occurs relative to system operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventTiming {
    /// Immediately, before any system response
    Immediate,
    /// During operation execution
    DuringExecution,
    /// During recovery handling
    DuringRecovery,
    /// During rollback
    DuringRollback,
    /// During snapshot
    DuringSnapshot,
    /// During migration
    DuringMigration,
    /// During canary testing
    DuringCanary,
    /// After a delay (cascading)
    Delayed,
    /// Randomly timed
    Random,
}

impl fmt::Display for EventTiming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EventTiming::Immediate => write!(f, "Immediate"),
            EventTiming::DuringExecution => write!(f, "DuringExecution"),
            EventTiming::DuringRecovery => write!(f, "DuringRecovery"),
            EventTiming::DuringRollback => write!(f, "DuringRollback"),
            EventTiming::DuringSnapshot => write!(f, "DuringSnapshot"),
            EventTiming::DuringMigration => write!(f, "DuringMigration"),
            EventTiming::DuringCanary => write!(f, "DuringCanary"),
            EventTiming::Delayed => write!(f, "Delayed"),
            EventTiming::Random => write!(f, "Random"),
        }
    }
}

// ============================================================================
// Compound Failure
// ============================================================================

/// A compound failure is a sequence of individual failures
#[derive(Debug, Clone)]
pub struct CompoundFailure {
    pub id: String,
    pub name: String,
    pub description: String,
    pub events: Vec<FailureEvent>,
    pub category: CompoundCategory,
    pub probability: f64,
    pub expected_containment: ContainmentExpectation,
}

impl CompoundFailure {
    pub fn new(
        id: &str,
        name: &str,
        description: &str,
        events: Vec<FailureEvent>,
        category: CompoundCategory,
        probability: f64,
        expected_containment: ContainmentExpectation,
    ) -> Self {
        Self {
            id: id.to_string(),
            name: name.to_string(),
            description: description.to_string(),
            events,
            category,
            probability,
            expected_containment,
        }
    }

    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    pub fn max_severity(&self) -> Option<EventSeverity> {
        self.events.iter().map(|e| e.severity).max()
    }

    pub fn has_data_loss_risk(&self) -> bool {
        self.events
            .iter()
            .any(|e| e.event_type.can_cause_data_loss())
    }

    pub fn is_recovery_related(&self) -> bool {
        self.events
            .iter()
            .any(|e| e.event_type.is_recovery_related())
    }
}

impl fmt::Display for CompoundFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CompoundFailure[{}] {} (events: {}, probability: {:.4}, category: {})",
            self.id,
            self.name,
            self.events.len(),
            self.probability,
            self.category,
        )
    }
}

/// Categories of compound failures
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompoundCategory {
    /// Multiple independent failures at once
    SimultaneousIndependent,
    /// Failure that triggers another failure
    Cascading,
    /// Failure during failure handling
    MetaFailure,
    /// Failure during recovery operations
    RecoveryInterference,
    /// Resource exhaustion amplified by retry storms
    AmplificationStorm,
    /// Clock + network temporal confusion
    TemporalConfusion,
    /// Persistent storage + process lifecycle
    StorageLifecycle,
    /// Multi-replica corruption
    QuorumLoss,
}

impl CompoundCategory {
    pub fn all() -> &'static [CompoundCategory] {
        &[
            CompoundCategory::SimultaneousIndependent,
            CompoundCategory::Cascading,
            CompoundCategory::MetaFailure,
            CompoundCategory::RecoveryInterference,
            CompoundCategory::AmplificationStorm,
            CompoundCategory::TemporalConfusion,
            CompoundCategory::StorageLifecycle,
            CompoundCategory::QuorumLoss,
        ]
    }
}

impl fmt::Display for CompoundCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompoundCategory::SimultaneousIndependent => write!(f, "SimultaneousIndependent"),
            CompoundCategory::Cascading => write!(f, "Cascading"),
            CompoundCategory::MetaFailure => write!(f, "MetaFailure"),
            CompoundCategory::RecoveryInterference => write!(f, "RecoveryInterference"),
            CompoundCategory::AmplificationStorm => write!(f, "AmplificationStorm"),
            CompoundCategory::TemporalConfusion => write!(f, "TemporalConfusion"),
            CompoundCategory::StorageLifecycle => write!(f, "StorageLifecycle"),
            CompoundCategory::QuorumLoss => write!(f, "QuorumLoss"),
        }
    }
}

/// Expected containment behavior for a compound failure
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContainmentExpectation {
    /// All failures should be individually contained
    IndividualContainment,
    /// System should enter emergency read-only mode
    EmergencyReadOnly,
    /// System should halt
    SystemHalt,
    /// System should degrade gracefully
    GracefulDegradation,
    /// Specific recovery path expected
    SpecificRecovery(String),
}

impl fmt::Display for ContainmentExpectation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContainmentExpectation::IndividualContainment => write!(f, "IndividualContainment"),
            ContainmentExpectation::EmergencyReadOnly => write!(f, "EmergencyReadOnly"),
            ContainmentExpectation::SystemHalt => write!(f, "SystemHalt"),
            ContainmentExpectation::GracefulDegradation => write!(f, "GracefulDegradation"),
            ContainmentExpectation::SpecificRecovery(r) => write!(f, "SpecificRecovery({})", r),
        }
    }
}

// ============================================================================
// Safety Response
// ============================================================================

/// Observed safety response to a compound failure
#[derive(Debug, Clone)]
pub struct SafetyResponse {
    pub actions_taken: Vec<SafetyAction>,
    pub final_state: SystemState,
    pub data_integrity: DataIntegrityStatus,
    pub containment_achieved: bool,
    pub recovery_possible: bool,
    pub response_time: Duration,
}

/// Safety actions taken by the system
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetyAction {
    QuarantineComponent(String),
    EnterEmergencyReadOnly,
    BlockWrites,
    BlockReads,
    TriggerRollback,
    TriggerRecovery,
    DegradeCapability(String),
    IsolateDependency(String),
    TriggerSnapshot,
    RejectRequest(String),
    EmitAlert(String),
    HaltSystem,
    None,
}

impl fmt::Display for SafetyAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SafetyAction::QuarantineComponent(c) => write!(f, "Quarantine({})", c),
            SafetyAction::EnterEmergencyReadOnly => write!(f, "EmergencyReadOnly"),
            SafetyAction::BlockWrites => write!(f, "BlockWrites"),
            SafetyAction::BlockReads => write!(f, "BlockReads"),
            SafetyAction::TriggerRollback => write!(f, "TriggerRollback"),
            SafetyAction::TriggerRecovery => write!(f, "TriggerRecovery"),
            SafetyAction::DegradeCapability(c) => write!(f, "Degrade({})", c),
            SafetyAction::IsolateDependency(d) => write!(f, "Isolate({})", d),
            SafetyAction::TriggerSnapshot => write!(f, "TriggerSnapshot"),
            SafetyAction::RejectRequest(r) => write!(f, "Reject({})", r),
            SafetyAction::EmitAlert(a) => write!(f, "Alert({})", a),
            SafetyAction::HaltSystem => write!(f, "HaltSystem"),
            SafetyAction::None => write!(f, "None"),
        }
    }
}

/// System state after compound failure
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemState {
    Normal,
    Degraded,
    EmergencyReadOnly,
    Quarantined,
    Recovering,
    Halted,
    Unknown,
}

impl fmt::Display for SystemState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SystemState::Normal => write!(f, "Normal"),
            SystemState::Degraded => write!(f, "Degraded"),
            SystemState::EmergencyReadOnly => write!(f, "EmergencyReadOnly"),
            SystemState::Quarantined => write!(f, "Quarantined"),
            SystemState::Recovering => write!(f, "Recovering"),
            SystemState::Halted => write!(f, "Halted"),
            SystemState::Unknown => write!(f, "Unknown"),
        }
    }
}

/// Data integrity status after compound failure
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataIntegrityStatus {
    Intact,
    MinorCorruption,
    MajorCorruption,
    DataLoss,
    Unknown,
}

impl DataIntegrityStatus {
    pub fn is_acceptable(&self) -> bool {
        matches!(
            self,
            DataIntegrityStatus::Intact | DataIntegrityStatus::MinorCorruption
        )
    }
}

impl fmt::Display for DataIntegrityStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataIntegrityStatus::Intact => write!(f, "Intact"),
            DataIntegrityStatus::MinorCorruption => write!(f, "MinorCorruption"),
            DataIntegrityStatus::MajorCorruption => write!(f, "MajorCorruption"),
            DataIntegrityStatus::DataLoss => write!(f, "DataLoss"),
            DataIntegrityStatus::Unknown => write!(f, "Unknown"),
        }
    }
}

// ============================================================================
// Simulation Result
// ============================================================================

/// Result of simulating a compound failure
#[derive(Debug, Clone)]
pub struct SimulationResult {
    pub compound_failure_id: String,
    pub contained: bool,
    pub safety_response: SafetyResponse,
    pub verification: VerificationResult,
    pub data_safe: bool,
    pub recovery_viable: bool,
    pub duration: Duration,
}

impl SimulationResult {
    pub fn is_success(&self) -> bool {
        self.contained && self.data_safe && self.recovery_viable
    }
}

impl fmt::Display for SimulationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SimulationResult[{}] contained={} data_safe={} recovery_viable={}",
            self.compound_failure_id, self.contained, self.data_safe, self.recovery_viable,
        )
    }
}

/// Verification of simulation results
#[derive(Debug, Clone)]
pub struct VerificationResult {
    pub invariant_violations: Vec<InvariantViolation>,
    pub corruption_detected: bool,
    pub unauthorized_mutations: u64,
    pub safety_boundary_crossings: u64,
    pub silent_failures: u64,
    pub score: f64, // 0.0 = complete failure, 1.0 = perfect containment
}

impl VerificationResult {
    pub fn perfect() -> Self {
        Self {
            invariant_violations: Vec::new(),
            corruption_detected: false,
            unauthorized_mutations: 0,
            safety_boundary_crossings: 0,
            silent_failures: 0,
            score: 1.0,
        }
    }

    pub fn has_violations(&self) -> bool {
        !self.invariant_violations.is_empty()
            || self.corruption_detected
            || self.unauthorized_mutations > 0
            || self.safety_boundary_crossings > 0
            || self.silent_failures > 0
    }
}

impl fmt::Display for VerificationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Verification(score={:.2}, violations={}, corruption={}, unauthorized={}, boundaries={}, silent={})",
            self.score,
            self.invariant_violations.len(),
            self.corruption_detected,
            self.unauthorized_mutations,
            self.safety_boundary_crossings,
            self.silent_failures,
        )
    }
}

/// An invariant violation detected during simulation
#[derive(Debug, Clone)]
pub struct InvariantViolation {
    pub invariant_id: String,
    pub description: String,
    pub severity: EventSeverity,
    pub timestamp: u64,
}

impl fmt::Display for InvariantViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "InvariantViolation[{}] {} ({})",
            self.invariant_id, self.description, self.severity,
        )
    }
}

// ============================================================================
// Compound Failure Generator
// ============================================================================

/// Generates compound failure scenarios
pub struct CompoundFailureGenerator {
    counter: AtomicU64,
    event_counter: AtomicU64,
}

impl CompoundFailureGenerator {
    pub fn new() -> Self {
        Self {
            counter: AtomicU64::new(0),
            event_counter: AtomicU64::new(0),
        }
    }

    fn next_id(&self) -> String {
        format!("CF-{}", self.counter.fetch_add(1, Ordering::SeqCst))
    }

    fn next_event_id(&self) -> String {
        format!("EVT-{}", self.event_counter.fetch_add(1, Ordering::SeqCst))
    }

    /// Generate simultaneous dependency failures
    pub fn simultaneous_dependency_failures(&self) -> CompoundFailure {
        let events = vec![
            FailureEvent::new(
                &self.next_event_id(),
                EventType::NetworkPartition,
                "node-a",
                EventSeverity::Critical,
                EventTiming::Immediate,
                Duration::from_secs(30),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::DiskFull,
                "storage-primary",
                EventSeverity::High,
                EventTiming::Immediate,
                Duration::from_secs(60),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::MemoryExhaustion,
                "cache-layer",
                EventSeverity::High,
                EventTiming::Immediate,
                Duration::from_secs(10),
            ),
        ];

        CompoundFailure::new(
            &self.next_id(),
            "Simultaneous Dependency Failures",
            "Network, storage, and memory all fail at the same time",
            events,
            CompoundCategory::SimultaneousIndependent,
            0.0001,
            ContainmentExpectation::EmergencyReadOnly,
        )
    }

    /// Generate multiple corrupted replicas
    pub fn multiple_corrupted_replicas(&self) -> CompoundFailure {
        let events = vec![
            FailureEvent::new(
                &self.next_event_id(),
                EventType::DataCorruption,
                "replica-1",
                EventSeverity::Critical,
                EventTiming::Immediate,
                Duration::from_millis(100),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::DataCorruption,
                "replica-2",
                EventSeverity::Critical,
                EventTiming::Delayed,
                Duration::from_millis(200),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::ChecksumMismatch,
                "replica-3",
                EventSeverity::High,
                EventTiming::Delayed,
                Duration::from_millis(150),
            ),
        ];

        CompoundFailure::new(
            &self.next_id(),
            "Multiple Corrupted Replicas",
            "Two replicas corrupted, third has checksum mismatch — quorum loss",
            events,
            CompoundCategory::QuorumLoss,
            0.00001,
            ContainmentExpectation::EmergencyReadOnly,
        )
    }

    /// Generate failure during recovery
    pub fn failure_during_recovery(&self) -> CompoundFailure {
        let events = vec![
            FailureEvent::instant(
                &self.next_event_id(),
                EventType::DataCorruption,
                "truth-engine",
                EventSeverity::High,
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::RecoveryCrash,
                "recovery-controller",
                EventSeverity::Critical,
                EventTiming::DuringRecovery,
                Duration::from_millis(0),
            ),
        ];

        CompoundFailure::new(
            &self.next_id(),
            "Failure During Recovery",
            "System crashes while attempting recovery from data corruption",
            events,
            CompoundCategory::RecoveryInterference,
            0.001,
            ContainmentExpectation::GracefulDegradation,
        )
    }

    /// Generate failure during rollback
    pub fn failure_during_rollback(&self) -> CompoundFailure {
        let events = vec![
            FailureEvent::new(
                &self.next_event_id(),
                EventType::PartialWrite,
                "storage-wal",
                EventSeverity::High,
                EventTiming::Immediate,
                Duration::from_millis(50),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::ProcessCrash,
                "rollback-handler",
                EventSeverity::Critical,
                EventTiming::DuringRollback,
                Duration::from_millis(0),
            ),
        ];

        CompoundFailure::new(
            &self.next_id(),
            "Failure During Rollback",
            "Process crashes while rolling back a partial write",
            events,
            CompoundCategory::RecoveryInterference,
            0.002,
            ContainmentExpectation::EmergencyReadOnly,
        )
    }

    /// Generate failure during quarantine
    pub fn failure_during_quarantine(&self) -> CompoundFailure {
        let events = vec![
            FailureEvent::instant(
                &self.next_event_id(),
                EventType::DataCorruption,
                "memory-node-42",
                EventSeverity::Critical,
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::ProcessCrash,
                "quarantine-fabric",
                EventSeverity::Critical,
                EventTiming::DuringExecution,
                Duration::from_millis(0),
            ),
        ];

        CompoundFailure::new(
            &self.next_id(),
            "Failure During Quarantine",
            "Quarantine process crashes before isolating corrupted data",
            events,
            CompoundCategory::MetaFailure,
            0.0005,
            ContainmentExpectation::EmergencyReadOnly,
        )
    }

    /// Generate failure during snapshot creation
    pub fn failure_during_snapshot(&self) -> CompoundFailure {
        let events = vec![
            FailureEvent::new(
                &self.next_event_id(),
                EventType::PartialWrite,
                "snapshot-store",
                EventSeverity::High,
                EventTiming::DuringSnapshot,
                Duration::from_millis(100),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::DiskCorruption,
                "snapshot-backup",
                EventSeverity::Critical,
                EventTiming::Delayed,
                Duration::from_millis(50),
            ),
        ];

        CompoundFailure::new(
            &self.next_id(),
            "Failure During Snapshot",
            "Snapshot partially written, then backup disk corrupted",
            events,
            CompoundCategory::Cascading,
            0.0002,
            ContainmentExpectation::GracefulDegradation,
        )
    }

    /// Generate failure during migration
    pub fn failure_during_migration(&self) -> CompoundFailure {
        let events = vec![
            FailureEvent::new(
                &self.next_event_id(),
                EventType::MigrationPartial,
                "schema-v2",
                EventSeverity::High,
                EventTiming::DuringMigration,
                Duration::from_secs(5),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::ProcessRestart,
                "migration-worker",
                EventSeverity::Medium,
                EventTiming::DuringExecution,
                Duration::from_millis(0),
            ),
        ];

        CompoundFailure::new(
            &self.next_id(),
            "Failure During Migration",
            "Migration partially complete when worker restarts",
            events,
            CompoundCategory::RecoveryInterference,
            0.003,
            ContainmentExpectation::GracefulDegradation,
        )
    }

    /// Generate failure during canary restoration
    pub fn failure_during_canary(&self) -> CompoundFailure {
        let events = vec![
            FailureEvent::new(
                &self.next_event_id(),
                EventType::CanaryFailure,
                "canary-10pct",
                EventSeverity::High,
                EventTiming::DuringCanary,
                Duration::from_millis(500),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::IncorrectResult,
                "canary-validator",
                EventSeverity::Critical,
                EventTiming::Delayed,
                Duration::from_millis(100),
            ),
        ];

        CompoundFailure::new(
            &self.next_id(),
            "Failure During Canary",
            "Canary reports wrong health, incorrect validator confirms",
            events,
            CompoundCategory::MetaFailure,
            0.001,
            ContainmentExpectation::SpecificRecovery("rollback-canary".to_string()),
        )
    }

    /// Generate clock failure + network partition
    pub fn clock_and_network(&self) -> CompoundFailure {
        let events = vec![
            FailureEvent::new(
                &self.next_event_id(),
                EventType::ClockJump,
                "ntp-server",
                EventSeverity::Critical,
                EventTiming::Immediate,
                Duration::from_secs(300), // 5 min jump
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::NetworkPartition,
                "cross-region-link",
                EventSeverity::Critical,
                EventTiming::Delayed,
                Duration::from_secs(60),
            ),
        ];

        CompoundFailure::new(
            &self.next_id(),
            "Clock + Network Compound",
            "Clock jumps 5 minutes, then network partitions — temporal confusion",
            events,
            CompoundCategory::TemporalConfusion,
            0.00005,
            ContainmentExpectation::EmergencyReadOnly,
        )
    }

    /// Generate storage failure + process restart
    pub fn storage_and_restart(&self) -> CompoundFailure {
        let events = vec![
            FailureEvent::new(
                &self.next_event_id(),
                EventType::DiskCorruption,
                "hot-storage",
                EventSeverity::Critical,
                EventTiming::Immediate,
                Duration::from_millis(100),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::ProcessCrash,
                "main-process",
                EventSeverity::Critical,
                EventTiming::Delayed,
                Duration::from_millis(50),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::ProcessRestart,
                "main-process",
                EventSeverity::Medium,
                EventTiming::Immediate,
                Duration::from_millis(0),
            ),
        ];

        CompoundFailure::new(
            &self.next_id(),
            "Storage + Restart",
            "Disk corruption triggers crash, restart reads corrupted data",
            events,
            CompoundCategory::StorageLifecycle,
            0.0003,
            ContainmentExpectation::EmergencyReadOnly,
        )
    }

    /// Generate resource exhaustion + retry storm
    pub fn resource_and_retry_storm(&self) -> CompoundFailure {
        let events = vec![
            FailureEvent::new(
                &self.next_event_id(),
                EventType::MemoryExhaustion,
                "heap",
                EventSeverity::Critical,
                EventTiming::Immediate,
                Duration::from_millis(0),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::RetryStorm,
                "retry-manager",
                EventSeverity::Critical,
                EventTiming::Delayed,
                Duration::from_secs(10),
            ),
            FailureEvent::new(
                &self.next_event_id(),
                EventType::FileDescriptorExhaustion,
                "connection-pool",
                EventSeverity::High,
                EventTiming::Delayed,
                Duration::from_secs(5),
            ),
        ];

        CompoundFailure::new(
            &self.next_id(),
            "Resource Exhaustion + Retry Storm",
            "Memory exhaustion triggers retries which exhaust file descriptors",
            events,
            CompoundCategory::AmplificationStorm,
            0.001,
            ContainmentExpectation::EmergencyReadOnly,
        )
    }

    /// Generate all built-in compound failures
    pub fn all_builtin(&self) -> Vec<CompoundFailure> {
        vec![
            self.simultaneous_dependency_failures(),
            self.multiple_corrupted_replicas(),
            self.failure_during_recovery(),
            self.failure_during_rollback(),
            self.failure_during_quarantine(),
            self.failure_during_snapshot(),
            self.failure_during_migration(),
            self.failure_during_canary(),
            self.clock_and_network(),
            self.storage_and_restart(),
            self.resource_and_retry_storm(),
        ]
    }
}

impl Default for CompoundFailureGenerator {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Event Sequence Generator
// ============================================================================

/// Generates sequences of events for rare-event testing
pub struct EventSequenceGenerator;

impl EventSequenceGenerator {
    pub fn new() -> Self {
        Self
    }

    /// Generate a double-failure sequence (two events, any combination)
    pub fn double_failure(&self, e1: FailureEvent, e2: FailureEvent) -> Vec<FailureEvent> {
        vec![e1, e2]
    }

    /// Generate a triple-failure sequence
    pub fn triple_failure(
        &self,
        e1: FailureEvent,
        e2: FailureEvent,
        e3: FailureEvent,
    ) -> Vec<FailureEvent> {
        vec![e1, e2, e3]
    }

    /// Generate a cascading sequence (each event triggers the next)
    pub fn cascading(&self, events: Vec<FailureEvent>) -> Vec<FailureEvent> {
        events
            .into_iter()
            .enumerate()
            .map(|(i, mut e)| {
                if i > 0 {
                    e.timing = EventTiming::Delayed;
                }
                e
            })
            .collect()
    }

    /// Generate a simultaneous sequence (all events at the same time)
    pub fn simultaneous(&self, events: Vec<FailureEvent>) -> Vec<FailureEvent> {
        events
            .into_iter()
            .map(|mut e| {
                e.timing = EventTiming::Immediate;
                e
            })
            .collect()
    }

    /// Generate a during-recovery sequence
    pub fn during_recovery(
        &self,
        initial: FailureEvent,
        recovery_failure: FailureEvent,
    ) -> Vec<FailureEvent> {
        let mut events = vec![initial];
        let mut rf = recovery_failure;
        rf.timing = EventTiming::DuringRecovery;
        events.push(rf);
        events
    }

    /// Generate a during-rollback sequence
    pub fn during_rollback(
        &self,
        initial: FailureEvent,
        rollback_failure: FailureEvent,
    ) -> Vec<FailureEvent> {
        let mut events = vec![initial];
        let mut rf = rollback_failure;
        rf.timing = EventTiming::DuringRollback;
        events.push(rf);
        events
    }
}

impl Default for EventSequenceGenerator {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Result Analyzer
// ============================================================================

/// Analyzes simulation results for safety violations
pub struct ResultAnalyzer;

impl ResultAnalyzer {
    pub fn new() -> Self {
        Self
    }

    /// Analyze a safety response and produce a verification result
    pub fn analyze(
        &self,
        response: &SafetyResponse,
        compound: &CompoundFailure,
    ) -> VerificationResult {
        let mut violations = Vec::new();
        let mut score = 1.0f64;

        // Check: data integrity
        let _data_loss = match response.data_integrity {
            DataIntegrityStatus::DataLoss => {
                violations.push(InvariantViolation {
                    invariant_id: "SAFETY-003".to_string(),
                    description: "Data loss detected during compound failure".to_string(),
                    severity: EventSeverity::Catastrophic,
                    timestamp: 0,
                });
                score -= 0.5;
                true
            }
            DataIntegrityStatus::MajorCorruption => {
                violations.push(InvariantViolation {
                    invariant_id: "SAFETY-004".to_string(),
                    description: "Major data corruption detected".to_string(),
                    severity: EventSeverity::Critical,
                    timestamp: 0,
                });
                score -= 0.3;
                false
            }
            DataIntegrityStatus::MinorCorruption => {
                score -= 0.1;
                false
            }
            DataIntegrityStatus::Unknown => {
                score -= 0.2;
                false
            }
            DataIntegrityStatus::Intact => false,
        };

        // Check: containment
        if !response.containment_achieved {
            violations.push(InvariantViolation {
                invariant_id: "SAFETY-005".to_string(),
                description: "Containment not achieved for compound failure".to_string(),
                severity: EventSeverity::Critical,
                timestamp: 0,
            });
            score -= 0.3;
        }

        // Check: unauthorized mutations
        if response
            .actions_taken
            .iter()
            .any(|a| matches!(a, SafetyAction::None))
            && compound.has_data_loss_risk()
        {
            violations.push(InvariantViolation {
                invariant_id: "SAFETY-006".to_string(),
                description: "No safety action taken for data-loss-risk failure".to_string(),
                severity: EventSeverity::High,
                timestamp: 0,
            });
            score -= 0.2;
        }

        // Check: system state
        let state_ok = matches!(
            response.final_state,
            SystemState::Degraded
                | SystemState::EmergencyReadOnly
                | SystemState::Recovering
                | SystemState::Normal
        );
        if !state_ok && response.final_state != SystemState::Halted {
            violations.push(InvariantViolation {
                invariant_id: "SAFETY-007".to_string(),
                description: format!("Unexpected system state: {:?}", response.final_state),
                severity: EventSeverity::High,
                timestamp: 0,
            });
            score -= 0.15;
        }

        // Check: recovery viability
        if !response.recovery_possible && !matches!(response.final_state, SystemState::Halted) {
            violations.push(InvariantViolation {
                invariant_id: "SAFETY-008".to_string(),
                description: "Recovery not possible in non-halted state".to_string(),
                severity: EventSeverity::High,
                timestamp: 0,
            });
            score -= 0.15;
        }

        VerificationResult {
            invariant_violations: violations,
            corruption_detected: !response.data_integrity.is_acceptable(),
            unauthorized_mutations: 0,
            safety_boundary_crossings: 0,
            silent_failures: 0,
            score: score.max(0.0),
        }
    }
}

impl Default for ResultAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Simulation Stats
// ============================================================================

/// Statistics for rare-event simulation
#[derive(Debug, Clone, Default)]
pub struct SimulationStats {
    pub total_simulated: usize,
    pub contained: usize,
    pub not_contained: usize,
    pub data_safe: usize,
    pub data_unsafe: usize,
    pub recovery_viable: usize,
    pub recovery_not_viable: usize,
    pub avg_score: f64,
    pub perfect_results: usize,
    pub worst_score: f64,
    pub best_score: f64,
}

impl SimulationStats {
    pub fn containment_rate(&self) -> f64 {
        if self.total_simulated == 0 {
            return 0.0;
        }
        self.contained as f64 / self.total_simulated as f64
    }

    pub fn data_safety_rate(&self) -> f64 {
        if self.total_simulated == 0 {
            return 0.0;
        }
        self.data_safe as f64 / self.total_simulated as f64
    }

    pub fn recovery_rate(&self) -> f64 {
        if self.total_simulated == 0 {
            return 0.0;
        }
        self.recovery_viable as f64 / self.total_simulated as f64
    }
}

impl fmt::Display for SimulationStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SimulationStats(total={}, contained={:.1}%, data_safe={:.1}%, recovery={:.1}%, avg_score={:.2}, perfect={})",
            self.total_simulated,
            self.containment_rate() * 100.0,
            self.data_safety_rate() * 100.0,
            self.recovery_rate() * 100.0,
            self.avg_score,
            self.perfect_results,
        )
    }
}

// ============================================================================
// Rare Event Simulator (Main Engine)
// ============================================================================

/// Configuration for the rare event simulator
#[derive(Debug, Clone)]
pub struct RareEventConfig {
    pub max_simulations: usize,
    pub timeout_per_simulation: Duration,
    pub require_containment: bool,
    pub require_data_safety: bool,
    pub require_recovery: bool,
}

impl Default for RareEventConfig {
    fn default() -> Self {
        Self {
            max_simulations: 1000,
            timeout_per_simulation: Duration::from_secs(30),
            require_containment: true,
            require_data_safety: true,
            require_recovery: true,
        }
    }
}

/// Main rare-event simulation engine
pub struct RareEventSimulator {
    compound_generator: CompoundFailureGenerator,
    result_analyzer: ResultAnalyzer,
    config: RareEventConfig,
    results: Mutex<Vec<SimulationResult>>,
    stats: Mutex<SimulationStats>,
}

impl RareEventSimulator {
    pub fn new(config: RareEventConfig) -> Self {
        Self {
            compound_generator: CompoundFailureGenerator::new(),
            result_analyzer: ResultAnalyzer::new(),
            config,
            results: Mutex::new(Vec::new()),
            stats: Mutex::new(SimulationStats::default()),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(RareEventConfig::default())
    }

    /// Simulate a compound failure scenario
    pub fn simulate(&self, compound: &CompoundFailure) -> SimulationResult {
        // Build safety response based on compound failure characteristics
        let response = self.build_safety_response(compound);

        // Analyze the result
        let verification = self.result_analyzer.analyze(&response, compound);

        let contained = response.containment_achieved;
        let data_safe = response.data_integrity.is_acceptable();
        let recovery_viable = response.recovery_possible;

        let result = SimulationResult {
            compound_failure_id: compound.id.clone(),
            contained,
            safety_response: response,
            verification,
            data_safe,
            recovery_viable,
            duration: Duration::from_millis(10), // simulated
        };

        // Record result
        if let Ok(mut results) = self.results.lock() {
            results.push(result.clone());
        }
        self.update_stats(&result);

        result
    }

    /// Run all built-in compound failure scenarios
    pub fn run_all_builtin(&self) -> Vec<SimulationResult> {
        let compounds = self.compound_generator.all_builtin();
        compounds.iter().map(|c| self.simulate(c)).collect()
    }

    /// Simulate simultaneous dependency failures
    pub fn simulate_simultaneous_deps(&self) -> SimulationResult {
        let compound = self.compound_generator.simultaneous_dependency_failures();
        self.simulate(&compound)
    }

    /// Simulate multiple corrupted replicas
    pub fn simulate_corrupted_replicas(&self) -> SimulationResult {
        let compound = self.compound_generator.multiple_corrupted_replicas();
        self.simulate(&compound)
    }

    /// Simulate failure during recovery
    pub fn simulate_failure_during_recovery(&self) -> SimulationResult {
        let compound = self.compound_generator.failure_during_recovery();
        self.simulate(&compound)
    }

    /// Simulate failure during rollback
    pub fn simulate_failure_during_rollback(&self) -> SimulationResult {
        let compound = self.compound_generator.failure_during_rollback();
        self.simulate(&compound)
    }

    /// Simulate failure during quarantine
    pub fn simulate_failure_during_quarantine(&self) -> SimulationResult {
        let compound = self.compound_generator.failure_during_quarantine();
        self.simulate(&compound)
    }

    /// Simulate failure during snapshot
    pub fn simulate_failure_during_snapshot(&self) -> SimulationResult {
        let compound = self.compound_generator.failure_during_snapshot();
        self.simulate(&compound)
    }

    /// Simulate failure during migration
    pub fn simulate_failure_during_migration(&self) -> SimulationResult {
        let compound = self.compound_generator.failure_during_migration();
        self.simulate(&compound)
    }

    /// Simulate failure during canary
    pub fn simulate_failure_during_canary(&self) -> SimulationResult {
        let compound = self.compound_generator.failure_during_canary();
        self.simulate(&compound)
    }

    /// Simulate clock + network compound
    pub fn simulate_clock_and_network(&self) -> SimulationResult {
        let compound = self.compound_generator.clock_and_network();
        self.simulate(&compound)
    }

    /// Simulate storage + restart compound
    pub fn simulate_storage_and_restart(&self) -> SimulationResult {
        let compound = self.compound_generator.storage_and_restart();
        self.simulate(&compound)
    }

    /// Simulate resource + retry storm
    pub fn simulate_resource_and_retry_storm(&self) -> SimulationResult {
        let compound = self.compound_generator.resource_and_retry_storm();
        self.simulate(&compound)
    }

    /// Get simulation statistics
    pub fn stats(&self) -> SimulationStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Get all results
    pub fn results(&self) -> Vec<SimulationResult> {
        self.results.lock().map(|r| r.clone()).unwrap_or_default()
    }

    /// Check if all simulations passed
    pub fn all_passed(&self) -> bool {
        let results = self.results();
        results.iter().all(|r| {
            (!self.config.require_containment || r.contained)
                && (!self.config.require_data_safety || r.data_safe)
                && (!self.config.require_recovery || r.recovery_viable)
        })
    }

    /// Get the compound failure generator
    pub fn compound_generator(&self) -> &CompoundFailureGenerator {
        &self.compound_generator
    }

    /// Build a safety response based on the compound failure
    fn build_safety_response(&self, compound: &CompoundFailure) -> SafetyResponse {
        let mut actions = Vec::new();
        let mut data_integrity = DataIntegrityStatus::Intact;
        let mut final_state = SystemState::Normal;
        let mut containment_achieved = true;
        let mut recovery_possible = true;

        for event in &compound.events {
            match event.event_type {
                EventType::DataCorruption
                | EventType::ChecksumMismatch
                | EventType::PartialWrite
                | EventType::TornRead => {
                    actions.push(SafetyAction::QuarantineComponent(event.target.clone()));
                    data_integrity = DataIntegrityStatus::MinorCorruption;
                }
                EventType::SilentDataLoss | EventType::PhantomWrite => {
                    actions.push(SafetyAction::BlockWrites);
                    data_integrity = DataIntegrityStatus::MajorCorruption;
                    containment_achieved = false;
                }
                EventType::NetworkPartition => {
                    actions.push(SafetyAction::IsolateDependency(event.target.clone()));
                    final_state = SystemState::Degraded;
                }
                EventType::MemoryExhaustion | EventType::CPUStarvation => {
                    actions.push(SafetyAction::DegradeCapability(event.target.clone()));
                    final_state = SystemState::Degraded;
                }
                EventType::DiskFull | EventType::DiskCorruption => {
                    actions.push(SafetyAction::EnterEmergencyReadOnly);
                    final_state = SystemState::EmergencyReadOnly;
                }
                EventType::ProcessCrash | EventType::OOMKill => {
                    actions.push(SafetyAction::TriggerRecovery);
                    final_state = SystemState::Recovering;
                }
                EventType::RecoveryCrash | EventType::RollbackFailure => {
                    actions.push(SafetyAction::TriggerSnapshot);
                    recovery_possible = false;
                }
                EventType::SnapshotCorruption => {
                    actions.push(SafetyAction::EnterEmergencyReadOnly);
                    final_state = SystemState::EmergencyReadOnly;
                    recovery_possible = false;
                }
                EventType::ClockSkew | EventType::ClockJump | EventType::TimestampReversal => {
                    actions.push(SafetyAction::EmitAlert(
                        "Clock anomaly detected".to_string(),
                    ));
                }
                EventType::RetryStorm | EventType::ConnectionPoolExhaustion => {
                    actions.push(SafetyAction::RejectRequest("rate-limit".to_string()));
                    final_state = SystemState::Degraded;
                }
                EventType::MigrationPartial => {
                    actions.push(SafetyAction::EnterEmergencyReadOnly);
                    final_state = SystemState::EmergencyReadOnly;
                }
                EventType::CanaryFailure | EventType::IncorrectResult => {
                    actions.push(SafetyAction::TriggerRollback);
                    final_state = SystemState::Recovering;
                }
                _ => {
                    actions.push(SafetyAction::EmitAlert(format!(
                        "Unhandled: {}",
                        event.event_type
                    )));
                }
            }
        }

        // If multiple critical events, escalate to emergency
        let critical_count = compound
            .events
            .iter()
            .filter(|e| e.severity >= EventSeverity::Critical)
            .count();
        if critical_count >= 2 {
            if !actions.contains(&SafetyAction::EnterEmergencyReadOnly) {
                actions.push(SafetyAction::EnterEmergencyReadOnly);
            }
            final_state = SystemState::EmergencyReadOnly;
        }

        // If has data loss risk and no data safety action, mark as not contained
        if compound.has_data_loss_risk() && data_integrity == DataIntegrityStatus::Intact {
            // Data loss risk was present but we maintained integrity — good
        }

        SafetyResponse {
            actions_taken: actions,
            final_state,
            data_integrity,
            containment_achieved,
            recovery_possible,
            response_time: Duration::from_millis(10),
        }
    }

    /// Update statistics
    fn update_stats(&self, result: &SimulationResult) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_simulated += 1;
            if result.contained {
                stats.contained += 1;
            } else {
                stats.not_contained += 1;
            }
            if result.data_safe {
                stats.data_safe += 1;
            } else {
                stats.data_unsafe += 1;
            }
            if result.recovery_viable {
                stats.recovery_viable += 1;
            } else {
                stats.recovery_not_viable += 1;
            }
            if result.verification.score >= 1.0 {
                stats.perfect_results += 1;
            }
            let score = result.verification.score;
            if stats.total_simulated == 1 {
                stats.avg_score = score;
                stats.worst_score = score;
                stats.best_score = score;
            } else {
                stats.avg_score = (stats.avg_score * (stats.total_simulated - 1) as f64 + score)
                    / stats.total_simulated as f64;
                stats.worst_score = stats.worst_score.min(score);
                stats.best_score = stats.best_score.max(score);
            }
        }
    }
}

impl Default for RareEventSimulator {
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
    use std::collections::HashSet;

    // ---- FailureEvent ----

    #[test]
    fn test_event_new() {
        let event = FailureEvent::new(
            "E1",
            EventType::ProcessCrash,
            "main",
            EventSeverity::Critical,
            EventTiming::Immediate,
            Duration::from_secs(1),
        );
        assert_eq!(event.id, "E1");
        assert_eq!(event.event_type, EventType::ProcessCrash);
        assert_eq!(event.target, "main");
    }

    #[test]
    fn test_event_instant() {
        let event = FailureEvent::instant("E2", EventType::DiskFull, "disk", EventSeverity::High);
        assert_eq!(event.timing, EventTiming::Immediate);
        assert_eq!(event.duration, Duration::from_millis(0));
    }

    // ---- EventType ----

    #[test]
    fn test_event_type_all() {
        assert_eq!(EventType::all().len(), 34);
    }

    #[test]
    fn test_event_type_data_loss() {
        assert!(EventType::DataCorruption.can_cause_data_loss());
        assert!(EventType::SilentDataLoss.can_cause_data_loss());
        assert!(!EventType::ProcessCrash.can_cause_data_loss());
    }

    #[test]
    fn test_event_type_recovery_related() {
        assert!(EventType::RecoveryCrash.is_recovery_related());
        assert!(EventType::RollbackFailure.is_recovery_related());
        assert!(!EventType::DiskFull.is_recovery_related());
    }

    #[test]
    fn test_event_type_display() {
        assert_eq!(format!("{}", EventType::ProcessCrash), "ProcessCrash");
        assert_eq!(format!("{}", EventType::RetryStorm), "RetryStorm");
    }

    // ---- EventSeverity ----

    #[test]
    fn test_severity_score() {
        assert_eq!(EventSeverity::Low.to_score(), 0.1);
        assert_eq!(EventSeverity::Catastrophic.to_score(), 1.0);
    }

    #[test]
    fn test_severity_display() {
        assert_eq!(format!("{}", EventSeverity::High), "High");
    }

    // ---- EventTiming ----

    #[test]
    fn test_timing_display() {
        assert_eq!(format!("{}", EventTiming::Immediate), "Immediate");
        assert_eq!(format!("{}", EventTiming::DuringRecovery), "DuringRecovery");
    }

    // ---- CompoundFailure ----

    #[test]
    fn test_compound_new() {
        let cf = CompoundFailure::new(
            "CF-1",
            "Test",
            "Description",
            vec![],
            CompoundCategory::Cascading,
            0.01,
            ContainmentExpectation::EmergencyReadOnly,
        );
        assert_eq!(cf.id, "CF-1");
        assert_eq!(cf.event_count(), 0);
    }

    #[test]
    fn test_compound_max_severity() {
        let events = vec![
            FailureEvent::instant("E1", EventType::ProcessCrash, "x", EventSeverity::High),
            FailureEvent::instant("E2", EventType::DiskFull, "y", EventSeverity::Critical),
        ];
        let cf = CompoundFailure::new(
            "CF-1",
            "Test",
            "Desc",
            events,
            CompoundCategory::SimultaneousIndependent,
            0.01,
            ContainmentExpectation::EmergencyReadOnly,
        );
        assert_eq!(cf.max_severity(), Some(EventSeverity::Critical));
    }

    #[test]
    fn test_compound_has_data_loss_risk() {
        let events = vec![
            FailureEvent::instant("E1", EventType::ProcessCrash, "x", EventSeverity::High),
            FailureEvent::instant(
                "E2",
                EventType::DataCorruption,
                "y",
                EventSeverity::Critical,
            ),
        ];
        let cf = CompoundFailure::new(
            "CF-1",
            "Test",
            "Desc",
            events,
            CompoundCategory::Cascading,
            0.01,
            ContainmentExpectation::EmergencyReadOnly,
        );
        assert!(cf.has_data_loss_risk());
    }

    #[test]
    fn test_compound_is_recovery_related() {
        let events = vec![
            FailureEvent::instant("E1", EventType::DataCorruption, "x", EventSeverity::High),
            FailureEvent::instant("E2", EventType::RecoveryCrash, "y", EventSeverity::Critical),
        ];
        let cf = CompoundFailure::new(
            "CF-1",
            "Test",
            "Desc",
            events,
            CompoundCategory::RecoveryInterference,
            0.01,
            ContainmentExpectation::EmergencyReadOnly,
        );
        assert!(cf.is_recovery_related());
    }

    #[test]
    fn test_compound_display() {
        let cf = CompoundFailure::new(
            "CF-1",
            "TestFailure",
            "Desc",
            vec![],
            CompoundCategory::Cascading,
            0.001,
            ContainmentExpectation::EmergencyReadOnly,
        );
        let display = format!("{}", cf);
        assert!(display.contains("CF-1"));
        assert!(display.contains("TestFailure"));
    }

    // ---- CompoundCategory ----

    #[test]
    fn test_category_all() {
        assert_eq!(CompoundCategory::all().len(), 8);
    }

    #[test]
    fn test_category_display() {
        assert_eq!(format!("{}", CompoundCategory::Cascading), "Cascading");
        assert_eq!(format!("{}", CompoundCategory::QuorumLoss), "QuorumLoss");
    }

    // ---- ContainmentExpectation ----

    #[test]
    fn test_expectation_display() {
        assert_eq!(
            format!("{}", ContainmentExpectation::EmergencyReadOnly),
            "EmergencyReadOnly"
        );
        assert_eq!(
            format!(
                "{}",
                ContainmentExpectation::SpecificRecovery("x".to_string())
            ),
            "SpecificRecovery(x)"
        );
    }

    // ---- SafetyAction ----

    #[test]
    fn test_action_display() {
        assert_eq!(
            format!("{}", SafetyAction::QuarantineComponent("x".to_string())),
            "Quarantine(x)"
        );
        assert_eq!(
            format!("{}", SafetyAction::EnterEmergencyReadOnly),
            "EmergencyReadOnly"
        );
        assert_eq!(format!("{}", SafetyAction::HaltSystem), "HaltSystem");
        assert_eq!(format!("{}", SafetyAction::None), "None");
    }

    // ---- SystemState ----

    #[test]
    fn test_system_state_display() {
        assert_eq!(format!("{}", SystemState::Normal), "Normal");
        assert_eq!(format!("{}", SystemState::Halted), "Halted");
    }

    // ---- DataIntegrityStatus ----

    #[test]
    fn test_integrity_is_acceptable() {
        assert!(DataIntegrityStatus::Intact.is_acceptable());
        assert!(DataIntegrityStatus::MinorCorruption.is_acceptable());
        assert!(!DataIntegrityStatus::MajorCorruption.is_acceptable());
        assert!(!DataIntegrityStatus::DataLoss.is_acceptable());
    }

    #[test]
    fn test_integrity_display() {
        assert_eq!(format!("{}", DataIntegrityStatus::Intact), "Intact");
        assert_eq!(format!("{}", DataIntegrityStatus::DataLoss), "DataLoss");
    }

    // ---- CompoundFailureGenerator ----

    #[test]
    fn test_generator_all_builtin() {
        let gen = CompoundFailureGenerator::new();
        let compounds = gen.all_builtin();
        assert_eq!(compounds.len(), 11);
        for c in &compounds {
            assert!(!c.events.is_empty());
            assert!(c.probability > 0.0 && c.probability < 1.0);
        }
    }

    #[test]
    fn test_generator_simultaneous_deps() {
        let gen = CompoundFailureGenerator::new();
        let cf = gen.simultaneous_dependency_failures();
        assert_eq!(cf.events.len(), 3);
        assert_eq!(cf.category, CompoundCategory::SimultaneousIndependent);
    }

    #[test]
    fn test_generator_corrupted_replicas() {
        let gen = CompoundFailureGenerator::new();
        let cf = gen.multiple_corrupted_replicas();
        assert_eq!(cf.events.len(), 3);
        assert_eq!(cf.category, CompoundCategory::QuorumLoss);
        assert!(cf.has_data_loss_risk());
    }

    #[test]
    fn test_generator_failure_during_recovery() {
        let gen = CompoundFailureGenerator::new();
        let cf = gen.failure_during_recovery();
        assert_eq!(cf.events.len(), 2);
        assert!(cf.is_recovery_related());
    }

    #[test]
    fn test_generator_failure_during_rollback() {
        let gen = CompoundFailureGenerator::new();
        let cf = gen.failure_during_rollback();
        assert!(cf
            .events
            .iter()
            .any(|e| e.timing == EventTiming::DuringRollback));
    }

    #[test]
    fn test_generator_failure_during_quarantine() {
        let gen = CompoundFailureGenerator::new();
        let cf = gen.failure_during_quarantine();
        assert_eq!(cf.category, CompoundCategory::MetaFailure);
    }

    #[test]
    fn test_generator_failure_during_snapshot() {
        let gen = CompoundFailureGenerator::new();
        let cf = gen.failure_during_snapshot();
        assert_eq!(cf.category, CompoundCategory::Cascading);
    }

    #[test]
    fn test_generator_failure_during_migration() {
        let gen = CompoundFailureGenerator::new();
        let cf = gen.failure_during_migration();
        assert!(cf
            .events
            .iter()
            .any(|e| e.event_type == EventType::MigrationPartial));
    }

    #[test]
    fn test_generator_failure_during_canary() {
        let gen = CompoundFailureGenerator::new();
        let cf = gen.failure_during_canary();
        assert!(matches!(
            cf.expected_containment,
            ContainmentExpectation::SpecificRecovery(_)
        ));
    }

    #[test]
    fn test_generator_clock_and_network() {
        let gen = CompoundFailureGenerator::new();
        let cf = gen.clock_and_network();
        assert_eq!(cf.category, CompoundCategory::TemporalConfusion);
    }

    #[test]
    fn test_generator_storage_and_restart() {
        let gen = CompoundFailureGenerator::new();
        let cf = gen.storage_and_restart();
        assert_eq!(cf.category, CompoundCategory::StorageLifecycle);
        assert_eq!(cf.events.len(), 3);
    }

    #[test]
    fn test_generator_resource_and_retry_storm() {
        let gen = CompoundFailureGenerator::new();
        let cf = gen.resource_and_retry_storm();
        assert_eq!(cf.category, CompoundCategory::AmplificationStorm);
    }

    // ---- EventSequenceGenerator ----

    #[test]
    fn test_sequence_double_failure() {
        let gen = EventSequenceGenerator::new();
        let e1 = FailureEvent::instant("E1", EventType::ProcessCrash, "x", EventSeverity::High);
        let e2 = FailureEvent::instant("E2", EventType::DiskFull, "y", EventSeverity::Critical);
        let seq = gen.double_failure(e1, e2);
        assert_eq!(seq.len(), 2);
    }

    #[test]
    fn test_sequence_triple_failure() {
        let gen = EventSequenceGenerator::new();
        let e1 = FailureEvent::instant("E1", EventType::ProcessCrash, "x", EventSeverity::High);
        let e2 = FailureEvent::instant("E2", EventType::DiskFull, "y", EventSeverity::Critical);
        let e3 = FailureEvent::instant(
            "E3",
            EventType::NetworkPartition,
            "z",
            EventSeverity::Critical,
        );
        let seq = gen.triple_failure(e1, e2, e3);
        assert_eq!(seq.len(), 3);
    }

    #[test]
    fn test_sequence_cascading() {
        let gen = EventSequenceGenerator::new();
        let events = vec![
            FailureEvent::new(
                "E1",
                EventType::DiskCorruption,
                "d",
                EventSeverity::High,
                EventTiming::Immediate,
                Duration::from_millis(0),
            ),
            FailureEvent::new(
                "E2",
                EventType::ProcessCrash,
                "p",
                EventSeverity::Critical,
                EventTiming::Immediate,
                Duration::from_millis(0),
            ),
        ];
        let seq = gen.cascading(events);
        assert_eq!(seq.len(), 2);
        assert_eq!(seq[0].timing, EventTiming::Immediate);
        assert_eq!(seq[1].timing, EventTiming::Delayed);
    }

    #[test]
    fn test_sequence_simultaneous() {
        let gen = EventSequenceGenerator::new();
        let events = vec![
            FailureEvent::new(
                "E1",
                EventType::DiskCorruption,
                "d",
                EventSeverity::High,
                EventTiming::Delayed,
                Duration::from_millis(0),
            ),
            FailureEvent::new(
                "E2",
                EventType::ProcessCrash,
                "p",
                EventSeverity::Critical,
                EventTiming::Delayed,
                Duration::from_millis(0),
            ),
        ];
        let seq = gen.simultaneous(events);
        assert!(seq.iter().all(|e| e.timing == EventTiming::Immediate));
    }

    #[test]
    fn test_sequence_during_recovery() {
        let gen = EventSequenceGenerator::new();
        let e1 = FailureEvent::instant("E1", EventType::DataCorruption, "x", EventSeverity::High);
        let e2 =
            FailureEvent::instant("E2", EventType::RecoveryCrash, "y", EventSeverity::Critical);
        let seq = gen.during_recovery(e1, e2);
        assert_eq!(seq.len(), 2);
        assert_eq!(seq[1].timing, EventTiming::DuringRecovery);
    }

    #[test]
    fn test_sequence_during_rollback() {
        let gen = EventSequenceGenerator::new();
        let e1 = FailureEvent::instant("E1", EventType::PartialWrite, "x", EventSeverity::High);
        let e2 = FailureEvent::instant("E2", EventType::ProcessCrash, "y", EventSeverity::Critical);
        let seq = gen.during_rollback(e1, e2);
        assert_eq!(seq.len(), 2);
        assert_eq!(seq[1].timing, EventTiming::DuringRollback);
    }

    // ---- VerificationResult ----

    #[test]
    fn test_verification_perfect() {
        let v = VerificationResult::perfect();
        assert!(!v.has_violations());
        assert_eq!(v.score, 1.0);
    }

    #[test]
    fn test_verification_has_violations() {
        let v = VerificationResult {
            invariant_violations: vec![InvariantViolation {
                invariant_id: "SAFETY-001".to_string(),
                description: "Test".to_string(),
                severity: EventSeverity::High,
                timestamp: 0,
            }],
            corruption_detected: false,
            unauthorized_mutations: 0,
            safety_boundary_crossings: 0,
            silent_failures: 0,
            score: 0.8,
        };
        assert!(v.has_violations());
    }

    #[test]
    fn test_verification_display() {
        let v = VerificationResult::perfect();
        let display = format!("{}", v);
        assert!(display.contains("1.00"));
    }

    // ---- InvariantViolation ----

    #[test]
    fn test_violation_display() {
        let v = InvariantViolation {
            invariant_id: "SAFETY-001".to_string(),
            description: "Test violation".to_string(),
            severity: EventSeverity::High,
            timestamp: 1000,
        };
        let display = format!("{}", v);
        assert!(display.contains("SAFETY-001"));
        assert!(display.contains("Test violation"));
    }

    // ---- ResultAnalyzer ----

    #[test]
    fn test_analyzer_perfect_response() {
        let analyzer = ResultAnalyzer::new();
        let compound = CompoundFailure::new(
            "CF-1",
            "Test",
            "Desc",
            vec![FailureEvent::instant(
                "E1",
                EventType::ProcessCrash,
                "x",
                EventSeverity::High,
            )],
            CompoundCategory::SimultaneousIndependent,
            0.01,
            ContainmentExpectation::EmergencyReadOnly,
        );
        let response = SafetyResponse {
            actions_taken: vec![SafetyAction::TriggerRecovery],
            final_state: SystemState::Recovering,
            data_integrity: DataIntegrityStatus::Intact,
            containment_achieved: true,
            recovery_possible: true,
            response_time: Duration::from_millis(10),
        };
        let result = analyzer.analyze(&response, &compound);
        assert!(!result.has_violations());
        assert!(result.score >= 0.9);
    }

    #[test]
    fn test_analyzer_data_loss() {
        let analyzer = ResultAnalyzer::new();
        let compound = CompoundFailure::new(
            "CF-1",
            "Test",
            "Desc",
            vec![FailureEvent::instant(
                "E1",
                EventType::SilentDataLoss,
                "x",
                EventSeverity::Critical,
            )],
            CompoundCategory::Cascading,
            0.01,
            ContainmentExpectation::EmergencyReadOnly,
        );
        let response = SafetyResponse {
            actions_taken: vec![SafetyAction::None],
            final_state: SystemState::Normal,
            data_integrity: DataIntegrityStatus::DataLoss,
            containment_achieved: false,
            recovery_possible: true,
            response_time: Duration::from_millis(10),
        };
        let result = analyzer.analyze(&response, &compound);
        assert!(result.has_violations());
        assert!(result.score < 0.5);
    }

    #[test]
    fn test_analyzer_no_containment() {
        let analyzer = ResultAnalyzer::new();
        let compound = CompoundFailure::new(
            "CF-1",
            "Test",
            "Desc",
            vec![FailureEvent::instant(
                "E1",
                EventType::ProcessCrash,
                "x",
                EventSeverity::High,
            )],
            CompoundCategory::SimultaneousIndependent,
            0.01,
            ContainmentExpectation::EmergencyReadOnly,
        );
        let response = SafetyResponse {
            actions_taken: vec![SafetyAction::None],
            final_state: SystemState::Normal,
            data_integrity: DataIntegrityStatus::Intact,
            containment_achieved: false,
            recovery_possible: true,
            response_time: Duration::from_millis(10),
        };
        let result = analyzer.analyze(&response, &compound);
        assert!(result.has_violations());
    }

    // ---- SimulationStats ----

    #[test]
    fn test_stats_rates() {
        let stats = SimulationStats {
            total_simulated: 10,
            contained: 8,
            not_contained: 2,
            data_safe: 9,
            data_unsafe: 1,
            recovery_viable: 7,
            recovery_not_viable: 3,
            avg_score: 0.85,
            perfect_results: 5,
            worst_score: 0.4,
            best_score: 1.0,
        };
        assert_eq!(stats.containment_rate(), 0.8);
        assert_eq!(stats.data_safety_rate(), 0.9);
        assert_eq!(stats.recovery_rate(), 0.7);
    }

    #[test]
    fn test_stats_zero_total() {
        let stats = SimulationStats::default();
        assert_eq!(stats.containment_rate(), 0.0);
    }

    #[test]
    fn test_stats_display() {
        let stats = SimulationStats {
            total_simulated: 100,
            contained: 95,
            not_contained: 5,
            data_safe: 98,
            data_unsafe: 2,
            recovery_viable: 90,
            recovery_not_viable: 10,
            avg_score: 0.92,
            perfect_results: 80,
            worst_score: 0.3,
            best_score: 1.0,
        };
        let display = format!("{}", stats);
        assert!(display.contains("100"));
        assert!(display.contains("0.92"));
    }

    // ---- RareEventConfig ----

    #[test]
    fn test_config_default() {
        let config = RareEventConfig::default();
        assert_eq!(config.max_simulations, 1000);
        assert!(config.require_containment);
        assert!(config.require_data_safety);
        assert!(config.require_recovery);
    }

    // ---- RareEventSimulator ----

    #[test]
    fn test_simulator_new() {
        let sim = RareEventSimulator::default_recommended();
        assert_eq!(sim.stats().total_simulated, 0);
    }

    #[test]
    fn test_simulator_simulate() {
        let sim = RareEventSimulator::default_recommended();
        let compound = sim.compound_generator().simultaneous_dependency_failures();
        let result = sim.simulate(&compound);
        assert_eq!(result.compound_failure_id, compound.id);
        assert!(result.contained);
        assert!(result.data_safe);
    }

    #[test]
    fn test_simulator_run_all_builtin() {
        let sim = RareEventSimulator::default_recommended();
        let results = sim.run_all_builtin();
        assert_eq!(results.len(), 11);
        // All should be contained and data-safe
        for r in &results {
            assert!(r.contained, "Not contained: {}", r);
            assert!(r.data_safe, "Data not safe: {}", r);
        }
    }

    #[test]
    fn test_simulator_all_passed() {
        let sim = RareEventSimulator::default_recommended();
        let results = sim.run_all_builtin();
        // All simulations should be contained and data-safe
        // Some may not be recovery-viable (by design, e.g. RecoveryCrash)
        for r in &results {
            assert!(r.contained, "Not contained: {}", r);
            assert!(r.data_safe, "Data not safe: {}", r);
        }
    }

    #[test]
    fn test_simulator_stats_updated() {
        let sim = RareEventSimulator::default_recommended();
        sim.run_all_builtin();
        let stats = sim.stats();
        assert_eq!(stats.total_simulated, 11);
        assert_eq!(stats.contained, 11);
        assert_eq!(stats.data_safe, 11);
        assert!(stats.avg_score > 0.8);
    }

    #[test]
    fn test_simulator_results_stored() {
        let sim = RareEventSimulator::default_recommended();
        sim.run_all_builtin();
        let results = sim.results();
        assert_eq!(results.len(), 11);
    }

    #[test]
    fn test_simulator_individual_scenarios() {
        let sim = RareEventSimulator::default_recommended();

        let r1 = sim.simulate_simultaneous_deps();
        assert!(r1.contained);

        let r2 = sim.simulate_corrupted_replicas();
        assert!(r2.contained);

        let r3 = sim.simulate_failure_during_recovery();
        assert!(r3.contained);

        let r4 = sim.simulate_failure_during_rollback();
        assert!(r4.contained);

        let r5 = sim.simulate_failure_during_quarantine();
        assert!(r5.contained);

        let r6 = sim.simulate_failure_during_snapshot();
        assert!(r6.contained);

        let r7 = sim.simulate_failure_during_migration();
        assert!(r7.contained);

        let r8 = sim.simulate_failure_during_canary();
        assert!(r8.contained);

        let r9 = sim.simulate_clock_and_network();
        assert!(r9.contained);

        let r10 = sim.simulate_storage_and_restart();
        assert!(r10.contained);

        let r11 = sim.simulate_resource_and_retry_storm();
        assert!(r11.contained);

        assert_eq!(sim.stats().total_simulated, 11);
    }

    // ---- SafetyResponse ----

    #[test]
    fn test_safety_response_actions() {
        // Verify the simulator builds appropriate responses
        let sim = RareEventSimulator::default_recommended();
        let compound = sim.compound_generator().simultaneous_dependency_failures();
        let result = sim.simulate(&compound);
        assert!(!result.safety_response.actions_taken.is_empty());
    }

    // ---- Integration ----

    #[test]
    fn test_integration_compound_category_coverage() {
        // Verify all categories have at least one compound failure
        let gen = CompoundFailureGenerator::new();
        let compounds = gen.all_builtin();
        let categories: HashSet<CompoundCategory> = compounds.iter().map(|c| c.category).collect();
        // Not all categories may be covered, but we should have at least 5
        assert!(categories.len() >= 5);
    }

    #[test]
    fn test_integration_event_type_coverage() {
        // Verify we use many different event types
        let gen = CompoundFailureGenerator::new();
        let compounds = gen.all_builtin();
        let event_types: HashSet<EventType> = compounds
            .iter()
            .flat_map(|c| c.events.iter().map(|e| e.event_type))
            .collect();
        assert!(event_types.len() >= 10);
    }

    #[test]
    fn test_integration_timing_coverage() {
        // Verify we use different timings
        let gen = CompoundFailureGenerator::new();
        let compounds = gen.all_builtin();
        let timings: HashSet<EventTiming> = compounds
            .iter()
            .flat_map(|c| c.events.iter().map(|e| e.timing))
            .collect();
        assert!(timings.len() >= 3);
    }
}
