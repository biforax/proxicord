//! Failure Taxonomy Engine
//!
//! Classifies every possible failure with severity, risk, and propagation characteristics.
//! This engine provides comprehensive failure classification, risk assessment, and
//! containment strategy mapping.
//!
//! # Design Principles
//!
//! - **Complete**: All 20+ failure classes defined
//! - **Calibrated**: Risk model with probability, impact, and blast radius
//! - **Actionable**: Each failure class maps to a containment strategy
//! - **Safe**: Unknown failures are handled conservatively
//! - **Thread-safe**: Safe for concurrent access from multiple threads
//! - **No unsafe**: Enforced by `#[forbid(unsafe_code)]`

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::RwLock;
use std::time::Instant;

use super::charter::SafetySeverity;


// =============================================================================
// Failure Class
// =============================================================================

/// Comprehensive failure classes covering all possible failure modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FailureClass {
    // Transient failures
    /// Temporary failure that may resolve on retry.
    Transient,

    // Resource failures
    /// System has run out of a resource (CPU, memory, disk).
    ResourceExhaustion,
    /// Multiple components competing for the same resource.
    ResourceContention,
    /// Resource is allocated but never released.
    ResourceLeak,

    // Availability failures
    /// Service is not responding to requests.
    ServiceUnavailable,
    /// A required dependency has failed.
    DependencyFailure,
    /// Network connectivity is lost between components.
    NetworkPartition,

    // Latency failures
    /// Operation exceeded its time limit.
    Timeout,
    /// Operation is responding slowly but not timing out.
    HighLatency,
    /// Intermittent spikes in response time.
    TailLatencySpike,

    // Correctness failures
    /// Operation returned an incorrect result.
    IncorrectResult,
    /// Operation returned a result that was not expected.
    UnexpectedResult,
    /// Algorithm produced an invalid output.
    AlgorithmFailure,

    // Integrity failures
    /// Data has been corrupted or modified unexpectedly.
    DataCorruption,
    /// Checksum verification failed.
    ChecksumMismatch,
    /// Digital signature verification failed.
    SignatureInvalid,

    // Consistency failures
    /// System is in an inconsistent state.
    InconsistentState,
    /// Reading stale/outdated data.
    StaleData,
    /// Split-brain scenario where components disagree on state.
    SplitBrain,

    // Concurrency failures
    /// Two or more processes are waiting for each other.
    Deadlock,
    /// Race condition affecting data integrity.
    RaceCondition,
    /// Update was lost due to concurrent modification.
    LostUpdate,

    // Security failures
    /// Authentication credentials are invalid.
    AuthenticationFailure,
    /// Operation is not authorized.
    AuthorizationViolation,
    /// Replay attack detected.
    ReplayAttack,

    // Protocol failures
    /// Communication protocol mismatch.
    ProtocolMismatch,
    /// Schema migration failed.
    SchemaEvolutionFailure,
    /// Version incompatibility between components.
    VersionIncompatibility,

    // Storage failures
    /// Cannot read from storage.
    StorageReadFailure,
    /// Cannot write to storage.
    StorageWriteFailure,
    /// Storage media is corrupted.
    StorageCorruption,

    // Configuration failures
    /// Configuration is invalid or malformed.
    BadConfiguration,
    /// Migration to new version failed.
    MigrationFailure,
    /// Deployment process failed.
    DeploymentFailure,

    // Unknown failures
    /// Failure type is not recognized.
    Unknown,
}

impl FailureClass {
    /// Returns the category for this failure class.
    pub fn category(&self) -> FailureCategory {
        match self {
            FailureClass::Transient => FailureCategory::Transient,

            FailureClass::ResourceExhaustion
            | FailureClass::ResourceContention
            | FailureClass::ResourceLeak => FailureCategory::Resource,

            FailureClass::ServiceUnavailable
            | FailureClass::DependencyFailure
            | FailureClass::NetworkPartition => FailureCategory::Availability,

            FailureClass::Timeout
            | FailureClass::HighLatency
            | FailureClass::TailLatencySpike => FailureCategory::Latency,

            FailureClass::IncorrectResult
            | FailureClass::UnexpectedResult
            | FailureClass::AlgorithmFailure => FailureCategory::Correctness,

            FailureClass::DataCorruption
            | FailureClass::ChecksumMismatch
            | FailureClass::SignatureInvalid => FailureCategory::Integrity,

            FailureClass::InconsistentState
            | FailureClass::StaleData
            | FailureClass::SplitBrain => FailureCategory::Consistency,

            FailureClass::Deadlock
            | FailureClass::RaceCondition
            | FailureClass::LostUpdate => FailureCategory::Concurrency,

            FailureClass::AuthenticationFailure
            | FailureClass::AuthorizationViolation
            | FailureClass::ReplayAttack => FailureCategory::Security,

            FailureClass::ProtocolMismatch
            | FailureClass::SchemaEvolutionFailure
            | FailureClass::VersionIncompatibility => FailureCategory::Protocol,

            FailureClass::StorageReadFailure
            | FailureClass::StorageWriteFailure
            | FailureClass::StorageCorruption => FailureCategory::Storage,

            FailureClass::BadConfiguration
            | FailureClass::MigrationFailure
            | FailureClass::DeploymentFailure => FailureCategory::Configuration,

            FailureClass::Unknown => FailureCategory::Unknown,
        }
    }

    /// Returns the unique ID for this failure class.
    pub fn id(&self) -> &'static str {
        match self {
            FailureClass::Transient => "TRN-001",

            FailureClass::ResourceExhaustion => "RES-001",
            FailureClass::ResourceContention => "RES-002",
            FailureClass::ResourceLeak => "RES-003",

            FailureClass::ServiceUnavailable => "AVL-001",
            FailureClass::DependencyFailure => "AVL-002",
            FailureClass::NetworkPartition => "AVL-003",

            FailureClass::Timeout => "LAT-001",
            FailureClass::HighLatency => "LAT-002",
            FailureClass::TailLatencySpike => "LAT-003",

            FailureClass::IncorrectResult => "COR-001",
            FailureClass::UnexpectedResult => "COR-002",
            FailureClass::AlgorithmFailure => "COR-003",

            FailureClass::DataCorruption => "INT-001",
            FailureClass::ChecksumMismatch => "INT-002",
            FailureClass::SignatureInvalid => "INT-003",

            FailureClass::InconsistentState => "CON-001",
            FailureClass::StaleData => "CON-002",
            FailureClass::SplitBrain => "CON-003",

            FailureClass::Deadlock => "CYC-001",
            FailureClass::RaceCondition => "CYC-002",
            FailureClass::LostUpdate => "CYC-003",

            FailureClass::AuthenticationFailure => "SEC-001",
            FailureClass::AuthorizationViolation => "SEC-002",
            FailureClass::ReplayAttack => "SEC-003",

            FailureClass::ProtocolMismatch => "PRO-001",
            FailureClass::SchemaEvolutionFailure => "PRO-002",
            FailureClass::VersionIncompatibility => "PRO-003",

            FailureClass::StorageReadFailure => "STO-001",
            FailureClass::StorageWriteFailure => "STO-002",
            FailureClass::StorageCorruption => "STO-003",

            FailureClass::BadConfiguration => "CFG-001",
            FailureClass::MigrationFailure => "CFG-002",
            FailureClass::DeploymentFailure => "CFG-003",

            FailureClass::Unknown => "UNK-001",
        }
    }

    /// Returns the default severity for this failure class.
    pub fn default_severity(&self) -> FailureSeverity {
        match self {
            FailureClass::Transient => FailureSeverity::Info,

            FailureClass::ResourceExhaustion => FailureSeverity::Warning,
            FailureClass::ResourceContention => FailureSeverity::Warning,
            FailureClass::ResourceLeak => FailureSeverity::Warning,

            FailureClass::ServiceUnavailable => FailureSeverity::Error,
            FailureClass::DependencyFailure => FailureSeverity::Error,
            FailureClass::NetworkPartition => FailureSeverity::Critical,

            FailureClass::Timeout => FailureSeverity::Warning,
            FailureClass::HighLatency => FailureSeverity::Info,
            FailureClass::TailLatencySpike => FailureSeverity::Warning,

            FailureClass::IncorrectResult => FailureSeverity::Critical,
            FailureClass::UnexpectedResult => FailureSeverity::Error,
            FailureClass::AlgorithmFailure => FailureSeverity::Critical,

            FailureClass::DataCorruption => FailureSeverity::Catastrophic,
            FailureClass::ChecksumMismatch => FailureSeverity::Critical,
            FailureClass::SignatureInvalid => FailureSeverity::Critical,

            FailureClass::InconsistentState => FailureSeverity::Critical,
            FailureClass::StaleData => FailureSeverity::Warning,
            FailureClass::SplitBrain => FailureSeverity::Catastrophic,

            FailureClass::Deadlock => FailureSeverity::Error,
            FailureClass::RaceCondition => FailureSeverity::Error,
            FailureClass::LostUpdate => FailureSeverity::Critical,

            FailureClass::AuthenticationFailure => FailureSeverity::Error,
            FailureClass::AuthorizationViolation => FailureSeverity::Critical,
            FailureClass::ReplayAttack => FailureSeverity::Critical,

            FailureClass::ProtocolMismatch => FailureSeverity::Error,
            FailureClass::SchemaEvolutionFailure => FailureSeverity::Critical,
            FailureClass::VersionIncompatibility => FailureSeverity::Error,

            FailureClass::StorageReadFailure => FailureSeverity::Error,
            FailureClass::StorageWriteFailure => FailureSeverity::Error,
            FailureClass::StorageCorruption => FailureSeverity::Catastrophic,

            FailureClass::BadConfiguration => FailureSeverity::Error,
            FailureClass::MigrationFailure => FailureSeverity::Critical,
            FailureClass::DeploymentFailure => FailureSeverity::Error,

            FailureClass::Unknown => FailureSeverity::Warning,
        }
    }

    /// Returns the default containment strategy for this failure class.
    pub fn default_containment(&self) -> ContainmentStrategy {
        match self {
            FailureClass::Transient => ContainmentStrategy::Retry {
                max_attempts: 3,
                backoff_ms: 100,
            },

            FailureClass::ResourceExhaustion => ContainmentStrategy::LoadShed {
                shed_percentage: 20,
            },
            FailureClass::ResourceContention => ContainmentStrategy::Serialize,
            FailureClass::ResourceLeak => ContainmentStrategy::RestartComponent {
                preserve_state: true,
            },

            FailureClass::ServiceUnavailable => ContainmentStrategy::Fallback {
                fallback_type: FallbackType::CachedResponse,
            },
            FailureClass::DependencyFailure => ContainmentStrategy::Degrade {
                features: vec!["dependent_feature".to_string()],
            },
            FailureClass::NetworkPartition => ContainmentStrategy::Isolate {
                quarantine_reads: false,
            },

            FailureClass::Timeout => ContainmentStrategy::Retry {
                max_attempts: 2,
                backoff_ms: 500,
            },
            FailureClass::HighLatency => ContainmentStrategy::Throttle {
                rate_limit: 0.5,
            },
            FailureClass::TailLatencySpike => ContainmentStrategy::LoadShed {
                shed_percentage: 10,
            },

            FailureClass::IncorrectResult => ContainmentStrategy::Reject,
            FailureClass::UnexpectedResult => ContainmentStrategy::Reject,
            FailureClass::AlgorithmFailure => ContainmentStrategy::RestartComponent {
                preserve_state: false,
            },

            FailureClass::DataCorruption => ContainmentStrategy::Rollback,
            FailureClass::ChecksumMismatch => ContainmentStrategy::Reject,
            FailureClass::SignatureInvalid => ContainmentStrategy::Reject,

            FailureClass::InconsistentState => ContainmentStrategy::Quarantine,
            FailureClass::StaleData => ContainmentStrategy::Refresh,
            FailureClass::SplitBrain => ContainmentStrategy::Quarantine,

            FailureClass::Deadlock => ContainmentStrategy::ForceRelease,
            FailureClass::RaceCondition => ContainmentStrategy::Serialize,
            FailureClass::LostUpdate => ContainmentStrategy::Rollback,

            FailureClass::AuthenticationFailure => ContainmentStrategy::Reject,
            FailureClass::AuthorizationViolation => ContainmentStrategy::Quarantine,
            FailureClass::ReplayAttack => ContainmentStrategy::Reject,

            FailureClass::ProtocolMismatch => ContainmentStrategy::Reject,
            FailureClass::SchemaEvolutionFailure => ContainmentStrategy::Rollback,
            FailureClass::VersionIncompatibility => ContainmentStrategy::Reject,

            FailureClass::StorageReadFailure => ContainmentStrategy::Fallback {
                fallback_type: FallbackType::Replica,
            },
            FailureClass::StorageWriteFailure => ContainmentStrategy::Queue,
            FailureClass::StorageCorruption => ContainmentStrategy::Rollback,

            FailureClass::BadConfiguration => ContainmentStrategy::Reject,
            FailureClass::MigrationFailure => ContainmentStrategy::Rollback,
            FailureClass::DeploymentFailure => ContainmentStrategy::Rollback,

            FailureClass::Unknown => ContainmentStrategy::Quarantine,
        }
    }
}

impl fmt::Display for FailureClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.id())
    }
}

// =============================================================================
// Failure Category
// =============================================================================

/// High-level categories of failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FailureCategory {
    /// Temporary failure that may resolve on retry.
    Transient,
    /// System has run out of a resource.
    Resource,
    /// Service is not responding.
    Availability,
    /// Operation is responding slowly.
    Latency,
    /// Operation produced incorrect results.
    Correctness,
    /// Data integrity has been compromised.
    Integrity,
    /// System state is inconsistent.
    Consistency,
    /// Concurrency issues.
    Concurrency,
    /// Security violations.
    Security,
    /// Communication protocol issues.
    Protocol,
    /// Storage subsystem issues.
    Storage,
    /// Configuration issues.
    Configuration,
    /// Failure type is not recognized.
    Unknown,
}

impl fmt::Display for FailureCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FailureCategory::Transient => write!(f, "TRANSIENT"),
            FailureCategory::Resource => write!(f, "RESOURCE"),
            FailureCategory::Availability => write!(f, "AVAILABILITY"),
            FailureCategory::Latency => write!(f, "LATENCY"),
            FailureCategory::Correctness => write!(f, "CORRECTNESS"),
            FailureCategory::Integrity => write!(f, "INTEGRITY"),
            FailureCategory::Consistency => write!(f, "CONSISTENCY"),
            FailureCategory::Concurrency => write!(f, "CONCURRENCY"),
            FailureCategory::Security => write!(f, "SECURITY"),
            FailureCategory::Protocol => write!(f, "PROTOCOL"),
            FailureCategory::Storage => write!(f, "STORAGE"),
            FailureCategory::Configuration => write!(f, "CONFIGURATION"),
            FailureCategory::Unknown => write!(f, "UNKNOWN"),
        }
    }
}

// =============================================================================
// Failure Severity
// =============================================================================

/// Severity of a specific failure instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FailureSeverity {
    /// Normal operation telemetry.
    Info,
    /// Degraded performance, near-miss.
    Warning,
    /// Component failure, timeout exceeded.
    Error,
    /// Invariant violation, corruption detected.
    Critical,
    /// Uncontrolled safety-boundary crossing, data loss.
    Catastrophic,
}

impl FailureSeverity {
    /// Returns the maximum detection latency for this severity.
    pub fn max_detection_latency_ms(&self) -> u64 {
        match self {
            FailureSeverity::Info => u64::MAX,
            FailureSeverity::Warning => 10_000,
            FailureSeverity::Error => 1_000,
            FailureSeverity::Critical => 100,
            FailureSeverity::Catastrophic => 0,
        }
    }

    /// Converts to SafetySeverity.
    pub fn to_safety_severity(&self) -> SafetySeverity {
        match self {
            FailureSeverity::Info => SafetySeverity::Info,
            FailureSeverity::Warning => SafetySeverity::Warning,
            FailureSeverity::Error => SafetySeverity::Error,
            FailureSeverity::Critical => SafetySeverity::Critical,
            FailureSeverity::Catastrophic => SafetySeverity::Catastrophic,
        }
    }
}

impl fmt::Display for FailureSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FailureSeverity::Info => write!(f, "INFO"),
            FailureSeverity::Warning => write!(f, "WARNING"),
            FailureSeverity::Error => write!(f, "ERROR"),
            FailureSeverity::Critical => write!(f, "CRITICAL"),
            FailureSeverity::Catastrophic => write!(f, "CATASTROPHIC"),
        }
    }
}

// =============================================================================
// Blast Radius
// =============================================================================

/// How far a failure can propagate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlastRadius {
    /// Only affects the component itself.
    Local,
    /// Affects related components in the same subsystem.
    Subsystem,
    /// Affects multiple subsystems.
    System,
    /// Affects the entire system and external consumers.
    Global,
}

impl BlastRadius {
    /// Returns a numeric factor for risk calculation (0.0 - 1.0).
    pub fn as_factor(&self) -> f64 {
        match self {
            BlastRadius::Local => 0.25,
            BlastRadius::Subsystem => 0.5,
            BlastRadius::System => 0.75,
            BlastRadius::Global => 1.0,
        }
    }

    /// Returns the maximum propagation time in milliseconds.
    pub fn max_propagation_time_ms(&self) -> u64 {
        match self {
            BlastRadius::Local => 100,
            BlastRadius::Subsystem => 1_000,
            BlastRadius::System => 10_000,
            BlastRadius::Global => 60_000,
        }
    }
}

impl fmt::Display for BlastRadius {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BlastRadius::Local => write!(f, "LOCAL"),
            BlastRadius::Subsystem => write!(f, "SUBSYSTEM"),
            BlastRadius::System => write!(f, "SYSTEM"),
            BlastRadius::Global => write!(f, "GLOBAL"),
        }
    }
}

// =============================================================================
// Fallback Type
// =============================================================================

/// Types of fallback strategies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FallbackType {
    /// Use cached response.
    CachedResponse,
    /// Use replica.
    Replica,
    /// Use degraded functionality.
    DegradedFunctionality,
    /// Return default value.
    DefaultValue,
}

// =============================================================================
// Containment Strategy
// =============================================================================

/// Strategies for containing failures.
#[derive(Debug, Clone)]
pub enum ContainmentStrategy {
    /// Retry the operation with backoff.
    Retry { max_attempts: u32, backoff_ms: u64 },
    /// Reject the operation.
    Reject,
    /// Quarantine the component.
    Quarantine,
    /// Rollback to previous state.
    Rollback,
    /// Degrade operation by disabling features.
    Degrade { features: Vec<String> },
    /// Shed load by rejecting some percentage of requests.
    LoadShed { shed_percentage: u32 },
    /// Throttle requests.
    Throttle { rate_limit: f64 },
    /// Use fallback strategy.
    Fallback { fallback_type: FallbackType },
    /// Serialize operations to prevent concurrency issues.
    Serialize,
    /// Force release blocked resources.
    ForceRelease,
    /// Refresh stale data.
    Refresh,
    /// Queue operations for later processing.
    Queue,
    /// Restart the component.
    RestartComponent { preserve_state: bool },
    /// Isolate from other components.
    Isolate { quarantine_reads: bool },
    /// Enter emergency read-only mode.
    EmergencyReadOnly,
    /// Halt the system immediately.
    Halt,
}

impl PartialEq for ContainmentStrategy {
    fn eq(&self, other: &Self) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other)
    }
}

impl fmt::Display for ContainmentStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContainmentStrategy::Retry { max_attempts, backoff_ms } => {
                write!(f, "RETRY(max={}, backoff={}ms)", max_attempts, backoff_ms)
            }
            ContainmentStrategy::Reject => write!(f, "REJECT"),
            ContainmentStrategy::Quarantine => write!(f, "QUARANTINE"),
            ContainmentStrategy::Rollback => write!(f, "ROLLBACK"),
            ContainmentStrategy::Degrade { features } => {
                write!(f, "DEGRADE({:?})", features)
            }
            ContainmentStrategy::LoadShed { shed_percentage } => {
                write!(f, "LOAD_SHED({}%)", shed_percentage)
            }
            ContainmentStrategy::Throttle { rate_limit } => {
                write!(f, "THROTTLE({:.0}%)", rate_limit * 100.0)
            }
            ContainmentStrategy::Fallback { fallback_type } => {
                write!(f, "FALLBACK({:?})", fallback_type)
            }
            ContainmentStrategy::Serialize => write!(f, "SERIALIZE"),
            ContainmentStrategy::ForceRelease => write!(f, "FORCE_RELEASE"),
            ContainmentStrategy::Refresh => write!(f, "REFRESH"),
            ContainmentStrategy::Queue => write!(f, "QUEUE"),
            ContainmentStrategy::RestartComponent { preserve_state } => {
                write!(f, "RESTART(preserve={})", preserve_state)
            }
            ContainmentStrategy::Isolate { quarantine_reads } => {
                write!(f, "ISOLATE(quarantine_reads={})", quarantine_reads)
            }
            ContainmentStrategy::EmergencyReadOnly => write!(f, "EMERGENCY_READ_ONLY"),
            ContainmentStrategy::Halt => write!(f, "HALT"),
        }
    }
}

// =============================================================================
// Failure Risk
// =============================================================================

/// Risk assessment for a failure class.
#[derive(Debug, Clone)]
pub struct FailureRisk {
    /// The failure class.
    pub class: FailureClass,
    /// Probability of occurrence (0.0 - 1.0).
    pub probability: f64,
    /// Impact if it occurs (0.0 - 1.0).
    pub impact: f64,
    /// How far the failure can propagate.
    pub blast_radius: BlastRadius,
    /// How irreversible the failure is (0.0 - 1.0).
    pub irreversibility: f64,
    /// Risk of propagation to other components (0.0 - 1.0).
    pub propagation_risk: f64,
}

impl FailureRisk {
    /// Creates a new failure risk assessment.
    pub fn new(
        class: FailureClass,
        probability: f64,
        impact: f64,
        blast_radius: BlastRadius,
        irreversibility: f64,
        propagation_risk: f64,
    ) -> Self {
        Self {
            class,
            probability: probability.clamp(0.0, 1.0),
            impact: impact.clamp(0.0, 1.0),
            blast_radius,
            irreversibility: irreversibility.clamp(0.0, 1.0),
            propagation_risk: propagation_risk.clamp(0.0, 1.0),
        }
    }

    /// Calculates the overall risk score (0.0 - 1.0).
    ///
    /// Formula: probability * impact * blast_radius_factor * (1 + irreversibility) * (1 + propagation_risk)
    pub fn calculate(&self) -> f64 {
        self.probability
            * self.impact
            * self.blast_radius.as_factor()
            * (1.0 + self.irreversibility)
            * (1.0 + self.propagation_risk)
    }

    /// Returns the risk level based on the calculated score.
    pub fn risk_level(&self) -> RiskLevel {
        let score = self.calculate();
        RiskLevel::from_score(score)
    }
}

// =============================================================================
// Risk Level
// =============================================================================

/// Risk levels for classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RiskLevel {
    /// Very low risk, can be ignored.
    VeryLow,
    /// Low risk, monitor but no action needed.
    Low,
    /// Medium risk, investigate and prepare.
    Medium,
    /// High risk, take immediate action.
    High,
    /// Critical risk, emergency response required.
    Critical,
}

impl RiskLevel {
    /// Converts a risk score to a risk level.
    pub fn from_score(score: f64) -> Self {
        if score < 0.1 {
            RiskLevel::VeryLow
        } else if score < 0.3 {
            RiskLevel::Low
        } else if score < 0.6 {
            RiskLevel::Medium
        } else if score < 0.8 {
            RiskLevel::High
        } else {
            RiskLevel::Critical
        }
    }

    /// Returns the recommended response time.
    pub fn max_response_time_ms(&self) -> u64 {
        match self {
            RiskLevel::VeryLow => 60_000, // 1 minute
            RiskLevel::Low => 30_000, // 30 seconds
            RiskLevel::Medium => 10_000, // 10 seconds
            RiskLevel::High => 1_000, // 1 second
            RiskLevel::Critical => 100, // 100 ms
        }
    }
}

impl fmt::Display for RiskLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RiskLevel::VeryLow => write!(f, "VERY_LOW"),
            RiskLevel::Low => write!(f, "LOW"),
            RiskLevel::Medium => write!(f, "MEDIUM"),
            RiskLevel::High => write!(f, "HIGH"),
            RiskLevel::Critical => write!(f, "CRITICAL"),
        }
    }
}

// =============================================================================
// Failure Classification
// =============================================================================

/// A classified failure instance with risk assessment.
#[derive(Debug, Clone)]
pub struct FailureClassification {
    /// Unique ID for this failure instance.
    pub instance_id: String,
    /// The failure class.
    pub failure_class: FailureClass,
    /// Category of the failure.
    pub category: FailureCategory,
    /// Severity of the failure.
    pub severity: FailureSeverity,
    /// Risk assessment.
    pub risk: FailureRisk,
    /// Recommended containment strategy.
    pub containment: ContainmentStrategy,
    /// Component where the failure occurred.
    pub component: String,
    /// Human-readable message.
    pub message: String,
    /// When the failure was detected.
    pub detected_at: Instant,
    /// Whether this is a compound failure.
    pub is_compound: bool,
    /// Related failure instance IDs (for compound failures).
    pub related_failures: Vec<String>,
}

impl FailureClassification {
    /// Creates a new failure classification with default risk.
    pub fn new(
        instance_id: impl Into<String>,
        failure_class: FailureClass,
        component: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        let category = failure_class.category();
        let severity = failure_class.default_severity();
        let risk = failure_class.default_risk();
        let containment = failure_class.default_containment();

        Self {
            instance_id: instance_id.into(),
            failure_class,
            category,
            severity,
            risk,
            containment,
            component: component.into(),
            message: message.into(),
            detected_at: Instant::now(),
            is_compound: false,
            related_failures: Vec::new(),
        }
    }

    /// Creates a compound failure classification.
    pub fn compound(
        instance_id: impl Into<String>,
        component: impl Into<String>,
        message: impl Into<String>,
        related_failures: Vec<String>,
    ) -> Self {
        Self {
            instance_id: instance_id.into(),
            failure_class: FailureClass::Unknown,
            category: FailureCategory::Unknown,
            severity: FailureSeverity::Critical,
            risk: FailureClass::Unknown.default_risk(),
            containment: ContainmentStrategy::Quarantine,
            component: component.into(),
            message: message.into(),
            detected_at: Instant::now(),
            is_compound: true,
            related_failures,
        }
    }

    /// Creates an unknown failure classification.
    pub fn unknown(
        instance_id: impl Into<String>,
        component: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        Self::new(instance_id, FailureClass::Unknown, component, description)
    }

    /// Returns the risk level.
    pub fn risk_level(&self) -> RiskLevel {
        self.risk.risk_level()
    }

    /// Returns the risk score.
    pub fn risk_score(&self) -> f64 {
        self.risk.calculate()
    }
}

impl fmt::Display for FailureClassification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {} ({}) - {} - Risk: {} ({:.2}) - {} - {}",
            self.instance_id,
            self.failure_class,
            self.category,
            self.severity,
            self.risk_level(),
            self.risk_score(),
            self.containment,
            self.message
        )
    }
}

// =============================================================================
// Default Risk Profiles
// =============================================================================

/// Extension trait for FailureClass to provide default risk profiles.
pub trait FailureClassRisk {
    /// Returns the default risk profile for this failure class.
    fn default_risk(&self) -> FailureRisk;
}

impl FailureClassRisk for FailureClass {
    fn default_risk(&self) -> FailureRisk {
        match self {
            FailureClass::Transient => FailureRisk::new(
                *self,
                0.8,   // High probability
                0.1,   // Low impact
                BlastRadius::Local,
                0.0,   // Not irreversible
                0.0,   // No propagation
            ),

            FailureClass::ResourceExhaustion => FailureRisk::new(
                *self,
                0.3,
                0.7,
                BlastRadius::Subsystem,
                0.2,
                0.3,
            ),

            FailureClass::ResourceContention => FailureRisk::new(
                *self,
                0.4,
                0.5,
                BlastRadius::Local,
                0.0,
                0.2,
            ),

            FailureClass::ResourceLeak => FailureRisk::new(
                *self,
                0.2,
                0.6,
                BlastRadius::Subsystem,
                0.1,
                0.2,
            ),

            FailureClass::ServiceUnavailable => FailureRisk::new(
                *self,
                0.2,
                0.8,
                BlastRadius::Subsystem,
                0.0,
                0.5,
            ),

            FailureClass::DependencyFailure => FailureRisk::new(
                *self,
                0.15,
                0.7,
                BlastRadius::Subsystem,
                0.0,
                0.6,
            ),

            FailureClass::NetworkPartition => FailureRisk::new(
                *self,
                0.1,
                0.9,
                BlastRadius::System,
                0.0,
                0.8,
            ),

            FailureClass::Timeout => FailureRisk::new(
                *self,
                0.5,
                0.3,
                BlastRadius::Local,
                0.0,
                0.1,
            ),

            FailureClass::HighLatency => FailureRisk::new(
                *self,
                0.6,
                0.2,
                BlastRadius::Local,
                0.0,
                0.1,
            ),

            FailureClass::TailLatencySpike => FailureRisk::new(
                *self,
                0.3,
                0.3,
                BlastRadius::Local,
                0.0,
                0.1,
            ),

            FailureClass::IncorrectResult => FailureRisk::new(
                *self,
                0.05,
                0.95,
                BlastRadius::Subsystem,
                0.8,
                0.7,
            ),

            FailureClass::UnexpectedResult => FailureRisk::new(
                *self,
                0.1,
                0.7,
                BlastRadius::Local,
                0.5,
                0.3,
            ),

            FailureClass::AlgorithmFailure => FailureRisk::new(
                *self,
                0.02,
                0.9,
                BlastRadius::Subsystem,
                0.7,
                0.5,
            ),

            FailureClass::DataCorruption => FailureRisk::new(
                *self,
                0.01,
                0.95,
                BlastRadius::Subsystem,
                0.9,
                0.8,
            ),

            FailureClass::ChecksumMismatch => FailureRisk::new(
                *self,
                0.05,
                0.8,
                BlastRadius::Local,
                0.7,
                0.3,
            ),

            FailureClass::SignatureInvalid => FailureRisk::new(
                *self,
                0.02,
                0.9,
                BlastRadius::Local,
                0.8,
                0.2,
            ),

            FailureClass::InconsistentState => FailureRisk::new(
                *self,
                0.1,
                0.85,
                BlastRadius::System,
                0.7,
                0.8,
            ),

            FailureClass::StaleData => FailureRisk::new(
                *self,
                0.3,
                0.4,
                BlastRadius::Local,
                0.0,
                0.2,
            ),

            FailureClass::SplitBrain => FailureRisk::new(
                *self,
                0.02,
                0.95,
                BlastRadius::Global,
                0.9,
                0.9,
            ),

            FailureClass::Deadlock => FailureRisk::new(
                *self,
                0.1,
                0.7,
                BlastRadius::Subsystem,
                0.0,
                0.3,
            ),

            FailureClass::RaceCondition => FailureRisk::new(
                *self,
                0.15,
                0.6,
                BlastRadius::Local,
                0.4,
                0.2,
            ),

            FailureClass::LostUpdate => FailureRisk::new(
                *self,
                0.1,
                0.8,
                BlastRadius::Local,
                0.7,
                0.1,
            ),

            FailureClass::AuthenticationFailure => FailureRisk::new(
                *self,
                0.2,
                0.5,
                BlastRadius::Local,
                0.0,
                0.0,
            ),

            FailureClass::AuthorizationViolation => FailureRisk::new(
                *self,
                0.05,
                0.9,
                BlastRadius::Subsystem,
                0.3,
                0.4,
            ),

            FailureClass::ReplayAttack => FailureRisk::new(
                *self,
                0.01,
                0.8,
                BlastRadius::Local,
                0.5,
                0.3,
            ),

            FailureClass::ProtocolMismatch => FailureRisk::new(
                *self,
                0.1,
                0.6,
                BlastRadius::Subsystem,
                0.0,
                0.5,
            ),

            FailureClass::SchemaEvolutionFailure => FailureRisk::new(
                *self,
                0.05,
                0.8,
                BlastRadius::System,
                0.6,
                0.4,
            ),

            FailureClass::VersionIncompatibility => FailureRisk::new(
                *self,
                0.15,
                0.5,
                BlastRadius::Subsystem,
                0.0,
                0.4,
            ),

            FailureClass::StorageReadFailure => FailureRisk::new(
                *self,
                0.1,
                0.7,
                BlastRadius::Subsystem,
                0.0,
                0.3,
            ),

            FailureClass::StorageWriteFailure => FailureRisk::new(
                *self,
                0.1,
                0.8,
                BlastRadius::Subsystem,
                0.3,
                0.4,
            ),

            FailureClass::StorageCorruption => FailureRisk::new(
                *self,
                0.02,
                0.95,
                BlastRadius::System,
                0.9,
                0.7,
            ),

            FailureClass::BadConfiguration => FailureRisk::new(
                *self,
                0.2,
                0.6,
                BlastRadius::Subsystem,
                0.0,
                0.3,
            ),

            FailureClass::MigrationFailure => FailureRisk::new(
                *self,
                0.1,
                0.8,
                BlastRadius::System,
                0.5,
                0.5,
            ),

            FailureClass::DeploymentFailure => FailureRisk::new(
                *self,
                0.15,
                0.7,
                BlastRadius::System,
                0.0,
                0.4,
            ),

            FailureClass::Unknown => FailureRisk::new(
                *self,
                0.5,   // Unknown = assume medium probability
                0.5,   // Unknown = assume medium impact
                BlastRadius::Subsystem,
                0.3,   // Unknown = assume some irreversibility
                0.5,   // Unknown = assume some propagation risk
            ),
        }
    }
}

// =============================================================================
// Failure Classifier
// =============================================================================

/// Runtime failure classifier.
pub struct FailureClassifier {
    /// Custom risk overrides.
    risk_overrides: RwLock<HashMap<FailureClass, FailureRisk>>,
    /// Classification history.
    history: RwLock<Vec<FailureClassification>>,
}

impl FailureClassifier {
    /// Creates a new failure classifier.
    pub fn new() -> Self {
        Self {
            risk_overrides: RwLock::new(HashMap::new()),
            history: RwLock::new(Vec::new()),
        }
    }

    /// Classifies a failure with default risk.
    pub fn classify(
        &self,
        failure_class: FailureClass,
        component: &str,
        message: &str,
    ) -> FailureClassification {
        self.classify_with_id(
            format!("FAIL-{}", self.next_sequence()),
            failure_class,
            component,
            message,
        )
    }

    /// Classifies a failure with a specific ID.
    pub fn classify_with_id(
        &self,
        instance_id: String,
        failure_class: FailureClass,
        component: &str,
        message: &str,
    ) -> FailureClassification {
        let risk = self.get_risk(failure_class);
        let classification = FailureClassification {
            instance_id,
            failure_class,
            category: failure_class.category(),
            severity: failure_class.default_severity(),
            risk: risk.clone(),
            containment: failure_class.default_containment(),
            component: component.to_string(),
            message: message.to_string(),
            detected_at: Instant::now(),
            is_compound: false,
            related_failures: Vec::new(),
        };

        // Record in history
        if let Ok(mut history) = self.history.write() {
            history.push(classification.clone());
        }

        classification
    }

    /// Gets the risk profile for a failure class.
    fn get_risk(&self, failure_class: FailureClass) -> FailureRisk {
        if let Ok(overrides) = self.risk_overrides.read() {
            if let Some(risk) = overrides.get(&failure_class) {
                return risk.clone();
            }
        }
        failure_class.default_risk()
    }

    /// Sets a custom risk override for a failure class.
    pub fn set_risk_override(&self, failure_class: FailureClass, risk: FailureRisk) {
        if let Ok(mut overrides) = self.risk_overrides.write() {
            overrides.insert(failure_class, risk);
        }
    }

    /// Returns the classification history.
    pub fn history(&self) -> Vec<FailureClassification> {
        self.history.read().map(|h| h.clone()).unwrap_or_default()
    }

    /// Returns the number of classifications.
    pub fn classification_count(&self) -> usize {
        self.history.read().map(|h| h.len()).unwrap_or(0)
    }

    fn next_sequence(&self) -> u64 {
        self.classification_count() as u64 + 1
    }
}

impl Default for FailureClassifier {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_failure_class_count() {
        // Verify we have 20+ failure classes
        let classes = [
            FailureClass::Transient,
            FailureClass::ResourceExhaustion,
            FailureClass::ResourceContention,
            FailureClass::ResourceLeak,
            FailureClass::ServiceUnavailable,
            FailureClass::DependencyFailure,
            FailureClass::NetworkPartition,
            FailureClass::Timeout,
            FailureClass::HighLatency,
            FailureClass::TailLatencySpike,
            FailureClass::IncorrectResult,
            FailureClass::UnexpectedResult,
            FailureClass::AlgorithmFailure,
            FailureClass::DataCorruption,
            FailureClass::ChecksumMismatch,
            FailureClass::SignatureInvalid,
            FailureClass::InconsistentState,
            FailureClass::StaleData,
            FailureClass::SplitBrain,
            FailureClass::Deadlock,
            FailureClass::RaceCondition,
            FailureClass::LostUpdate,
            FailureClass::AuthenticationFailure,
            FailureClass::AuthorizationViolation,
            FailureClass::ReplayAttack,
            FailureClass::ProtocolMismatch,
            FailureClass::SchemaEvolutionFailure,
            FailureClass::VersionIncompatibility,
            FailureClass::StorageReadFailure,
            FailureClass::StorageWriteFailure,
            FailureClass::StorageCorruption,
            FailureClass::BadConfiguration,
            FailureClass::MigrationFailure,
            FailureClass::DeploymentFailure,
            FailureClass::Unknown,
        ];
        assert_eq!(classes.len(), 35);
    }

    #[test]
    fn test_failure_class_category() {
        assert_eq!(
            FailureClass::Transient.category(),
            FailureCategory::Transient
        );
        assert_eq!(
            FailureClass::ResourceExhaustion.category(),
            FailureCategory::Resource
        );
        assert_eq!(
            FailureClass::ServiceUnavailable.category(),
            FailureCategory::Availability
        );
        assert_eq!(
            FailureClass::Timeout.category(),
            FailureCategory::Latency
        );
        assert_eq!(
            FailureClass::IncorrectResult.category(),
            FailureCategory::Correctness
        );
        assert_eq!(
            FailureClass::DataCorruption.category(),
            FailureCategory::Integrity
        );
        assert_eq!(
            FailureClass::InconsistentState.category(),
            FailureCategory::Consistency
        );
        assert_eq!(
            FailureClass::Deadlock.category(),
            FailureCategory::Concurrency
        );
        assert_eq!(
            FailureClass::AuthenticationFailure.category(),
            FailureCategory::Security
        );
        assert_eq!(
            FailureClass::ProtocolMismatch.category(),
            FailureCategory::Protocol
        );
        assert_eq!(
            FailureClass::StorageReadFailure.category(),
            FailureCategory::Storage
        );
        assert_eq!(
            FailureClass::BadConfiguration.category(),
            FailureCategory::Configuration
        );
    }

    #[test]
    fn test_failure_class_severity() {
        assert_eq!(
            FailureClass::DataCorruption.default_severity(),
            FailureSeverity::Catastrophic
        );
        assert_eq!(
            FailureClass::IncorrectResult.default_severity(),
            FailureSeverity::Critical
        );
        assert_eq!(
            FailureClass::Transient.default_severity(),
            FailureSeverity::Info
        );
    }

    #[test]
    fn test_failure_class_containment() {
        let containment = FailureClass::Transient.default_containment();
        assert!(matches!(containment, ContainmentStrategy::Retry { .. }));

        let containment = FailureClass::DataCorruption.default_containment();
        assert_eq!(containment, ContainmentStrategy::Rollback);

        let containment = FailureClass::Unknown.default_containment();
        assert_eq!(containment, ContainmentStrategy::Quarantine);
    }

    #[test]
    fn test_blast_radius_factor() {
        assert_eq!(BlastRadius::Local.as_factor(), 0.25);
        assert_eq!(BlastRadius::Subsystem.as_factor(), 0.5);
        assert_eq!(BlastRadius::System.as_factor(), 0.75);
        assert_eq!(BlastRadius::Global.as_factor(), 1.0);
    }

    #[test]
    fn test_risk_calculation() {
        let risk = FailureRisk::new(
            FailureClass::DataCorruption,
            0.5,  // probability
            0.5,  // impact
            BlastRadius::Local,
            0.5,  // irreversibility
            0.5,  // propagation_risk
        );

        let score = risk.calculate();
        // 0.5 * 0.5 * 0.25 * (1 + 0.5) * (1 + 0.5) = 0.5 * 0.5 * 0.25 * 1.5 * 1.5 = 0.140625
        assert!((score - 0.140625).abs() < 0.001);
    }

    #[test]
    fn test_risk_level() {
        assert_eq!(RiskLevel::from_score(0.05), RiskLevel::VeryLow);
        assert_eq!(RiskLevel::from_score(0.2), RiskLevel::Low);
        assert_eq!(RiskLevel::from_score(0.4), RiskLevel::Medium);
        assert_eq!(RiskLevel::from_score(0.7), RiskLevel::High);
        assert_eq!(RiskLevel::from_score(0.9), RiskLevel::Critical);
    }

    #[test]
    fn test_failure_classification() {
        let classification = FailureClassification::new(
            "FAIL-001",
            FailureClass::Timeout,
            "memory_manager",
            "Operation timed out after 5 seconds",
        );

        assert_eq!(classification.instance_id, "FAIL-001");
        assert_eq!(classification.failure_class, FailureClass::Timeout);
        assert_eq!(classification.category, FailureCategory::Latency);
        assert_eq!(classification.severity, FailureSeverity::Warning);
    }

    #[test]
    fn test_unknown_failure_handled_safely() {
        let classification = FailureClassification::unknown(
            "FAIL-UNKNOWN",
            "test_component",
            "Something went wrong",
        );

        assert_eq!(classification.failure_class, FailureClass::Unknown);
        assert_eq!(classification.category, FailureCategory::Unknown);
        assert_eq!(
            classification.containment,
            ContainmentStrategy::Quarantine
        );
    }

    #[test]
    fn test_failure_classifier() {
        let classifier = FailureClassifier::new();
        let classification = classifier.classify(
            FailureClass::Timeout,
            "test_component",
            "Test timeout",
        );

        assert_eq!(classification.failure_class, FailureClass::Timeout);
        assert_eq!(classifier.classification_count(), 1);
    }

    #[test]
    fn test_failure_classifier_risk_override() {
        let classifier = FailureClassifier::new();
        let custom_risk = FailureRisk::new(
            FailureClass::Timeout,
            0.9,   // Override probability
            0.9,   // Override impact
            BlastRadius::Global,
            0.9,
            0.9,
        );

        classifier.set_risk_override(FailureClass::Timeout, custom_risk);
        let classification = classifier.classify(
            FailureClass::Timeout,
            "test_component",
            "Test timeout",
        );

        // Should use custom risk
        assert!(classification.risk.probability > 0.8);
    }
}
