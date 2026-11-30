//! Failure Taxonomy
//!
//! Defines the complete classification of failure types that the
//! Fail-Safe Engine must detect, classify, and handle.

use std::fmt;

use super::charter::SafetySeverity;

// =============================================================================
// Failure Category
// =============================================================================

/// High-level categories of failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FailureCategory {
    /// Hardware failures (CPU, memory, disk, network).
    Hardware,
    /// Software failures (crashes, deadlocks, leaks).
    Software,
    /// Data failures (corruption, schema violations).
    Data,
    /// Logic failures (invariant violations, incorrect results).
    Logic,
    /// External failures (API timeouts, auth failures).
    External,
    /// Temporal failures (clock skew, timeouts, race conditions).
    Temporal,
    /// Compound failures (cascading, correlated).
    Compound,
}

impl fmt::Display for FailureCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FailureCategory::Hardware => write!(f, "HARDWARE"),
            FailureCategory::Software => write!(f, "SOFTWARE"),
            FailureCategory::Data => write!(f, "DATA"),
            FailureCategory::Logic => write!(f, "LOGIC"),
            FailureCategory::External => write!(f, "EXTERNAL"),
            FailureCategory::Temporal => write!(f, "TEMPORAL"),
            FailureCategory::Compound => write!(f, "COMPOUND"),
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
            FailureSeverity::Info => u64::MAX, // Best-effort
            FailureSeverity::Warning => 10_000, // 10 seconds
            FailureSeverity::Error => 1_000, // 1 second
            FailureSeverity::Critical => 100, // 100 milliseconds
            FailureSeverity::Catastrophic => 0, // Immediate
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
// Failure Type
// =============================================================================

/// Specific failure types within each category.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FailureType {
    // Hardware failures
    CpuOverload,
    MemoryExhaustion,
    VramOverflow,
    DiskFailure,
    NetworkPartition,

    // Software failures
    Panic,
    Deadlock,
    MemoryLeak,
    InfiniteLoop,
    StackOverflow,
    UseAfterFree,

    // Data failures
    SchemaViolation,
    Corruption,
    StaleRead,
    WriteConflict,
    OrphanedData,
    PartialWrite,

    // Logic failures
    InvariantViolation,
    InvalidTransition,
    IncorrectResult,
    ResourceExhaustion,
    PrivilegeEscalation,

    // External failures
    ApiTimeout,
    RateLimit,
    AuthFailure,
    ExternalCorruption,
    ServiceUnavailable,

    // Temporal failures
    ClockSkew,
    TimeoutExceeded,
    StaleState,
    RaceCondition,

    // Compound failures
    CascadingFailure,
    CorrelatedAnomalies,
    FeedbackLoop,

    /// Unknown failure type.
    Unknown(String),
}

impl FailureType {
    /// Returns the category for this failure type.
    pub fn category(&self) -> FailureCategory {
        match self {
            FailureType::CpuOverload
            | FailureType::MemoryExhaustion
            | FailureType::VramOverflow
            | FailureType::DiskFailure
            | FailureType::NetworkPartition => FailureCategory::Hardware,

            FailureType::Panic
            | FailureType::Deadlock
            | FailureType::MemoryLeak
            | FailureType::InfiniteLoop
            | FailureType::StackOverflow
            | FailureType::UseAfterFree => FailureCategory::Software,

            FailureType::SchemaViolation
            | FailureType::Corruption
            | FailureType::StaleRead
            | FailureType::WriteConflict
            | FailureType::OrphanedData
            | FailureType::PartialWrite => FailureCategory::Data,

            FailureType::InvariantViolation
            | FailureType::InvalidTransition
            | FailureType::IncorrectResult
            | FailureType::ResourceExhaustion
            | FailureType::PrivilegeEscalation => FailureCategory::Logic,

            FailureType::ApiTimeout
            | FailureType::RateLimit
            | FailureType::AuthFailure
            | FailureType::ExternalCorruption
            | FailureType::ServiceUnavailable => FailureCategory::External,

            FailureType::ClockSkew
            | FailureType::TimeoutExceeded
            | FailureType::StaleState
            | FailureType::RaceCondition => FailureCategory::Temporal,

            FailureType::CascadingFailure
            | FailureType::CorrelatedAnomalies
            | FailureType::FeedbackLoop => FailureCategory::Compound,

            FailureType::Unknown(_) => FailureCategory::Compound,
        }
    }

    /// Returns the default severity for this failure type.
    pub fn default_severity(&self) -> FailureSeverity {
        match self {
            FailureType::CpuOverload => FailureSeverity::Warning,
            FailureType::MemoryExhaustion => FailureSeverity::Critical,
            FailureType::VramOverflow => FailureSeverity::Critical,
            FailureType::DiskFailure => FailureSeverity::Critical,
            FailureType::NetworkPartition => FailureSeverity::Critical,

            FailureType::Panic => FailureSeverity::Critical,
            FailureType::Deadlock => FailureSeverity::Error,
            FailureType::MemoryLeak => FailureSeverity::Warning,
            FailureType::InfiniteLoop => FailureSeverity::Critical,
            FailureType::StackOverflow => FailureSeverity::Critical,
            FailureType::UseAfterFree => FailureSeverity::Catastrophic,

            FailureType::SchemaViolation => FailureSeverity::Error,
            FailureType::Corruption => FailureSeverity::Critical,
            FailureType::StaleRead => FailureSeverity::Warning,
            FailureType::WriteConflict => FailureSeverity::Error,
            FailureType::OrphanedData => FailureSeverity::Warning,
            FailureType::PartialWrite => FailureSeverity::Critical,

            FailureType::InvariantViolation => FailureSeverity::Critical,
            FailureType::InvalidTransition => FailureSeverity::Error,
            FailureType::IncorrectResult => FailureSeverity::Critical,
            FailureType::ResourceExhaustion => FailureSeverity::Warning,
            FailureType::PrivilegeEscalation => FailureSeverity::Catastrophic,

            FailureType::ApiTimeout => FailureSeverity::Warning,
            FailureType::RateLimit => FailureSeverity::Info,
            FailureType::AuthFailure => FailureSeverity::Error,
            FailureType::ExternalCorruption => FailureSeverity::Critical,
            FailureType::ServiceUnavailable => FailureSeverity::Error,

            FailureType::ClockSkew => FailureSeverity::Warning,
            FailureType::TimeoutExceeded => FailureSeverity::Error,
            FailureType::StaleState => FailureSeverity::Warning,
            FailureType::RaceCondition => FailureSeverity::Error,

            FailureType::CascadingFailure => FailureSeverity::Critical,
            FailureType::CorrelatedAnomalies => FailureSeverity::Warning,
            FailureType::FeedbackLoop => FailureSeverity::Error,

            FailureType::Unknown(_) => FailureSeverity::Warning,
        }
    }

    /// Returns the unique ID for this failure type.
    pub fn id(&self) -> String {
        match self {
            FailureType::CpuOverload => "HW-001".to_string(),
            FailureType::MemoryExhaustion => "HW-002".to_string(),
            FailureType::VramOverflow => "HW-003".to_string(),
            FailureType::DiskFailure => "HW-004".to_string(),
            FailureType::NetworkPartition => "HW-005".to_string(),

            FailureType::Panic => "SW-001".to_string(),
            FailureType::Deadlock => "SW-002".to_string(),
            FailureType::MemoryLeak => "SW-003".to_string(),
            FailureType::InfiniteLoop => "SW-004".to_string(),
            FailureType::StackOverflow => "SW-005".to_string(),
            FailureType::UseAfterFree => "SW-006".to_string(),

            FailureType::SchemaViolation => "DA-001".to_string(),
            FailureType::Corruption => "DA-002".to_string(),
            FailureType::StaleRead => "DA-003".to_string(),
            FailureType::WriteConflict => "DA-004".to_string(),
            FailureType::OrphanedData => "DA-005".to_string(),
            FailureType::PartialWrite => "DA-006".to_string(),

            FailureType::InvariantViolation => "LG-001".to_string(),
            FailureType::InvalidTransition => "LG-002".to_string(),
            FailureType::IncorrectResult => "LG-003".to_string(),
            FailureType::ResourceExhaustion => "LG-004".to_string(),
            FailureType::PrivilegeEscalation => "LG-005".to_string(),

            FailureType::ApiTimeout => "EX-001".to_string(),
            FailureType::RateLimit => "EX-002".to_string(),
            FailureType::AuthFailure => "EX-003".to_string(),
            FailureType::ExternalCorruption => "EX-004".to_string(),
            FailureType::ServiceUnavailable => "EX-005".to_string(),

            FailureType::ClockSkew => "TM-001".to_string(),
            FailureType::TimeoutExceeded => "TM-002".to_string(),
            FailureType::StaleState => "TM-003".to_string(),
            FailureType::RaceCondition => "TM-004".to_string(),

            FailureType::CascadingFailure => "CP-001".to_string(),
            FailureType::CorrelatedAnomalies => "CP-002".to_string(),
            FailureType::FeedbackLoop => "CP-003".to_string(),

            FailureType::Unknown(name) => format!("UNK-{}", name),
        }
    }
}

impl fmt::Display for FailureType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.id())
    }
}

// =============================================================================
// Failure Classification
// =============================================================================

/// A classified failure instance.
#[derive(Debug, Clone)]
pub struct FailureClassification {
    /// Unique ID for this failure instance.
    pub instance_id: String,
    /// The failure type.
    pub failure_type: FailureType,
    /// Category of the failure.
    pub category: FailureCategory,
    /// Severity of the failure.
    pub severity: FailureSeverity,
    /// Component where the failure occurred.
    pub component: String,
    /// Human-readable message.
    pub message: String,
    /// When the failure was detected.
    pub detected_at: std::time::Instant,
    /// Whether this is a compound failure.
    pub is_compound: bool,
    /// Related failure instance IDs (for compound failures).
    pub related_failures: Vec<String>,
}

impl FailureClassification {
    /// Creates a new failure classification.
    pub fn new(
        instance_id: impl Into<String>,
        failure_type: FailureType,
        component: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        let category = failure_type.category();
        let severity = failure_type.default_severity();

        Self {
            instance_id: instance_id.into(),
            failure_type,
            category,
            severity,
            component: component.into(),
            message: message.into(),
            detected_at: std::time::Instant::now(),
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
            failure_type: FailureType::CascadingFailure,
            category: FailureCategory::Compound,
            severity: FailureSeverity::Critical,
            component: component.into(),
            message: message.into(),
            detected_at: std::time::Instant::now(),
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
        let desc = description.into();
        Self {
            instance_id: instance_id.into(),
            failure_type: FailureType::Unknown(desc.clone()),
            category: FailureCategory::Compound,
            severity: FailureSeverity::Warning,
            component: component.into(),
            message: desc,
            detected_at: std::time::Instant::now(),
            is_compound: false,
            related_failures: Vec::new(),
        }
    }
}

impl fmt::Display for FailureClassification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {} ({}) - {} - {}",
            self.instance_id, self.failure_type, self.category, self.severity, self.message
        )
    }
}

// =============================================================================
// Failure State
// =============================================================================

/// State of a failure through its lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureState {
    /// Failure has not been detected.
    Undetected,
    /// Failure has been detected.
    Detected,
    /// Failure has been classified.
    Classified,
    /// Failure is being contained.
    Containing,
    /// Failure has been contained.
    Contained,
    /// Failure is being recovered from.
    Recovering,
    /// Failure has been recovered.
    Recovered,
    /// Failure was quarantined.
    Quarantined,
    /// Failure is unknown.
    Unknown,
}

impl FailureState {
    /// Returns the next state in the lifecycle.
    pub fn next(&self) -> Option<FailureState> {
        match self {
            FailureState::Undetected => Some(FailureState::Detected),
            FailureState::Detected => Some(FailureState::Classified),
            FailureState::Classified => Some(FailureState::Containing),
            FailureState::Containing => Some(FailureState::Contained),
            FailureState::Contained => Some(FailureState::Recovering),
            FailureState::Recovering => Some(FailureState::Recovered),
            FailureState::Recovered => None,
            FailureState::Quarantined => None,
            FailureState::Unknown => None,
        }
    }
}

impl fmt::Display for FailureState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FailureState::Undetected => write!(f, "UNDETECTED"),
            FailureState::Detected => write!(f, "DETECTED"),
            FailureState::Classified => write!(f, "CLASSIFIED"),
            FailureState::Containing => write!(f, "CONTAINING"),
            FailureState::Contained => write!(f, "CONTAINED"),
            FailureState::Recovering => write!(f, "RECOVERING"),
            FailureState::Recovered => write!(f, "RECOVERED"),
            FailureState::Quarantined => write!(f, "QUARANTINED"),
            FailureState::Unknown => write!(f, "UNKNOWN"),
        }
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_failure_type_category() {
        assert_eq!(
            FailureType::CpuOverload.category(),
            FailureCategory::Hardware
        );
        assert_eq!(
            FailureType::Panic.category(),
            FailureCategory::Software
        );
        assert_eq!(
            FailureType::Corruption.category(),
            FailureCategory::Data
        );
        assert_eq!(
            FailureType::InvariantViolation.category(),
            FailureCategory::Logic
        );
        assert_eq!(
            FailureType::ApiTimeout.category(),
            FailureCategory::External
        );
        assert_eq!(
            FailureType::ClockSkew.category(),
            FailureCategory::Temporal
        );
        assert_eq!(
            FailureType::CascadingFailure.category(),
            FailureCategory::Compound
        );
    }

    #[test]
    fn test_failure_type_severity() {
        assert_eq!(
            FailureType::UseAfterFree.default_severity(),
            FailureSeverity::Catastrophic
        );
        assert_eq!(
            FailureType::InvariantViolation.default_severity(),
            FailureSeverity::Critical
        );
        assert_eq!(
            FailureType::RateLimit.default_severity(),
            FailureSeverity::Info
        );
    }

    #[test]
    fn test_failure_type_id() {
        assert_eq!(FailureType::CpuOverload.id(), "HW-001");
        assert_eq!(FailureType::Panic.id(), "SW-001");
        assert_eq!(FailureType::Corruption.id(), "DA-002");
    }

    #[test]
    fn test_failure_classification() {
        let classification = FailureClassification::new(
            "test-001",
            FailureType::Panic,
            "test-component",
            "Test panic message",
        );
        assert_eq!(classification.instance_id, "test-001");
        assert_eq!(classification.failure_type, FailureType::Panic);
        assert_eq!(classification.category, FailureCategory::Software);
        assert_eq!(classification.severity, FailureSeverity::Critical);
    }

    #[test]
    fn test_failure_state_next() {
        assert_eq!(
            FailureState::Undetected.next(),
            Some(FailureState::Detected)
        );
        assert_eq!(
            FailureState::Recovered.next(),
            None
        );
    }
}
