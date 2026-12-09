//! Safety Charter — Core safety principles and state definitions
//!
//! This module defines the foundational types for the Fail-Safe Engine:
//! - Safety states and their allowed transitions
//! - Safety severity levels
//! - Safety invariants (immutable rules)
//! - Recovery actions

use std::fmt;

// =============================================================================
// Safety States
// =============================================================================

/// The safety state of the system or a component.
///
/// Each state has specific capabilities and allowed transitions.
/// See `docs/failsafe/state_machine.md` for the full state machine definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SafetyState {
    #[default]
    /// System operating at full capacity.
    Normal,
    /// Some features disabled or reduced.
    Degraded,
    /// Under investigation for potential failure.
    Suspected,
    /// Preventive measures active. Safety-critical operations only.
    Protective,
    /// Failure is being isolated. Only containment operations allowed.
    Containing,
    /// Component fully isolated. No operations allowed.
    Quarantined,
    /// No writes allowed. Emergency state.
    EmergencyReadOnly,
    /// Restoration in progress. Recovery operations only.
    Recovering,
    /// Restored but under close monitoring.
    Probation,
    /// Full trust restored after successful recovery.
    Verified,
}

impl SafetyState {
    /// Returns true if this state allows write operations.
    pub fn allows_writes(&self) -> bool {
        matches!(
            self,
            SafetyState::Normal
                | SafetyState::Degraded
                | SafetyState::Probation
                | SafetyState::Verified
        )
    }

    /// Returns true if this state allows read operations.
    pub fn allows_reads(&self) -> bool {
        !matches!(self, SafetyState::Quarantined)
    }

    /// Returns true if this state allows recovery operations.
    pub fn allows_recovery(&self) -> bool {
        matches!(
            self,
            SafetyState::Recovering | SafetyState::Quarantined | SafetyState::EmergencyReadOnly
        )
    }

    /// Returns the severity level associated with entering this state.
    pub fn severity(&self) -> SafetySeverity {
        match self {
            SafetyState::Normal => SafetySeverity::Info,
            SafetyState::Degraded => SafetySeverity::Warning,
            SafetyState::Suspected => SafetySeverity::Warning,
            SafetyState::Protective => SafetySeverity::Error,
            SafetyState::Containing => SafetySeverity::Critical,
            SafetyState::Quarantined => SafetySeverity::Critical,
            SafetyState::EmergencyReadOnly => SafetySeverity::Catastrophic,
            SafetyState::Recovering => SafetySeverity::Error,
            SafetyState::Probation => SafetySeverity::Info,
            SafetyState::Verified => SafetySeverity::Info,
        }
    }
}

impl fmt::Display for SafetyState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SafetyState::Normal => write!(f, "NORMAL"),
            SafetyState::Degraded => write!(f, "DEGRADED"),
            SafetyState::Suspected => write!(f, "SUSPECTED"),
            SafetyState::Protective => write!(f, "PROTECTIVE"),
            SafetyState::Containing => write!(f, "CONTAINING"),
            SafetyState::Quarantined => write!(f, "QUARANTINED"),
            SafetyState::EmergencyReadOnly => write!(f, "EMERGENCY_READ_ONLY"),
            SafetyState::Recovering => write!(f, "RECOVERING"),
            SafetyState::Probation => write!(f, "PROBATION"),
            SafetyState::Verified => write!(f, "VERIFIED"),
        }
    }
}

// =============================================================================
// Safety Severity
// =============================================================================

/// Severity levels for safety events and violations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SafetySeverity {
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

impl SafetySeverity {
    /// Returns the maximum response time in milliseconds for this severity.
    pub fn max_response_ms(&self) -> u64 {
        match self {
            SafetySeverity::Info => u64::MAX,  // Best-effort
            SafetySeverity::Warning => 10_000, // 10 seconds
            SafetySeverity::Error => 1_000,    // 1 second
            SafetySeverity::Critical => 100,   // 100 milliseconds
            SafetySeverity::Catastrophic => 0, // Immediate halt
        }
    }
}

impl fmt::Display for SafetySeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SafetySeverity::Info => write!(f, "INFO"),
            SafetySeverity::Warning => write!(f, "WARNING"),
            SafetySeverity::Error => write!(f, "ERROR"),
            SafetySeverity::Critical => write!(f, "CRITICAL"),
            SafetySeverity::Catastrophic => write!(f, "CATASTROPHIC"),
        }
    }
}

// =============================================================================
// Recovery Actions
// =============================================================================

/// Actions that can be taken in response to a safety event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecoveryAction {
    /// No action required.
    None,
    /// Log the event and continue.
    LogOnly,
    /// Retry the failed operation.
    Retry { max_attempts: u32 },
    /// Checkpoint current state before proceeding.
    Checkpoint,
    /// Rollback to the last known good state.
    Rollback,
    /// Quarantine the affected component.
    Quarantine,
    /// Degrade operation (disable non-critical features).
    Degrade { features: Vec<String> },
    /// Enter emergency read-only mode.
    EmergencyReadOnly,
    /// Halt the system immediately.
    Halt,
    /// Escalate to human operators.
    Escalate { message: String },
    /// Custom recovery action.
    Custom(String),
}

impl fmt::Display for RecoveryAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecoveryAction::None => write!(f, "NONE"),
            RecoveryAction::LogOnly => write!(f, "LOG_ONLY"),
            RecoveryAction::Retry { max_attempts } => write!(f, "RETRY(max={})", max_attempts),
            RecoveryAction::Checkpoint => write!(f, "CHECKPOINT"),
            RecoveryAction::Rollback => write!(f, "ROLLBACK"),
            RecoveryAction::Quarantine => write!(f, "QUARANTINE"),
            RecoveryAction::Degrade { features } => write!(f, "DEGRADE({:?})", features),
            RecoveryAction::EmergencyReadOnly => write!(f, "EMERGENCY_READ_ONLY"),
            RecoveryAction::Halt => write!(f, "HALT"),
            RecoveryAction::Escalate { message } => write!(f, "ESCALATE({})", message),
            RecoveryAction::Custom(name) => write!(f, "CUSTOM({})", name),
        }
    }
}

// =============================================================================
// Safety Invariant
// =============================================================================

/// A safety invariant is an immutable rule that must always hold.
///
/// Each invariant has:
/// - A unique identifier (e.g., "SAFETY-001")
/// - A human-readable description
/// - A severity level
/// - A recovery action to take if violated
/// - A check function that determines if the invariant holds
pub struct SafetyInvariant {
    /// Unique identifier for this invariant (e.g., "SAFETY-001").
    pub id: String,
    /// Human-readable description of what this invariant guarantees.
    pub description: String,
    /// Severity level if this invariant is violated.
    pub severity: SafetySeverity,
    /// Recovery action to take if this invariant is violated.
    pub recovery_action: RecoveryAction,
}

impl SafetyInvariant {
    /// Creates a new safety invariant.
    pub fn new(
        id: impl Into<String>,
        description: impl Into<String>,
        severity: SafetySeverity,
        recovery_action: RecoveryAction,
    ) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            severity,
            recovery_action,
        }
    }

    /// Creates the standard set of safety invariants (SAFETY-001 through SAFETY-010).
    pub fn standard_set() -> Vec<Self> {
        vec![
            SafetyInvariant::new(
                "SAFETY-001",
                "No unauthorized namespace transition",
                SafetySeverity::Critical,
                RecoveryAction::Quarantine,
            ),
            SafetyInvariant::new(
                "SAFETY-002",
                "No duplicate mutation with same idempotency key",
                SafetySeverity::Error,
                RecoveryAction::LogOnly,
            ),
            SafetyInvariant::new(
                "SAFETY-003",
                "No invalid schema reaches persistence",
                SafetySeverity::Critical,
                RecoveryAction::Quarantine,
            ),
            SafetyInvariant::new(
                "SAFETY-004",
                "UNCERTAIN status cannot become authoritative memory",
                SafetySeverity::Critical,
                RecoveryAction::Rollback,
            ),
            SafetyInvariant::new(
                "SAFETY-005",
                "Quarantined subsystem cannot perform writes",
                SafetySeverity::Catastrophic,
                RecoveryAction::Halt,
            ),
            SafetyInvariant::new(
                "SAFETY-006",
                "Critical mutation requires provenance",
                SafetySeverity::Critical,
                RecoveryAction::Quarantine,
            ),
            SafetyInvariant::new(
                "SAFETY-007",
                "Recovery cannot bypass verification",
                SafetySeverity::Catastrophic,
                RecoveryAction::Halt,
            ),
            SafetyInvariant::new(
                "SAFETY-008",
                "Partial transaction cannot report success",
                SafetySeverity::Critical,
                RecoveryAction::Rollback,
            ),
            SafetyInvariant::new(
                "SAFETY-009",
                "Corrupted snapshot cannot become canonical",
                SafetySeverity::Catastrophic,
                RecoveryAction::Halt,
            ),
            SafetyInvariant::new(
                "SAFETY-010",
                "Subsystem cannot exceed resource envelope",
                SafetySeverity::Error,
                RecoveryAction::Degrade { features: vec![] },
            ),
        ]
    }
}

impl fmt::Display for SafetyInvariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {} (severity: {}, action: {})",
            self.id, self.description, self.severity, self.recovery_action
        )
    }
}

// =============================================================================
// Safety Charter
// =============================================================================

/// The Safety Charter defines the immutable safety rules and forbidden transitions.
///
/// It is the source of truth for the Fail-Safe Engine's safety doctrine.
pub struct SafetyCharter {
    /// All defined safety invariants.
    pub invariants: Vec<SafetyInvariant>,
    /// Forbidden state transitions (from, to).
    pub forbidden_transitions: Vec<(SafetyState, SafetyState)>,
}

impl SafetyCharter {
    /// Creates a new SafetyCharter with the standard invariants and forbidden transitions.
    pub fn new() -> Self {
        Self {
            invariants: SafetyInvariant::standard_set(),
            forbidden_transitions: Self::default_forbidden_transitions(),
        }
    }

    /// Returns the default set of forbidden transitions.
    fn default_forbidden_transitions() -> Vec<(SafetyState, SafetyState)> {
        vec![
            // Quarantined must go through recovery
            (SafetyState::Quarantined, SafetyState::Normal),
            (SafetyState::Quarantined, SafetyState::Verified),
            // EmergencyReadOnly must go through recovery
            (SafetyState::EmergencyReadOnly, SafetyState::Normal),
            // Recovering must go through verification
            (SafetyState::Recovering, SafetyState::Normal),
            // Probation must go through verification
            (SafetyState::Probation, SafetyState::Normal),
        ]
    }

    /// Checks if a state transition is allowed.
    pub fn is_transition_allowed(&self, from: SafetyState, to: SafetyState) -> bool {
        !self.forbidden_transitions.contains(&(from, to))
    }

    /// Returns the recovery action for a given invariant ID.
    pub fn recovery_for_invariant(&self, invariant_id: &str) -> Option<&RecoveryAction> {
        self.invariants
            .iter()
            .find(|i| i.id == invariant_id)
            .map(|i| &i.recovery_action)
    }

    /// Returns all invariants with a given severity or higher.
    pub fn invariants_at_least(&self, severity: SafetySeverity) -> Vec<&SafetyInvariant> {
        self.invariants
            .iter()
            .filter(|i| i.severity >= severity)
            .collect()
    }
}

impl Default for SafetyCharter {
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
    fn test_safety_state_display() {
        assert_eq!(SafetyState::Normal.to_string(), "NORMAL");
        assert_eq!(
            SafetyState::EmergencyReadOnly.to_string(),
            "EMERGENCY_READ_ONLY"
        );
        assert_eq!(SafetyState::Quarantined.to_string(), "QUARANTINED");
    }

    #[test]
    fn test_safety_state_capabilities() {
        assert!(SafetyState::Normal.allows_writes());
        assert!(SafetyState::Normal.allows_reads());
        assert!(!SafetyState::Quarantined.allows_writes());
        assert!(!SafetyState::Quarantined.allows_reads());
        assert!(SafetyState::Recovering.allows_recovery());
    }

    #[test]
    fn test_severity_ordering() {
        assert!(SafetySeverity::Catastrophic > SafetySeverity::Critical);
        assert!(SafetySeverity::Critical > SafetySeverity::Error);
        assert!(SafetySeverity::Error > SafetySeverity::Warning);
        assert!(SafetySeverity::Warning > SafetySeverity::Info);
    }

    #[test]
    fn test_forbidden_transitions() {
        let charter = SafetyCharter::new();
        assert!(!charter.is_transition_allowed(SafetyState::Quarantined, SafetyState::Normal));
        assert!(!charter.is_transition_allowed(SafetyState::Recovering, SafetyState::Normal));
        assert!(charter.is_transition_allowed(SafetyState::Normal, SafetyState::Degraded));
    }

    #[test]
    fn test_standard_invariants_count() {
        let invariants = SafetyInvariant::standard_set();
        assert_eq!(invariants.len(), 10);
    }

    #[test]
    fn test_recovery_action_display() {
        assert_eq!(RecoveryAction::Halt.to_string(), "HALT");
        assert_eq!(
            RecoveryAction::Retry { max_attempts: 3 }.to_string(),
            "RETRY(max=3)"
        );
    }
}
