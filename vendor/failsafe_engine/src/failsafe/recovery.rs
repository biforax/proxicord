//! Recovery Policy and Procedures
//!
//! Implements the recovery strategies, policies, and procedures for the
//! Fail-Safe Engine. Recovery must be safe, verifiable, and idempotent.

use std::fmt;
use std::time::{Duration, Instant};

use super::charter::SafetySeverity;

// =============================================================================
// Recovery Level
// =============================================================================

/// Recovery levels define the escalation path for recovery operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RecoveryLevel {
    /// Automatic recovery for transient failures.
    Automatic,
    /// Component-level recovery for persistent failures.
    Component,
    /// System-level recovery for multiple failures.
    System,
    /// Manual recovery requiring human intervention.
    Manual,
}

impl RecoveryLevel {
    /// Returns the timeout for this recovery level.
    pub fn timeout(&self) -> Duration {
        match self {
            RecoveryLevel::Automatic => Duration::from_secs(30),
            RecoveryLevel::Component => Duration::from_secs(300), // 5 minutes
            RecoveryLevel::System => Duration::from_secs(900), // 15 minutes
            RecoveryLevel::Manual => Duration::from_secs(u64::MAX), // Human-dependent
        }
    }

    /// Returns the next escalation level, if any.
    pub fn next(&self) -> Option<RecoveryLevel> {
        match self {
            RecoveryLevel::Automatic => Some(RecoveryLevel::Component),
            RecoveryLevel::Component => Some(RecoveryLevel::System),
            RecoveryLevel::System => Some(RecoveryLevel::Manual),
            RecoveryLevel::Manual => None,
        }
    }
}

impl fmt::Display for RecoveryLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecoveryLevel::Automatic => write!(f, "AUTOMATIC"),
            RecoveryLevel::Component => write!(f, "COMPONENT"),
            RecoveryLevel::System => write!(f, "SYSTEM"),
            RecoveryLevel::Manual => write!(f, "MANUAL"),
        }
    }
}

// =============================================================================
// Recovery Action
// =============================================================================

/// A specific recovery action to be executed.
#[derive(Debug, Clone)]
pub enum RecoveryOperation {
    /// Retry the failed operation.
    Retry {
        /// Maximum number of retry attempts.
        max_attempts: u32,
        /// Delay between retries.
        delay: Duration,
    },
    /// Checkpoint current state.
    Checkpoint {
        /// Description of the checkpoint.
        description: String,
    },
    /// Rollback to a previous checkpoint.
    Rollback {
        /// Checkpoint ID to rollback to.
        checkpoint_id: String,
    },
    /// Quarantine a component.
    Quarantine {
        /// Component to quarantine.
        component: String,
        /// Reason for quarantine.
        reason: String,
    },
    /// Restart a component.
    Restart {
        /// Component to restart.
        component: String,
        /// Whether to preserve state.
        preserve_state: bool,
    },
    /// Degrade operation.
    Degrade {
        /// Features to disable.
        features: Vec<String>,
        /// Reason for degradation.
        reason: String,
    },
    /// Enter emergency read-only mode.
    EmergencyReadOnly {
        /// Reason for emergency mode.
        reason: String,
    },
    /// Alert human operators.
    Alert {
        /// Alert severity.
        severity: SafetySeverity,
        /// Alert message.
        message: String,
    },
}

impl fmt::Display for RecoveryOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecoveryOperation::Retry { max_attempts, delay } => {
                write!(f, "RETRY(max={}, delay={:?})", max_attempts, delay)
            }
            RecoveryOperation::Checkpoint { description } => {
                write!(f, "CHECKPOINT({})", description)
            }
            RecoveryOperation::Rollback { checkpoint_id } => {
                write!(f, "ROLLBACK({})", checkpoint_id)
            }
            RecoveryOperation::Quarantine { component, reason } => {
                write!(f, "QUARANTINE({}: {})", component, reason)
            }
            RecoveryOperation::Restart {
                component,
                preserve_state,
            } => {
                write!(
                    f,
                    "RESTART({}: preserve={})",
                    component, preserve_state
                )
            }
            RecoveryOperation::Degrade { features, reason } => {
                write!(f, "DEGRADE({:?}: {})", features, reason)
            }
            RecoveryOperation::EmergencyReadOnly { reason } => {
                write!(f, "EMERGENCY_READ_ONLY({})", reason)
            }
            RecoveryOperation::Alert { severity, message } => {
                write!(f, "ALERT({}: {})", severity, message)
            }
        }
    }
}

// =============================================================================
// Recovery Attempt
// =============================================================================

/// Record of a recovery attempt.
#[derive(Debug, Clone)]
pub struct RecoveryAttempt {
    /// Unique ID for this attempt.
    pub id: String,
    /// Recovery level.
    pub level: RecoveryLevel,
    /// Component being recovered.
    pub component: String,
    /// When the attempt started.
    pub started_at: Instant,
    /// When the attempt completed (if completed).
    pub completed_at: Option<Instant>,
    /// Whether the attempt was successful.
    pub success: bool,
    /// Operations performed.
    pub operations: Vec<RecoveryOperation>,
    /// Error message if failed.
    pub error: Option<String>,
}

impl RecoveryAttempt {
    /// Creates a new recovery attempt.
    pub fn new(id: impl Into<String>, level: RecoveryLevel, component: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            level,
            component: component.into(),
            started_at: Instant::now(),
            completed_at: None,
            success: false,
            operations: Vec::new(),
            error: None,
        }
    }

    /// Marks the attempt as completed.
    pub fn complete(&mut self, success: bool, error: Option<String>) {
        self.completed_at = Some(Instant::now());
        self.success = success;
        self.error = error;
    }

    /// Returns the duration of the attempt.
    pub fn duration(&self) -> Duration {
        match self.completed_at {
            Some(end) => end.duration_since(self.started_at),
            None => self.started_at.elapsed(),
        }
    }
}

// =============================================================================
// Recovery Policy
// =============================================================================

/// Defines the recovery policy for the system.
///
/// The policy determines:
/// - Which recovery level to use for different failure types
/// - Timeouts for recovery operations
/// - Escalation rules
/// - Verification requirements
pub struct RecoveryPolicy {
    /// Maximum automatic recovery attempts before escalating.
    pub max_automatic_attempts: u32,
    /// Maximum component recovery attempts before escalating.
    pub max_component_attempts: u32,
    /// Whether to require verification after recovery.
    pub require_verification: bool,
    /// Whether to checkpoint before recovery.
    pub checkpoint_before_recovery: bool,
    /// Maximum time in quarantine before forced escalation.
    pub max_quarantine_time: Duration,
    /// Severity threshold for human escalation.
    pub escalation_severity: SafetySeverity,
}

impl RecoveryPolicy {
    /// Creates a new recovery policy with default settings.
    pub fn new() -> Self {
        Self {
            max_automatic_attempts: 3,
            max_component_attempts: 2,
            require_verification: true,
            checkpoint_before_recovery: true,
            max_quarantine_time: Duration::from_secs(3600), // 1 hour
            escalation_severity: SafetySeverity::Catastrophic,
        }
    }

    /// Determines the appropriate recovery level for a given severity.
    pub fn level_for_severity(&self, severity: SafetySeverity) -> RecoveryLevel {
        match severity {
            SafetySeverity::Info => RecoveryLevel::Automatic,
            SafetySeverity::Warning => RecoveryLevel::Automatic,
            SafetySeverity::Error => RecoveryLevel::Component,
            SafetySeverity::Critical => RecoveryLevel::System,
            SafetySeverity::Catastrophic => RecoveryLevel::Manual,
        }
    }

    /// Determines if escalation is needed based on attempt count and level.
    pub fn needs_escalation(&self, level: RecoveryLevel, attempts: u32) -> bool {
        match level {
            RecoveryLevel::Automatic => attempts >= self.max_automatic_attempts,
            RecoveryLevel::Component => attempts >= self.max_component_attempts,
            RecoveryLevel::System => true, // Always escalate after system-level
            RecoveryLevel::Manual => false, // Already at highest level
        }
    }

    /// Determines if human escalation is needed.
    pub fn needs_human_escalation(&self, severity: SafetySeverity) -> bool {
        severity >= self.escalation_severity
    }

    /// Determines if verification is required after recovery.
    pub fn requires_verification(&self, _level: RecoveryLevel) -> bool {
        self.require_verification
    }
}

impl Default for RecoveryPolicy {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Recovery Metrics
// =============================================================================

/// Metrics for tracking recovery operations.
#[derive(Debug, Clone, Default)]
pub struct RecoveryMetrics {
    /// Total recovery attempts.
    pub total_attempts: u64,
    /// Successful recovery attempts.
    pub successful_attempts: u64,
    /// Failed recovery attempts.
    pub failed_attempts: u64,
    /// Total recovery time.
    pub total_recovery_time: Duration,
    /// Average recovery time.
    pub average_recovery_time: Duration,
    /// Escalation count.
    pub escalation_count: u64,
    /// Human intervention count.
    pub human_intervention_count: u64,
}

impl RecoveryMetrics {
    /// Updates metrics with a completed recovery attempt.
    pub fn record_attempt(&mut self, attempt: &RecoveryAttempt) {
        self.total_attempts += 1;
        if attempt.success {
            self.successful_attempts += 1;
        } else {
            self.failed_attempts += 1;
        }
        self.total_recovery_time += attempt.duration();
        self.average_recovery_time =
            self.total_recovery_time / self.total_attempts as u32;
    }

    /// Returns the success rate (0.0 - 1.0).
    pub fn success_rate(&self) -> f64 {
        if self.total_attempts == 0 {
            0.0
        } else {
            self.successful_attempts as f64 / self.total_attempts as f64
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
    fn test_recovery_level_ordering() {
        assert!(RecoveryLevel::Automatic < RecoveryLevel::Component);
        assert!(RecoveryLevel::Component < RecoveryLevel::System);
        assert!(RecoveryLevel::System < RecoveryLevel::Manual);
    }

    #[test]
    fn test_recovery_level_timeout() {
        assert_eq!(
            RecoveryLevel::Automatic.timeout(),
            Duration::from_secs(30)
        );
        assert_eq!(
            RecoveryLevel::Component.timeout(),
            Duration::from_secs(300)
        );
        assert_eq!(
            RecoveryLevel::System.timeout(),
            Duration::from_secs(900)
        );
    }

    #[test]
    fn test_recovery_level_next() {
        assert_eq!(
            RecoveryLevel::Automatic.next(),
            Some(RecoveryLevel::Component)
        );
        assert_eq!(
            RecoveryLevel::Component.next(),
            Some(RecoveryLevel::System)
        );
        assert_eq!(
            RecoveryLevel::System.next(),
            Some(RecoveryLevel::Manual)
        );
        assert_eq!(RecoveryLevel::Manual.next(), None);
    }

    #[test]
    fn test_recovery_policy_level_for_severity() {
        let policy = RecoveryPolicy::new();
        assert_eq!(
            policy.level_for_severity(SafetySeverity::Info),
            RecoveryLevel::Automatic
        );
        assert_eq!(
            policy.level_for_severity(SafetySeverity::Error),
            RecoveryLevel::Component
        );
        assert_eq!(
            policy.level_for_severity(SafetySeverity::Critical),
            RecoveryLevel::System
        );
        assert_eq!(
            policy.level_for_severity(SafetySeverity::Catastrophic),
            RecoveryLevel::Manual
        );
    }

    #[test]
    fn test_recovery_policy_needs_escalation() {
        let policy = RecoveryPolicy::new();
        assert!(!policy.needs_escalation(RecoveryLevel::Automatic, 0));
        assert!(!policy.needs_escalation(RecoveryLevel::Automatic, 2));
        assert!(policy.needs_escalation(RecoveryLevel::Automatic, 3));
        assert!(policy.needs_escalation(RecoveryLevel::System, 1));
    }

    #[test]
    fn test_recovery_metrics() {
        let mut metrics = RecoveryMetrics::default();
        let mut attempt = RecoveryAttempt::new("test", RecoveryLevel::Automatic, "component");
        attempt.complete(true, None);
        metrics.record_attempt(&attempt);
        assert_eq!(metrics.total_attempts, 1);
        assert_eq!(metrics.successful_attempts, 1);
        assert_eq!(metrics.success_rate(), 1.0);
    }
}
