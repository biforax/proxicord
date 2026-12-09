//! Safety State Machine
//!
//! Implements the formal state machine for safety state transitions.
//! All transitions are atomic, logged, and verified.

use std::collections::VecDeque;
use std::fmt;
use std::time::{Duration, Instant};

use super::charter::{SafetyCharter, SafetyState};

// =============================================================================
// Transition Event
// =============================================================================

/// Events that trigger state transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransitionEvent {
    /// A warning was detected by the anomaly detector.
    WarningDetected { component: String, message: String },
    /// An anomaly was detected by the anomaly detector.
    AnomalyDetected { component: String, message: String },
    /// A failure was confirmed by the invariant engine.
    FailureConfirmed {
        invariant_id: String,
        message: String,
    },
    /// Containment is complete.
    ContainmentComplete { component: String },
    /// Recovery has been initiated.
    RecoveryInitiated { component: String },
    /// Recovery is complete.
    RecoveryComplete { component: String },
    /// Verification passed.
    VerificationPassed { component: String },
    /// Verification complete (for Probation → Verified).
    VerificationComplete { component: String },
    /// Issue resolved.
    IssueResolved { component: String, message: String },
    /// Threat resolved (for EmergencyReadOnly → Recovering).
    ThreatResolved { component: String, message: String },
    /// Catastrophic threat detected (triggers EmergencyReadOnly from any state).
    CatastrophicThreat { component: String, message: String },
    /// Watchdog override (forces transition).
    WatchdogOverride { target: SafetyState, reason: String },
    /// Timeout occurred during containment.
    ContainmentTimeout { component: String },
}

impl fmt::Display for TransitionEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransitionEvent::WarningDetected { component, message } => {
                write!(f, "WARNING_DETECTED({}: {})", component, message)
            }
            TransitionEvent::AnomalyDetected { component, message } => {
                write!(f, "ANOMALY_DETECTED({}: {})", component, message)
            }
            TransitionEvent::FailureConfirmed {
                invariant_id,
                message,
            } => {
                write!(f, "FAILURE_CONFIRMED({}: {})", invariant_id, message)
            }
            TransitionEvent::ContainmentComplete { component } => {
                write!(f, "CONTAINMENT_COMPLETE({})", component)
            }
            TransitionEvent::RecoveryInitiated { component } => {
                write!(f, "RECOVERY_INITIATED({})", component)
            }
            TransitionEvent::RecoveryComplete { component } => {
                write!(f, "RECOVERY_COMPLETE({})", component)
            }
            TransitionEvent::VerificationPassed { component } => {
                write!(f, "VERIFICATION_PASSED({})", component)
            }
            TransitionEvent::VerificationComplete { component } => {
                write!(f, "VERIFICATION_COMPLETE({})", component)
            }
            TransitionEvent::IssueResolved { component, message } => {
                write!(f, "ISSUE_RESOLVED({}: {})", component, message)
            }
            TransitionEvent::ThreatResolved { component, message } => {
                write!(f, "THREAT_RESOLVED({}: {})", component, message)
            }
            TransitionEvent::CatastrophicThreat { component, message } => {
                write!(f, "CATASTROPHIC_THREAT({}: {})", component, message)
            }
            TransitionEvent::WatchdogOverride { target, reason } => {
                write!(f, "WATCHDOG_OVERRIDE({}: {})", target, reason)
            }
            TransitionEvent::ContainmentTimeout { component } => {
                write!(f, "CONTAINMENT_TIMEOUT({})", component)
            }
        }
    }
}

// =============================================================================
// State Transition Record
// =============================================================================

/// A record of a state transition.
#[derive(Debug, Clone)]
pub struct StateTransition {
    /// The state before the transition.
    pub from: SafetyState,
    /// The state after the transition.
    pub to: SafetyState,
    /// The event that triggered this transition.
    pub event: TransitionEvent,
    /// When this transition occurred.
    pub timestamp: Instant,
    /// Duration since previous transition.
    pub duration_since_previous: Duration,
}

impl fmt::Display for StateTransition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{:?}] {} → {} ({})",
            self.timestamp, self.from, self.to, self.event
        )
    }
}

// =============================================================================
// State Machine
// =============================================================================

/// The safety state machine manages transitions between safety states.
///
/// Properties:
/// - Deterministic: For any state and event, there is exactly one target state.
/// - Safe: Every reachable state is a valid safety state.
/// - Liveness: From any state, it is eventually possible to reach Normal.
/// - Monitored: Every state transition is logged and verified.
pub struct SafetyStateMachine {
    /// Current safety state.
    current_state: SafetyState,
    /// The safety charter defining rules and invariants.
    charter: SafetyCharter,
    /// History of state transitions.
    history: VecDeque<StateTransition>,
    /// Maximum history size.
    max_history: usize,
    /// When the current state was entered.
    state_entered_at: Instant,
    /// Number of transitions since last Normal state.
    transitions_since_normal: u64,
}

impl SafetyStateMachine {
    /// Creates a new state machine starting in Normal state.
    pub fn new() -> Self {
        Self {
            current_state: SafetyState::Normal,
            charter: SafetyCharter::new(),
            history: VecDeque::new(),
            max_history: 1000,
            state_entered_at: Instant::now(),
            transitions_since_normal: 0,
        }
    }

    /// Creates a new state machine with a custom charter.
    pub fn with_charter(charter: SafetyCharter) -> Self {
        Self {
            current_state: SafetyState::Normal,
            charter,
            history: VecDeque::new(),
            max_history: 1000,
            state_entered_at: Instant::now(),
            transitions_since_normal: 0,
        }
    }

    /// Returns the current safety state.
    pub fn current_state(&self) -> SafetyState {
        self.current_state
    }

    /// Returns the time since the current state was entered.
    pub fn time_in_state(&self) -> Duration {
        self.state_entered_at.elapsed()
    }

    /// Returns the number of transitions since last Normal state.
    pub fn transitions_since_normal(&self) -> u64 {
        self.transitions_since_normal
    }

    /// Returns the transition history.
    pub fn history(&self) -> &VecDeque<StateTransition> {
        &self.history
    }

    /// Attempts to transition to a new state based on an event.
    ///
    /// Returns `Ok(target_state)` if the transition succeeded, or
    /// `Err(reason)` if the transition was not allowed.
    pub fn transition(&mut self, event: TransitionEvent) -> Result<SafetyState, String> {
        let target_state = self.resolve_target(&event)?;

        // Check if transition is allowed by charter
        if !self
            .charter
            .is_transition_allowed(self.current_state, target_state)
        {
            return Err(format!(
                "Forbidden transition: {} → {} (event: {})",
                self.current_state, target_state, event
            ));
        }

        // Record the transition
        let transition = StateTransition {
            from: self.current_state,
            to: target_state,
            event: event.clone(),
            timestamp: Instant::now(),
            duration_since_previous: self.time_in_state(),
        };

        // Update state
        self.current_state = target_state;
        self.state_entered_at = Instant::now();

        if target_state == SafetyState::Normal {
            self.transitions_since_normal = 0;
        } else {
            self.transitions_since_normal += 1;
        }

        // Store in history
        if self.history.len() >= self.max_history {
            self.history.pop_front();
        }
        self.history.push_back(transition);

        Ok(target_state)
    }

    /// Resolves the target state for a given event.
    ///
    /// Implements the transition rules defined in the state machine.
    fn resolve_target(&self, event: &TransitionEvent) -> Result<SafetyState, String> {
        match event {
            // Catastrophic threats can trigger EmergencyReadOnly from any state
            TransitionEvent::CatastrophicThreat { .. } => Ok(SafetyState::EmergencyReadOnly),

            // Watchdog override forces the target state
            TransitionEvent::WatchdogOverride { target, .. } => Ok(*target),

            // Event-based transitions depend on current state
            _ => self.resolve_target_from_state(event),
        }
    }

    /// Resolves target state based on current state and event.
    fn resolve_target_from_state(&self, event: &TransitionEvent) -> Result<SafetyState, String> {
        match self.current_state {
            SafetyState::Normal => match event {
                TransitionEvent::WarningDetected { .. } => Ok(SafetyState::Degraded),
                TransitionEvent::AnomalyDetected { .. } => Ok(SafetyState::Suspected),
                _ => Err(format!(
                    "No transition defined for {} in NORMAL state",
                    event
                )),
            },

            SafetyState::Degraded => match event {
                TransitionEvent::IssueResolved { .. } => Ok(SafetyState::Normal),
                TransitionEvent::AnomalyDetected { .. } => Ok(SafetyState::Suspected),
                TransitionEvent::WarningDetected { .. } => Ok(SafetyState::Protective),
                _ => Err(format!(
                    "No transition defined for {} in DEGRADED state",
                    event
                )),
            },

            SafetyState::Suspected => match event {
                TransitionEvent::IssueResolved { .. } => Ok(SafetyState::Normal),
                TransitionEvent::WarningDetected { .. } => Ok(SafetyState::Degraded),
                TransitionEvent::FailureConfirmed { .. } => Ok(SafetyState::Containing),
                _ => Err(format!(
                    "No transition defined for {} in SUSPECTED state",
                    event
                )),
            },

            SafetyState::Protective => match event {
                TransitionEvent::IssueResolved { .. } => Ok(SafetyState::Degraded),
                TransitionEvent::FailureConfirmed { .. } => Ok(SafetyState::Containing),
                TransitionEvent::CatastrophicThreat { .. } => Ok(SafetyState::EmergencyReadOnly),
                _ => Err(format!(
                    "No transition defined for {} in PROTECTIVE state",
                    event
                )),
            },

            SafetyState::Containing => match event {
                TransitionEvent::ContainmentComplete { .. } => Ok(SafetyState::Quarantined),
                TransitionEvent::RecoveryInitiated { .. } => Ok(SafetyState::Recovering),
                TransitionEvent::ContainmentTimeout { .. } => Ok(SafetyState::EmergencyReadOnly),
                _ => Err(format!(
                    "No transition defined for {} in CONTAINING state",
                    event
                )),
            },

            SafetyState::Quarantined => match event {
                TransitionEvent::RecoveryInitiated { .. } => Ok(SafetyState::Recovering),
                _ => Err(format!(
                    "No transition defined for {} in QUARANTINED state",
                    event
                )),
            },

            SafetyState::EmergencyReadOnly => match event {
                TransitionEvent::ThreatResolved { .. } => Ok(SafetyState::Recovering),
                TransitionEvent::RecoveryInitiated { .. } => Ok(SafetyState::Recovering),
                _ => Err(format!(
                    "No transition defined for {} in EMERGENCY_READ_ONLY state",
                    event
                )),
            },

            SafetyState::Recovering => match event {
                TransitionEvent::RecoveryComplete { .. } => Ok(SafetyState::Probation),
                TransitionEvent::ContainmentTimeout { .. } => Ok(SafetyState::Containing),
                TransitionEvent::FailureConfirmed { .. } => Ok(SafetyState::EmergencyReadOnly),
                _ => Err(format!(
                    "No transition defined for {} in RECOVERING state",
                    event
                )),
            },

            SafetyState::Probation => match event {
                TransitionEvent::VerificationPassed { .. } => Ok(SafetyState::Verified),
                TransitionEvent::AnomalyDetected { .. } => Ok(SafetyState::Suspected),
                TransitionEvent::WarningDetected { .. } => Ok(SafetyState::Degraded),
                _ => Err(format!(
                    "No transition defined for {} in PROBATION state",
                    event
                )),
            },

            SafetyState::Verified => match event {
                TransitionEvent::VerificationComplete { .. } => Ok(SafetyState::Normal),
                TransitionEvent::AnomalyDetected { .. } => Ok(SafetyState::Suspected),
                _ => Err(format!(
                    "No transition defined for {} in VERIFIED state",
                    event
                )),
            },
        }
    }
}

impl Default for SafetyStateMachine {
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
    fn test_initial_state() {
        let sm = SafetyStateMachine::new();
        assert_eq!(sm.current_state(), SafetyState::Normal);
    }

    #[test]
    fn test_normal_to_degraded() {
        let mut sm = SafetyStateMachine::new();
        let result = sm.transition(TransitionEvent::WarningDetected {
            component: "test".to_string(),
            message: "test warning".to_string(),
        });
        assert!(result.is_ok());
        assert_eq!(sm.current_state(), SafetyState::Degraded);
    }

    #[test]
    fn test_normal_to_suspected() {
        let mut sm = SafetyStateMachine::new();
        let result = sm.transition(TransitionEvent::AnomalyDetected {
            component: "test".to_string(),
            message: "test anomaly".to_string(),
        });
        assert!(result.is_ok());
        assert_eq!(sm.current_state(), SafetyState::Suspected);
    }

    #[test]
    fn test_degraded_to_normal() {
        let mut sm = SafetyStateMachine::new();
        sm.transition(TransitionEvent::WarningDetected {
            component: "test".to_string(),
            message: "test".to_string(),
        })
        .unwrap();

        let result = sm.transition(TransitionEvent::IssueResolved {
            component: "test".to_string(),
            message: "resolved".to_string(),
        });
        assert!(result.is_ok());
        assert_eq!(sm.current_state(), SafetyState::Normal);
    }

    #[test]
    fn test_forbidden_transition_blocked() {
        let mut sm = SafetyStateMachine::new();
        let result = sm.transition(TransitionEvent::WatchdogOverride {
            target: SafetyState::Quarantined,
            reason: "test".to_string(),
        });
        assert!(result.is_ok());

        // Quarantined → Normal is forbidden
        let result = sm.transition(TransitionEvent::WatchdogOverride {
            target: SafetyState::Normal,
            reason: "test".to_string(),
        });
        assert!(result.is_err());
    }

    #[test]
    fn test_catastrophic_threat_from_any_state() {
        let mut sm = SafetyStateMachine::new();
        let result = sm.transition(TransitionEvent::CatastrophicThreat {
            component: "test".to_string(),
            message: "catastrophic".to_string(),
        });
        assert!(result.is_ok());
        assert_eq!(sm.current_state(), SafetyState::EmergencyReadOnly);
    }

    #[test]
    fn test_full_recovery_cycle() {
        let mut sm = SafetyStateMachine::new();

        // Normal → Degraded
        sm.transition(TransitionEvent::WarningDetected {
            component: "test".to_string(),
            message: "warning".to_string(),
        })
        .unwrap();
        assert_eq!(sm.current_state(), SafetyState::Degraded);

        // Degraded → Suspected
        sm.transition(TransitionEvent::AnomalyDetected {
            component: "test".to_string(),
            message: "anomaly".to_string(),
        })
        .unwrap();
        assert_eq!(sm.current_state(), SafetyState::Suspected);

        // Suspected → Containing
        sm.transition(TransitionEvent::FailureConfirmed {
            invariant_id: "SAFETY-001".to_string(),
            message: "failure".to_string(),
        })
        .unwrap();
        assert_eq!(sm.current_state(), SafetyState::Containing);

        // Containing → Quarantined
        sm.transition(TransitionEvent::ContainmentComplete {
            component: "test".to_string(),
        })
        .unwrap();
        assert_eq!(sm.current_state(), SafetyState::Quarantined);

        // Quarantined → Recovering
        sm.transition(TransitionEvent::RecoveryInitiated {
            component: "test".to_string(),
        })
        .unwrap();
        assert_eq!(sm.current_state(), SafetyState::Recovering);

        // Recovering → Probation
        sm.transition(TransitionEvent::RecoveryComplete {
            component: "test".to_string(),
        })
        .unwrap();
        assert_eq!(sm.current_state(), SafetyState::Probation);

        // Probation → Verified
        sm.transition(TransitionEvent::VerificationPassed {
            component: "test".to_string(),
        })
        .unwrap();
        assert_eq!(sm.current_state(), SafetyState::Verified);

        // Verified → Normal
        sm.transition(TransitionEvent::VerificationComplete {
            component: "test".to_string(),
        })
        .unwrap();
        assert_eq!(sm.current_state(), SafetyState::Normal);
    }

    #[test]
    fn test_history_tracking() {
        let mut sm = SafetyStateMachine::new();
        assert_eq!(sm.history().len(), 0);

        sm.transition(TransitionEvent::WarningDetected {
            component: "test".to_string(),
            message: "test".to_string(),
        })
        .unwrap();

        assert_eq!(sm.history().len(), 1);
        assert_eq!(sm.history()[0].from, SafetyState::Normal);
        assert_eq!(sm.history()[0].to, SafetyState::Degraded);
    }
}
