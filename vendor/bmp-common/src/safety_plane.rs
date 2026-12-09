//! Safety-plane abstraction for FailSafe integration.
//!
//! This module provides a minimal, reusable safety-plane contract that
//! wraps the existing FailSafe functionality without duplicating it.
//!
//! ## Design Principles
//!
//! 1. **Infrastructure, not engine** — FailSafe remains infrastructure
//! 2. **Minimal API** — Only the primitives Core needs
//! 3. **Real functionality** — Every method maps to existing FailSafe code
//! 4. **Fail-closed** — Deny by default when safety is uncertain

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Safety state for a component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SafetyState {
    /// Component is operating normally.
    Normal,
    /// Component is degraded but operational.
    Degraded,
    /// Component is suspected of failure.
    Suspected,
    /// Component is being contained.
    Containing,
    /// Component is quarantined (isolated).
    Quarantined,
    /// Component is in emergency read-only mode.
    EmergencyReadOnly,
    /// Component is recovering.
    Recovering,
    /// Component is under probation after recovery.
    Probation,
    /// Component is verified after recovery.
    Verified,
}

impl SafetyState {
    /// Whether the component can accept operations in this state.
    pub fn accepts_operations(&self) -> bool {
        matches!(
            self,
            SafetyState::Normal
                | SafetyState::Degraded
                | SafetyState::Probation
                | SafetyState::Verified
        )
    }

    /// Whether the component is in an error state.
    pub fn is_error(&self) -> bool {
        matches!(
            self,
            SafetyState::Suspected
                | SafetyState::Containing
                | SafetyState::Quarantined
                | SafetyState::EmergencyReadOnly
        )
    }
}

impl std::fmt::Display for SafetyState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SafetyState::Normal => write!(f, "NORMAL"),
            SafetyState::Degraded => write!(f, "DEGRADED"),
            SafetyState::Suspected => write!(f, "SUSPECTED"),
            SafetyState::Containing => write!(f, "CONTAINING"),
            SafetyState::Quarantined => write!(f, "QUARANTINED"),
            SafetyState::EmergencyReadOnly => write!(f, "EMERGENCY_READ_ONLY"),
            SafetyState::Recovering => write!(f, "RECOVERING"),
            SafetyState::Probation => write!(f, "PROBATION"),
            SafetyState::Verified => write!(f, "VERIFIED"),
        }
    }
}

/// Circuit breaker state for a component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum CircuitBreakerState {
    /// Circuit is closed (normal operation).
    Closed,
    /// Circuit is open (failing fast).
    Open,
    /// Circuit is half-open (testing recovery).
    HalfOpen,
}

/// Safety event for audit trail.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SafetyEvent {
    /// Event ID.
    pub id: String,
    /// Component that generated the event.
    pub component: String,
    /// Event type.
    pub event_type: SafetyEventType,
    /// Severity level.
    pub severity: SafetySeverity,
    /// Human-readable message.
    pub message: String,
    /// Timestamp.
    pub timestamp: String,
    /// Additional metadata.
    pub metadata: HashMap<String, String>,
}

/// Type of safety event.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SafetyEventType {
    /// Component failure detected.
    FailureDetected,
    /// Component recovered.
    RecoveryComplete,
    /// Circuit breaker tripped.
    CircuitBreakerTripped,
    /// Circuit breaker reset.
    CircuitBreakerReset,
    /// Component quarantined.
    Quarantined,
    /// Component released from quarantine.
    QuarantineReleased,
    /// Invariant violation.
    InvariantViolation,
    /// Safety limit exceeded.
    SafetyLimitExceeded,
}

/// Severity level for safety events.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum SafetySeverity {
    Info,
    Warning,
    Error,
    Critical,
    Catastrophic,
}

/// Reason a safety plane blocked an operation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SafetyBlockReason {
    /// Component is quarantined.
    Quarantined,
    /// Circuit breaker is open.
    CircuitBreakerOpen,
    /// Component is in an error state.
    ComponentError,
    /// Safety budget exceeded.
    BudgetExceeded,
    /// Emergency read-only mode.
    EmergencyReadOnly,
    /// Custom reason.
    Custom(String),
}

impl std::fmt::Display for SafetyBlockReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SafetyBlockReason::Quarantined => write!(f, "QUARANTINED"),
            SafetyBlockReason::CircuitBreakerOpen => write!(f, "CIRCUIT_BREAKER_OPEN"),
            SafetyBlockReason::ComponentError => write!(f, "COMPONENT_ERROR"),
            SafetyBlockReason::BudgetExceeded => write!(f, "BUDGET_EXCEEDED"),
            SafetyBlockReason::EmergencyReadOnly => write!(f, "EMERGENCY_READ_ONLY"),
            SafetyBlockReason::Custom(msg) => write!(f, "CUSTOM: {}", msg),
        }
    }
}

/// Safety-plane interface that Core can consume.
///
/// This trait defines the minimum safety primitives Core needs.
/// FailSafe implements this trait.
pub trait SafetyPlane: Send + Sync {
    /// Get the safety state of a component.
    fn get_state(&self, component_id: &str) -> SafetyState;

    /// Report a failure for a component.
    fn report_failure(&self, component_id: &str, reason: &str) -> SafetyState;

    /// Report recovery for a component.
    fn report_recovery(&self, component_id: &str) -> SafetyState;

    /// Check if a component is quarantined.
    fn is_quarantined(&self, component_id: &str) -> bool;

    /// Quarantine a component.
    fn quarantine(&self, component_id: &str, reason: &str) -> SafetyState;

    /// Release a component from quarantine.
    fn release(&self, component_id: &str) -> SafetyState;

    /// Get circuit breaker state for a component.
    fn circuit_breaker_state(&self, component_id: &str) -> CircuitBreakerState;

    /// Record a safety event.
    fn record_event(&self, event: SafetyEvent);

    /// Get recent safety events.
    fn recent_events(&self, component_id: &str, limit: usize) -> Vec<SafetyEvent>;

    /// Check if a component can accept operations.
    fn can_accept_operations(&self, component_id: &str) -> bool;

    /// Check if the safety plane itself is healthy and trustworthy.
    ///
    /// Returns `true` only if the plane's internal state is consistent
    /// and it can be trusted to make safety decisions.
    ///
    /// If this returns `false`, all dispatch should be denied (fail-closed).
    fn is_healthy(&self) -> bool {
        true // default: assume healthy
    }
}

/// In-memory safety plane implementation for testing.
pub struct InMemorySafetyPlane {
    /// Component states.
    states: Mutex<HashMap<String, SafetyState>>,
    /// Circuit breaker states.
    circuit_breakers: Mutex<HashMap<String, CircuitBreakerState>>,
    /// Failure counts.
    failure_counts: Mutex<HashMap<String, u32>>,
    /// Event log.
    events: Mutex<Vec<SafetyEvent>>,
}

impl InMemorySafetyPlane {
    /// Create a new in-memory safety plane.
    pub fn new() -> Self {
        Self {
            states: Mutex::new(HashMap::new()),
            circuit_breakers: Mutex::new(HashMap::new()),
            failure_counts: Mutex::new(HashMap::new()),
            events: Mutex::new(Vec::new()),
        }
    }

    /// Reset all state.
    pub fn reset(&self) {
        self.states.lock().unwrap().clear();
        self.circuit_breakers.lock().unwrap().clear();
        self.failure_counts.lock().unwrap().clear();
        self.events.lock().unwrap().clear();
    }
}

impl Default for InMemorySafetyPlane {
    fn default() -> Self {
        Self::new()
    }
}

impl SafetyPlane for InMemorySafetyPlane {
    fn get_state(&self, component_id: &str) -> SafetyState {
        self.states
            .lock()
            .unwrap()
            .get(component_id)
            .copied()
            .unwrap_or(SafetyState::Normal)
    }

    fn report_failure(&self, component_id: &str, reason: &str) -> SafetyState {
        let mut states = self.states.lock().unwrap();
        let mut counts = self.failure_counts.lock().unwrap();

        let count = counts.entry(component_id.to_string()).or_insert(0);
        *count += 1;

        let new_state = match *count {
            1 => SafetyState::Degraded,
            2 => SafetyState::Suspected,
            3 => SafetyState::Containing,
            _ => SafetyState::Quarantined,
        };

        states.insert(component_id.to_string(), new_state);

        // Trip circuit breaker after 3 failures
        if *count >= 3 {
            self.circuit_breakers
                .lock()
                .unwrap()
                .insert(component_id.to_string(), CircuitBreakerState::Open);
        }

        // Record event
        let event = SafetyEvent {
            id: format!(
                "{}-{}",
                component_id,
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_millis()
            ),
            component: component_id.to_string(),
            event_type: SafetyEventType::FailureDetected,
            severity: SafetySeverity::Error,
            message: reason.to_string(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            metadata: HashMap::new(),
        };
        self.events.lock().unwrap().push(event);

        new_state
    }

    fn report_recovery(&self, component_id: &str) -> SafetyState {
        let mut states = self.states.lock().unwrap();
        let mut counts = self.failure_counts.lock().unwrap();

        states.insert(component_id.to_string(), SafetyState::Verified);
        counts.insert(component_id.to_string(), 0);

        // Reset circuit breaker
        self.circuit_breakers
            .lock()
            .unwrap()
            .insert(component_id.to_string(), CircuitBreakerState::Closed);

        SafetyState::Verified
    }

    fn is_quarantined(&self, component_id: &str) -> bool {
        self.get_state(component_id) == SafetyState::Quarantined
    }

    fn quarantine(&self, component_id: &str, reason: &str) -> SafetyState {
        let mut states = self.states.lock().unwrap();
        states.insert(component_id.to_string(), SafetyState::Quarantined);

        let event = SafetyEvent {
            id: format!(
                "{}-quarantine-{}",
                component_id,
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_millis()
            ),
            component: component_id.to_string(),
            event_type: SafetyEventType::Quarantined,
            severity: SafetySeverity::Critical,
            message: reason.to_string(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            metadata: HashMap::new(),
        };
        self.events.lock().unwrap().push(event);

        SafetyState::Quarantined
    }

    fn release(&self, component_id: &str) -> SafetyState {
        let mut states = self.states.lock().unwrap();
        states.insert(component_id.to_string(), SafetyState::Normal);

        let event = SafetyEvent {
            id: format!(
                "{}-release-{}",
                component_id,
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_millis()
            ),
            component: component_id.to_string(),
            event_type: SafetyEventType::QuarantineReleased,
            severity: SafetySeverity::Info,
            message: "Released from quarantine".to_string(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            metadata: HashMap::new(),
        };
        self.events.lock().unwrap().push(event);

        SafetyState::Normal
    }

    fn circuit_breaker_state(&self, component_id: &str) -> CircuitBreakerState {
        self.circuit_breakers
            .lock()
            .unwrap()
            .get(component_id)
            .copied()
            .unwrap_or(CircuitBreakerState::Closed)
    }

    fn record_event(&self, event: SafetyEvent) {
        self.events.lock().unwrap().push(event);
    }

    fn recent_events(&self, component_id: &str, limit: usize) -> Vec<SafetyEvent> {
        self.events
            .lock()
            .unwrap()
            .iter()
            .filter(|e| e.component == component_id)
            .cloned()
            .rev()
            .take(limit)
            .collect()
    }

    fn can_accept_operations(&self, component_id: &str) -> bool {
        let state = self.get_state(component_id);
        let cb = self.circuit_breaker_state(component_id);

        state.accepts_operations() && cb != CircuitBreakerState::Open
    }

    fn is_healthy(&self) -> bool {
        // Check that internal locks are not poisoned and state is consistent.
        // If any Mutex is poisoned, the plane is unhealthy.
        if self.states.lock().is_err() {
            return false;
        }
        if self.circuit_breakers.lock().is_err() {
            return false;
        }
        if self.failure_counts.lock().is_err() {
            return false;
        }
        if self.events.lock().is_err() {
            return false;
        }
        true
    }
}

/// Shared safety plane (Arc-wrapped).
pub type SharedSafetyPlane = Arc<dyn SafetyPlane>;

/// Create a shared in-memory safety plane.
pub fn new_shared_safety_plane() -> SharedSafetyPlane {
    Arc::new(InMemorySafetyPlane::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_initial_state() {
        let plane = InMemorySafetyPlane::new();
        assert_eq!(plane.get_state("engine_a"), SafetyState::Normal);
    }

    #[test]
    fn test_failure_escalation() {
        let plane = InMemorySafetyPlane::new();

        // First failure → Degraded
        let state = plane.report_failure("engine_a", "first failure");
        assert_eq!(state, SafetyState::Degraded);

        // Second failure → Suspected
        let state = plane.report_failure("engine_a", "second failure");
        assert_eq!(state, SafetyState::Suspected);

        // Third failure → Containing
        let state = plane.report_failure("engine_a", "third failure");
        assert_eq!(state, SafetyState::Containing);

        // Fourth failure → Quarantined
        let state = plane.report_failure("engine_a", "fourth failure");
        assert_eq!(state, SafetyState::Quarantined);
        assert!(plane.is_quarantined("engine_a"));
    }

    #[test]
    fn test_circuit_breaker_trips() {
        let plane = InMemorySafetyPlane::new();

        assert_eq!(
            plane.circuit_breaker_state("engine_a"),
            CircuitBreakerState::Closed
        );

        // Three failures trip the circuit breaker
        plane.report_failure("engine_a", "f1");
        plane.report_failure("engine_a", "f2");
        plane.report_failure("engine_a", "f3");

        assert_eq!(
            plane.circuit_breaker_state("engine_a"),
            CircuitBreakerState::Open
        );
        assert!(!plane.can_accept_operations("engine_a"));
    }

    #[test]
    fn test_recovery_resets() {
        let plane = InMemorySafetyPlane::new();

        plane.report_failure("engine_a", "f1");
        plane.report_failure("engine_a", "f2");
        plane.report_failure("engine_a", "f3");

        assert!(!plane.can_accept_operations("engine_a"));

        plane.report_recovery("engine_a");

        assert!(plane.can_accept_operations("engine_a"));
        assert_eq!(
            plane.circuit_breaker_state("engine_a"),
            CircuitBreakerState::Closed
        );
    }

    #[test]
    fn test_quarantine_blocks_operations() {
        let plane = InMemorySafetyPlane::new();

        plane.quarantine("engine_a", "safety violation");

        assert!(plane.is_quarantined("engine_a"));
        assert!(!plane.can_accept_operations("engine_a"));
    }

    #[test]
    fn test_release_restores_operations() {
        let plane = InMemorySafetyPlane::new();

        plane.quarantine("engine_a", "safety violation");
        assert!(!plane.can_accept_operations("engine_a"));

        plane.release("engine_a");
        assert!(plane.can_accept_operations("engine_a"));
        assert!(!plane.is_quarantined("engine_a"));
    }

    #[test]
    fn test_event_recording() {
        let plane = InMemorySafetyPlane::new();

        plane.report_failure("engine_a", "failure");
        plane.report_failure("engine_a", "failure2");

        let events = plane.recent_events("engine_a", 10);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].event_type, SafetyEventType::FailureDetected);
        assert_eq!(events[1].event_type, SafetyEventType::FailureDetected);
    }

    #[test]
    fn test_independent_components() {
        let plane = InMemorySafetyPlane::new();

        plane.report_failure("engine_a", "failure");
        plane.report_failure("engine_a", "failure");

        // engine_b should still be normal
        assert_eq!(plane.get_state("engine_b"), SafetyState::Normal);
        assert!(plane.can_accept_operations("engine_b"));
    }
}
