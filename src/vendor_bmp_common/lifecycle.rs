//! Canonical engine lifecycle states.
//!
//! Every engine transitions through a well-defined lifecycle.
//! Core Orchestrator controls lifecycle transitions.
//!
//! ## State Machine
//!
//! ```text
//! DISCOVERED → REGISTERED → VALIDATING → INITIALIZING → READY
//!                                                          │
//!                   ┌──────────────────────────────────────┤
//!                   │                                      │
//!                   ▼                                      ▼
//!               DEGRADED                              DRAINING
//!                   │                                      │
//!                   ▼                                      ▼
//!              RECOVERING                             STOPPING
//!                   │                                      │
//!                   ▼                                      ▼
//!                 READY                                 STOPPED
//!                                                          │
//!                                                          ▼
//!                    ┌─────────────────────────────────────┤
//!                    │                                     │
//!                    ▼                                     ▼
//!                 FAILED                              QUARANTINED
//!                    │                                     │
//!                    ▼                                     ▼
//!              RECOVERING                            RECOVERING
//! ```

use std::fmt;

/// Canonical lifecycle state for BMP engines.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum LifecycleState {
    /// Engine has been discovered but not yet registered.
    Discovered,
    /// Engine is registered in the registry but not yet initialized.
    Registered,
    /// Engine is undergoing validation (dependencies, capabilities).
    Validating,
    /// Engine is initializing (loading state, warming caches).
    Initializing,
    /// Engine is ready to accept operations.
    Ready,
    /// Engine is operational but degraded (partial functionality).
    Degraded,
    /// Engine is being drained (no new operations accepted).
    Draining,
    /// Engine is shutting down.
    Stopping,
    /// Engine has stopped.
    Stopped,
    /// Engine has failed.
    Failed,
    /// Engine is quarantined (safety restriction).
    Quarantined,
    /// Engine is recovering from failure.
    Recovering,
}

impl LifecycleState {
    /// Whether the engine can accept operations in this state.
    pub fn accepts_operations(&self) -> bool {
        matches!(self, LifecycleState::Ready | LifecycleState::Degraded)
    }

    /// Whether the engine is in a terminal state.
    pub fn is_terminal(&self) -> bool {
        matches!(self, LifecycleState::Stopped)
    }

    /// Whether the engine is in an error state.
    pub fn is_error(&self) -> bool {
        matches!(
            self,
            LifecycleState::Failed | LifecycleState::Quarantined
        )
    }

    /// Whether the engine is transitioning (not stable).
    pub fn is_transitioning(&self) -> bool {
        matches!(
            self,
            LifecycleState::Discovered
                | LifecycleState::Registered
                | LifecycleState::Validating
                | LifecycleState::Initializing
                | LifecycleState::Draining
                | LifecycleState::Stopping
                | LifecycleState::Recovering
        )
    }

    /// Get the canonical string representation.
    pub fn as_str(&self) -> &'static str {
        match self {
            LifecycleState::Discovered => "DISCOVERED",
            LifecycleState::Registered => "REGISTERED",
            LifecycleState::Validating => "VALIDATING",
            LifecycleState::Initializing => "INITIALIZING",
            LifecycleState::Ready => "READY",
            LifecycleState::Degraded => "DEGRADED",
            LifecycleState::Draining => "DRAINING",
            LifecycleState::Stopping => "STOPPING",
            LifecycleState::Stopped => "STOPPED",
            LifecycleState::Failed => "FAILED",
            LifecycleState::Quarantined => "QUARANTINED",
            LifecycleState::Recovering => "RECOVERING",
        }
    }
}

impl fmt::Display for LifecycleState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

/// Valid lifecycle transitions.
pub fn is_valid_transition(from: &LifecycleState, to: &LifecycleState) -> bool {
    matches!(
        (from, to),
        // Discovered transitions
        (LifecycleState::Discovered, LifecycleState::Registered)
        // Registered transitions
        | (LifecycleState::Registered, LifecycleState::Validating)
        | (LifecycleState::Registered, LifecycleState::Failed)
        // Validating transitions
        | (LifecycleState::Validating, LifecycleState::Initializing)
        | (LifecycleState::Validating, LifecycleState::Failed)
        // Initializing transitions
        | (LifecycleState::Initializing, LifecycleState::Ready)
        | (LifecycleState::Initializing, LifecycleState::Degraded)
        | (LifecycleState::Initializing, LifecycleState::Failed)
        // Ready transitions
        | (LifecycleState::Ready, LifecycleState::Degraded)
        | (LifecycleState::Ready, LifecycleState::Draining)
        // Degraded transitions
        | (LifecycleState::Degraded, LifecycleState::Ready)
        | (LifecycleState::Degraded, LifecycleState::Draining)
        | (LifecycleState::Degraded, LifecycleState::Failed)
        // Draining transitions
        | (LifecycleState::Draining, LifecycleState::Stopping)
        | (LifecycleState::Draining, LifecycleState::Failed)
        // Stopping transitions
        | (LifecycleState::Stopping, LifecycleState::Stopped)
        | (LifecycleState::Stopping, LifecycleState::Failed)
        // Stopped transitions
        | (LifecycleState::Stopped, LifecycleState::Registered)
        // Failed transitions
        | (LifecycleState::Failed, LifecycleState::Recovering)
        | (LifecycleState::Failed, LifecycleState::Quarantined)
        // Recovering transitions
        | (LifecycleState::Recovering, LifecycleState::Ready)
        | (LifecycleState::Recovering, LifecycleState::Degraded)
        | (LifecycleState::Recovering, LifecycleState::Failed)
        | (LifecycleState::Recovering, LifecycleState::Quarantined)
        // Quarantined transitions
        | (LifecycleState::Quarantined, LifecycleState::Recovering)
    )
}

/// Lifecycle event — records state transitions with metadata.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LifecycleEvent {
    /// Engine that transitioned.
    pub engine_id: String,
    /// Previous state.
    pub from: LifecycleState,
    /// New state.
    pub to: LifecycleState,
    /// Reason for the transition.
    pub reason: String,
    /// Timestamp (ISO 8601).
    pub timestamp: String,
    /// Optional trace ID.
    pub trace_id: Option<String>,
}

impl LifecycleEvent {
    pub fn new(
        engine_id: impl Into<String>,
        from: LifecycleState,
        to: LifecycleState,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            engine_id: engine_id.into(),
            from,
            to,
            reason: reason.into(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            trace_id: None,
        }
    }

    /// Validate that this transition is legal.
    pub fn is_valid(&self) -> bool {
        is_valid_transition(&self.from, &self.to)
    }
}
