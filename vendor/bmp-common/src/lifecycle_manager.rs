//! Lifecycle manager for engine state tracking.
//!
//! Provides a reusable lifecycle manager that engines can embed to track
//! and validate state transitions.

use std::sync::RwLock;

use super::{is_valid_transition, LifecycleEvent, LifecycleState};

/// Lifecycle manager that tracks engine state with transition validation.
///
/// Usage:
/// ```ignore
/// use bmp_common::lifecycle::LifecycleManager;
///
/// let lm = LifecycleManager::new("my_engine");
/// assert_eq!(lm.state(), LifecycleState::Discovered);
///
/// lm.transition(LifecycleState::Registered, "registered by core").unwrap();
/// assert_eq!(lm.state(), LifecycleState::Registered);
/// ```
pub struct LifecycleManager {
    /// Engine identifier.
    engine_id: String,
    /// Current state.
    state: RwLock<LifecycleState>,
    /// Transition history.
    history: RwLock<Vec<LifecycleEvent>>,
}

impl LifecycleManager {
    /// Create a new lifecycle manager in the Discovered state.
    pub fn new(engine_id: impl Into<String>) -> Self {
        Self {
            engine_id: engine_id.into(),
            state: RwLock::new(LifecycleState::Discovered),
            history: RwLock::new(Vec::new()),
        }
    }

    /// Get the current lifecycle state.
    pub fn state(&self) -> LifecycleState {
        self.state.read().unwrap().clone()
    }

    /// Attempt a lifecycle transition.
    ///
    /// Returns Ok(()) on success, Err(message) on invalid transition.
    pub fn transition(&self, to: LifecycleState, reason: impl Into<String>) -> Result<(), String> {
        let from = self.state.read().unwrap().clone();

        if !is_valid_transition(&from, &to) {
            return Err(format!(
                "Invalid lifecycle transition: {} → {} (engine: {})",
                from, to, self.engine_id
            ));
        }

        // Record the event
        let event = LifecycleEvent::new(&self.engine_id, from, to.clone(), reason);
        {
            let mut history = self.history.write().unwrap();
            history.push(event);
        }

        // Apply the transition
        {
            let mut state = self.state.write().unwrap();
            *state = to;
        }

        Ok(())
    }

    /// Check if the engine can accept operations.
    pub fn accepts_operations(&self) -> bool {
        self.state.read().unwrap().accepts_operations()
    }

    /// Check if the engine is in a terminal state.
    pub fn is_terminal(&self) -> bool {
        self.state.read().unwrap().is_terminal()
    }

    /// Check if the engine is in an error state.
    pub fn is_error(&self) -> bool {
        self.state.read().unwrap().is_error()
    }

    /// Get the transition history.
    pub fn history(&self) -> Vec<LifecycleEvent> {
        self.history.read().unwrap().clone()
    }

    /// Get the engine ID.
    pub fn engine_id(&self) -> &str {
        &self.engine_id
    }

    /// Convenience: transition to Ready from any valid state.
    pub fn mark_ready(&self) -> Result<(), String> {
        let current = self.state.read().unwrap().clone();
        match current {
            LifecycleState::Initializing => {
                self.transition(LifecycleState::Ready, "initialization complete")
            }
            LifecycleState::Degraded => {
                self.transition(LifecycleState::Ready, "recovered from degraded")
            }
            LifecycleState::Recovering => {
                self.transition(LifecycleState::Ready, "recovery complete")
            }
            _ => Err(format!(
                "Cannot mark ready from state {} (engine: {})",
                current, self.engine_id
            )),
        }
    }

    /// Convenience: transition to Failed from any valid state.
    pub fn mark_failed(&self, reason: impl Into<String>) -> Result<(), String> {
        let current = self.state.read().unwrap().clone();
        if current.is_terminal() {
            return Err(format!(
                "Cannot fail from terminal state {} (engine: {})",
                current, self.engine_id
            ));
        }
        self.transition(LifecycleState::Failed, reason)
    }

    /// Convenience: begin draining.
    pub fn begin_drain(&self) -> Result<(), String> {
        let current = self.state.read().unwrap().clone();
        match current {
            LifecycleState::Ready | LifecycleState::Degraded => {
                self.transition(LifecycleState::Draining, "drain initiated")
            }
            _ => Err(format!(
                "Cannot drain from state {} (engine: {})",
                current, self.engine_id
            )),
        }
    }

    /// Convenience: complete shutdown.
    pub fn complete_shutdown(&self) -> Result<(), String> {
        let current = self.state.read().unwrap().clone();
        match current {
            LifecycleState::Stopping => {
                self.transition(LifecycleState::Stopped, "shutdown complete")
            }
            _ => Err(format!(
                "Cannot complete shutdown from state {} (engine: {})",
                current, self.engine_id
            )),
        }
    }
}

/// Shared lifecycle manager (Arc-wrapped for engine embedding).
pub type SharedLifecycleManager = std::sync::Arc<LifecycleManager>;

/// Create a shared lifecycle manager.
pub fn new_shared_lifecycle(engine_id: impl Into<String>) -> SharedLifecycleManager {
    std::sync::Arc::new(LifecycleManager::new(engine_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_initial_state() {
        let lm = LifecycleManager::new("test_engine");
        assert_eq!(lm.state(), LifecycleState::Discovered);
    }

    #[test]
    fn test_valid_transitions() {
        let lm = LifecycleManager::new("test_engine");

        lm.transition(LifecycleState::Registered, "registered")
            .unwrap();
        assert_eq!(lm.state(), LifecycleState::Registered);

        lm.transition(LifecycleState::Validating, "validating")
            .unwrap();
        assert_eq!(lm.state(), LifecycleState::Validating);

        lm.transition(LifecycleState::Initializing, "initializing")
            .unwrap();
        assert_eq!(lm.state(), LifecycleState::Initializing);

        lm.transition(LifecycleState::Ready, "ready").unwrap();
        assert_eq!(lm.state(), LifecycleState::Ready);
    }

    #[test]
    fn test_invalid_transition() {
        let lm = LifecycleManager::new("test_engine");

        let result = lm.transition(LifecycleState::Ready, "skip to ready");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Invalid lifecycle transition"));
    }

    #[test]
    fn test_mark_ready() {
        let lm = LifecycleManager::new("test_engine");
        lm.transition(LifecycleState::Registered, "reg").unwrap();
        lm.transition(LifecycleState::Validating, "val").unwrap();
        lm.transition(LifecycleState::Initializing, "init").unwrap();

        lm.mark_ready().unwrap();
        assert_eq!(lm.state(), LifecycleState::Ready);
    }

    #[test]
    fn test_mark_failed_from_initializing() {
        let lm = LifecycleManager::new("test_engine");
        lm.transition(LifecycleState::Registered, "reg").unwrap();
        lm.transition(LifecycleState::Validating, "val").unwrap();
        lm.transition(LifecycleState::Initializing, "init").unwrap();

        lm.mark_failed("something broke").unwrap();
        assert_eq!(lm.state(), LifecycleState::Failed);
    }

    #[test]
    fn test_drain_and_shutdown() {
        let lm = LifecycleManager::new("test_engine");
        lm.transition(LifecycleState::Registered, "reg").unwrap();
        lm.transition(LifecycleState::Validating, "val").unwrap();
        lm.transition(LifecycleState::Initializing, "init").unwrap();
        lm.transition(LifecycleState::Ready, "ready").unwrap();

        lm.begin_drain().unwrap();
        assert_eq!(lm.state(), LifecycleState::Draining);

        lm.transition(LifecycleState::Stopping, "stopping").unwrap();
        assert_eq!(lm.state(), LifecycleState::Stopping);

        lm.complete_shutdown().unwrap();
        assert_eq!(lm.state(), LifecycleState::Stopped);
        assert!(lm.is_terminal());
    }

    #[test]
    fn test_accepts_operations() {
        let lm = LifecycleManager::new("test_engine");
        assert!(!lm.accepts_operations());

        lm.transition(LifecycleState::Registered, "reg").unwrap();
        lm.transition(LifecycleState::Validating, "val").unwrap();
        lm.transition(LifecycleState::Initializing, "init").unwrap();
        lm.transition(LifecycleState::Ready, "ready").unwrap();

        assert!(lm.accepts_operations());
    }

    #[test]
    fn test_history() {
        let lm = LifecycleManager::new("test_engine");
        lm.transition(LifecycleState::Registered, "reg").unwrap();
        lm.transition(LifecycleState::Validating, "val").unwrap();

        let history = lm.history();
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].from, LifecycleState::Discovered);
        assert_eq!(history[0].to, LifecycleState::Registered);
        assert_eq!(history[1].from, LifecycleState::Registered);
        assert_eq!(history[1].to, LifecycleState::Validating);
    }

    #[test]
    fn test_degraded_recovery() {
        let lm = LifecycleManager::new("test_engine");
        lm.transition(LifecycleState::Registered, "reg").unwrap();
        lm.transition(LifecycleState::Validating, "val").unwrap();
        lm.transition(LifecycleState::Initializing, "init").unwrap();
        lm.transition(LifecycleState::Ready, "ready").unwrap();

        lm.transition(LifecycleState::Degraded, "degraded").unwrap();
        assert_eq!(lm.state(), LifecycleState::Degraded);
        assert!(lm.accepts_operations());

        lm.mark_ready().unwrap();
        assert_eq!(lm.state(), LifecycleState::Ready);
    }

    #[test]
    fn test_failure_to_quarantine() {
        let lm = LifecycleManager::new("test_engine");
        lm.transition(LifecycleState::Registered, "reg").unwrap();
        lm.transition(LifecycleState::Validating, "val").unwrap();
        lm.transition(LifecycleState::Initializing, "init").unwrap();
        lm.transition(LifecycleState::Ready, "ready").unwrap();

        // From Ready, must go to Degraded first, then Failed
        lm.transition(LifecycleState::Degraded, "degraded").unwrap();
        lm.mark_failed("critical failure").unwrap();
        assert_eq!(lm.state(), LifecycleState::Failed);

        lm.transition(LifecycleState::Quarantined, "quarantine")
            .unwrap();
        assert_eq!(lm.state(), LifecycleState::Quarantined);
        assert!(lm.is_error());
    }

    #[test]
    fn test_recovery_from_failure() {
        let lm = LifecycleManager::new("test_engine");
        lm.transition(LifecycleState::Registered, "reg").unwrap();
        lm.transition(LifecycleState::Validating, "val").unwrap();
        lm.transition(LifecycleState::Initializing, "init").unwrap();
        lm.transition(LifecycleState::Ready, "ready").unwrap();

        // From Ready, must go to Degraded first, then Failed
        lm.transition(LifecycleState::Degraded, "degraded").unwrap();
        lm.mark_failed("failure").unwrap();
        lm.transition(LifecycleState::Recovering, "recovering")
            .unwrap();
        assert_eq!(lm.state(), LifecycleState::Recovering);

        lm.mark_ready().unwrap();
        assert_eq!(lm.state(), LifecycleState::Ready);
    }
}
