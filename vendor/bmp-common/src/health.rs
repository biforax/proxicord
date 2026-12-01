//! Canonical health state and health report types.
//!
//! Every engine exposes health information through a standardized interface.
//! Core Orchestrator aggregates health reports for system-wide visibility.

use std::collections::HashMap;

/// Health state for an engine.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HealthState {
    /// Engine is healthy and fully operational.
    Healthy,
    /// Engine is operational but with degraded performance or partial functionality.
    Degraded,
    /// Engine is unhealthy but still responding.
    Unhealthy,
    /// Engine is not responding.
    Unreachable,
    /// Engine state is unknown.
    Unknown,
}

impl HealthState {
    /// Whether the engine can accept operations.
    pub fn accepts_operations(&self) -> bool {
        matches!(self, HealthState::Healthy | HealthState::Degraded)
    }

    /// Whether the engine is in an error state.
    pub fn is_error(&self) -> bool {
        matches!(self, HealthState::Unhealthy | HealthState::Unreachable)
    }
}

/// Complete health report from an engine.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HealthReport {
    /// Engine identifier.
    pub engine_id: String,
    /// Current health state.
    pub state: HealthState,
    /// Human-readable health message.
    pub message: String,
    /// Uptime in seconds.
    pub uptime_seconds: u64,
    /// Current metrics snapshot.
    pub metrics: HashMap<String, String>,
    /// Diagnostic information.
    pub diagnostics: Vec<String>,
    /// Timestamp of this report.
    pub timestamp: String,
    /// Optional sub-component health reports.
    pub components: Vec<HealthReport>,
}

impl HealthReport {
    /// Create a healthy report.
    pub fn healthy(engine_id: impl Into<String>) -> Self {
        Self {
            engine_id: engine_id.into(),
            state: HealthState::Healthy,
            message: "healthy".to_string(),
            uptime_seconds: 0,
            metrics: HashMap::new(),
            diagnostics: Vec::new(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            components: Vec::new(),
        }
    }

    /// Create a degraded report.
    pub fn degraded(engine_id: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            engine_id: engine_id.into(),
            state: HealthState::Degraded,
            message: message.into(),
            uptime_seconds: 0,
            metrics: HashMap::new(),
            diagnostics: Vec::new(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            components: Vec::new(),
        }
    }

    /// Create an unhealthy report.
    pub fn unhealthy(engine_id: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            engine_id: engine_id.into(),
            state: HealthState::Unhealthy,
            message: message.into(),
            uptime_seconds: 0,
            metrics: HashMap::new(),
            diagnostics: Vec::new(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            components: Vec::new(),
        }
    }

    /// Check if the engine can accept operations.
    pub fn accepts_operations(&self) -> bool {
        self.state.accepts_operations()
    }
}
