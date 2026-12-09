//! Foundation-level observability for engine correlation.
//!
//! This module provides canonical observability primitives that enable
//! correlation of requests across engine boundaries.
//!
//! ## Correlation Model
//!
//! Every engine operation should be correlatable through:
//! - request_id — unique per request
//! - trace_id — unique per distributed trace
//! - engine_id — which engine processed the request
//! - operation_id — which operation was executed
//! - duration — how long the operation took
//! - outcome — success/failure
//! - error — error details if failed

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Correlation context for a single request.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CorrelationContext {
    /// Unique request identifier.
    pub request_id: String,
    /// Distributed trace identifier.
    pub trace_id: String,
    /// Engine that processed the request.
    pub engine_id: String,
    /// Operation that was executed.
    pub operation_code: u16,
    /// When the request started.
    pub started_at: String,
    /// Duration in milliseconds (if completed).
    pub duration_ms: Option<u64>,
    /// Outcome of the request.
    pub outcome: RequestOutcome,
    /// Error message if failed.
    pub error: Option<String>,
    /// Tenant context (safe for logging).
    pub tenant_id: String,
    /// Additional metadata.
    pub metadata: HashMap<String, String>,
}

/// Outcome of a request.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum RequestOutcome {
    /// Request completed successfully.
    Success,
    /// Request failed.
    Failure,
    /// Request was rejected (invalid input).
    Rejected,
    /// Request timed out.
    Timeout,
    /// Request was cancelled.
    Cancelled,
    /// Request is still in progress.
    InProgress,
}

impl std::fmt::Display for RequestOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RequestOutcome::Success => write!(f, "SUCCESS"),
            RequestOutcome::Failure => write!(f, "FAILURE"),
            RequestOutcome::Rejected => write!(f, "REJECTED"),
            RequestOutcome::Timeout => write!(f, "TIMEOUT"),
            RequestOutcome::Cancelled => write!(f, "CANCELLED"),
            RequestOutcome::InProgress => write!(f, "IN_PROGRESS"),
        }
    }
}

/// Lifecycle event for observability.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LifecycleObservabilityEvent {
    /// Engine that transitioned.
    pub engine_id: String,
    /// Previous state.
    pub from_state: String,
    /// New state.
    pub to_state: String,
    /// Reason for transition.
    pub reason: String,
    /// Timestamp.
    pub timestamp: String,
    /// Request ID (if triggered by a request).
    pub request_id: Option<String>,
    /// Trace ID (if part of a distributed trace).
    pub trace_id: Option<String>,
}

/// Safety event for observability.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SafetyObservabilityEvent {
    /// Component affected.
    pub component_id: String,
    /// Event type.
    pub event_type: String,
    /// Severity.
    pub severity: String,
    /// Message.
    pub message: String,
    /// Timestamp.
    pub timestamp: String,
    /// Request ID (if triggered by a request).
    pub request_id: Option<String>,
}

/// Correlation store for observability.
pub struct CorrelationStore {
    /// Recent correlation contexts.
    contexts: Mutex<Vec<CorrelationContext>>,
    /// Lifecycle events.
    lifecycle_events: Mutex<Vec<LifecycleObservabilityEvent>>,
    /// Safety events.
    safety_events: Mutex<Vec<SafetyObservabilityEvent>>,
    /// Maximum entries to keep.
    max_entries: usize,
}

impl CorrelationStore {
    /// Create a new correlation store.
    pub fn new(max_entries: usize) -> Self {
        Self {
            contexts: Mutex::new(Vec::new()),
            lifecycle_events: Mutex::new(Vec::new()),
            safety_events: Mutex::new(Vec::new()),
            max_entries,
        }
    }

    /// Record a correlation context.
    pub fn record_context(&self, context: CorrelationContext) {
        let mut contexts = self.contexts.lock().unwrap();
        if contexts.len() >= self.max_entries {
            contexts.remove(0);
        }
        contexts.push(context);
    }

    /// Record a lifecycle event.
    pub fn record_lifecycle_event(&self, event: LifecycleObservabilityEvent) {
        let mut events = self.lifecycle_events.lock().unwrap();
        if events.len() >= self.max_entries {
            events.remove(0);
        }
        events.push(event);
    }

    /// Record a safety event.
    pub fn record_safety_event(&self, event: SafetyObservabilityEvent) {
        let mut events = self.safety_events.lock().unwrap();
        if events.len() >= self.max_entries {
            events.remove(0);
        }
        events.push(event);
    }

    /// Get recent contexts for a request.
    pub fn recent_contexts(&self, request_id: &str, limit: usize) -> Vec<CorrelationContext> {
        self.contexts
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.request_id == request_id)
            .cloned()
            .take(limit)
            .collect()
    }

    /// Get recent contexts for a trace.
    pub fn trace_contexts(&self, trace_id: &str) -> Vec<CorrelationContext> {
        self.contexts
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.trace_id == trace_id)
            .cloned()
            .collect()
    }

    /// Get recent contexts for an engine.
    pub fn engine_contexts(&self, engine_id: &str, limit: usize) -> Vec<CorrelationContext> {
        self.contexts
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.engine_id == engine_id)
            .cloned()
            .take(limit)
            .collect()
    }

    /// Get recent lifecycle events for an engine.
    pub fn lifecycle_events(
        &self,
        engine_id: &str,
        limit: usize,
    ) -> Vec<LifecycleObservabilityEvent> {
        self.lifecycle_events
            .lock()
            .unwrap()
            .iter()
            .filter(|e| e.engine_id == engine_id)
            .cloned()
            .take(limit)
            .collect()
    }

    /// Get recent safety events for a component.
    pub fn safety_events(&self, component_id: &str, limit: usize) -> Vec<SafetyObservabilityEvent> {
        self.safety_events
            .lock()
            .unwrap()
            .iter()
            .filter(|e| e.component_id == component_id)
            .cloned()
            .take(limit)
            .collect()
    }

    /// Get total context count.
    pub fn context_count(&self) -> usize {
        self.contexts.lock().unwrap().len()
    }

    /// Clear all data.
    pub fn clear(&self) {
        self.contexts.lock().unwrap().clear();
        self.lifecycle_events.lock().unwrap().clear();
        self.safety_events.lock().unwrap().clear();
    }
}

impl Default for CorrelationStore {
    fn default() -> Self {
        Self::new(10000)
    }
}

/// Create a new correlation context from a request.
pub fn new_correlation_context(
    request_id: impl Into<String>,
    trace_id: impl Into<String>,
    engine_id: impl Into<String>,
    operation_code: u16,
    tenant_id: impl Into<String>,
) -> CorrelationContext {
    CorrelationContext {
        request_id: request_id.into(),
        trace_id: trace_id.into(),
        engine_id: engine_id.into(),
        operation_code,
        started_at: chrono::Utc::now().to_rfc3339(),
        duration_ms: None,
        outcome: RequestOutcome::InProgress,
        error: None,
        tenant_id: tenant_id.into(),
        metadata: HashMap::new(),
    }
}

/// Timer for measuring operation duration.
pub struct OperationTimer {
    /// When the operation started.
    started: Instant,
    /// Request ID.
    request_id: String,
    /// Trace ID.
    trace_id: String,
}

impl OperationTimer {
    /// Create a new operation timer.
    pub fn new(request_id: impl Into<String>, trace_id: impl Into<String>) -> Self {
        Self {
            started: Instant::now(),
            request_id: request_id.into(),
            trace_id: trace_id.into(),
        }
    }

    /// Complete the operation and return duration in milliseconds.
    pub fn complete(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    /// Get the request ID.
    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    /// Get the trace ID.
    pub fn trace_id(&self) -> &str {
        &self.trace_id
    }
}

/// Shared correlation store.
pub type SharedCorrelationStore = Arc<CorrelationStore>;

/// Create a shared correlation store.
pub fn new_shared_correlation_store() -> SharedCorrelationStore {
    Arc::new(CorrelationStore::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_correlation_context_creation() {
        let ctx = new_correlation_context("req-1", "trace-1", "engine-a", 0x1000, "tenant-a");
        assert_eq!(ctx.request_id, "req-1");
        assert_eq!(ctx.trace_id, "trace-1");
        assert_eq!(ctx.engine_id, "engine-a");
        assert_eq!(ctx.operation_code, 0x1000);
        assert_eq!(ctx.outcome, RequestOutcome::InProgress);
    }

    #[test]
    fn test_correlation_store() {
        let store = CorrelationStore::new(100);

        let ctx = new_correlation_context("req-1", "trace-1", "engine-a", 0x1000, "tenant-a");
        store.record_context(ctx);

        assert_eq!(store.context_count(), 1);

        let contexts = store.recent_contexts("req-1", 10);
        assert_eq!(contexts.len(), 1);
        assert_eq!(contexts[0].engine_id, "engine-a");
    }

    #[test]
    fn test_trace_correlation() {
        let store = CorrelationStore::new(100);

        // Multiple requests in same trace
        store.record_context(new_correlation_context(
            "req-1", "trace-1", "engine-a", 0x1000, "tenant-a",
        ));
        store.record_context(new_correlation_context(
            "req-2", "trace-1", "engine-b", 0x2000, "tenant-a",
        ));
        store.record_context(new_correlation_context(
            "req-3", "trace-1", "engine-c", 0x3000, "tenant-a",
        ));

        let contexts = store.trace_contexts("trace-1");
        assert_eq!(contexts.len(), 3);
    }

    #[test]
    fn test_engine_contexts() {
        let store = CorrelationStore::new(100);

        store.record_context(new_correlation_context(
            "req-1", "trace-1", "engine-a", 0x1000, "tenant-a",
        ));
        store.record_context(new_correlation_context(
            "req-2", "trace-2", "engine-a", 0x1001, "tenant-b",
        ));
        store.record_context(new_correlation_context(
            "req-3", "trace-3", "engine-b", 0x2000, "tenant-a",
        ));

        let contexts = store.engine_contexts("engine-a", 10);
        assert_eq!(contexts.len(), 2);
    }

    #[test]
    fn test_lifecycle_events() {
        let store = CorrelationStore::new(100);

        let event = LifecycleObservabilityEvent {
            engine_id: "engine-a".to_string(),
            from_state: "INITIALIZING".to_string(),
            to_state: "READY".to_string(),
            reason: "initialization complete".to_string(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            request_id: Some("req-1".to_string()),
            trace_id: Some("trace-1".to_string()),
        };
        store.record_lifecycle_event(event);

        let events = store.lifecycle_events("engine-a", 10);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].to_state, "READY");
    }

    #[test]
    fn test_operation_timer() {
        let timer = OperationTimer::new("req-1", "trace-1");
        std::thread::sleep(std::time::Duration::from_millis(10));
        let duration = timer.complete();
        assert!(duration >= 10);
    }

    #[test]
    fn test_request_outcome_display() {
        assert_eq!(RequestOutcome::Success.to_string(), "SUCCESS");
        assert_eq!(RequestOutcome::Failure.to_string(), "FAILURE");
        assert_eq!(RequestOutcome::Timeout.to_string(), "TIMEOUT");
    }
}
