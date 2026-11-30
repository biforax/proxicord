//! Canonical structured error model for BMP engines.
//!
//! Every error returned through BMP must use this model.
//! Errors must not leak secrets or tenant information across boundaries.

use std::collections::HashMap;

/// Canonical BMP error type.
///
/// Every error carries:
/// - A machine-readable code
/// - A human-readable message
/// - Request/engine/operation context
/// - Retryability information
/// - Severity classification
/// - Optional cause chain
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, thiserror::Error)]
pub enum BmpError {
    #[error("INVALID_REQUEST: {message}")]
    InvalidRequest {
        message: String,
        #[serde(default)]
        field: Option<String>,
    },

    #[error("UNAUTHORIZED: {message}")]
    Unauthorized { message: String },

    #[error("FORBIDDEN: {message}")]
    Forbidden { message: String },

    #[error("TENANT_ISOLATION_VIOLATION: {message}")]
    TenantIsolationViolation { message: String },

    #[error("ENGINE_UNAVAILABLE: {message}")]
    EngineUnavailable { message: String },

    #[error("ENGINE_NOT_READY: {message}")]
    EngineNotReady { message: String },

    #[error("UNSUPPORTED_OPERATION: {message}")]
    UnsupportedOperation {
        message: String,
        operation_code: u16,
    },

    #[error("INVALID_OPERATION: {message}")]
    InvalidOperation {
        message: String,
        operation_code: u16,
    },

    #[error("TIMEOUT: {message}")]
    Timeout { message: String },

    #[error("RESOURCE_EXHAUSTED: {message}")]
    ResourceExhausted { message: String },

    #[error("BUDGET_EXCEEDED: {message}")]
    BudgetExceeded { message: String },

    #[error("SAFETY_BLOCKED: {message}")]
    SafetyBlocked { message: String },

    #[error("VALIDATION_FAILED: {message}")]
    ValidationFailed {
        message: String,
        #[serde(default)]
        errors: Vec<String>,
    },

    #[error("DEPENDENCY_FAILURE: {message}")]
    DependencyFailure {
        message: String,
        dependency: String,
    },

    #[error("STORAGE_FAILURE: {message}")]
    StorageFailure { message: String },

    #[error("CONSISTENCY_FAILURE: {message}")]
    ConsistencyFailure { message: String },

    #[error("RECOVERY_FAILED: {message}")]
    RecoveryFailed { message: String },

    #[error("INTERNAL_ERROR: {message}")]
    InternalError { message: String },
}

impl BmpError {
    /// Get the machine-readable error code.
    pub fn code(&self) -> &'static str {
        match self {
            BmpError::InvalidRequest { .. } => "INVALID_REQUEST",
            BmpError::Unauthorized { .. } => "UNAUTHORIZED",
            BmpError::Forbidden { .. } => "FORBIDDEN",
            BmpError::TenantIsolationViolation { .. } => "TENANT_ISOLATION_VIOLATION",
            BmpError::EngineUnavailable { .. } => "ENGINE_UNAVAILABLE",
            BmpError::EngineNotReady { .. } => "ENGINE_NOT_READY",
            BmpError::UnsupportedOperation { .. } => "UNSUPPORTED_OPERATION",
            BmpError::InvalidOperation { .. } => "INVALID_OPERATION",
            BmpError::Timeout { .. } => "TIMEOUT",
            BmpError::ResourceExhausted { .. } => "RESOURCE_EXHAUSTED",
            BmpError::BudgetExceeded { .. } => "BUDGET_EXCEEDED",
            BmpError::SafetyBlocked { .. } => "SAFETY_BLOCKED",
            BmpError::ValidationFailed { .. } => "VALIDATION_FAILED",
            BmpError::DependencyFailure { .. } => "DEPENDENCY_FAILURE",
            BmpError::StorageFailure { .. } => "STORAGE_FAILURE",
            BmpError::ConsistencyFailure { .. } => "CONSISTENCY_FAILURE",
            BmpError::RecoveryFailed { .. } => "RECOVERY_FAILED",
            BmpError::InternalError { .. } => "INTERNAL_ERROR",
        }
    }

    /// Get the human-readable message.
    pub fn message(&self) -> String {
        self.to_string()
    }

    /// Whether this error is retryable.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            BmpError::Timeout { .. }
                | BmpError::EngineUnavailable { .. }
                | BmpError::ResourceExhausted { .. }
                | BmpError::StorageFailure { .. }
                | BmpError::DependencyFailure { .. }
        )
    }

    /// Get the severity level: "critical", "high", "medium", "low".
    pub fn severity(&self) -> &'static str {
        match self {
            BmpError::TenantIsolationViolation { .. } => "critical",
            BmpError::SafetyBlocked { .. } => "critical",
            BmpError::InternalError { .. } => "high",
            BmpError::EngineUnavailable { .. } => "high",
            BmpError::StorageFailure { .. } => "high",
            BmpError::RecoveryFailed { .. } => "high",
            BmpError::ConsistencyFailure { .. } => "high",
            BmpError::EngineNotReady { .. } => "medium",
            BmpError::DependencyFailure { .. } => "medium",
            BmpError::ResourceExhausted { .. } => "medium",
            BmpError::BudgetExceeded { .. } => "medium",
            BmpError::Timeout { .. } => "medium",
            BmpError::Unauthorized { .. } => "medium",
            BmpError::Forbidden { .. } => "medium",
            BmpError::UnsupportedOperation { .. } => "low",
            BmpError::InvalidOperation { .. } => "low",
            BmpError::InvalidRequest { .. } => "low",
            BmpError::ValidationFailed { .. } => "low",
        }
    }

    /// Get additional error details as a map.
    pub fn details(&self) -> HashMap<String, String> {
        let mut map = HashMap::new();
        match self {
            BmpError::UnsupportedOperation {
                operation_code, ..
            }
            | BmpError::InvalidOperation {
                operation_code, ..
            } => {
                map.insert("operation_code".to_string(), format!("0x{:04x}", operation_code));
            }
            BmpError::DependencyFailure { dependency, .. } => {
                map.insert("dependency".to_string(), dependency.clone());
            }
            BmpError::ValidationFailed { errors, .. } => {
                map.insert("error_count".to_string(), errors.len().to_string());
            }
            BmpError::InvalidRequest { field: Some(f), .. } => {
                map.insert("field".to_string(), f.clone());
            }
            _ => {}
        }
        map
    }
}

impl From<String> for BmpError {
    fn from(msg: String) -> Self {
        BmpError::InternalError { message: msg }
    }
}

impl From<&str> for BmpError {
    fn from(msg: &str) -> Self {
        BmpError::InternalError {
            message: msg.to_string(),
        }
    }
}

/// Enriched error context for cross-boundary error propagation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ErrorContext {
    /// The original error.
    pub error: String,
    /// Error code.
    pub code: String,
    /// Engine that produced the error.
    pub engine_id: String,
    /// Operation that failed.
    pub operation_code: u16,
    /// Request ID.
    pub request_id: String,
    /// Trace ID.
    pub trace_id: String,
    /// Timestamp.
    pub timestamp: String,
    /// Retryable flag.
    pub retryable: bool,
    /// Severity.
    pub severity: String,
    /// Additional details.
    pub details: HashMap<String, String>,
}
