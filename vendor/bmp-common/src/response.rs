//! Canonical EngineResponse envelope — the response type every BMP engine returns.
//!
//! This is the single source of truth for BMP response envelopes.
//! Engines MUST NOT define local copies of this struct.

/// The canonical BMP response envelope.
///
/// Every response from a BMP engine carries this structure.
/// The `success` field indicates whether the operation completed successfully.
/// The `payload` field carries the serialized result.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EngineResponse {
    /// Whether the operation succeeded.
    pub success: bool,

    /// Status string: "success", "error", "partial", "timeout", "unsupported".
    pub status: String,

    /// Human-readable message describing the result.
    pub message: String,

    /// Serialized payload (JSON or engine-specific format).
    pub payload: String,

    /// Execution time in milliseconds.
    pub execution_time_ms: u64,

    /// List of error messages (empty on success).
    pub errors: Vec<String>,
}

impl EngineResponse {
    /// Create a successful response with a message.
    pub fn ok(msg: impl Into<String>) -> Self {
        Self {
            success: true,
            status: "success".to_string(),
            message: msg.into(),
            payload: String::new(),
            execution_time_ms: 0,
            errors: Vec::new(),
        }
    }

    /// Create an error response with a message.
    pub fn error(msg: impl Into<String>) -> Self {
        let message = msg.into();
        Self {
            success: false,
            status: "error".to_string(),
            message: message.clone(),
            payload: String::new(),
            execution_time_ms: 0,
            errors: vec![message],
        }
    }

    /// Create a "partial success" response.
    pub fn partial(msg: impl Into<String>, errors: Vec<String>) -> Self {
        Self {
            success: false,
            status: "partial".to_string(),
            message: msg.into(),
            payload: String::new(),
            execution_time_ms: 0,
            errors,
        }
    }

    /// Create a timeout response.
    pub fn timeout(msg: impl Into<String>) -> Self {
        Self {
            success: false,
            status: "timeout".to_string(),
            message: msg.into(),
            payload: String::new(),
            execution_time_ms: 0,
            errors: vec!["operation timed out".to_string()],
        }
    }

    /// Create an "unsupported operation" response.
    pub fn unsupported(engine_name: &str, operation: u16) -> Self {
        Self {
            success: false,
            status: "unsupported".to_string(),
            message: format!(
                "operation 0x{:04x} is not supported by {}",
                operation, engine_name
            ),
            payload: String::new(),
            execution_time_ms: 0,
            errors: vec![format!("unsupported operation: 0x{:04x}", operation)],
        }
    }

    /// Create a successful response with a message and payload.
    pub fn ok_with_payload(msg: impl Into<String>, payload: impl Into<String>) -> Self {
        Self {
            success: true,
            status: "success".to_string(),
            message: msg.into(),
            payload: payload.into(),
            execution_time_ms: 0,
            errors: Vec::new(),
        }
    }

    /// Attach a serialized payload to the response.
    pub fn with_payload(mut self, payload: impl Into<String>) -> Self {
        self.payload = payload.into();
        self
    }

    /// Attach execution time in milliseconds.
    pub fn with_time(mut self, execution_time_ms: u64) -> Self {
        self.execution_time_ms = execution_time_ms;
        self
    }

    /// Attach a status string.
    pub fn with_status(mut self, status: impl Into<String>) -> Self {
        self.status = status.into();
        self
    }
}
