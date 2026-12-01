//! Canonical EngineRequest envelope — the request type every BMP engine receives.
//!
//! This is the single source of truth for BMP request envelopes.
//! Engines MUST NOT define local copies of this struct.

use std::collections::HashMap;

/// The canonical BMP request envelope.
///
/// Every request entering a BMP engine carries this structure.
/// The `operation` field determines which operation the engine should execute.
/// The `namespace_id` and `identity_id` fields provide tenant/identity context.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EngineRequest {
    /// Operation code — determines which operation to execute.
    /// Must match one of the engine's `supported_operations()`.
    pub operation: u16,

    /// Serialized payload (JSON or engine-specific format).
    pub payload: String,

    /// Key-value parameters for the operation.
    pub params: HashMap<String, String>,

    /// Namespace identifier for tenant isolation.
    pub namespace_id: String,

    /// Identity identifier for the requesting principal.
    pub identity_id: String,

    /// Additional context (trace IDs, deadlines, etc.).
    pub context: HashMap<String, String>,

    /// Operation timeout in milliseconds. 0 = no timeout.
    pub timeout_ms: u32,

    /// Whether this is a batch operation.
    pub batch: bool,
}

impl EngineRequest {
    /// Create a simple request with an operation code and a single key-value param.
    pub fn simple(op: u16, key: &str, value: &str) -> Self {
        let mut params = HashMap::new();
        if !key.is_empty() {
            params.insert(key.to_string(), value.to_string());
        }
        Self {
            operation: op,
            payload: String::new(),
            params,
            namespace_id: String::new(),
            identity_id: String::new(),
            context: HashMap::new(),
            timeout_ms: 0,
            batch: false,
        }
    }

    /// Create a request with an operation code and a serialized payload.
    pub fn with_payload(op: u16, payload: impl Into<String>) -> Self {
        Self {
            operation: op,
            payload: payload.into(),
            params: HashMap::new(),
            namespace_id: String::new(),
            identity_id: String::new(),
            context: HashMap::new(),
            timeout_ms: 0,
            batch: false,
        }
    }

    /// Create a request with full context.
    pub fn with_context(
        op: u16,
        payload: impl Into<String>,
        namespace_id: impl Into<String>,
        identity_id: impl Into<String>,
    ) -> Self {
        Self {
            operation: op,
            payload: payload.into(),
            params: HashMap::new(),
            namespace_id: namespace_id.into(),
            identity_id: identity_id.into(),
            context: HashMap::new(),
            timeout_ms: 0,
            batch: false,
        }
    }

    /// Set a trace ID in the context.
    pub fn with_trace_id(mut self, trace_id: impl Into<String>) -> Self {
        self.context
            .insert("trace_id".to_string(), trace_id.into());
        self
    }

    /// Set a deadline in the context.
    pub fn with_deadline_ms(mut self, deadline_ms: u32) -> Self {
        self.timeout_ms = deadline_ms;
        self
    }

    /// Get a context value by key.
    pub fn get_context(&self, key: &str) -> Option<&str> {
        self.context.get(key).map(|s| s.as_str())
    }

    /// Get a param value by key.
    pub fn get_param(&self, key: &str) -> Option<&str> {
        self.params.get(key).map(|s| s.as_str())
    }

    /// Validate that this request has proper tenant context.
    /// Returns Ok(()) if valid, Err(message) if tenant isolation violation.
    pub fn validate_tenant_context(&self) -> Result<(), String> {
        if self.namespace_id.is_empty() {
            return Err("Missing tenant namespace_id".to_string());
        }
        if self.identity_id.is_empty() {
            return Err("Missing tenant identity_id".to_string());
        }
        Ok(())
    }

    /// Check if this request matches a given tenant.
    pub fn belongs_to_tenant(&self, tenant_id: &str) -> bool {
        self.namespace_id == tenant_id
    }

    /// Get the effective tenant ID (namespace_id).
    pub fn tenant_id(&self) -> &str {
        &self.namespace_id
    }

    /// Get the effective identity ID.
    pub fn identity(&self) -> &str {
        &self.identity_id
    }
}
