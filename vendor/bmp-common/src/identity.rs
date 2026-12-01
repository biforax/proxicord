//! Engine identity, capabilities, and versioning.
//!
//! Every orchestratable engine has a canonical identity that Core can discover
//! without executing arbitrary engine operations.

use std::fmt;

/// Globally unique engine identifier.
///
/// This is a strongly-typed wrapper around a string to prevent
/// accidental confusion with other string identifiers.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct EngineId(String);

impl EngineId {
    /// Create a new engine ID. Must be non-empty and lowercase alphanumeric with hyphens.
    pub fn new(name: impl Into<String>) -> Result<Self, String> {
        let name = name.into();
        if name.is_empty() {
            return Err("engine ID must not be empty".to_string());
        }
        if !name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        {
            return Err(format!(
                "engine ID '{}' must be lowercase alphanumeric with hyphens only",
                name
            ));
        }
        if name.starts_with('-') || name.ends_with('-') {
            return Err(format!(
                "engine ID '{}' must not start or end with a hyphen",
                name
            ));
        }
        Ok(Self(name))
    }

    /// Get the engine ID as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EngineId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl AsRef<str> for EngineId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Engine version information.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EngineVersion {
    /// Semantic version string (e.g., "0.1.0").
    pub version: String,
    /// Protocol version this engine conforms to.
    pub protocol_version: String,
    /// Minimum compatible protocol version.
    pub min_protocol_version: String,
}

impl EngineVersion {
    pub fn new(version: impl Into<String>) -> Self {
        Self {
            version: version.into(),
            protocol_version: "1.0".to_string(),
            min_protocol_version: "1.0".to_string(),
        }
    }
}

/// Engine capability declaration.
///
/// Capabilities correspond to real implementation — do not add
/// capabilities that the engine cannot actually perform.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct EngineCapabilities {
    /// List of capability strings (e.g., "READ_MEMORY", "VECTOR_SEARCH").
    capabilities: Vec<String>,
}

impl EngineCapabilities {
    /// Create capabilities from a list of strings.
    pub fn new(capabilities: Vec<String>) -> Self {
        Self { capabilities }
    }

    /// Check if this engine has a specific capability.
    pub fn has(&self, capability: &str) -> bool {
        self.capabilities.iter().any(|c| c == capability)
    }

    /// Get all capabilities.
    pub fn all(&self) -> &[String] {
        &self.capabilities
    }

    /// Check if capabilities are empty.
    pub fn is_empty(&self) -> bool {
        self.capabilities.is_empty()
    }

    /// Get the number of capabilities.
    pub fn len(&self) -> usize {
        self.capabilities.len()
    }

    /// Check if this engine's capabilities are a superset of the required ones.
    pub fn satisfies(&self, required: &[String]) -> bool {
        required.iter().all(|r| self.has(r))
    }
}

/// Complete engine identity — combines ID, version, name, and capabilities.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EngineIdentity {
    /// Globally unique engine identifier.
    pub id: EngineId,
    /// Human-readable engine name.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Version information.
    pub version: EngineVersion,
    /// Declared capabilities.
    pub capabilities: EngineCapabilities,
    /// Supported operation codes.
    pub supported_operations: Vec<u16>,
    /// Engine category: "domain", "infrastructure", "application".
    pub category: String,
}

impl EngineIdentity {
    /// Create a new engine identity.
    pub fn new(
        id: EngineId,
        name: impl Into<String>,
        description: impl Into<String>,
        version: EngineVersion,
        capabilities: EngineCapabilities,
        supported_operations: Vec<u16>,
        category: impl Into<String>,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            description: description.into(),
            version,
            capabilities,
            supported_operations,
            category: category.into(),
        }
    }

    /// Check if this engine supports a given operation code.
    pub fn supports_operation(&self, code: u16) -> bool {
        self.supported_operations.contains(&code)
    }
}

/// Common capability constants.
pub mod capabilities {
    pub const READ_MEMORY: &str = "READ_MEMORY";
    pub const WRITE_MEMORY: &str = "WRITE_MEMORY";
    pub const VECTOR_SEARCH: &str = "VECTOR_SEARCH";
    pub const GRAPH_SEARCH: &str = "GRAPH_SEARCH";
    pub const TEMPORAL_QUERY: &str = "TEMPORAL_QUERY";
    pub const TRUTH_VALIDATION: &str = "TRUTH_VALIDATION";
    pub const CONSOLIDATION: &str = "CONSOLIDATION";
    pub const REPLAY: &str = "REPLAY";
    pub const PREFETCH: &str = "PREFETCH";
    pub const SYNC: &str = "SYNC";
    pub const OBSERVABILITY: &str = "OBSERVABILITY";
    pub const SECURITY: &str = "SECURITY";
    pub const ACCELERATION: &str = "ACCELERATION";
    pub const POLICY_DECISION: &str = "POLICY_DECISION";
    pub const DSS_SCORING: &str = "DSS_SCORING";
    pub const BUDGET_CONTROL: &str = "BUDGET_CONTROL";
    pub const DATA_INGESTION: &str = "DATA_INGESTION";
    pub const COGNITIVE_RETRIEVAL: &str = "COGNITIVE_RETRIEVAL";
    pub const SAFETY: &str = "SAFETY";
}
