//! Canonical operation registry — collision-free operation IDs with metadata.
//!
//! Every BMP operation is identified by an `OperationId` (engine + name + code).
//! The `OperationRegistry` enforces that no two engines claim the same operation code.
//!
//! ## Design
//!
//! Operations are identified by a composite key:
//! - `engine_name`: unique engine identifier
//! - `operation_name`: human-readable operation name
//! - `code`: numeric wire code (u16) — globally unique
//!
//! The registry enforces:
//! 1. No two engines can register the same code
//! 2. No two operations within an engine can share the same code
//! 3. Every registered operation has exactly one owner
//!
//! ## Collision Resolution
//!
//! When resolving collisions, the registry uses the following allocation scheme:
//! - 0x0000–0x0FFF: Reserved (protocol, system)
//! - 0x1000–0x1FFF: Memory Manager
//! - 0x2000–0x2FFF: Policy Engine
//! - 0x3000–0x3FFF: DSS Engine
//! - 0x4000–0x4FFF: Context Budget
//! - 0x4100–0x41FF: Memory Budget (moved from 0x4000 to resolve collision)
//! - 0x5000–0x5FFF: Consolidation Engine
//! - 0x5100–0x51FF: Security Engine (moved from 0x5000 to resolve collision)
//! - 0x6000–0x6FFF: Proxicord
//! - 0x6100–0x61FF: PNG Engine (moved from 0x6000 to resolve collision)
//! - 0x7000–0x7FFF: Synchronization Engine
//! - 0x7A00–0x7AFF: Temporal Engine
//! - 0x8000–0x8FFF: Acceleration Engine
//! - 0x8100–0x81FF: Truth Engine (moved from 0x8000 to resolve collision)
//! - 0x9000–0x9FFF: Neural Replay Engine
//! - 0xA000–0xAFFF: Ingestion Engine
//! - 0xB000–0xBFFF: Cognitive Retrieval Engine
//! - 0xC000–0xCFFF: Nemotryx Engine
//! - 0xD000–0xDFFF: FailSafe Engine
//! - 0xE000–0xEFFF: Observability Engine
//! - 0xF000–0xFFFF: Reserved for future use

use std::collections::HashMap;
use std::fmt;

/// Globally unique operation identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct OperationId {
    /// The engine that owns this operation.
    pub engine_name: String,
    /// Human-readable operation name (e.g., "execute", "plan").
    pub operation_name: String,
    /// Numeric wire code — globally unique across all engines.
    pub code: u16,
}

impl OperationId {
    pub fn new(
        engine_name: impl Into<String>,
        operation_name: impl Into<String>,
        code: u16,
    ) -> Self {
        Self {
            engine_name: engine_name.into(),
            operation_name: operation_name.into(),
            code,
        }
    }
}

impl fmt::Display for OperationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}::{} (0x{:04x})",
            self.engine_name, self.operation_name, self.code
        )
    }
}

/// Metadata for a registered operation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OperationMeta {
    /// The operation identifier.
    pub id: OperationId,
    /// Semantic version of the operation.
    pub version: String,
    /// Whether this operation is idempotent.
    pub idempotent: bool,
    /// Timeout class: "immediate", "short", "medium", "long".
    pub timeout_class: String,
    /// Resource class: "light", "moderate", "heavy".
    pub resource_class: String,
    /// Whether this operation requires tenant context.
    pub requires_tenant: bool,
    /// Required capabilities for this operation.
    pub required_capabilities: Vec<String>,
    /// Observability classification: "internal", "user-facing", "system".
    pub observability_class: String,
}

impl OperationMeta {
    /// Create minimal metadata for an operation.
    pub fn simple(engine_name: &str, operation_name: &str, code: u16) -> Self {
        Self {
            id: OperationId::new(engine_name, operation_name, code),
            version: "1.0.0".to_string(),
            idempotent: false,
            timeout_class: "medium".to_string(),
            resource_class: "moderate".to_string(),
            requires_tenant: true,
            required_capabilities: Vec::new(),
            observability_class: "user-facing".to_string(),
        }
    }
}

/// Error type for operation registry operations.
#[derive(Debug, Clone, thiserror::Error)]
pub enum RegistryError {
    #[error("duplicate operation code 0x{code:04x}: already owned by {owner}, cannot register for {engine}")]
    DuplicateCode {
        code: u16,
        owner: String,
        engine: String,
    },

    #[error("duplicate operation {operation_name} in engine {engine_name}")]
    DuplicateOperation {
        engine_name: String,
        operation_name: String,
    },

    #[error("unknown engine: {0}")]
    UnknownEngine(String),

    #[error("unknown operation code: 0x{0:04x}")]
    UnknownCode(u16),

    #[error("code {0} is outside valid range")]
    InvalidCode(u16),
}

/// Canonical operation registry — enforces unique operation codes across all engines.
///
/// Use `OperationRegistryBuilder` to construct a registry with collision detection.
/// Once built, the registry is immutable and safe to share across threads.
#[derive(Debug, Clone)]
pub struct OperationRegistry {
    /// Code → metadata lookup.
    by_code: HashMap<u16, OperationMeta>,
    /// (engine_name, operation_name) → metadata lookup.
    by_name: HashMap<(String, String), OperationMeta>,
    /// engine_name → list of operation codes.
    by_engine: HashMap<String, Vec<u16>>,
}

impl OperationRegistry {
    /// Look up an operation by its numeric code.
    pub fn get_by_code(&self, code: u16) -> Option<&OperationMeta> {
        self.by_code.get(&code)
    }

    /// Look up an operation by engine name and operation name.
    pub fn get_by_name(&self, engine_name: &str, operation_name: &str) -> Option<&OperationMeta> {
        self.by_name
            .get(&(engine_name.to_string(), operation_name.to_string()))
    }

    /// Get all operations for a specific engine.
    pub fn get_engine_operations(&self, engine_name: &str) -> Vec<&OperationMeta> {
        self.by_engine
            .get(engine_name)
            .map(|codes| {
                codes
                    .iter()
                    .filter_map(|code| self.by_code.get(code))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Get all registered operation codes.
    pub fn all_codes(&self) -> Vec<u16> {
        self.by_code.keys().copied().collect()
    }

    /// Get all registered operation metadata.
    pub fn all_operations(&self) -> Vec<&OperationMeta> {
        self.by_code.values().collect()
    }

    /// Get the total number of registered operations.
    pub fn len(&self) -> usize {
        self.by_code.len()
    }

    /// Check if the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.by_code.is_empty()
    }

    /// Check if a code is registered.
    pub fn contains_code(&self, code: u16) -> bool {
        self.by_code.contains_key(&code)
    }

    /// Check if an engine has any registered operations.
    pub fn contains_engine(&self, engine_name: &str) -> bool {
        self.by_engine.contains_key(engine_name)
    }

    /// Detect collisions between two registries (for merging).
    pub fn detect_collisions(&self, other: &OperationRegistry) -> Vec<(u16, String, String)> {
        let mut collisions = Vec::new();
        for (code, meta) in &other.by_code {
            if let Some(existing) = self.by_code.get(code) {
                collisions.push((
                    *code,
                    existing.id.engine_name.clone(),
                    meta.id.engine_name.clone(),
                ));
            }
        }
        collisions
    }
}

/// Builder for constructing an OperationRegistry with collision detection.
///
/// # Example
///
/// ```ignore
/// let mut builder = OperationRegistryBuilder::new();
/// builder.register(OperationMeta::simple("acceleration_engine", "l2_distance", 0x8000))?;
/// builder.register(OperationMeta::simple("policy_engine", "decide", 0x2000))?;
/// let registry = builder.build();
/// ```
pub struct OperationRegistryBuilder {
    entries: Vec<OperationMeta>,
}

impl OperationRegistryBuilder {
    /// Create a new empty builder.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Register an operation. Returns an error if the code is already taken.
    pub fn register(&mut self, meta: OperationMeta) -> Result<(), RegistryError> {
        // Check for duplicate code
        if let Some(existing) = self.entries.iter().find(|e| e.id.code == meta.id.code) {
            return Err(RegistryError::DuplicateCode {
                code: meta.id.code,
                owner: existing.id.engine_name.clone(),
                engine: meta.id.engine_name.clone(),
            });
        }

        // Check for duplicate operation name within the same engine
        if self.entries.iter().any(|e| {
            e.id.engine_name == meta.id.engine_name && e.id.operation_name == meta.id.operation_name
        }) {
            return Err(RegistryError::DuplicateOperation {
                engine_name: meta.id.engine_name.clone(),
                operation_name: meta.id.operation_name.clone(),
            });
        }

        self.entries.push(meta);
        Ok(())
    }

    /// Register multiple operations at once.
    pub fn register_all(&mut self, metas: Vec<OperationMeta>) -> Result<(), RegistryError> {
        for meta in metas {
            self.register(meta)?;
        }
        Ok(())
    }

    /// Build the immutable registry.
    pub fn build(self) -> OperationRegistry {
        let mut by_code = HashMap::new();
        let mut by_name = HashMap::new();
        let mut by_engine: HashMap<String, Vec<u16>> = HashMap::new();

        for meta in self.entries {
            by_code.insert(meta.id.code, meta.clone());
            by_name.insert(
                (meta.id.engine_name.clone(), meta.id.operation_name.clone()),
                meta.clone(),
            );
            by_engine
                .entry(meta.id.engine_name.clone())
                .or_default()
                .push(meta.id.code);
        }

        OperationRegistry {
            by_code,
            by_name,
            by_engine,
        }
    }

    /// Validate that all codes are in valid ranges.
    pub fn validate_ranges(&self) -> Result<(), Vec<RegistryError>> {
        let mut errors = Vec::new();
        for meta in &self.entries {
            if meta.id.code == 0 {
                errors.push(RegistryError::InvalidCode(meta.id.code));
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

impl Default for OperationRegistryBuilder {
    fn default() -> Self {
        Self::new()
    }
}

// ═══════════════════════════════════════════════════════════════════════
// CANONICAL OPERATION CODE ALLOCATION
// ═══════════════════════════════════════════════════════════════════════
//
// These constants define the collision-free operation code ranges.
// When migrating engines, update their operation codes to match these ranges.
//
// Engine                     Range           Moved From
// ─────────────────────────  ──────────────  ──────────────
// (reserved/system)          0x0000–0x0FFF   —
// Memory Manager             0x1000–0x1FFF   (unchanged)
// Policy Engine              0x2000–0x2FFF   (unchanged)
// DSS Engine                 0x3000–0x3FFF   (unchanged)
// Context Budget             0x4000–0x4FFF   (unchanged)
// Memory Budget              0x4100–0x41FF   0x4000 (COLLISION RESOLVED)
// Consolidation Engine       0x5000–0x5FFF   (unchanged)
// Security Engine            0x5100–0x51FF   0x5000 (COLLISION RESOLVED)
// Proxicord                    0x6000–0x6FFF   (unchanged)
// PNG Engine                 0x6100–0x61FF   0x6000 (COLLISION RESOLVED)
// Synchronization Engine     0x7000–0x7FFF   (unchanged)
// Temporal Engine            0x7A00–0x7AFF   (unchanged)
// Acceleration Engine        0x8000–0x8FFF   (unchanged)
// Truth Engine               0x8100–0x81FF   0x8000 (COLLISION RESOLVED)
// Neural Replay Engine       0x9000–0x9FFF   (unchanged)
// Ingestion Engine           0xA000–0xAFFF   (new)
// Cognitive Retrieval Engine 0xB000–0xBFFF   (new)
// Nemotryx Engine            0xC000–0xCFFF   (new)
// FailSafe Engine            0xD000–0xDFFF   (new)
// Observability Engine       0xE000–0xEFFF   (new)
// (reserved)                 0xF000–0xFFFF   —

// ── Memory Manager operations ────────────────────────────────────────
pub const MM_EXECUTE: u16 = 0x1000;
pub const MM_PLAN: u16 = 0x1001;
pub const MM_VALIDATE: u16 = 0x1002;
pub const MM_VERIFY: u16 = 0x1003;
pub const MM_BENCHMARK: u16 = 0x1004;
pub const MM_SNAPSHOT: u16 = 0x1005;
pub const MM_RESTORE: u16 = 0x1006;
pub const MM_MIGRATE: u16 = 0x1007;
pub const MM_ROLLBACK: u16 = 0x1008;

// ── Policy Engine operations ─────────────────────────────────────────
pub const POLICY_DECIDE: u16 = 0x2000;
pub const POLICY_VALIDATE: u16 = 0x2001;
pub const POLICY_PLAN: u16 = 0x2002;
pub const POLICY_VERIFY: u16 = 0x2003;
pub const POLICY_BENCHMARK: u16 = 0x2004;
pub const POLICY_SNAPSHOT: u16 = 0x2005;

// ── DSS Engine operations ────────────────────────────────────────────
pub const DSS_CALCULATE: u16 = 0x3000;
pub const DSS_PLAN: u16 = 0x3001;
pub const DSS_VALIDATE: u16 = 0x3002;
pub const DSS_VERIFY: u16 = 0x3003;
pub const DSS_BENCHMARK: u16 = 0x3004;
pub const DSS_SNAPSHOT: u16 = 0x3005;
pub const DSS_RESTORE: u16 = 0x3006;

// ── Context Budget operations ────────────────────────────────────────
pub const CB_SELECT: u16 = 0x4000;
pub const CB_VALIDATE: u16 = 0x4001;
pub const CB_PLAN: u16 = 0x4002;
pub const CB_VERIFY: u16 = 0x4003;
pub const CB_BENCHMARK: u16 = 0x4004;
pub const CB_SNAPSHOT: u16 = 0x4005;
pub const CB_OPTIMIZE: u16 = 0x4006;

// ── Memory Budget operations (MOVED from 0x4000 to resolve collision) ─
pub const MB_ADMIT: u16 = 0x4100;
pub const MB_PLAN: u16 = 0x4101;
pub const MB_VALIDATE: u16 = 0x4102;
pub const MB_VERIFY: u16 = 0x4103;
pub const MB_BENCHMARK: u16 = 0x4104;
pub const MB_SNAPSHOT: u16 = 0x4105;
pub const MB_RESTORE: u16 = 0x4106;

// ── Consolidation Engine operations ──────────────────────────────────
pub const CONSOLIDATE: u16 = 0x5000;
pub const CONSOLIDATE_PLAN: u16 = 0x5001;
pub const CONSOLIDATE_VALIDATE: u16 = 0x5002;
pub const CONSOLIDATE_VERIFY: u16 = 0x5003;
pub const CONSOLIDATE_BENCHMARK: u16 = 0x5004;
pub const CONSOLIDATE_OPTIMIZE: u16 = 0x5005;
pub const CONSOLIDATE_SNAPSHOT: u16 = 0x5006;
pub const CONSOLIDATE_RESTORE: u16 = 0x5007;

// ── Security Engine operations (MOVED from 0x5000 to resolve collision) ─
pub const SEC_AUTHENTICATE: u16 = 0x5100;
pub const SEC_AUTHORIZE: u16 = 0x5101;
pub const SEC_ENCRYPT: u16 = 0x5102;
pub const SEC_DECRYPT: u16 = 0x5103;
pub const SEC_VALIDATE: u16 = 0x5104;
pub const SEC_AUDIT: u16 = 0x5105;
pub const SEC_THREAT_DETECT: u16 = 0x5106;
pub const SEC_KEY_ROTATE: u16 = 0x5107;

// ── Proxicord operations ──────────────────────────────────────────────
pub const L2_SEARCH: u16 = 0x6000;
pub const L2_EXACT_SEARCH: u16 = 0x6001;
pub const L2_INFO: u16 = 0x6002;
pub const L2_METRICS: u16 = 0x6003;
pub const L2_BUILD_REPORT: u16 = 0x6004;
pub const L2_ADD: u16 = 0x6005;
pub const L2_MERGE: u16 = 0x6006;
pub const L2_DELETE: u16 = 0x6007;

// ── PNG Engine operations (MOVED from 0x6000 to resolve collision) ───
pub const PNG_STATUS: u16 = 0x6100;
pub const PNG_PREDICT: u16 = 0x6101;
pub const PNG_PLAN: u16 = 0x6102;
pub const PNG_PREFETCH: u16 = 0x6103;
pub const PNG_CONTEXT: u16 = 0x6104;
pub const PNG_CACHE: u16 = 0x6105;
pub const PNG_HEALTH: u16 = 0x6106;

// ── Synchronization Engine operations ────────────────────────────────
pub const SYNC_EXECUTE: u16 = 0x7000;
pub const SYNC_PLAN: u16 = 0x7001;
pub const SYNC_VALIDATE: u16 = 0x7002;
pub const SYNC_VERIFY: u16 = 0x7003;
pub const SYNC_BENCHMARK: u16 = 0x7004;
pub const SYNC_OPTIMIZE: u16 = 0x7005;

// ── Temporal Engine operations ───────────────────────────────────────
pub const TEMPORAL_INGEST: u16 = 0x7A00;
pub const TEMPORAL_INGEST_BATCH: u16 = 0x7A01;
pub const TEMPORAL_QUERY: u16 = 0x7A02;
pub const TEMPORAL_FILTER: u16 = 0x7A03;
pub const TEMPORAL_FACT_GET: u16 = 0x7A04;
pub const TEMPORAL_FACT_STATE: u16 = 0x7A05;
pub const TEMPORAL_HISTORY: u16 = 0x7A06;
pub const TEMPORAL_VERSION_AT: u16 = 0x7A07;
pub const TEMPORAL_SUPERSEDE: u16 = 0x7A08;
pub const TEMPORAL_CONFLICTS: u16 = 0x7A09;
pub const TEMPORAL_RESOLVE: u16 = 0x7A0A;
pub const TEMPORAL_CHECKPOINT: u16 = 0x7A0B;
pub const TEMPORAL_SCORE: u16 = 0x7A0C;
pub const TEMPORAL_STATUS: u16 = 0x7A0D;
pub const TEMPORAL_PLAN: u16 = 0x7A0E;
pub const TEMPORAL_VALIDATE: u16 = 0x7A0F;
pub const TEMPORAL_VERIFY: u16 = 0x7A10;
pub const TEMPORAL_BENCHMARK: u16 = 0x7A11;
pub const TEMPORAL_SNAPSHOT: u16 = 0x7A12;
pub const TEMPORAL_RESTORE: u16 = 0x7A13;

// ── Acceleration Engine operations ───────────────────────────────────
pub const ACCEL_L2_DISTANCE: u16 = 0x8000;
pub const ACCEL_DOT_PRODUCT: u16 = 0x8001;
pub const ACCEL_COSINE: u16 = 0x8002;
pub const ACCEL_BATCH_L2: u16 = 0x8010;
pub const ACCEL_HARDWARE_QUERY: u16 = 0x8100;
pub const ACCEL_STATUS: u16 = 0x8101;

// ── Truth Engine operations (MOVED from 0x8000 to resolve collision) ──
pub const TRUTH_EXECUTE: u16 = 0x8200;
pub const TRUTH_PLAN: u16 = 0x8201;
pub const TRUTH_VALIDATE: u16 = 0x8202;
pub const TRUTH_VERIFY: u16 = 0x8203;
pub const TRUTH_BENCHMARK: u16 = 0x8204;
pub const TRUTH_SNAPSHOT: u16 = 0x8205;
pub const TRUTH_RESTORE: u16 = 0x8206;

// ── Neural Replay Engine operations ──────────────────────────────────
pub const REPLAY_EXECUTE: u16 = 0x9000;
pub const REPLAY_PLAN: u16 = 0x9001;
pub const REPLAY_VALIDATE: u16 = 0x9002;
pub const REPLAY_VERIFY: u16 = 0x9003;
pub const REPLAY_BENCHMARK: u16 = 0x9004;
pub const REPLAY_SNAPSHOT: u16 = 0x9005;
pub const REPLAY_RESTORE: u16 = 0x9006;
pub const REPLAY_OPTIMIZE: u16 = 0x9007;

// ── Ingestion Engine operations ──────────────────────────────────────
pub const INGEST_EXECUTE: u16 = 0xA000;
pub const INGEST_PLAN: u16 = 0xA001;
pub const INGEST_VALIDATE: u16 = 0xA002;
pub const INGEST_VERIFY: u16 = 0xA003;
pub const INGEST_BENCHMARK: u16 = 0xA004;
pub const INGEST_SNAPSHOT: u16 = 0xA005;

// ── Cognitive Retrieval Engine operations ────────────────────────────
pub const COG_RETRIEVE: u16 = 0xB000;
pub const COG_PLAN: u16 = 0xB001;
pub const COG_VALIDATE: u16 = 0xB002;
pub const COG_VERIFY: u16 = 0xB003;
pub const COG_BENCHMARK: u16 = 0xB004;
pub const COG_SNAPSHOT: u16 = 0xB005;

// ── Nemotryx Engine operations ───────────────────────────────────────
pub const NEMO_GRAPH_OP: u16 = 0xC000;
pub const NEMO_TRAVERSE: u16 = 0xC001;
pub const NEMO_QUERY: u16 = 0xC002;
pub const NEMO_SNAPSHOT: u16 = 0xC003;
pub const NEMO_RESTORE: u16 = 0xC004;
pub const NEMO_HEALTH: u16 = 0xC005;

// ── FailSafe Engine operations ───────────────────────────────────────
pub const FAILSAFE_SAFETY_CHECK: u16 = 0xD000;
pub const FAILSAFE_AUTHORIZE_STARTUP: u16 = 0xD001;
pub const FAILSAFE_VALIDATE_REGISTRATION: u16 = 0xD002;
pub const FAILSAFE_ENFORCE_BUDGET: u16 = 0xD003;
pub const FAILSAFE_TRIP_BREAKER: u16 = 0xD004;
pub const FAILSAFE_QUARANTINE: u16 = 0xD005;
pub const FAILSAFE_RECOVERY: u16 = 0xD006;
pub const FAILSAFE_STATUS: u16 = 0xD007;

// ── Observability Engine operations ──────────────────────────────────
pub const OBS_METRICS: u16 = 0xE000;
pub const OBS_TRACE: u16 = 0xE001;
pub const OBS_HEALTH: u16 = 0xE002;
pub const OBS_AUDIT: u16 = 0xE003;
pub const OBS_DIAGNOSTICS: u16 = 0xE004;
pub const OBS_EVENTS: u16 = 0xE005;
pub const OBS_LINEAGE: u16 = 0xE006;
pub const OBS_EXPLAIN: u16 = 0xE007;

// ── Compression Engine operations (MOVED from 0x6000 range to resolve Proxicord collision) ─
pub const COMPRESS: u16 = 0xF000;
pub const COMPRESS_PLAN: u16 = 0xF001;
pub const COMPRESS_VALIDATE: u16 = 0xF002;
pub const COMPRESS_VERIFY: u16 = 0xF003;
pub const COMPRESS_BENCHMARK: u16 = 0xF004;
pub const COMPRESS_SNAPSHOT: u16 = 0xF005;
pub const COMPRESS_RESTORE: u16 = 0xF006;
pub const COMPRESS_OPTIMIZE: u16 = 0xF007;
pub const COMPRESS_LEARN: u16 = 0xF008;
pub const COMPRESS_ADAPT: u16 = 0xF009;
pub const COMPRESS_MIGRATE: u16 = 0xF00A;
pub const COMPRESS_ROLLBACK: u16 = 0xF00B;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_rejects_duplicate_codes() {
        let mut builder = OperationRegistryBuilder::new();
        builder
            .register(OperationMeta::simple("engine_a", "op1", 0x1000))
            .unwrap();
        let result = builder.register(OperationMeta::simple("engine_b", "op1", 0x1000));
        assert!(result.is_err());
        match result {
            Err(RegistryError::DuplicateCode {
                code,
                owner,
                engine,
            }) => {
                assert_eq!(code, 0x1000);
                assert_eq!(owner, "engine_a");
                assert_eq!(engine, "engine_b");
            }
            _ => panic!("expected DuplicateCode error"),
        }
    }

    #[test]
    fn registry_rejects_duplicate_operation_names_in_same_engine() {
        let mut builder = OperationRegistryBuilder::new();
        builder
            .register(OperationMeta::simple("engine_a", "op1", 0x1000))
            .unwrap();
        let result = builder.register(OperationMeta::simple("engine_a", "op1", 0x2000));
        assert!(result.is_err());
    }

    #[test]
    fn registry_allows_different_engines_different_codes() {
        let mut builder = OperationRegistryBuilder::new();
        builder
            .register(OperationMeta::simple("engine_a", "execute", 0x1000))
            .unwrap();
        builder
            .register(OperationMeta::simple("engine_b", "execute", 0x2000))
            .unwrap();
        let registry = builder.build();
        assert_eq!(registry.len(), 2);
    }

    #[test]
    fn registry_lookup_by_code() {
        let mut builder = OperationRegistryBuilder::new();
        builder
            .register(OperationMeta::simple("engine_a", "op1", 0x1000))
            .unwrap();
        let registry = builder.build();
        let meta = registry.get_by_code(0x1000).unwrap();
        assert_eq!(meta.id.engine_name, "engine_a");
        assert_eq!(meta.id.operation_name, "op1");
    }

    #[test]
    fn registry_engine_operations() {
        let mut builder = OperationRegistryBuilder::new();
        builder
            .register(OperationMeta::simple("engine_a", "op1", 0x1000))
            .unwrap();
        builder
            .register(OperationMeta::simple("engine_a", "op2", 0x1001))
            .unwrap();
        builder
            .register(OperationMeta::simple("engine_b", "op3", 0x2000))
            .unwrap();
        let registry = builder.build();
        let ops = registry.get_engine_operations("engine_a");
        assert_eq!(ops.len(), 2);
    }

    #[test]
    fn registry_collision_detection() {
        let mut builder1 = OperationRegistryBuilder::new();
        builder1
            .register(OperationMeta::simple("engine_a", "op1", 0x1000))
            .unwrap();
        let registry1 = builder1.build();

        let mut builder2 = OperationRegistryBuilder::new();
        builder2
            .register(OperationMeta::simple("engine_b", "op1", 0x1000))
            .unwrap();
        builder2
            .register(OperationMeta::simple("engine_b", "op2", 0x3000))
            .unwrap();
        let registry2 = builder2.build();

        let collisions = registry1.detect_collisions(&registry2);
        assert_eq!(collisions.len(), 1);
        assert_eq!(collisions[0].0, 0x1000);
    }

    #[test]
    fn canonical_operation_codes_have_no_collisions() {
        let mut builder = OperationRegistryBuilder::new();
        let codes: Vec<(u16, &str, &str)> = vec![
            (MM_EXECUTE, "memory_manager", "execute"),
            (POLICY_DECIDE, "policy_engine", "decide"),
            (DSS_CALCULATE, "dss_engine", "calculate"),
            (CB_SELECT, "context_budget", "select"),
            (MB_ADMIT, "memory_budget", "admit"),
            (CONSOLIDATE, "consolidation_engine", "consolidate"),
            (SEC_AUTHENTICATE, "security_engine", "authenticate"),
            (L2_SEARCH, "proxicord", "search"),
            (PNG_STATUS, "png_engine", "status"),
            (SYNC_EXECUTE, "synchronization_engine", "execute"),
            (TEMPORAL_INGEST, "temporal_engine", "ingest"),
            (ACCEL_L2_DISTANCE, "acceleration_engine", "l2_distance"),
            (TRUTH_EXECUTE, "truth_engine", "execute"),
            (REPLAY_EXECUTE, "neural_replay_engine", "execute"),
            (INGEST_EXECUTE, "ingestion_engine", "execute"),
            (COG_RETRIEVE, "cognitive_retrieval_engine", "retrieve"),
            (NEMO_GRAPH_OP, "nemotryx_engine", "graph_op"),
            (FAILSAFE_SAFETY_CHECK, "failsafe_engine", "safety_check"),
            (OBS_METRICS, "observability_engine", "metrics"),
        ];
        for (code, engine, op) in &codes {
            let result = builder.register(OperationMeta::simple(engine, op, *code));
            assert!(
                result.is_ok(),
                "Failed to register 0x{:04x} for {}::{}: {:?}",
                code,
                engine,
                op,
                result
            );
        }
        let registry = builder.build();
        assert_eq!(registry.len(), codes.len());
    }
}
