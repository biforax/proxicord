//! Canonical BmpEngine trait — the single interface every orchestratable engine implements.
//!
//! This trait defines the complete lifecycle and operational interface for BMP engines.
//! All engines MUST import this trait from `bmp-common` rather than defining local copies.
//!
//! ## Design Principles
//!
//! 1. **Minimal required methods** — only identity + lifecycle + execute + introspection
//! 2. **Default implementations** for batch, optimize, learn, adapt, snapshot, restore, migrate, rollback
//! 3. **Unsupported operations return canonical errors** — never fake success
//! 4. **Async-first** — all lifecycle and operational methods are async
//! 5. **Send + Sync** — all engines must be thread-safe

use std::collections::HashMap;

use async_trait::async_trait;

use crate::request::EngineRequest;
use crate::response::EngineResponse;

/// The canonical BMP engine trait.
///
/// Every engine that participates in BMP orchestration MUST implement this trait.
/// Engines MUST NOT define local copies of this trait.
///
/// # Required Methods
///
/// The following methods MUST be implemented by every engine:
/// - `name()` — unique engine identifier
/// - `description()` — human-readable description
/// - `version()` — semantic version string
/// - `initialize()` — async initialization
/// - `shutdown()` — async shutdown
/// - `execute()` — primary operation dispatch
/// - `plan()` — dry-run / planning
/// - `validate()` — request validation
/// - `verify()` — readiness verification
/// - `benchmark()` — performance measurement
/// - `health()` — synchronous health check
/// - `metrics()` — current metrics snapshot
/// - `diagnostics()` — diagnostic information
/// - `capabilities()` — declared capabilities
/// - `configuration()` — current configuration
/// - `supported_operations()` — list of supported operation codes
///
/// # Default Methods
///
/// These have default implementations that can be overridden:
/// - `execute_batch()` — batch execution (default: sequential)
/// - `optimize()` — optimization pass (default: unsupported)
/// - `learn()` — learning pass (default: unsupported)
/// - `adapt()` — adaptation pass (default: unsupported)
/// - `snapshot()` — state snapshot (default: unsupported)
/// - `restore()` — state restore (default: unsupported)
/// - `migrate()` — schema migration (default: unsupported)
/// - `rollback()` — rollback (default: unsupported)
#[async_trait]
pub trait BmpEngine: Send + Sync {
    // ── Identity ──────────────────────────────────────────────────────

    /// Unique engine name (e.g., "acceleration_engine", "policy_engine").
    /// Must be globally unique across all engines.
    fn name(&self) -> String;

    /// Human-readable description of the engine's purpose.
    fn description(&self) -> String;

    /// Semantic version string (e.g., "0.1.0").
    fn version(&self) -> String;

    // ── Lifecycle ─────────────────────────────────────────────────────

    /// Initialize the engine. Called once before any operations.
    /// Returns `Ok(true)` on success, `Ok(false)` for graceful degradation,
    /// or `Err(message)` for initialization failure.
    async fn initialize(&self) -> Result<bool, String>;

    /// Gracefully shut down the engine. Flushes pending work.
    async fn shutdown(&self) -> Result<(), String>;

    // ── Operations ────────────────────────────────────────────────────

    /// Primary operation dispatch. Routes by `request.operation`.
    async fn execute(&self, request: &EngineRequest) -> EngineResponse;

    /// Batch execution. Default: sequential dispatch.
    /// Override for engines that benefit from batched processing.
    async fn execute_batch(&self, requests: &[EngineRequest]) -> Vec<EngineResponse> {
        let mut responses = Vec::with_capacity(requests.len());
        for req in requests {
            responses.push(self.execute(req).await);
        }
        responses
    }

    /// Dry-run / planning. Produces a plan without side effects.
    async fn plan(&self, request: &EngineRequest) -> EngineResponse;

    /// Validate a request without executing it.
    async fn validate(&self, request: &EngineRequest) -> EngineResponse;

    /// Verify engine readiness and correctness.
    async fn verify(&self, request: &EngineRequest) -> EngineResponse;

    /// Run a performance benchmark.
    async fn benchmark(&self, request: &EngineRequest) -> EngineResponse;

    /// Optimization pass. Default: unsupported.
    /// Override if the engine supports optimization operations.
    async fn optimize(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `optimize` is not supported by {}",
            self.name()
        ))
    }

    /// Learning pass. Default: unsupported.
    async fn learn(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `learn` is not supported by {}",
            self.name()
        ))
    }

    /// Adaptation pass. Default: unsupported.
    async fn adapt(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `adapt` is not supported by {}",
            self.name()
        ))
    }

    /// Snapshot engine state. Default: unsupported.
    async fn snapshot(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `snapshot` is not supported by {}",
            self.name()
        ))
    }

    /// Restore engine state from snapshot. Default: unsupported.
    async fn restore(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `restore` is not supported by {}",
            self.name()
        ))
    }

    /// Schema/data migration. Default: unsupported.
    async fn migrate(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `migrate` is not supported by {}",
            self.name()
        ))
    }

    /// Rollback to previous state. Default: unsupported.
    async fn rollback(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `rollback` is not supported by {}",
            self.name()
        ))
    }

    // ── Introspection ─────────────────────────────────────────────────

    /// Synchronous health check. Returns `true` if healthy.
    fn health(&self) -> bool;

    /// Current metrics snapshot as key-value pairs.
    fn metrics(&self) -> HashMap<String, String>;

    /// Diagnostic information for debugging.
    fn diagnostics(&self) -> Vec<String>;

    /// Declared capabilities of this engine.
    fn capabilities(&self) -> Vec<String>;

    /// Current configuration as key-value pairs.
    fn configuration(&self) -> HashMap<String, String>;

    /// List of operation codes this engine supports.
    fn supported_operations(&self) -> Vec<u16>;
}
