//! Canonical synchronous BMP engine trait â€” counterpart of `BmpEngine` for sync engines.
//!
//! This trait defines the complete lifecycle and operational interface for
//! **synchronous** BMP engines (e.g., Nemotryx, Ingestion).
//!
//! ## Design Principles
//!
//! 1. **Identical API surface** to `BmpEngine` but without `async`
//! 2. **Same request/response types** â€” uses `EngineRequest` and `EngineResponse` from this crate
//! 3. **Send + Sync** â€” all sync engines must still be thread-safe
//! 4. **Default implementations** for batch, optimize, learn, adapt, snapshot, restore, migrate, rollback
//! 5. **Unsupported operations return canonical errors** â€” never fake success
//!
//! ## When to use
//!
//! Use `SyncBmpEngine` for engines that are inherently synchronous:
//! - CPU-bound graph engines (Nemotryx)
//! - Engines that own their own runtime (Ingestion facade)
//!
//! Use `BmpEngine` (async) for all other engines.

use std::collections::HashMap;

use crate::vendor_bmp_common::request::EngineRequest;
use crate::vendor_bmp_common::response::EngineResponse;

/// The canonical synchronous BMP engine trait.
///
/// Every synchronous engine that participates in BMP orchestration
/// MUST implement this trait. Engines MUST NOT define local copies of this trait.
///
/// # Required Methods
///
/// The following methods MUST be implemented by every engine:
/// - `name()` â€” unique engine identifier
/// - `description()` â€” human-readable description
/// - `version()` â€” semantic version string
/// - `initialize()` â€” one-time initialization
/// - `shutdown()` â€” graceful shutdown
/// - `execute()` â€” primary operation dispatch
/// - `plan()` â€” dry-run / planning
/// - `validate()` â€” request validation
/// - `verify()` â€” readiness verification
/// - `benchmark()` â€” performance measurement
/// - `health()` â€” synchronous health check
/// - `metrics()` â€” current metrics snapshot
/// - `diagnostics()` â€” diagnostic information
/// - `capabilities()` â€” declared capabilities
/// - `configuration()` â€” current configuration
/// - `supported_operations()` â€” list of supported operation codes
///
/// # Default Methods
///
/// These have default implementations that can be overridden:
/// - `execute_batch()` â€” batch execution (default: sequential)
/// - `optimize()` â€” optimization pass (default: unsupported)
/// - `learn()` â€” learning pass (default: unsupported)
/// - `adapt()` â€” adaptation pass (default: unsupported)
/// - `snapshot()` â€” state snapshot (default: unsupported)
/// - `restore()` â€” state restore (default: unsupported)
/// - `migrate()` â€” schema migration (default: unsupported)
/// - `rollback()` â€” rollback (default: unsupported)
pub trait SyncBmpEngine: Send + Sync {
    // â”€â”€ Identity â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    /// Unique engine name (e.g., "nemotryx_engine", "ingestion_engine").
    /// Must be globally unique across all engines.
    fn name(&self) -> String;

    /// Human-readable description of the engine's purpose.
    fn description(&self) -> String;

    /// Semantic version string (e.g., "0.1.0").
    fn version(&self) -> String;

    // â”€â”€ Lifecycle â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    /// Initialize the engine. Called once before any operations.
    /// Returns `Ok(true)` on success, `Ok(false)` for graceful degradation,
    /// or `Err(message)` for initialization failure.
    fn initialize(&self) -> Result<bool, String>;

    /// Gracefully shut down the engine. Flushes pending work.
    fn shutdown(&self) -> Result<(), String>;

    // â”€â”€ Operations â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    /// Primary operation dispatch. Routes by `request.operation`.
    fn execute(&self, request: &EngineRequest) -> EngineResponse;

    /// Batch execution. Default: sequential dispatch.
    /// Override for engines that benefit from batched processing.
    fn execute_batch(&self, requests: &[EngineRequest]) -> Vec<EngineResponse> {
        let mut responses = Vec::with_capacity(requests.len());
        for req in requests {
            responses.push(self.execute(req));
        }
        responses
    }

    /// Dry-run / planning. Produces a plan without side effects.
    fn plan(&self, request: &EngineRequest) -> EngineResponse;

    /// Validate a request without executing it.
    fn validate(&self, request: &EngineRequest) -> EngineResponse;

    /// Verify engine readiness and correctness.
    fn verify(&self, request: &EngineRequest) -> EngineResponse;

    /// Run a performance benchmark.
    fn benchmark(&self, request: &EngineRequest) -> EngineResponse;

    /// Optimization pass. Default: unsupported.
    fn optimize(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `optimize` is not supported by {}",
            self.name()
        ))
    }

    /// Learning pass. Default: unsupported.
    fn learn(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `learn` is not supported by {}",
            self.name()
        ))
    }

    /// Adaptation pass. Default: unsupported.
    fn adapt(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `adapt` is not supported by {}",
            self.name()
        ))
    }

    /// Snapshot engine state. Default: unsupported.
    fn snapshot(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `snapshot` is not supported by {}",
            self.name()
        ))
    }

    /// Restore engine state from snapshot. Default: unsupported.
    fn restore(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `restore` is not supported by {}",
            self.name()
        ))
    }

    /// Schema/data migration. Default: unsupported.
    fn migrate(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `migrate` is not supported by {}",
            self.name()
        ))
    }

    /// Rollback to previous state. Default: unsupported.
    fn rollback(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(format!(
            "operation `rollback` is not supported by {}",
            self.name()
        ))
    }

    // â”€â”€ Introspection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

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

#[cfg(test)]
mod tests {
    use super::*;

    /// A simple test sync engine for verifying the trait.
    struct TestSyncEngine;

    impl SyncBmpEngine for TestSyncEngine {
        fn name(&self) -> String {
            "test_sync_engine".to_string()
        }
        fn description(&self) -> String {
            "Test sync engine".to_string()
        }
        fn version(&self) -> String {
            "0.1.0".to_string()
        }
        fn initialize(&self) -> Result<bool, String> {
            Ok(true)
        }
        fn shutdown(&self) -> Result<(), String> {
            Ok(())
        }
        fn execute(&self, request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok(format!("executed op 0x{:04x}", request.operation))
        }
        fn plan(&self, request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok(format!("planned op 0x{:04x}", request.operation))
        }
        fn validate(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("valid".to_string())
        }
        fn verify(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("verified".to_string())
        }
        fn benchmark(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("benchmarked".to_string())
        }
        fn health(&self) -> bool {
            true
        }
        fn metrics(&self) -> HashMap<String, String> {
            HashMap::new()
        }
        fn diagnostics(&self) -> Vec<String> {
            vec!["ok".to_string()]
        }
        fn capabilities(&self) -> Vec<String> {
            vec!["test".to_string()]
        }
        fn configuration(&self) -> HashMap<String, String> {
            HashMap::new()
        }
        fn supported_operations(&self) -> Vec<u16> {
            vec![0xC000, 0xC001]
        }
    }

    #[test]
    fn test_sync_engine_identity() {
        let engine = TestSyncEngine;
        assert_eq!(engine.name(), "test_sync_engine");
        assert_eq!(engine.version(), "0.1.0");
        assert!(engine.health());
    }

    #[test]
    fn test_sync_engine_execute() {
        let engine = TestSyncEngine;
        let req = EngineRequest::simple(0xC000, "", "");
        let resp = engine.execute(&req);
        assert!(resp.success);
        assert!(resp.message.contains("0xc000"));
    }

    #[test]
    fn test_sync_engine_batch() {
        let engine = TestSyncEngine;
        let reqs = vec![
            EngineRequest::simple(0xC000, "", ""),
            EngineRequest::simple(0xC001, "", ""),
        ];
        let resps = engine.execute_batch(&reqs);
        assert_eq!(resps.len(), 2);
        assert!(resps[0].success);
        assert!(resps[1].success);
    }

    #[test]
    fn test_sync_engine_unsupported_operations() {
        let engine = TestSyncEngine;
        let req = EngineRequest::simple(0xC000, "", "");

        // Default implementations return unsupported errors
        assert!(!engine.optimize(&req).success);
        assert!(!engine.learn(&req).success);
        assert!(!engine.adapt(&req).success);
        assert!(!engine.snapshot(&req).success);
        assert!(!engine.restore(&req).success);
        assert!(!engine.migrate(&req).success);
        assert!(!engine.rollback(&req).success);
    }

    #[test]
    fn test_sync_engine_supported_operations() {
        let engine = TestSyncEngine;
        let ops = engine.supported_operations();
        assert_eq!(ops, vec![0xC000, 0xC001]);
    }
}
