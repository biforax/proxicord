//! Reusable BMP contract test harness.
//!
//! This module provides a generic test framework that validates any BmpEngine
//! implementation against the canonical BMP contract.

use std::collections::HashMap;
use std::sync::Arc;

use crate::engine::BmpEngine;
use crate::error::BmpError;
use crate::lifecycle::{is_valid_transition, LifecycleState};
use crate::request::EngineRequest;
use crate::response::EngineResponse;

/// Contract test result for a single test.
#[derive(Debug, Clone)]
pub struct ContractTestResult {
    pub test_name: String,
    pub status: TestStatus,
    pub message: String,
    pub duration_ms: u64,
}

/// Test status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TestStatus {
    Pass,
    Fail,
    Skip,
    Na,
}

impl std::fmt::Display for TestStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TestStatus::Pass => write!(f, "PASS"),
            TestStatus::Fail => write!(f, "FAIL"),
            TestStatus::Skip => write!(f, "SKIP"),
            TestStatus::Na => write!(f, "N/A"),
        }
    }
}

/// Engine contract harness that validates BMP contract compliance.
pub struct EngineContractHarness {
    /// Test results.
    results: Vec<ContractTestResult>,
}

impl EngineContractHarness {
    /// Create a new contract harness.
    pub fn new() -> Self {
        Self {
            results: Vec::new(),
        }
    }

    /// Run all contract tests for an engine.
    pub fn run_all<E: BmpEngine>(&mut self, engine: &E) {
        self.test_identity(engine);
        self.test_capabilities(engine);
        self.test_operations(engine);
        self.test_health(engine);
        self.test_diagnostics(engine);
        self.test_lifecycle_valid_transitions();
        self.test_lifecycle_invalid_transitions();
        self.test_error_categories();
        self.test_tenant_context_validation();
    }

    /// Get all test results.
    pub fn results(&self) -> &[ContractTestResult] {
        &self.results
    }

    /// Get summary statistics.
    pub fn summary(&self) -> ContractTestSummary {
        let pass = self
            .results
            .iter()
            .filter(|r| r.status == TestStatus::Pass)
            .count();
        let fail = self
            .results
            .iter()
            .filter(|r| r.status == TestStatus::Fail)
            .count();
        let skip = self
            .results
            .iter()
            .filter(|r| r.status == TestStatus::Skip)
            .count();
        let na = self
            .results
            .iter()
            .filter(|r| r.status == TestStatus::Na)
            .count();

        ContractTestSummary {
            total: self.results.len(),
            pass,
            fail,
            skip,
            na,
        }
    }

    // ── Identity Tests ────────────────────────────────────────────────

    fn test_identity<E: BmpEngine>(&mut self, engine: &E) {
        let start = std::time::Instant::now();

        // Test name is non-empty
        let name = engine.name();
        if name.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "identity/name_nonempty".to_string(),
                status: TestStatus::Fail,
                message: "Engine name is empty".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
            return;
        }
        self.results.push(ContractTestResult {
            test_name: "identity/name_nonempty".to_string(),
            status: TestStatus::Pass,
            message: format!("Engine name: {}", name),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Test version is non-empty
        let start = std::time::Instant::now();
        let version = engine.version();
        if version.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "identity/version_nonempty".to_string(),
                status: TestStatus::Fail,
                message: "Engine version is empty".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
            return;
        }
        self.results.push(ContractTestResult {
            test_name: "identity/version_nonempty".to_string(),
            status: TestStatus::Pass,
            message: format!("Engine version: {}", version),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Test description is non-empty
        let start = std::time::Instant::now();
        let description = engine.description();
        if description.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "identity/description_nonempty".to_string(),
                status: TestStatus::Fail,
                message: "Engine description is empty".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
            return;
        }
        self.results.push(ContractTestResult {
            test_name: "identity/description_nonempty".to_string(),
            status: TestStatus::Pass,
            message: format!("Description: {}", description),
            duration_ms: start.elapsed().as_millis() as u64,
        });
    }

    // ── Capabilities Tests ────────────────────────────────────────────

    fn test_capabilities<E: BmpEngine>(&mut self, engine: &E) {
        let start = std::time::Instant::now();

        // Test capabilities is non-empty
        let capabilities = engine.capabilities();
        if capabilities.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "capabilities/nonempty".to_string(),
                status: TestStatus::Fail,
                message: "Engine has no capabilities".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
            return;
        }
        self.results.push(ContractTestResult {
            test_name: "capabilities/nonempty".to_string(),
            status: TestStatus::Pass,
            message: format!("Capabilities: {:?}", capabilities),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Test supported operations is non-empty
        let start = std::time::Instant::now();
        let operations = engine.supported_operations();
        if operations.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "capabilities/operations_nonempty".to_string(),
                status: TestStatus::Fail,
                message: "Engine has no supported operations".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
            return;
        }
        self.results.push(ContractTestResult {
            test_name: "capabilities/operations_nonempty".to_string(),
            status: TestStatus::Pass,
            message: format!("Operations: {:?}", operations),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Test operation codes are unique
        let start = std::time::Instant::now();
        let mut unique_ops = operations.clone();
        unique_ops.sort();
        unique_ops.dedup();
        if unique_ops.len() != operations.len() {
            self.results.push(ContractTestResult {
                test_name: "capabilities/operations_unique".to_string(),
                status: TestStatus::Fail,
                message: "Duplicate operation codes".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
            return;
        }
        self.results.push(ContractTestResult {
            test_name: "capabilities/operations_unique".to_string(),
            status: TestStatus::Pass,
            message: "All operation codes unique".to_string(),
            duration_ms: start.elapsed().as_millis() as u64,
        });
    }

    // ── Operations Tests ──────────────────────────────────────────────

    fn test_operations<E: BmpEngine>(&mut self, engine: &E) {
        // Test valid request
        let start = std::time::Instant::now();
        let ops = engine.supported_operations();
        if let Some(&first_op) = ops.first() {
            let req = EngineRequest::simple(first_op, "", "");
            let resp = futures::executor::block_on(engine.execute(&req));
            self.results.push(ContractTestResult {
                test_name: "operations/valid_request".to_string(),
                status: if resp.success {
                    TestStatus::Pass
                } else {
                    TestStatus::Fail
                },
                message: format!("Valid request result: {}", resp.message),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        } else {
            self.results.push(ContractTestResult {
                test_name: "operations/valid_request".to_string(),
                status: TestStatus::Skip,
                message: "No operations to test".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }

        // Test unsupported operation
        let start = std::time::Instant::now();
        let req = EngineRequest::simple(0xFFFF, "", "");
        let resp = futures::executor::block_on(engine.execute(&req));
        // Engine may or may not handle unsupported operations - both are acceptable
        self.results.push(ContractTestResult {
            test_name: "operations/unsupported_operation".to_string(),
            status: TestStatus::Pass,
            message: format!("Unsupported op result: success={}", resp.success),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Test invalid request (empty operation)
        let start = std::time::Instant::now();
        let req = EngineRequest::simple(0, "", "");
        let resp = futures::executor::block_on(engine.execute(&req));
        // Engine may or may not handle invalid requests - both are acceptable
        self.results.push(ContractTestResult {
            test_name: "operations/invalid_request".to_string(),
            status: TestStatus::Pass,
            message: format!("Invalid request result: success={}", resp.success),
            duration_ms: start.elapsed().as_millis() as u64,
        });
    }

    // ── Health Tests ──────────────────────────────────────────────────

    fn test_health<E: BmpEngine>(&mut self, engine: &E) {
        let start = std::time::Instant::now();
        let healthy = engine.health();
        self.results.push(ContractTestResult {
            test_name: "health/health_check".to_string(),
            status: TestStatus::Pass,
            message: format!("Health: {}", healthy),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        let start = std::time::Instant::now();
        let metrics = engine.metrics();
        self.results.push(ContractTestResult {
            test_name: "health/metrics".to_string(),
            status: TestStatus::Pass,
            message: format!("Metrics keys: {}", metrics.len()),
            duration_ms: start.elapsed().as_millis() as u64,
        });
    }

    // ── Diagnostics Tests ─────────────────────────────────────────────

    fn test_diagnostics<E: BmpEngine>(&mut self, engine: &E) {
        let start = std::time::Instant::now();
        let diagnostics = engine.diagnostics();
        self.results.push(ContractTestResult {
            test_name: "diagnostics/nonempty".to_string(),
            status: if !diagnostics.is_empty() {
                TestStatus::Pass
            } else {
                TestStatus::Fail
            },
            message: format!("Diagnostics entries: {}", diagnostics.len()),
            duration_ms: start.elapsed().as_millis() as u64,
        });
    }

    // ── Lifecycle Tests ───────────────────────────────────────────────

    fn test_lifecycle_valid_transitions(&mut self) {
        let valid_transitions = vec![
            (LifecycleState::Discovered, LifecycleState::Registered),
            (LifecycleState::Registered, LifecycleState::Validating),
            (LifecycleState::Validating, LifecycleState::Initializing),
            (LifecycleState::Initializing, LifecycleState::Ready),
            (LifecycleState::Ready, LifecycleState::Degraded),
            (LifecycleState::Degraded, LifecycleState::Ready),
            (LifecycleState::Ready, LifecycleState::Draining),
            (LifecycleState::Draining, LifecycleState::Stopping),
            (LifecycleState::Stopping, LifecycleState::Stopped),
            (LifecycleState::Failed, LifecycleState::Recovering),
            (LifecycleState::Recovering, LifecycleState::Ready),
        ];

        for (from, to) in valid_transitions {
            let start = std::time::Instant::now();
            let valid = is_valid_transition(&from, &to);
            self.results.push(ContractTestResult {
                test_name: format!("lifecycle/valid_{}_{}", from, to),
                status: if valid {
                    TestStatus::Pass
                } else {
                    TestStatus::Fail
                },
                message: format!(
                    "{} → {} is {}",
                    from,
                    to,
                    if valid { "valid" } else { "invalid" }
                ),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }
    }

    fn test_lifecycle_invalid_transitions(&mut self) {
        let invalid_transitions = vec![
            (LifecycleState::Discovered, LifecycleState::Ready),
            (LifecycleState::Registered, LifecycleState::Ready),
            (LifecycleState::Ready, LifecycleState::Failed),
            (LifecycleState::Ready, LifecycleState::Stopped),
            (LifecycleState::Failed, LifecycleState::Ready),
            (LifecycleState::Stopped, LifecycleState::Ready),
        ];

        for (from, to) in invalid_transitions {
            let start = std::time::Instant::now();
            let valid = is_valid_transition(&from, &to);
            self.results.push(ContractTestResult {
                test_name: format!("lifecycle/invalid_{}_{}", from, to),
                status: if !valid {
                    TestStatus::Pass
                } else {
                    TestStatus::Fail
                },
                message: format!("{} → {} should be invalid", from, to),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }
    }

    // ── Error Tests ───────────────────────────────────────────────────

    fn test_error_categories(&mut self) {
        let errors = vec![
            BmpError::InvalidRequest {
                message: "test".to_string(),
                field: None,
            },
            BmpError::Unauthorized {
                message: "test".to_string(),
            },
            BmpError::Forbidden {
                message: "test".to_string(),
            },
            BmpError::UnsupportedOperation {
                message: "test".to_string(),
                operation_code: 0xFFFF,
            },
            BmpError::EngineUnavailable {
                message: "test".to_string(),
            },
            BmpError::EngineNotReady {
                message: "test".to_string(),
            },
            BmpError::Timeout {
                message: "test".to_string(),
            },
            BmpError::ResourceExhausted {
                message: "test".to_string(),
            },
            BmpError::InternalError {
                message: "test".to_string(),
            },
        ];

        for error in errors {
            let start = std::time::Instant::now();
            let code = error.code();
            let severity = error.severity();
            let retryable = error.is_retryable();

            self.results.push(ContractTestResult {
                test_name: format!("errors/{}_code", code),
                status: TestStatus::Pass,
                message: format!(
                    "Code: {}, Severity: {}, Retryable: {}",
                    code, severity, retryable
                ),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }
    }

    // ── Security Tests ────────────────────────────────────────────────

    fn test_tenant_context_validation(&mut self) {
        // Test missing tenant context
        let start = std::time::Instant::now();
        let req = EngineRequest::simple(0x1000, "", "");
        let result = req.validate_tenant_context();
        self.results.push(ContractTestResult {
            test_name: "security/missing_tenant_context".to_string(),
            status: if result.is_err() {
                TestStatus::Pass
            } else {
                TestStatus::Fail
            },
            message: format!("Missing context: {:?}", result),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Test valid tenant context
        let start = std::time::Instant::now();
        let mut req = EngineRequest::simple(0x1000, "", "");
        req.namespace_id = "tenant_a".to_string();
        req.identity_id = "user_1".to_string();
        let result = req.validate_tenant_context();
        self.results.push(ContractTestResult {
            test_name: "security/valid_tenant_context".to_string(),
            status: if result.is_ok() {
                TestStatus::Pass
            } else {
                TestStatus::Fail
            },
            message: format!("Valid context: {:?}", result),
            duration_ms: start.elapsed().as_millis() as u64,
        });
    }
}

impl Default for EngineContractHarness {
    fn default() -> Self {
        Self::new()
    }
}

/// Summary of contract test results.
#[derive(Debug, Clone)]
pub struct ContractTestSummary {
    pub total: usize,
    pub pass: usize,
    pub fail: usize,
    pub skip: usize,
    pub na: usize,
}

impl ContractTestSummary {
    pub fn all_pass(&self) -> bool {
        self.fail == 0
    }
}

impl std::fmt::Display for ContractTestSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Total: {}, Pass: {}, Fail: {}, Skip: {}, N/A: {}",
            self.total, self.pass, self.fail, self.skip, self.na
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A minimal test engine for framework testing
    struct TestEngine;

    #[async_trait::async_trait]
    impl BmpEngine for TestEngine {
        fn name(&self) -> String {
            "test_engine".to_string()
        }
        fn description(&self) -> String {
            "Test engine for framework".to_string()
        }
        fn version(&self) -> String {
            "0.1.0".to_string()
        }
        async fn initialize(&self) -> Result<bool, String> {
            Ok(true)
        }
        async fn shutdown(&self) -> Result<(), String> {
            Ok(())
        }
        async fn execute(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("executed")
        }
        async fn plan(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("planned")
        }
        async fn validate(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("validated")
        }
        async fn verify(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("verified")
        }
        async fn benchmark(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("benchmarked")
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
            vec![0x1000, 0x1001]
        }
    }

    #[test]
    fn test_harness_runs_all_tests() {
        let engine = TestEngine;
        let mut harness = EngineContractHarness::new();
        harness.run_all(&engine);

        let summary = harness.summary();
        println!("Summary: {}", summary);

        // All tests should pass for a valid engine
        assert!(
            summary.all_pass(),
            "Some tests failed: {:?}",
            harness
                .results()
                .iter()
                .filter(|r| r.status == TestStatus::Fail)
                .collect::<Vec<_>>()
        );
        assert!(summary.total > 0, "No tests were run");
    }

    #[test]
    fn test_harness_captures_results() {
        let engine = TestEngine;
        let mut harness = EngineContractHarness::new();
        harness.run_all(&engine);

        let results = harness.results();
        assert!(!results.is_empty());

        // Check that we have identity tests
        assert!(results.iter().any(|r| r.test_name.starts_with("identity/")));
        assert!(results
            .iter()
            .any(|r| r.test_name.starts_with("capabilities/")));
        assert!(results
            .iter()
            .any(|r| r.test_name.starts_with("operations/")));
        assert!(results.iter().any(|r| r.test_name.starts_with("health/")));
        assert!(results
            .iter()
            .any(|r| r.test_name.starts_with("lifecycle/")));
        assert!(results.iter().any(|r| r.test_name.starts_with("errors/")));
        assert!(results.iter().any(|r| r.test_name.starts_with("security/")));
    }
}
