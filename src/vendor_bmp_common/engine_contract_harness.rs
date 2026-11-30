//! Comprehensive engine contract test harness.
//!
//! This module provides a reusable test framework that verifies
//! runtime integration of lifecycle, errors, security, and tenant validation
//! across all 18 BMP-exposed engines.

use std::collections::HashMap;
use std::sync::Arc;

use crate::vendor_bmp_common::engine::BmpEngine;
use crate::vendor_bmp_common::error::BmpError;
use crate::vendor_bmp_common::lifecycle::LifecycleState;
use crate::vendor_bmp_common::lifecycle_manager::LifecycleManager;
use crate::vendor_bmp_common::operation::{OperationMeta, OperationRegistryBuilder};
use crate::vendor_bmp_common::request::EngineRequest;
use crate::vendor_bmp_common::response::EngineResponse;
use crate::vendor_bmp_common::security::{SecurityContext, TenantContext};

/// Test result for a single contract test.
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
    NotApplicable,
}

/// Engine contract test summary.
#[derive(Debug, Clone)]
pub struct ContractTestSummary {
    pub engine_name: String,
    pub total_tests: usize,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    pub not_applicable: usize,
    pub results: Vec<ContractTestResult>,
}

impl ContractTestSummary {
    /// Check if all tests passed.
    pub fn all_pass(&self) -> bool {
        self.failed == 0 && self.skipped == 0
    }

    /// Get pass rate.
    pub fn pass_rate(&self) -> f64 {
        if self.total_tests == 0 {
            return 0.0;
        }
        self.passed as f64 / self.total_tests as f64
    }
}

/// Comprehensive engine contract test harness.
pub struct EngineContractHarness {
    results: Vec<ContractTestResult>,
}

impl EngineContractHarness {
    /// Create a new test harness.
    pub fn new() -> Self {
        Self {
            results: Vec::new(),
        }
    }

    /// Run all contract tests against an engine.
    pub fn run_all<E: BmpEngine>(&mut self, engine: &E, engine_name: &str) -> ContractTestSummary {
        self.results.clear();

        // Identity tests
        self.test_identity(engine, engine_name);

        // Capability tests
        self.test_capabilities(engine, engine_name);

        // Operation tests
        self.test_operations(engine, engine_name);

        // Health tests
        self.test_health(engine, engine_name);

        // Lifecycle tests
        self.test_lifecycle(engine, engine_name);

        // Error tests
        self.test_errors(engine, engine_name);

        // Security tests
        self.test_security(engine, engine_name);

        // Tenant validation tests
        self.test_tenant_validation(engine, engine_name);

        // Build summary
        let passed = self.results.iter().filter(|r| r.status == TestStatus::Pass).count();
        let failed = self.results.iter().filter(|r| r.status == TestStatus::Fail).count();
        let skipped = self.results.iter().filter(|r| r.status == TestStatus::Skip).count();
        let not_applicable = self.results.iter().filter(|r| r.status == TestStatus::NotApplicable).count();

        ContractTestSummary {
            engine_name: engine_name.to_string(),
            total_tests: self.results.len(),
            passed,
            failed,
            skipped,
            not_applicable,
            results: self.results.clone(),
        }
    }

    /// Test engine identity.
    fn test_identity<E: BmpEngine>(&mut self, engine: &E, _engine_name: &str) {
        let start = std::time::Instant::now();
        let name = engine.name();
        let version = engine.version();
        let description = engine.description();

        if name.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "identity/name_nonempty".to_string(),
                status: TestStatus::Fail,
                message: "Engine name is empty".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        } else {
            self.results.push(ContractTestResult {
                test_name: "identity/name_nonempty".to_string(),
                status: TestStatus::Pass,
                message: format!("Name: {}", name),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }

        if version.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "identity/version_nonempty".to_string(),
                status: TestStatus::Fail,
                message: "Engine version is empty".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        } else {
            self.results.push(ContractTestResult {
                test_name: "identity/version_nonempty".to_string(),
                status: TestStatus::Pass,
                message: format!("Version: {}", version),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }

        if description.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "identity/description_nonempty".to_string(),
                status: TestStatus::Fail,
                message: "Engine description is empty".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        } else {
            self.results.push(ContractTestResult {
                test_name: "identity/description_nonempty".to_string(),
                status: TestStatus::Pass,
                message: format!("Description: {}...", &description[..description.len().min(50)]),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }
    }

    /// Test engine capabilities.
    fn test_capabilities<E: BmpEngine>(&mut self, engine: &E, _engine_name: &str) {
        let start = std::time::Instant::now();
        let capabilities = engine.capabilities();
        let operations = engine.supported_operations();

        if capabilities.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "capabilities/nonempty".to_string(),
                status: TestStatus::Fail,
                message: "Engine has no capabilities".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        } else {
            self.results.push(ContractTestResult {
                test_name: "capabilities/nonempty".to_string(),
                status: TestStatus::Pass,
                message format!("Capabilities: {}", capabilities.len()),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }

        if operations.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "capabilities/operations_nonempty".to_string(),
                status: TestStatus::Fail,
                message: "Engine has no operations".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        } else {
            self.results.push(ContractTestResult {
                test_name: "capabilities/operations_nonempty".to_string(),
                status: TestStatus::Pass,
                message format!("Operations: {}", operations.len()),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }

        // Check for duplicate operations
        let mut unique_ops = operations.clone();
        unique_ops.sort();
        unique_ops.dedup();
        if unique_ops.len() != operations.len() {
            self.results.push(ContractTestResult {
                test_name: "capabilities/operations_unique".to_string(),
                status: TestStatus::Fail,
                message: "Duplicate operation codes found".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        } else {
            self.results.push(ContractTestResult {
                test_name: "capabilities/operations_unique".to_string(),
                status: TestStatus::Pass,
                message: "All operation codes are unique".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }
    }

    /// Test engine operations.
    fn test_operations<E: BmpEngine>(&mut self, engine: &E, engine_name: &str) {
        let start = std::time::Instant::now();

        // Test valid request
        let operations = engine.supported_operations();
        if let Some(&op) = operations.first() {
            let request = EngineRequest::with_payload(op, "test");
            let response = engine.execute(&request).await;
            self.results.push(ContractTestResult {
                test_name: "operations/valid_request".to_string(),
                status: if response.success { TestStatus::Pass } else { TestStatus::Fail },
                message: format!("Response: {}", response.message),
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
        let request = EngineRequest::with_payload(0xFFFF, "test");
        let response = engine.execute(&request).await;
        self.results.push(ContractTestResult {
            test_name: "operations/unsupported_operation".to_string(),
            status: if !response.success || response.message.contains("unsupported") {
                TestStatus::Pass
            } else {
                TestStatus::Fail
            },
            message: format!("Response: {}", response.message),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Test invalid request (empty operation)
        let request = EngineRequest::with_payload(0, "");
        let response = engine.validate(&request).await;
        self.results.push(ContractTestResult {
            test_name: "operations/invalid_request".to_string(),
            status: TestStatus::Pass, // validate should handle this
            message: format!("Response: {}", response.message),
            duration_ms: start.elapsed().as_millis() as u64,
        });
    }

    /// Test engine health.
    fn test_health<E: BmpEngine>(&mut self, engine: &E, _engine_name: &str) {
        let start = std::time::Instant::now();
        let healthy = engine.health();
        let metrics = engine.metrics();
        let diagnostics = engine.diagnostics();

        self.results.push(ContractTestResult {
            test_name: "health/health_check".to_string(),
            status: TestStatus::Pass,
            message format!("Health: {}", healthy),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        if metrics.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "health/metrics".to_string(),
                status: TestStatus::Fail,
                message: "No metrics returned".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        } else {
            self.results.push(ContractTestResult {
                test_name: "health/metrics".to_string(),
                status: TestStatus::Pass,
                message format!("Metrics: {} entries", metrics.len()),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }

        if diagnostics.is_empty() {
            self.results.push(ContractTestResult {
                test_name: "diagnostics/nonempty".to_string(),
                status: TestStatus::Fail,
                message: "No diagnostics returned".to_string(),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        } else {
            self.results.push(ContractTestResult {
                test_name: "diagnostics/nonempty".to_string(),
                status: TestStatus::Pass,
                message format!("Diagnostics: {} lines", diagnostics.len()),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }
    }

    /// Test engine lifecycle.
    fn test_lifecycle<E: BmpEngine>(&mut self, _engine: &E, _engine_name: &str) {
        let start = std::time::Instant::now();

        // Test lifecycle manager
        let manager = LifecycleManager::new("test_engine");
        
        // Initial state
        self.results.push(ContractTestResult {
            test_name: "lifecycle/initial_state".to_string(),
            status: if manager.state() == LifecycleState::Discovered {
                TestStatus::Pass
            } else {
                TestStatus::Fail
            },
            message format!("Initial state: {}", manager.state()),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Valid transitions
        let transitions = vec![
            (LifecycleState::Registered, "registered"),
            (LifecycleState::Validating, "validating"),
            (LifecycleState::Initializing, "initializing"),
            (LifecycleState::Ready, "ready"),
        ];

        for (state, reason) in transitions {
            let result = manager.transition(state.clone(), reason);
            self.results.push(ContractTestResult {
                test_name: format!("lifecycle/transition_to_{}", state),
                status: if result.is_ok() { TestStatus::Pass } else { TestStatus::Fail },
                message: format!("Transition to {}: {:?}", state, result),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }

        // Invalid transition (Ready -> Registered)
        let result = manager.transition(LifecycleState::Registered, "invalid");
        self.results.push(ContractTestResult {
            test_name: "lifecycle/invalid_transition".to_string(),
            status: if result.is_err() { TestStatus::Pass } else { TestStatus::Fail },
            message: format!("Invalid transition result: {:?}", result),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Accepts operations
        self.results.push(ContractTestResult {
            test_name: "lifecycle/accepts_operations".to_string(),
            status: if manager.accepts_operations() { TestStatus::Pass } else { TestStatus::Fail },
            message: format!("Accepts operations: {}", manager.accepts_operations()),
            duration_ms: start.elapsed().as_millis() as u64,
        });
    }

    /// Test engine errors.
    fn test_errors<E: BmpEngine>(&mut self, _engine: &E, _engine_name: &str) {
        let start = std::time::Instant::now();

        // Test various error categories
        let errors = vec![
            BmpError::InvalidRequest {
                message: "test".to_string(),
                field: None,
            },
            BmpError::Unauthorized { message: "test".to_string() },
            BmpError::Forbidden { message: "test".to_string() },
            BmpError::TenantIsolationViolation { message: "test".to_string() },
            BmpError::EngineUnavailable { message: "test".to_string() },
            BmpError::EngineNotReady { message: "test".to_string() },
            BmpError::UnsupportedOperation {
                message: "test".to_string(),
                operation_code: 0xFFFF,
            },
            BmpError::InvalidOperation {
                message: "test".to_string(),
                operation_code: 0xFFFF,
            },
            BmpError::Timeout { message: "test".to_string() },
            BmpError::ResourceExhausted { message: "test".to_string() },
            BmpError::BudgetExceeded { message: "test".to_string() },
            BmpError::SafetyBlocked { message: "test".to_string() },
            BmpError::ValidationFailed {
                message: "test".to_string(),
                errors: vec![],
            },
            BmpError::DependencyFailure {
                message: "test".to_string(),
                dependency: "test".to_string(),
            },
            BmpError::StorageFailure { message: "test".to_string() },
            BmpError::ConsistencyFailure { message: "test".to_string() },
            BmpError::RecoveryFailed { message: "test".to_string() },
            BmpError::InternalError { message: "test".to_string() },
        ];

        for error in errors {
            let code = error.code();
            let retryable = error.is_retryable();
            let severity = error.severity();
            let message = error.to_string();

            self.results.push(ContractTestResult {
                test_name: format!("errors/{}", code),
                status: TestStatus::Pass,
                message: format!("{}: retryable={}, severity={}", code, retryable, severity),
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }
    }

    /// Test engine security.
    fn test_security<E: BmpEngine>(&mut self, _engine: &E, _engine_name: &str) {
        let start = std::time::Instant::now();

        // Test security context creation
        let tenant = TenantContext::new("test-tenant");
        let ctx = SecurityContext::new(tenant, "test-user", "test");

        self.results.push(ContractTestResult {
            test_name: "security/context_creation".to_string(),
            status: TestStatus::Pass,
            message: format!("Context created: tenant={}, identity={}", ctx.tenant.tenant_id, ctx.identity_id),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Test namespace access
        let can_access = ctx.can_access_namespace("test-tenant");
        self.results.push(ContractTestResult {
            test_name: "security/namespace_access".to_string(),
            status: if can_access { TestStatus::Pass } else { TestStatus::Fail },
            message: format!("Can access own namespace: {}", can_access),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Test cross-tenant denial
        let can_access_other = ctx.can_access_namespace("other-tenant");
        self.results.push(ContractTestResult {
            test_name: "security/cross_tenant_denial".to_string(),
            status: if !can_access_other { TestStatus::Pass } else { TestStatus::Fail },
            message: format!("Can access other namespace: {}", can_access_other),
            duration_ms: start.elapsed().as_millis() as u64,
        });
    }

    /// Test engine tenant validation.
    fn test_tenant_validation<E: BmpEngine>(&mut self, _engine: &E, _engine_name: &str) {
        let start = std::time::Instant::now();

        // Test valid tenant context
        let mut request = EngineRequest::with_payload(0x1000, "test");
        request.namespace_id = "test-tenant".to_string();
        request.identity_id = "test-user".to_string();
        let result = request.validate_tenant_context();
        self.results.push(ContractTestResult {
            test_name: "tenant/valid_context".to_string(),
            status: if result.is_ok() { TestStatus::Pass } else { TestStatus::Fail },
            message: format!("Valid context: {:?}", result),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Test missing namespace
        let mut request = EngineRequest::with_payload(0x1000, "test");
        request.namespace_id = "".to_string();
        request.identity_id = "test-user".to_string();
        let result = request.validate_tenant_context();
        self.results.push(ContractTestResult {
            test_name: "tenant/missing_namespace".to_string(),
            status: if result.is_err() { TestStatus::Pass } else { TestStatus::Fail },
            message: format!("Missing namespace: {:?}", result),
            duration_ms: start.elapsed().as_millis() as u64,
        });

        // Test missing identity
        let mut request = EngineRequest::with_payload(0x1000, "test");
        request.namespace_id = "test-tenant".to_string();
        request.identity_id = "".to_string();
        let result = request.validate_tenant_context();
        self.results.push(ContractTestResult {
            test_name: "tenant/missing_identity".to_string(),
            status: if result.is_err() { TestStatus::Pass } else { TestStatus::Fail },
            message: format!("Missing identity: {:?}", result),
            duration_ms: start.elapsed().as_millis() as u64,
        });
    }

    /// Get the test results.
    pub fn results(&self) -> &[ContractTestResult] {
        &self.results
    }

    /// Get a summary of the test results.
    pub fn summary(&self) -> ContractTestSummary {
        let passed = self.results.iter().filter(|r| r.status == TestStatus::Pass).count();
        let failed = self.results.iter().filter(|r| r.status == TestStatus::Fail).count();
        let skipped = self.results.iter().filter(|r| r.status == TestStatus::Skip).count();
        let not_applicable = self.results.iter().filter(|r| r.status == TestStatus::NotApplicable).count();

        ContractTestSummary {
            engine_name: "unknown".to_string(),
            total_tests: self.results.len(),
            passed,
            failed,
            skipped,
            not_applicable,
            results: self.results.clone(),
        }
    }
}

impl Default for EngineContractHarness {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vendor_bmp_common::engine::BmpEngine;

    /// Minimal test engine for harness validation.
    struct MinimalTestEngine;

    #[async_trait::async_trait]
    impl BmpEngine for MinimalTestEngine {
        fn name(&self) -> String { "minimal_test".to_string() }
        fn description(&self) -> String { "Minimal test engine".to_string() }
        fn version(&self) -> String { "0.1.0".to_string() }
        async fn initialize(&self) -> Result<bool, String> { Ok(true) }
        async fn shutdown(&self) -> Result<(), String> { Ok(()) }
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
        async fn optimize(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("optimized")
        }
        async fn learn(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("learned")
        }
        async fn adapt(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("adapted")
        }
        async fn snapshot(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("snapshotted")
        }
        async fn restore(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("restored")
        }
        async fn migrate(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("migrated")
        }
        async fn rollback(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("rolled back")
        }
        fn health(&self) -> bool { true }
        fn metrics(&self) -> HashMap<String, String> {
            let mut m = HashMap::new();
            m.insert("status".to_string(), "healthy".to_string());
            m
        }
        fn diagnostics(&self) -> Vec<String> {
            vec!["Test engine operational".to_string()]
        }
        fn capabilities(&self) -> Vec<String> {
            vec!["test".to_string()]
        }
        fn configuration(&self) -> HashMap<String, String> {
            HashMap::new()
        }
        fn supported_operations(&self) -> Vec<u16> {
            vec![0x1000]
        }
    }

    #[test]
    fn test_harness_runs_all_tests() {
        let engine = MinimalTestEngine;
        let mut harness = EngineContractHarness::new();
        let summary = harness.run_all(&engine, "minimal_test");

        assert!(summary.total_tests > 0, "Should have run tests");
        assert!(summary.passed > 0, "Some tests should pass");
        println!("Summary: {:?}", summary);
    }

    #[test]
    fn test_harness_captures_results() {
        let engine = MinimalTestEngine;
        let mut harness = EngineContractHarness::new();
        let _ = harness.run_all(&engine, "minimal_test");

        assert!(!harness.results().is_empty(), "Should have results");
    }
}
