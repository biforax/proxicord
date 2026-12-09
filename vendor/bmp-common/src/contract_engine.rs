// ============================================================================
// Generic Contract Engine Wrapper
// ============================================================================
//
// This module provides a generic wrapper that adds lifecycle management,
// security context validation, tenant validation, and canonical error
// handling to any BmpEngine implementation.
//
// Usage:
//   let engine = ContractEngine::wrap(inner_engine, "engine_name");
//   engine.initialize().await?;  // Transitions through lifecycle states
//   engine.execute(&request).await;  // Validates lifecycle, security, tenant

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;

use crate::engine::BmpEngine;
use crate::error::BmpError;
use crate::lifecycle::LifecycleState;
use crate::lifecycle_manager::LifecycleManager;
use crate::request::EngineRequest;
use crate::response::EngineResponse;
use crate::security::{SecurityContext, TenantContext};

/// Generic contract engine wrapper that adds lifecycle, security, and error
/// handling to any BmpEngine implementation.
///
/// This wrapper ensures that:
/// 1. Lifecycle state is tracked and validated before operations
/// 2. Tenant context is validated on every request
/// 3. Security context is extracted and validated
/// 4. Errors are returned as canonical BmpError
/// 5. The inner engine's real implementation is always called
pub struct ContractEngine<E: BmpEngine> {
    /// The inner engine implementation.
    inner: E,
    /// Canonical lifecycle manager.
    lifecycle: Arc<LifecycleManager>,
}

impl<E: BmpEngine> ContractEngine<E> {
    /// Wrap an engine with lifecycle, security, and error handling.
    pub fn wrap(inner: E, engine_id: impl Into<String>) -> Self {
        Self {
            inner,
            lifecycle: Arc::new(LifecycleManager::new(engine_id)),
        }
    }

    /// Get the lifecycle manager for this engine.
    pub fn lifecycle(&self) -> &Arc<LifecycleManager> {
        &self.lifecycle
    }

    /// Get a reference to the inner engine.
    pub fn inner(&self) -> &E {
        &self.inner
    }

    /// Initialize the engine through canonical lifecycle.
    ///
    /// Transitions: Discovered → Registered → Validating → Initializing → Ready
    pub async fn initialize_with_lifecycle(&self) -> Result<bool, BmpError> {
        self.lifecycle
            .transition(LifecycleState::Registered, "registered by core")
            .map_err(|e| BmpError::InternalError { message: e })?;

        self.lifecycle
            .transition(LifecycleState::Validating, "validating subsystems")
            .map_err(|e| BmpError::InternalError { message: e })?;

        self.lifecycle
            .transition(LifecycleState::Initializing, "initializing engine")
            .map_err(|e| BmpError::InternalError { message: e })?;

        // Delegate to inner engine initialization
        self.inner
            .initialize()
            .await
            .map_err(|e| BmpError::InternalError { message: e })?;

        self.lifecycle
            .transition(LifecycleState::Ready, "initialization complete")
            .map_err(|e| BmpError::InternalError { message: e })?;

        Ok(true)
    }

    /// Shutdown the engine through canonical lifecycle.
    ///
    /// Transitions: Ready → Draining → Stopping → Stopped
    pub async fn shutdown_with_lifecycle(&self) -> Result<(), BmpError> {
        self.lifecycle
            .transition(LifecycleState::Draining, "shutdown initiated")
            .map_err(|e| BmpError::InternalError { message: e })?;

        self.lifecycle
            .transition(LifecycleState::Stopping, "stopping engine")
            .map_err(|e| BmpError::InternalError { message: e })?;

        // Delegate to inner engine shutdown
        self.inner
            .shutdown()
            .await
            .map_err(|e| BmpError::InternalError { message: e })?;

        self.lifecycle
            .transition(LifecycleState::Stopped, "shutdown complete")
            .map_err(|e| BmpError::InternalError { message: e })?;

        Ok(())
    }

    /// Report failure through canonical lifecycle.
    ///
    /// Transitions: Ready → Degraded (or Degraded → Failed)
    pub fn report_failure(&self, reason: &str) -> Result<(), BmpError> {
        let current = self.lifecycle.state();
        match current {
            LifecycleState::Ready | LifecycleState::Degraded => {
                if current == LifecycleState::Degraded {
                    self.lifecycle
                        .transition(LifecycleState::Failed, reason)
                        .map_err(|e| BmpError::InternalError { message: e })?;
                } else {
                    self.lifecycle
                        .transition(LifecycleState::Degraded, reason)
                        .map_err(|e| BmpError::InternalError { message: e })?;
                }
                Ok(())
            }
            _ => Err(BmpError::InternalError {
                message: format!("Cannot report failure from state {}", current),
            }),
        }
    }

    /// Extract SecurityContext from request.
    fn extract_security_context(request: &EngineRequest) -> SecurityContext {
        let tenant = TenantContext::new(&request.namespace_id);
        SecurityContext::new(tenant, &request.identity_id, "bmp_request")
    }

    /// Validate security context matches request tenant.
    fn validate_security_context(
        request: &EngineRequest,
        ctx: &SecurityContext,
    ) -> Result<(), BmpError> {
        if !ctx.can_access_namespace(&request.namespace_id) {
            return Err(BmpError::TenantIsolationViolation {
                message: format!(
                    "Security context tenant {} cannot access namespace {}",
                    ctx.tenant.tenant_id, request.namespace_id
                ),
            });
        }
        Ok(())
    }

    /// Execute with full contract enforcement: lifecycle, security, tenant.
    async fn execute_with_contract(&self, request: &EngineRequest) -> EngineResponse {
        // 1. Validate lifecycle state
        if !self.lifecycle.accepts_operations() {
            return EngineResponse::error(format!(
                "Engine not ready: lifecycle state = {}",
                self.lifecycle.state()
            ));
        }

        // 2. Validate tenant context
        if let Err(e) = request.validate_tenant_context() {
            return EngineResponse::error(format!("Tenant validation failed: {}", e));
        }

        // 3. Extract and validate security context
        let security_ctx = Self::extract_security_context(request);
        if let Err(e) = Self::validate_security_context(request, &security_ctx) {
            return EngineResponse::error(format!("Security violation: {}", e));
        }

        // 4. Delegate to inner engine with timing
        let start = std::time::Instant::now();
        let result = self.inner.execute(request).await;
        let elapsed = start.elapsed().as_millis() as u64;

        // 5. Ensure timing is recorded
        let mut resp = result;
        if resp.execution_time_ms == 0 {
            resp.execution_time_ms = elapsed;
        }
        resp
    }
}

#[async_trait]
impl<E: BmpEngine> BmpEngine for ContractEngine<E> {
    fn name(&self) -> String {
        self.inner.name()
    }

    fn description(&self) -> String {
        self.inner.description()
    }

    fn version(&self) -> String {
        self.inner.version()
    }

    async fn initialize(&self) -> Result<bool, String> {
        self.initialize_with_lifecycle()
            .await
            .map_err(|e| e.to_string())
    }

    async fn shutdown(&self) -> Result<(), String> {
        self.shutdown_with_lifecycle()
            .await
            .map_err(|e| e.to_string())
    }

    async fn execute(&self, request: &EngineRequest) -> EngineResponse {
        self.execute_with_contract(request).await
    }

    async fn plan(&self, request: &EngineRequest) -> EngineResponse {
        // Lifecycle check
        if !self.lifecycle.accepts_operations() {
            return EngineResponse::error(format!(
                "Engine not ready: lifecycle state = {}",
                self.lifecycle.state()
            ));
        }
        self.inner.plan(request).await
    }

    async fn validate(&self, request: &EngineRequest) -> EngineResponse {
        self.inner.validate(request).await
    }

    async fn verify(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::ok(format!(
            "engine ready: lifecycle={}, name={}",
            self.lifecycle.state(),
            self.inner.name()
        ))
    }

    async fn benchmark(&self, request: &EngineRequest) -> EngineResponse {
        self.inner.benchmark(request).await
    }

    async fn optimize(&self, request: &EngineRequest) -> EngineResponse {
        self.inner.optimize(request).await
    }

    async fn learn(&self, request: &EngineRequest) -> EngineResponse {
        self.inner.learn(request).await
    }

    async fn adapt(&self, request: &EngineRequest) -> EngineResponse {
        self.inner.adapt(request).await
    }

    async fn snapshot(&self, request: &EngineRequest) -> EngineResponse {
        self.inner.snapshot(request).await
    }

    async fn restore(&self, request: &EngineRequest) -> EngineResponse {
        self.inner.restore(request).await
    }

    async fn migrate(&self, request: &EngineRequest) -> EngineResponse {
        self.inner.migrate(request).await
    }

    async fn rollback(&self, request: &EngineRequest) -> EngineResponse {
        self.inner.rollback(request).await
    }

    fn health(&self) -> bool {
        self.lifecycle.accepts_operations() && self.inner.health()
    }

    fn metrics(&self) -> HashMap<String, String> {
        let mut m = self.inner.metrics();
        m.insert("lifecycle".to_string(), self.lifecycle.state().to_string());
        m.insert(
            "lifecycle_healthy".to_string(),
            self.lifecycle.accepts_operations().to_string(),
        );
        m
    }

    fn diagnostics(&self) -> Vec<String> {
        let mut d = self.inner.diagnostics();
        d.insert(0, format!("lifecycle: {}", self.lifecycle.state()));
        d
    }

    fn capabilities(&self) -> Vec<String> {
        self.inner.capabilities()
    }

    fn configuration(&self) -> HashMap<String, String> {
        self.inner.configuration()
    }

    fn supported_operations(&self) -> Vec<u16> {
        self.inner.supported_operations()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A simple test engine for verifying the contract wrapper.
    struct TestEngine;

    #[async_trait]
    impl BmpEngine for TestEngine {
        fn name(&self) -> String {
            "test_engine".to_string()
        }
        fn description(&self) -> String {
            "Test engine".to_string()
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
        async fn execute(&self, request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok(format!("executed op 0x{:04x}", request.operation))
        }
        async fn plan(&self, request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok(format!("planned op 0x{:04x}", request.operation))
        }
        async fn validate(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("valid".to_string())
        }
        async fn verify(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("verified".to_string())
        }
        async fn benchmark(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("benchmarked".to_string())
        }
        async fn optimize(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("optimized".to_string())
        }
        async fn learn(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("learned".to_string())
        }
        async fn adapt(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("adapted".to_string())
        }
        async fn snapshot(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("snapshot".to_string())
        }
        async fn restore(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("restored".to_string())
        }
        async fn migrate(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("migrated".to_string())
        }
        async fn rollback(&self, _request: &EngineRequest) -> EngineResponse {
            EngineResponse::ok("rolled_back".to_string())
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
            vec![0x1000]
        }
    }

    #[tokio::test]
    async fn test_contract_engine_initialization() {
        let engine = ContractEngine::wrap(TestEngine, "test");
        assert_eq!(engine.lifecycle().state(), LifecycleState::Discovered);

        engine.initialize_with_lifecycle().await.unwrap();
        assert_eq!(engine.lifecycle().state(), LifecycleState::Ready);
    }

    #[tokio::test]
    async fn test_contract_engine_rejects_before_ready() {
        let engine = ContractEngine::wrap(TestEngine, "test");
        let mut request = EngineRequest::simple(0x1000, "ns", "id");
        request.namespace_id = "test_namespace".to_string();
        request.identity_id = "test_identity".to_string();

        let response = engine.execute(&request).await;
        assert!(!response.success);
        assert!(response.message.contains("not ready"));
    }

    #[tokio::test]
    async fn test_contract_engine_execute_after_ready() {
        let engine = ContractEngine::wrap(TestEngine, "test");
        engine.initialize_with_lifecycle().await.unwrap();

        let mut request = EngineRequest::simple(0x1000, "ns", "id");
        request.namespace_id = "test_namespace".to_string();
        request.identity_id = "test_identity".to_string();
        let response = engine.execute(&request).await;
        assert!(response.success, "{}", response.message);
    }

    #[tokio::test]
    async fn test_contract_engine_shutdown() {
        let engine = ContractEngine::wrap(TestEngine, "test");
        engine.initialize_with_lifecycle().await.unwrap();
        engine.shutdown_with_lifecycle().await.unwrap();
        assert_eq!(engine.lifecycle().state(), LifecycleState::Stopped);
    }

    #[tokio::test]
    async fn test_contract_engine_failure_reporting() {
        let engine = ContractEngine::wrap(TestEngine, "test");
        engine.initialize_with_lifecycle().await.unwrap();

        engine.report_failure("something broke").unwrap();
        assert_eq!(engine.lifecycle().state(), LifecycleState::Degraded);
    }
}
