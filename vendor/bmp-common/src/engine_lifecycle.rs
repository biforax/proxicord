//! Lifecycle-aware BmpEngine wrapper.
//!
//! Provides a wrapper that adds canonical lifecycle management to any BmpEngine.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;

use super::engine::BmpEngine;
use super::lifecycle::LifecycleState;
use super::lifecycle_manager::LifecycleManager;
use super::request::EngineRequest;
use super::response::EngineResponse;

/// A lifecycle-aware wrapper around any BmpEngine.
///
/// This wrapper adds:
/// - Canonical lifecycle state tracking
/// - Transition validation
/// - Lifecycle-aware operation gating
/// - Health/status reporting
///
/// Usage:
/// ```ignore
/// use bmp_common::engine_lifecycle::LifecycleAwareEngine;
///
/// let inner = MyEngine::new();
/// let engine = LifecycleAwareEngine::new("my_engine", inner);
///
/// // Lifecycle is automatically tracked
/// engine.transition_to(LifecycleState::Registered).unwrap();
/// engine.transition_to(LifecycleState::Validating).unwrap();
/// engine.transition_to(LifecycleState::Initializing).unwrap();
/// engine.initialize().await.unwrap(); // calls inner + marks Ready
/// ```
pub struct LifecycleAwareEngine<E: BmpEngine> {
    /// The inner engine.
    inner: E,
    /// Lifecycle manager.
    lifecycle: Arc<LifecycleManager>,
}

impl<E: BmpEngine> LifecycleAwareEngine<E> {
    /// Create a new lifecycle-aware engine wrapper.
    pub fn new(engine_id: impl Into<String>, inner: E) -> Self {
        Self {
            inner,
            lifecycle: Arc::new(LifecycleManager::new(engine_id)),
        }
    }

    /// Get a reference to the lifecycle manager.
    pub fn lifecycle(&self) -> &Arc<LifecycleManager> {
        &self.lifecycle
    }

    /// Get the current lifecycle state.
    pub fn state(&self) -> LifecycleState {
        self.lifecycle.state()
    }

    /// Transition to a new lifecycle state.
    pub fn transition_to(
        &self,
        to: LifecycleState,
        reason: impl Into<String>,
    ) -> Result<(), String> {
        self.lifecycle.transition(to, reason)
    }

    /// Check if the engine can accept operations.
    pub fn accepts_operations(&self) -> bool {
        self.lifecycle.accepts_operations()
    }

    /// Get a reference to the inner engine.
    pub fn inner(&self) -> &E {
        &self.inner
    }

    /// Consume the wrapper and return the inner engine.
    pub fn into_inner(self) -> E {
        self.inner
    }
}

#[async_trait]
impl<E: BmpEngine> BmpEngine for LifecycleAwareEngine<E> {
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
        // Transition to Initializing if currently Validating
        if self.state() == LifecycleState::Validating {
            self.transition_to(LifecycleState::Initializing, "starting initialization")?;
        }

        // Call inner initialization
        let result = self.inner.initialize().await?;

        // Mark Ready if initialization succeeded
        if result {
            self.lifecycle.mark_ready()?;
        } else {
            self.transition_to(LifecycleState::Degraded, "initialization degraded")?;
        }

        Ok(result)
    }

    async fn shutdown(&self) -> Result<(), String> {
        // Begin draining if currently Ready or Degraded
        if self.accepts_operations() {
            self.lifecycle.begin_drain()?;
        }

        // Transition to Stopping if currently Draining
        if self.state() == LifecycleState::Draining {
            self.transition_to(LifecycleState::Stopping, "starting shutdown")?;
        }

        // Call inner shutdown
        self.inner.shutdown().await?;

        // Mark Stopped
        self.lifecycle.complete_shutdown()?;

        Ok(())
    }

    async fn execute(&self, request: &EngineRequest) -> EngineResponse {
        // Gate on lifecycle state
        if !self.accepts_operations() {
            let state = self.state();
            return EngineResponse::error(format!(
                "Engine {} not ready for operations (state: {})",
                self.name(),
                state
            ));
        }

        // Delegate to inner engine
        self.inner.execute(request).await
    }

    async fn plan(&self, request: &EngineRequest) -> EngineResponse {
        if !self.accepts_operations() {
            let state = self.state();
            return EngineResponse::error(format!(
                "Engine {} not ready for operations (state: {})",
                self.name(),
                state
            ));
        }
        self.inner.plan(request).await
    }

    async fn validate(&self, request: &EngineRequest) -> EngineResponse {
        self.inner.validate(request).await
    }

    async fn verify(&self, request: &EngineRequest) -> EngineResponse {
        self.inner.verify(request).await
    }

    async fn benchmark(&self, request: &EngineRequest) -> EngineResponse {
        if !self.accepts_operations() {
            let state = self.state();
            return EngineResponse::error(format!(
                "Engine {} not ready for operations (state: {})",
                self.name(),
                state
            ));
        }
        self.inner.benchmark(request).await
    }

    async fn optimize(&self, request: &EngineRequest) -> EngineResponse {
        if !self.accepts_operations() {
            let state = self.state();
            return EngineResponse::error(format!(
                "Engine {} not ready for operations (state: {})",
                self.name(),
                state
            ));
        }
        self.inner.optimize(request).await
    }

    async fn learn(&self, request: &EngineRequest) -> EngineResponse {
        if !self.accepts_operations() {
            let state = self.state();
            return EngineResponse::error(format!(
                "Engine {} not ready for operations (state: {})",
                self.name(),
                state
            ));
        }
        self.inner.learn(request).await
    }

    async fn adapt(&self, request: &EngineRequest) -> EngineResponse {
        if !self.accepts_operations() {
            let state = self.state();
            return EngineResponse::error(format!(
                "Engine {} not ready for operations (state: {})",
                self.name(),
                state
            ));
        }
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
        self.inner.health() && !self.state().is_error()
    }

    fn metrics(&self) -> HashMap<String, String> {
        let mut m = self.inner.metrics();
        m.insert("lifecycle_state".to_string(), self.state().to_string());
        m
    }

    fn diagnostics(&self) -> Vec<String> {
        let mut d = self.inner.diagnostics();
        d.insert(0, format!("Lifecycle: {}", self.state()));
        d
    }

    fn capabilities(&self) -> Vec<String> {
        self.inner.capabilities()
    }

    fn configuration(&self) -> HashMap<String, String> {
        let mut c = self.inner.configuration();
        c.insert("lifecycle_state".to_string(), self.state().to_string());
        c
    }

    fn supported_operations(&self) -> Vec<u16> {
        self.inner.supported_operations()
    }
}

/// Create a lifecycle-aware engine.
pub fn lifecycle_wrap<E: BmpEngine>(
    engine_id: impl Into<String>,
    inner: E,
) -> LifecycleAwareEngine<E> {
    LifecycleAwareEngine::new(engine_id, inner)
}

#[cfg(test)]
mod tests {
    use super::super::operation;
    use super::*;

    // A minimal test engine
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
            vec![0x1000]
        }
    }

    #[test]
    fn test_lifecycle_gating() {
        let engine = LifecycleAwareEngine::new("test", TestEngine);
        assert_eq!(engine.state(), LifecycleState::Discovered);
        assert!(!engine.accepts_operations());

        // Try to execute before ready
        let req = EngineRequest::simple(0x1000, "", "");
        let resp = futures::executor::block_on(engine.execute(&req));
        assert!(!resp.success);
        assert!(resp.message.contains("not ready"));
    }

    #[test]
    fn test_full_lifecycle() {
        let engine = LifecycleAwareEngine::new("test", TestEngine);

        // Normal lifecycle flow
        engine
            .transition_to(LifecycleState::Registered, "reg")
            .unwrap();
        engine
            .transition_to(LifecycleState::Validating, "val")
            .unwrap();
        engine
            .transition_to(LifecycleState::Initializing, "init")
            .unwrap();

        // Initialize
        let result = futures::executor::block_on(engine.initialize());
        assert!(result.unwrap());
        assert_eq!(engine.state(), LifecycleState::Ready);
        assert!(engine.accepts_operations());

        // Execute
        let req = EngineRequest::simple(0x1000, "", "");
        let resp = futures::executor::block_on(engine.execute(&req));
        assert!(resp.success);

        // Shutdown
        let result = futures::executor::block_on(engine.shutdown());
        assert!(result.is_ok());
        assert_eq!(engine.state(), LifecycleState::Stopped);
        assert!(engine.state().is_terminal());
    }
}
