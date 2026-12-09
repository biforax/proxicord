//! Engine-specific contract tests.
//!
//! This module runs the contract test harness against all BMP engines.

#[cfg(test)]
mod tests {
    use crate::contract_tests::{EngineContractHarness, TestStatus};
    use crate::engine::BmpEngine;
    use crate::request::EngineRequest;
    use crate::response::EngineResponse;
    use std::collections::HashMap;

    /// Generic test function that runs all contract tests for any engine.
    fn run_engine_contract_tests<E: BmpEngine>(engine: &E, engine_name: &str) {
        let mut harness = EngineContractHarness::new();
        harness.run_all(engine);

        let summary = harness.summary();
        println!("\n=== {} Contract Test Results ===", engine_name);
        println!("Summary: {}", summary);

        for result in harness.results() {
            println!(
                "  [{}] {}: {}",
                result.status, result.test_name, result.message
            );
        }

        // All tests should pass
        assert!(
            summary.all_pass(),
            "{}: Some contract tests failed! Failures: {:?}",
            engine_name,
            harness
                .results()
                .iter()
                .filter(|r| r.status == TestStatus::Fail)
                .collect::<Vec<_>>()
        );
    }

    // ── Minimal test engine for framework validation ──────────────────

    struct MinimalTestEngine;

    #[async_trait::async_trait]
    impl BmpEngine for MinimalTestEngine {
        fn name(&self) -> String {
            "minimal_test_engine".to_string()
        }
        fn description(&self) -> String {
            "Minimal test engine".to_string()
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
    fn test_minimal_engine_contract() {
        let engine = MinimalTestEngine;
        run_engine_contract_tests(&engine, "MinimalTestEngine");
    }

    // ── Engine-specific tests ─────────────────────────────────────────
    //
    // To test a real engine, add it here and run:
    //
    // #[test]
    // fn test_my_engine_contract() {
    //     let engine = MyEngine::new();
    //     run_engine_contract_tests(&engine, "MyEngine");
    // }

    // Note: Real engine tests require engine-specific initialization.
    // The harness is designed to be reused by each engine's test suite.
}
