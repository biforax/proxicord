//! # Phase 46: Determinism Certification
//!
//! Verifies deterministic behavior where required and properly marks
//! nondeterministic paths. Repeated execution with identical inputs
//! must yield identical outputs unless nondeterminism is expected and marked.

use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, Mutex};

// ─── Core Types ───────────────────────────────────────────────────

/// A deterministic test execution unit
#[derive(Debug, Clone)]
pub struct DeterminismTest {
    pub id: String,
    pub name: String,
    pub input_hash: u64,
    pub output_hash: u64,
    pub state_hash: u64,
    pub execution_time_ms: u64,
}

/// Types of deviations detected between runs
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DeviationKind {
    OutputHash,
    StateHash,
    ExecutionTime,
    ResponseContent,
    OrderOfOperations,
    MetricValues,
}

impl fmt::Display for DeviationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviationKind::OutputHash => write!(f, "OutputHash"),
            DeviationKind::StateHash => write!(f, "StateHash"),
            DeviationKind::ExecutionTime => write!(f, "ExecutionTime"),
            DeviationKind::ResponseContent => write!(f, "ResponseContent"),
            DeviationKind::OrderOfOperations => write!(f, "OrderOfOperations"),
            DeviationKind::MetricValues => write!(f, "MetricValues"),
        }
    }
}

/// A single deviation between two runs
#[derive(Debug, Clone)]
pub struct Deviation {
    pub run_a: usize,
    pub run_b: usize,
    pub kind: DeviationKind,
    pub description: String,
}

/// Result of a single determinism test execution
#[derive(Debug, Clone)]
pub struct SingleRunResult {
    pub run_index: usize,
    pub output_hash: u64,
    pub state_hash: u64,
    pub response_code: u32,
    pub execution_time_ms: u64,
    pub metric_values: Vec<(String, f64)>,
    pub operation_order: Vec<String>,
}

impl SingleRunResult {
    pub fn new(run_index: usize) -> Self {
        Self {
            run_index,
            output_hash: 0,
            state_hash: 0,
            response_code: 0,
            execution_time_ms: 0,
            metric_values: Vec::new(),
            operation_order: Vec::new(),
        }
    }
}

/// Result of a complete determinism test
#[derive(Debug, Clone)]
pub struct DeterminismTestResult {
    pub test_id: u64,
    pub test_name: String,
    pub num_runs: usize,
    pub consistent: bool,
    pub deviations: Vec<Deviation>,
    pub expected_nondeterministic: bool,
    pub marked_as_nondeterministic: bool,
    pub run_results: Vec<SingleRunResult>,
}

impl DeterminismTestResult {
    /// Create a deterministic (consistent) result
    pub fn deterministic(
        test_name: &str,
        num_runs: usize,
        run_results: Vec<SingleRunResult>,
    ) -> Self {
        Self {
            test_id: 0,
            test_name: test_name.to_string(),
            num_runs,
            consistent: true,
            deviations: Vec::new(),
            expected_nondeterministic: false,
            marked_as_nondeterministic: false,
            run_results,
        }
    }

    /// Create a nondeterministic result
    pub fn nondeterministic(
        test_name: &str,
        num_runs: usize,
        deviations: Vec<Deviation>,
        run_results: Vec<SingleRunResult>,
    ) -> Self {
        Self {
            test_id: 1,
            test_name: test_name.to_string(),
            num_runs,
            consistent: false,
            deviations,
            expected_nondeterministic: false,
            marked_as_nondeterministic: false,
            run_results,
        }
    }

    /// Create an expected nondeterministic result (properly marked)
    pub fn expected_nondeterministic(
        test_name: &str,
        num_runs: usize,
        deviations: Vec<Deviation>,
        run_results: Vec<SingleRunResult>,
    ) -> Self {
        Self {
            test_id: 2,
            test_name: test_name.to_string(),
            num_runs,
            consistent: false,
            deviations,
            expected_nondeterministic: true,
            marked_as_nondeterministic: true,
            run_results,
        }
    }

    /// Is this result properly classified?
    pub fn is_properly_classified(&self) -> bool {
        if self.consistent {
            // Deterministic: no deviations, not marked as nondeterministic
            self.deviations.is_empty() && !self.expected_nondeterministic
        } else {
            // Nondeterministic: has deviations, and is either expected or marked
            self.expected_nondeterministic || self.marked_as_nondeterministic
        }
    }

    /// Is this a valid test result? (either deterministic or properly marked nondeterministic)
    pub fn is_valid(&self) -> bool {
        self.is_properly_classified()
    }
}

impl fmt::Display for DeterminismTestResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.consistent {
            write!(
                f,
                "✅ DETERMINISTIC '{}' ({} runs, 0 deviations)",
                self.test_name, self.num_runs
            )
        } else if self.marked_as_nondeterministic {
            write!(
                f,
                "⚠️ NONDETERMINISTIC '{}' ({} runs, {} deviations, marked)",
                self.test_name,
                self.num_runs,
                self.deviations.len()
            )
        } else {
            write!(
                f,
                "❌ UNMARKED NONDETERMINISM '{}' ({} runs, {} deviations)",
                self.test_name,
                self.num_runs,
                self.deviations.len()
            )
        }
    }
}

// ─── Nondeterminism Marker ────────────────────────────────────────

/// Marks operations or paths as expected-nondeterministic
#[derive(Debug, Clone)]
pub struct NondeterminismMarker {
    /// Test names or IDs that are expected to be nondeterministic
    marked_tests: HashSet<String>,
    /// Function-level nondeterminism markers
    marked_functions: HashSet<String>,
    /// Reason for each marker
    reasons: std::collections::HashMap<String, String>,
}

impl NondeterminismMarker {
    pub fn new() -> Self {
        Self {
            marked_tests: HashSet::new(),
            marked_functions: HashSet::new(),
            reasons: std::collections::HashMap::new(),
        }
    }

    /// Mark a test as expected-nondeterministic
    pub fn mark_test(&mut self, test_name: &str, reason: &str) {
        self.marked_tests.insert(test_name.to_string());
        self.reasons
            .insert(test_name.to_string(), reason.to_string());
    }

    /// Mark a function as expected-nondeterministic
    pub fn mark_function(&mut self, function_name: &str, reason: &str) {
        self.marked_functions.insert(function_name.to_string());
        self.reasons
            .insert(function_name.to_string(), reason.to_string());
    }

    /// Check if a test is expected to be nondeterministic
    pub fn is_expected(&self, test_name: &str) -> bool {
        self.marked_tests.contains(test_name)
    }

    /// Check if a function is expected to be nondeterministic
    pub fn is_function_expected(&self, function_name: &str) -> bool {
        self.marked_functions.contains(function_name)
    }

    /// Get the reason for nondeterminism
    pub fn reason_for(&self, name: &str) -> Option<&str> {
        self.reasons.get(name).map(|s| s.as_str())
    }

    /// Total number of markers
    pub fn total_markers(&self) -> usize {
        self.marked_tests.len() + self.marked_functions.len()
    }
}

impl Default for NondeterminismMarker {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Simple Hasher ────────────────────────────────────────────────

/// Simple deterministic hasher for output/state comparison
#[derive(Debug, Clone)]
pub struct OutputHasher;

impl OutputHasher {
    /// Compute a simple FNV-1a hash of the data
    pub fn hash_bytes(data: &[u8]) -> u64 {
        let mut hash: u64 = 0xcbf29ce484222325; // FNV offset basis
        for &byte in data {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3); // FNV prime
        }
        hash
    }

    /// Hash a string
    pub fn hash_string(s: &str) -> u64 {
        Self::hash_bytes(s.as_bytes())
    }

    /// Hash two values together
    pub fn hash_pair(a: u64, b: u64) -> u64 {
        let mut hash = Self::hash_bytes(&a.to_le_bytes());
        hash ^= Self::hash_bytes(&b.to_le_bytes());
        hash.wrapping_mul(0x100000001b3)
    }
}

// ─── Result Compactor ─────────────────────────────────────────────

/// Compares run results for determinism verification
#[derive(Debug, Clone)]
pub struct ResultCompactor {
    /// Tolerance for execution time comparison (in milliseconds)
    pub time_tolerance_ms: u64,
    /// Tolerance for metric value comparison
    pub metric_tolerance: f64,
}

impl ResultCompactor {
    pub fn new() -> Self {
        Self {
            time_tolerance_ms: 0,
            metric_tolerance: 0.0,
        }
    }

    pub fn with_time_tolerance(tolerance_ms: u64) -> Self {
        Self {
            time_tolerance_ms: tolerance_ms,
            metric_tolerance: 0.0,
        }
    }

    pub fn with_tolerance(tolerance_ms: u64, metric_tolerance: f64) -> Self {
        Self {
            time_tolerance_ms: tolerance_ms,
            metric_tolerance,
        }
    }

    /// Compare two single-run results for determinism
    pub fn compare_runs(&self, a: &SingleRunResult, b: &SingleRunResult) -> Vec<Deviation> {
        let mut deviations = Vec::new();

        // Compare output hashes (must be identical)
        if a.output_hash != b.output_hash {
            deviations.push(Deviation {
                run_a: a.run_index,
                run_b: b.run_index,
                kind: DeviationKind::OutputHash,
                description: format!(
                    "Output hash mismatch: {:#018x} vs {:#018x}",
                    a.output_hash, b.output_hash
                ),
            });
        }

        // Compare state hashes (must be identical)
        if a.state_hash != b.state_hash {
            deviations.push(Deviation {
                run_a: a.run_index,
                run_b: b.run_index,
                kind: DeviationKind::StateHash,
                description: format!(
                    "State hash mismatch: {:#018x} vs {:#018x}",
                    a.state_hash, b.state_hash
                ),
            });
        }

        // Compare response codes (must be identical)
        if a.response_code != b.response_code {
            deviations.push(Deviation {
                run_a: a.run_index,
                run_b: b.run_index,
                kind: DeviationKind::ResponseContent,
                description: format!(
                    "Response code mismatch: {} vs {}",
                    a.response_code, b.response_code
                ),
            });
        }

        // Compare execution times (within tolerance)
        let time_diff = (a.execution_time_ms as i64 - b.execution_time_ms as i64).unsigned_abs();
        if time_diff > self.time_tolerance_ms {
            deviations.push(Deviation {
                run_a: a.run_index,
                run_b: b.run_index,
                kind: DeviationKind::ExecutionTime,
                description: format!(
                    "Execution time mismatch: {}ms vs {}ms (diff: {}ms, tolerance: {}ms)",
                    a.execution_time_ms, b.execution_time_ms, time_diff, self.time_tolerance_ms
                ),
            });
        }

        // Compare metric values (within tolerance)
        for (i, ((name_a, val_a), (name_b, val_b))) in a
            .metric_values
            .iter()
            .zip(b.metric_values.iter())
            .enumerate()
        {
            if name_a != name_b {
                deviations.push(Deviation {
                    run_a: a.run_index,
                    run_b: b.run_index,
                    kind: DeviationKind::MetricValues,
                    description: format!(
                        "Metric name mismatch at index {}: '{}' vs '{}'",
                        i, name_a, name_b
                    ),
                });
            } else if (val_a - val_b).abs() > self.metric_tolerance {
                deviations.push(Deviation {
                    run_a: a.run_index,
                    run_b: b.run_index,
                    kind: DeviationKind::MetricValues,
                    description: format!(
                        "Metric '{}' value mismatch: {} vs {} (tolerance: {})",
                        name_a, val_a, val_b, self.metric_tolerance
                    ),
                });
            }
        }

        // Compare operation order (must be identical)
        if a.operation_order != b.operation_order {
            deviations.push(Deviation {
                run_a: a.run_index,
                run_b: b.run_index,
                kind: DeviationKind::OrderOfOperations,
                description: format!(
                    "Operation order mismatch: {:?} vs {:?}",
                    a.operation_order, b.operation_order
                ),
            });
        }

        deviations
    }
}

impl Default for ResultCompactor {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Determinism Test Engine ──────────────────────────────────────

/// Configuration for determinism testing
#[derive(Debug, Clone)]
pub struct DeterminismConfig {
    /// Number of runs per test
    pub runs_per_test: usize,
    /// Tolerance for execution time
    pub time_tolerance_ms: u64,
    /// Tolerance for metric values
    pub metric_tolerance: f64,
    /// Stop on first deviation
    pub stop_on_first_deviation: bool,
}

impl Default for DeterminismConfig {
    fn default() -> Self {
        Self {
            runs_per_test: 10,
            time_tolerance_ms: 0,
            metric_tolerance: 0.0,
            stop_on_first_deviation: false,
        }
    }
}

impl DeterminismConfig {
    pub fn strict() -> Self {
        Self {
            runs_per_test: 20,
            time_tolerance_ms: 0,
            metric_tolerance: 0.0,
            stop_on_first_deviation: false,
        }
    }

    pub fn relaxed() -> Self {
        Self {
            runs_per_test: 5,
            time_tolerance_ms: 5,
            metric_tolerance: 0.001,
            stop_on_first_deviation: false,
        }
    }
}

/// Statistics for determinism testing
#[derive(Debug, Clone, Default)]
pub struct DeterminismStats {
    pub total_tests: usize,
    pub deterministic: usize,
    pub nondeterministic: usize,
    pub properly_marked: usize,
    pub improperly_unmarked: usize,
    pub total_runs: usize,
}

impl DeterminismStats {
    pub fn pass_rate(&self) -> f64 {
        if self.total_tests == 0 {
            return 1.0;
        }
        (self.deterministic + self.properly_marked) as f64 / self.total_tests as f64
    }

    pub fn marking_coverage(&self) -> f64 {
        let nd_tests = self.nondeterministic;
        if nd_tests == 0 {
            return 1.0;
        }
        self.properly_marked as f64 / nd_tests as f64
    }
}

impl fmt::Display for DeterminismStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DeterminismStats: {}/{} tests pass ({:.0}%), {}/{} nondeterministic properly marked ({:.0}%), {} total runs",
            self.deterministic + self.properly_marked,
            self.total_tests,
            self.pass_rate() * 100.0,
            self.properly_marked,
            self.nondeterministic,
            self.marking_coverage() * 100.0,
            self.total_runs,
        )
    }
}

/// A determinism test case
pub struct DeterminismTestCase {
    pub name: String,
    pub run_fn: Arc<dyn Fn() -> SingleRunResult + Send + Sync>,
    pub expected_nondeterministic: bool,
}

impl Clone for DeterminismTestCase {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            run_fn: Arc::clone(&self.run_fn),
            expected_nondeterministic: self.expected_nondeterministic,
        }
    }
}

impl fmt::Debug for DeterminismTestCase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeterminismTestCase")
            .field("name", &self.name)
            .field("expected_nondeterministic", &self.expected_nondeterministic)
            .finish()
    }
}

/// Main determinism test engine
#[derive(Clone)]
pub struct DeterminismTestEngine {
    config: DeterminismConfig,
    compactor: ResultCompactor,
    marker: Arc<Mutex<NondeterminismMarker>>,
    test_cases: Arc<Mutex<Vec<DeterminismTestCase>>>,
    results: Arc<Mutex<Vec<DeterminismTestResult>>>,
    stats: Arc<Mutex<DeterminismStats>>,
}

impl DeterminismTestEngine {
    pub fn new(config: DeterminismConfig) -> Self {
        let compactor =
            ResultCompactor::with_tolerance(config.time_tolerance_ms, config.metric_tolerance);
        Self {
            config,
            compactor,
            marker: Arc::new(Mutex::new(NondeterminismMarker::new())),
            test_cases: Arc::new(Mutex::new(Vec::new())),
            results: Arc::new(Mutex::new(Vec::new())),
            stats: Arc::new(Mutex::new(DeterminismStats::default())),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(DeterminismConfig::default())
    }

    pub fn strict() -> Self {
        Self::new(DeterminismConfig::strict())
    }

    /// Register a test case
    pub fn register_test(&self, test_case: DeterminismTestCase) {
        if let Ok(mut cases) = self.test_cases.lock() {
            cases.push(test_case);
        }
    }

    /// Register a simple deterministic test (run function repeated N times)
    pub fn register_deterministic_test(
        &self,
        name: &str,
        run_fn: Arc<dyn Fn() -> SingleRunResult + Send + Sync>,
    ) {
        self.register_test(DeterminismTestCase {
            name: name.to_string(),
            run_fn,
            expected_nondeterministic: false,
        });
    }

    /// Register a test expected to be nondeterministic
    pub fn register_nondeterministic_test(
        &self,
        name: &str,
        run_fn: Arc<dyn Fn() -> SingleRunResult + Send + Sync>,
        reason: &str,
    ) {
        if let Ok(mut marker) = self.marker.lock() {
            marker.mark_test(name, reason);
        }
        self.register_test(DeterminismTestCase {
            name: name.to_string(),
            run_fn,
            expected_nondeterministic: true,
        });
    }

    /// Mark a function as expected-nondeterministic
    pub fn mark_nondeterministic(&self, function_name: &str, reason: &str) {
        if let Ok(mut marker) = self.marker.lock() {
            marker.mark_function(function_name, reason);
        }
    }

    /// Run a single test case multiple times and check determinism
    pub fn run_test_by_name(&self, test_name: &str) -> Option<DeterminismTestResult> {
        let cases = self.test_cases.lock().ok()?;
        let test = cases.iter().find(|tc| tc.name == test_name)?;
        let name = test.name.clone();
        let run_fn = Arc::clone(&test.run_fn);
        drop(cases);
        Some(self.run_test_inner(&name, &run_fn))
    }

    fn run_test_inner(
        &self,
        name: &str,
        run_fn: &Arc<dyn Fn() -> SingleRunResult + Send + Sync>,
    ) -> DeterminismTestResult {
        let num_runs = self.config.runs_per_test;
        let mut run_results = Vec::with_capacity(num_runs);

        for _i in 0..num_runs {
            run_results.push(run_fn());
        }

        // Compare all runs against the first
        let first = &run_results[0];
        let mut deviations = Vec::new();
        let mut consistent = true;

        for (_i, result) in run_results.iter().enumerate().skip(1) {
            let mut run_deviations = self.compactor.compare_runs(first, result);
            if !run_deviations.is_empty() {
                consistent = false;
                deviations.append(&mut run_deviations);
                if self.config.stop_on_first_deviation {
                    break;
                }
            }
        }

        // Check if nondeterminism is expected
        let expected_nd = self
            .marker
            .lock()
            .ok()
            .map_or(false, |m| m.is_expected(name));

        if consistent {
            DeterminismTestResult::deterministic(name, num_runs, run_results)
        } else if expected_nd {
            DeterminismTestResult::expected_nondeterministic(
                name,
                num_runs,
                deviations,
                run_results,
            )
        } else {
            DeterminismTestResult::nondeterministic(name, num_runs, deviations, run_results)
        }
    }

    /// Run all registered tests
    pub fn run_all(&self) -> Vec<DeterminismTestResult> {
        let test_names: Vec<(String, bool)> = self
            .test_cases
            .lock()
            .map(|c| {
                c.iter()
                    .map(|tc| (tc.name.clone(), tc.expected_nondeterministic))
                    .collect()
            })
            .unwrap_or_default();

        let mut all_results = Vec::new();
        for (name, _expected_nd) in &test_names {
            if let Some(result) = self.run_test_by_name(name) {
                all_results.push(result);
            }
        }

        // Store results
        if let Ok(mut results) = self.results.lock() {
            results.extend(all_results.clone());
        }

        // Update stats
        self.update_stats(&all_results);

        all_results
    }

    fn update_stats(&self, results: &[DeterminismTestResult]) {
        if let Ok(mut stats) = self.stats.lock() {
            for r in results {
                stats.total_tests += 1;
                stats.total_runs += r.num_runs;
                if r.consistent {
                    stats.deterministic += 1;
                } else {
                    stats.nondeterministic += 1;
                    if r.marked_as_nondeterministic {
                        stats.properly_marked += 1;
                    } else {
                        stats.improperly_unmarked += 1;
                    }
                }
            }
        }
    }

    /// Get current statistics
    pub fn get_stats(&self) -> DeterminismStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Get all stored results
    pub fn get_results(&self) -> Vec<DeterminismTestResult> {
        self.results.lock().map(|r| r.clone()).unwrap_or_default()
    }

    /// Get a specific result by test name
    pub fn get_result_by_name(&self, name: &str) -> Option<DeterminismTestResult> {
        self.results
            .lock()
            .ok()
            .and_then(|r| r.iter().find(|t| t.test_name == name).cloned())
    }

    /// Clear all results
    pub fn clear_results(&self) {
        if let Ok(mut results) = self.results.lock() {
            results.clear();
        }
        if let Ok(mut stats) = self.stats.lock() {
            *stats = DeterminismStats::default();
        }
    }
}

impl Default for DeterminismTestEngine {
    fn default() -> Self {
        Self::default_recommended()
    }
}

// ─── Determinism Certification ────────────────────────────────────

/// Certification result for determinism testing
pub enum DeterminismCertification {
    Passed {
        total_tests: usize,
        deterministic: usize,
        properly_marked_nondeterministic: usize,
    },
    Failed {
        total_tests: usize,
        deterministic: usize,
        improperly_unmarked: usize,
        failed_tests: Vec<String>,
    },
}

impl fmt::Debug for DeterminismCertification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Passed {
                total_tests,
                deterministic,
                properly_marked_nondeterministic,
            } => f
                .debug_struct("Passed")
                .field("total_tests", total_tests)
                .field("deterministic", deterministic)
                .field(
                    "properly_marked_nondeterministic",
                    properly_marked_nondeterministic,
                )
                .finish(),
            Self::Failed {
                total_tests,
                deterministic,
                improperly_unmarked,
                failed_tests,
            } => f
                .debug_struct("Failed")
                .field("total_tests", total_tests)
                .field("deterministic", deterministic)
                .field("improperly_unmarked", improperly_unmarked)
                .field("failed_tests", failed_tests)
                .finish(),
        }
    }
}

impl DeterminismCertification {
    pub fn is_passed(&self) -> bool {
        matches!(self, DeterminismCertification::Passed { .. })
    }
}

impl fmt::Display for DeterminismCertification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeterminismCertification::Passed {
                total_tests,
                deterministic,
                properly_marked_nondeterministic,
            } => {
                write!(
                    f,
                    "✅ DETERMINISM CERTIFIED: {}/{} deterministic, {}/{} nondeterministic properly marked",
                    deterministic, total_tests,
                    properly_marked_nondeterministic, total_tests - deterministic
                )
            }
            DeterminismCertification::Failed {
                total_tests,
                deterministic,
                improperly_unmarked,
                failed_tests,
            } => {
                write!(
                    f,
                    "❌ DETERMINISM FAILED: {}/{} deterministic, {} improperly unmarked, failures: {:?}",
                    deterministic, total_tests, improperly_unmarked, failed_tests
                )
            }
        }
    }
}

/// Certification engine for determinism
#[derive(Clone)]
pub struct DeterminismCertifier {
    engine: DeterminismTestEngine,
}

impl DeterminismCertifier {
    pub fn new(engine: DeterminismTestEngine) -> Self {
        Self { engine }
    }

    /// Run all tests and certify determinism
    pub fn certify(&self) -> DeterminismCertification {
        let results = self.engine.run_all();
        let stats = self.engine.get_stats();

        let total_tests = stats.total_tests;
        let deterministic = stats.deterministic;
        let properly_marked = stats.properly_marked;
        let improperly_unmarked = stats.improperly_unmarked;

        let failed_tests: Vec<String> = results
            .iter()
            .filter(|r| !r.is_properly_classified())
            .map(|r| r.test_name.clone())
            .collect();

        if failed_tests.is_empty() {
            DeterminismCertification::Passed {
                total_tests,
                deterministic,
                properly_marked_nondeterministic: properly_marked,
            }
        } else {
            DeterminismCertification::Failed {
                total_tests,
                deterministic,
                improperly_unmarked,
                failed_tests,
            }
        }
    }
}

// ─── Tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ---- DeviationKind ----

    #[test]
    fn test_deviation_kind_display() {
        assert_eq!(format!("{}", DeviationKind::OutputHash), "OutputHash");
        assert_eq!(format!("{}", DeviationKind::StateHash), "StateHash");
        assert_eq!(format!("{}", DeviationKind::ExecutionTime), "ExecutionTime");
        assert_eq!(
            format!("{}", DeviationKind::ResponseContent),
            "ResponseContent"
        );
        assert_eq!(
            format!("{}", DeviationKind::OrderOfOperations),
            "OrderOfOperations"
        );
        assert_eq!(format!("{}", DeviationKind::MetricValues), "MetricValues");
    }

    #[test]
    fn test_deviation_kind_equality() {
        assert_eq!(DeviationKind::OutputHash, DeviationKind::OutputHash);
        assert_ne!(DeviationKind::OutputHash, DeviationKind::StateHash);
    }

    #[test]
    fn test_deviation_kind_hash() {
        let mut set = HashSet::new();
        set.insert(DeviationKind::OutputHash);
        set.insert(DeviationKind::OutputHash);
        set.insert(DeviationKind::StateHash);
        assert_eq!(set.len(), 2);
    }

    // ---- DeterminismTestResult ----

    #[test]
    fn test_result_deterministic() {
        let r = DeterminismTestResult::deterministic("test_det", 5, vec![]);
        assert!(r.consistent);
        assert!(r.deviations.is_empty());
        assert!(r.is_properly_classified());
        assert!(r.is_valid());
    }

    #[test]
    fn test_result_nondeterministic_unmarked() {
        let devs = vec![Deviation {
            run_a: 0,
            run_b: 1,
            kind: DeviationKind::OutputHash,
            description: "mismatch".to_string(),
        }];
        let r = DeterminismTestResult::nondeterministic("test_nd", 5, devs, vec![]);
        assert!(!r.consistent);
        assert!(!r.expected_nondeterministic);
        assert!(!r.marked_as_nondeterministic);
        assert!(!r.is_properly_classified());
        assert!(!r.is_valid());
    }

    #[test]
    fn test_result_nondeterministic_marked() {
        let devs = vec![Deviation {
            run_a: 0,
            run_b: 1,
            kind: DeviationKind::OutputHash,
            description: "mismatch".to_string(),
        }];
        let r = DeterminismTestResult::expected_nondeterministic("test_nd", 5, devs, vec![]);
        assert!(!r.consistent);
        assert!(r.expected_nondeterministic);
        assert!(r.marked_as_nondeterministic);
        assert!(r.is_properly_classified());
        assert!(r.is_valid());
    }

    #[test]
    fn test_result_display_deterministic() {
        let r = DeterminismTestResult::deterministic("my_test", 10, vec![]);
        let display = format!("{}", r);
        assert!(display.contains("DETERMINISTIC"));
        assert!(display.contains("my_test"));
        assert!(display.contains("10 runs"));
    }

    #[test]
    fn test_result_display_nondeterministic() {
        let devs = vec![Deviation {
            run_a: 0,
            run_b: 1,
            kind: DeviationKind::OutputHash,
            description: "mismatch".to_string(),
        }];
        let r = DeterminismTestResult::expected_nondeterministic("nd_test", 5, devs, vec![]);
        let display = format!("{}", r);
        assert!(display.contains("NONDETERMINISTIC"));
        assert!(display.contains("nd_test"));
        assert!(display.contains("marked"));
    }

    #[test]
    fn test_result_display_unmarked() {
        let devs = vec![Deviation {
            run_a: 0,
            run_b: 1,
            kind: DeviationKind::OutputHash,
            description: "mismatch".to_string(),
        }];
        let r = DeterminismTestResult::nondeterministic("bad_test", 5, devs, vec![]);
        let display = format!("{}", r);
        assert!(display.contains("UNMARKED"));
        assert!(display.contains("bad_test"));
    }

    // ---- NondeterminismMarker ----

    #[test]
    fn test_marker_new() {
        let marker = NondeterminismMarker::new();
        assert_eq!(marker.total_markers(), 0);
    }

    #[test]
    fn test_marker_mark_test() {
        let mut marker = NondeterminismMarker::new();
        marker.mark_test("timing_test", "uses wall clock");
        assert!(marker.is_expected("timing_test"));
        assert!(!marker.is_expected("other_test"));
        assert_eq!(marker.total_markers(), 1);
    }

    #[test]
    fn test_marker_mark_function() {
        let mut marker = NondeterminismMarker::new();
        marker.mark_function("rand()", "random number generator");
        assert!(marker.is_function_expected("rand()"));
        assert!(!marker.is_function_expected("add()"));
        assert_eq!(marker.total_markers(), 1);
    }

    #[test]
    fn test_marker_reason() {
        let mut marker = NondeterminismMarker::new();
        marker.mark_test("concurrent_test", "race condition timing");
        assert_eq!(
            marker.reason_for("concurrent_test"),
            Some("race condition timing")
        );
        assert_eq!(marker.reason_for("other"), None);
    }

    #[test]
    fn test_marker_multiple() {
        let mut marker = NondeterminismMarker::new();
        marker.mark_test("t1", "reason1");
        marker.mark_test("t2", "reason2");
        marker.mark_function("f1", "reason3");
        assert_eq!(marker.total_markers(), 3);
        assert!(marker.is_expected("t1"));
        assert!(marker.is_expected("t2"));
        assert!(marker.is_function_expected("f1"));
    }

    // ---- OutputHasher ----

    #[test]
    fn test_hasher_deterministic() {
        let h1 = OutputHasher::hash_string("hello");
        let h2 = OutputHasher::hash_string("hello");
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_hasher_different_inputs() {
        let h1 = OutputHasher::hash_string("hello");
        let h2 = OutputHasher::hash_string("world");
        assert_ne!(h1, h2);
    }

    #[test]
    fn test_hasher_bytes() {
        let h1 = OutputHasher::hash_bytes(b"hello");
        let h2 = OutputHasher::hash_string("hello");
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_hasher_pair() {
        let h1 = OutputHasher::hash_pair(1, 2);
        let h2 = OutputHasher::hash_pair(1, 2);
        assert_eq!(h1, h2);
        let h3 = OutputHasher::hash_pair(3, 4);
        // Just verify different inputs can produce different hashes
        // (not required to be different for swapped args)
        assert_ne!(h1, h3);
    }

    // ---- ResultCompactor ----

    #[test]
    fn test_compactor_identical() {
        let compactor = ResultCompactor::new();
        let r1 = SingleRunResult {
            run_index: 0,
            output_hash: 42,
            state_hash: 99,
            response_code: 200,
            execution_time_ms: 10,
            metric_values: vec![("cpu".to_string(), 0.5)],
            operation_order: vec!["read".to_string(), "write".to_string()],
        };
        let r2 = r1.clone();
        let deviations = compactor.compare_runs(&r1, &r2);
        assert!(deviations.is_empty());
    }

    #[test]
    fn test_compactor_output_mismatch() {
        let compactor = ResultCompactor::new();
        let mut r1 = SingleRunResult::new(0);
        r1.output_hash = 42;
        let mut r2 = SingleRunResult::new(1);
        r2.output_hash = 43;
        let deviations = compactor.compare_runs(&r1, &r2);
        assert_eq!(deviations.len(), 1);
        assert_eq!(deviations[0].kind, DeviationKind::OutputHash);
    }

    #[test]
    fn test_compactor_state_mismatch() {
        let compactor = ResultCompactor::new();
        let mut r1 = SingleRunResult::new(0);
        r1.state_hash = 100;
        let mut r2 = SingleRunResult::new(1);
        r2.state_hash = 200;
        let deviations = compactor.compare_runs(&r1, &r2);
        assert_eq!(deviations.len(), 1);
        assert_eq!(deviations[0].kind, DeviationKind::StateHash);
    }

    #[test]
    fn test_compactor_response_code_mismatch() {
        let compactor = ResultCompactor::new();
        let mut r1 = SingleRunResult::new(0);
        r1.response_code = 200;
        let mut r2 = SingleRunResult::new(1);
        r2.response_code = 500;
        let deviations = compactor.compare_runs(&r1, &r2);
        assert_eq!(deviations.len(), 1);
        assert_eq!(deviations[0].kind, DeviationKind::ResponseContent);
    }

    #[test]
    fn test_compactor_time_within_tolerance() {
        let compactor = ResultCompactor::with_time_tolerance(5);
        let mut r1 = SingleRunResult::new(0);
        r1.execution_time_ms = 100;
        let mut r2 = SingleRunResult::new(1);
        r2.execution_time_ms = 103;
        let deviations = compactor.compare_runs(&r1, &r2);
        assert!(deviations.is_empty());
    }

    #[test]
    fn test_compactor_time_exceeds_tolerance() {
        let compactor = ResultCompactor::with_time_tolerance(5);
        let mut r1 = SingleRunResult::new(0);
        r1.execution_time_ms = 100;
        let mut r2 = SingleRunResult::new(1);
        r2.execution_time_ms = 110;
        let deviations = compactor.compare_runs(&r1, &r2);
        assert_eq!(deviations.len(), 1);
        assert_eq!(deviations[0].kind, DeviationKind::ExecutionTime);
    }

    #[test]
    fn test_compactor_metric_mismatch() {
        let compactor = ResultCompactor::new();
        let mut r1 = SingleRunResult::new(0);
        r1.metric_values = vec![("cpu".to_string(), 0.5)];
        let mut r2 = SingleRunResult::new(1);
        r2.metric_values = vec![("cpu".to_string(), 0.8)];
        let deviations = compactor.compare_runs(&r1, &r2);
        assert_eq!(deviations.len(), 1);
        assert_eq!(deviations[0].kind, DeviationKind::MetricValues);
    }

    #[test]
    fn test_compactor_metric_name_mismatch() {
        let compactor = ResultCompactor::new();
        let mut r1 = SingleRunResult::new(0);
        r1.metric_values = vec![("cpu".to_string(), 0.5)];
        let mut r2 = SingleRunResult::new(1);
        r2.metric_values = vec![("mem".to_string(), 0.5)];
        let deviations = compactor.compare_runs(&r1, &r2);
        assert_eq!(deviations.len(), 1);
        assert_eq!(deviations[0].kind, DeviationKind::MetricValues);
    }

    #[test]
    fn test_compactor_operation_order_mismatch() {
        let compactor = ResultCompactor::new();
        let mut r1 = SingleRunResult::new(0);
        r1.operation_order = vec!["a".to_string(), "b".to_string()];
        let mut r2 = SingleRunResult::new(1);
        r2.operation_order = vec!["b".to_string(), "a".to_string()];
        let deviations = compactor.compare_runs(&r1, &r2);
        assert_eq!(deviations.len(), 1);
        assert_eq!(deviations[0].kind, DeviationKind::OrderOfOperations);
    }

    #[test]
    fn test_compactor_multiple_mismatches() {
        let compactor = ResultCompactor::new();
        let mut r1 = SingleRunResult::new(0);
        r1.output_hash = 1;
        r1.state_hash = 1;
        r1.response_code = 200;
        let mut r2 = SingleRunResult::new(1);
        r2.output_hash = 2;
        r2.state_hash = 2;
        r2.response_code = 500;
        let deviations = compactor.compare_runs(&r1, &r2);
        assert_eq!(deviations.len(), 3);
    }

    // ---- DeterminismConfig ----

    #[test]
    fn test_config_default() {
        let config = DeterminismConfig::default();
        assert_eq!(config.runs_per_test, 10);
        assert_eq!(config.time_tolerance_ms, 0);
        assert_eq!(config.metric_tolerance, 0.0);
        assert!(!config.stop_on_first_deviation);
    }

    #[test]
    fn test_config_strict() {
        let config = DeterminismConfig::strict();
        assert_eq!(config.runs_per_test, 20);
        assert_eq!(config.time_tolerance_ms, 0);
        assert_eq!(config.metric_tolerance, 0.0);
    }

    #[test]
    fn test_config_relaxed() {
        let config = DeterminismConfig::relaxed();
        assert_eq!(config.runs_per_test, 5);
        assert_eq!(config.time_tolerance_ms, 5);
        assert_eq!(config.metric_tolerance, 0.001);
    }

    // ---- DeterminismStats ----

    #[test]
    fn test_stats_pass_rate_empty() {
        let stats = DeterminismStats::default();
        assert_eq!(stats.pass_rate(), 1.0);
    }

    #[test]
    fn test_stats_pass_rate() {
        let stats = DeterminismStats {
            total_tests: 10,
            deterministic: 8,
            nondeterministic: 2,
            properly_marked: 2,
            improperly_unmarked: 0,
            total_runs: 100,
        };
        assert_eq!(stats.pass_rate(), 1.0);
    }

    #[test]
    fn test_stats_pass_rate_partial() {
        let stats = DeterminismStats {
            total_tests: 10,
            deterministic: 6,
            nondeterministic: 4,
            properly_marked: 2,
            improperly_unmarked: 2,
            total_runs: 100,
        };
        assert_eq!(stats.pass_rate(), 0.8);
    }

    #[test]
    fn test_stats_marking_coverage_empty() {
        let stats = DeterminismStats::default();
        assert_eq!(stats.marking_coverage(), 1.0);
    }

    #[test]
    fn test_stats_marking_coverage() {
        let stats = DeterminismStats {
            total_tests: 10,
            deterministic: 5,
            nondeterministic: 5,
            properly_marked: 3,
            improperly_unmarked: 2,
            total_runs: 100,
        };
        assert_eq!(stats.marking_coverage(), 0.6);
    }

    #[test]
    fn test_stats_display() {
        let stats = DeterminismStats {
            total_tests: 10,
            deterministic: 8,
            nondeterministic: 2,
            properly_marked: 2,
            improperly_unmarked: 0,
            total_runs: 100,
        };
        let display = format!("{}", stats);
        assert!(display.contains("100%"));
        assert!(display.contains("100 total runs"));
    }

    // ---- DeterminismTestEngine ----

    #[test]
    fn test_engine_new() {
        let engine = DeterminismTestEngine::default_recommended();
        let stats = engine.get_stats();
        assert_eq!(stats.total_tests, 0);
    }

    #[test]
    fn test_engine_strict() {
        let engine = DeterminismTestEngine::strict();
        assert_eq!(engine.config.runs_per_test, 20);
    }

    #[test]
    fn test_engine_register_and_run_deterministic() {
        let engine = DeterminismTestEngine::default_recommended();
        let counter = Arc::new(Mutex::new(0u64));

        let counter_clone = counter.clone();
        engine.register_deterministic_test(
            "deterministic_test",
            Arc::new(move || {
                let mut c = counter_clone.lock().unwrap();
                *c += 1;
                let mut result = SingleRunResult::new(*c as usize);
                result.output_hash = 42; // Always same
                result.state_hash = 99; // Always same
                result.response_code = 200;
                result.execution_time_ms = 10;
                result
            }),
        );

        let results = engine.run_all();
        assert_eq!(results.len(), 1);
        assert!(results[0].consistent);
        assert!(results[0].is_properly_classified());

        let stats = engine.get_stats();
        assert_eq!(stats.total_tests, 1);
        assert_eq!(stats.deterministic, 1);
    }

    #[test]
    fn test_engine_register_nondeterministic() {
        let engine = DeterminismTestEngine::default_recommended();
        let counter = Arc::new(Mutex::new(0u64));

        let counter_clone = counter.clone();
        engine.register_nondeterministic_test(
            "timing_test",
            Arc::new(move || {
                let mut c = counter_clone.lock().unwrap();
                *c += 1;
                let mut result = SingleRunResult::new(*c as usize);
                // Output changes each time
                result.output_hash = *c * 17;
                result.state_hash = *c * 31;
                result.response_code = 200;
                result.execution_time_ms = *c * 5;
                result
            }),
            "uses wall clock",
        );

        let results = engine.run_all();
        assert_eq!(results.len(), 1);
        assert!(!results[0].consistent);
        assert!(results[0].expected_nondeterministic);
        assert!(results[0].is_properly_classified());

        let stats = engine.get_stats();
        assert_eq!(stats.nondeterministic, 1);
        assert_eq!(stats.properly_marked, 1);
    }

    #[test]
    fn test_engine_unmarked_nondeterminism() {
        let engine = DeterminismTestEngine::default_recommended();
        let counter = Arc::new(Mutex::new(0u64));

        let counter_clone = counter.clone();
        engine.register_deterministic_test(
            "should_be_deterministic",
            Arc::new(move || {
                let mut c = counter_clone.lock().unwrap();
                *c += 1;
                let mut result = SingleRunResult::new(*c as usize);
                result.output_hash = *c; // Different each time — NOT expected
                result.state_hash = *c;
                result.response_code = 200;
                result
            }),
        );

        let results = engine.run_all();
        assert_eq!(results.len(), 1);
        assert!(!results[0].consistent);
        assert!(!results[0].expected_nondeterministic);
        assert!(!results[0].is_properly_classified());

        let stats = engine.get_stats();
        assert_eq!(stats.improperly_unmarked, 1);
    }

    #[test]
    fn test_engine_mark_nondeterministic() {
        let engine = DeterminismTestEngine::default_recommended();
        engine.mark_nondeterministic("rand()", "random by design");

        let marker = engine.marker.lock().unwrap();
        assert!(marker.is_function_expected("rand()"));
    }

    #[test]
    fn test_engine_results_stored() {
        let engine = DeterminismTestEngine::default_recommended();

        engine.register_deterministic_test("test1", Arc::new(|| SingleRunResult::new(1)));
        engine.register_deterministic_test("test2", Arc::new(|| SingleRunResult::new(2)));

        engine.run_all();

        let results = engine.get_results();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_engine_get_result_by_name() {
        let engine = DeterminismTestEngine::default_recommended();

        engine.register_deterministic_test("findme", Arc::new(|| SingleRunResult::new(1)));
        engine.register_deterministic_test("other", Arc::new(|| SingleRunResult::new(2)));

        engine.run_all();

        assert!(engine.get_result_by_name("findme").is_some());
        assert!(engine.get_result_by_name("other").is_some());
        assert!(engine.get_result_by_name("missing").is_none());
    }

    #[test]
    fn test_engine_clear_results() {
        let engine = DeterminismTestEngine::default_recommended();

        engine.register_deterministic_test("test1", Arc::new(|| SingleRunResult::new(1)));
        engine.run_all();

        assert_eq!(engine.get_results().len(), 1);
        engine.clear_results();
        assert_eq!(engine.get_results().len(), 0);
        assert_eq!(engine.get_stats().total_tests, 0);
    }

    // ---- DeterminismCertification ----

    #[test]
    fn test_certification_passed() {
        let cert = DeterminismCertification::Passed {
            total_tests: 10,
            deterministic: 8,
            properly_marked_nondeterministic: 2,
        };
        assert!(cert.is_passed());
        let display = format!("{}", cert);
        assert!(display.contains("CERTIFIED"));
    }

    #[test]
    fn test_certification_failed() {
        let cert = DeterminismCertification::Failed {
            total_tests: 10,
            deterministic: 6,
            improperly_unmarked: 4,
            failed_tests: vec!["test1".to_string(), "test2".to_string()],
        };
        assert!(!cert.is_passed());
        let display = format!("{}", cert);
        assert!(display.contains("FAILED"));
    }

    // ---- DeterminismCertifier ----

    #[test]
    fn test_certifier_all_deterministic() {
        let engine = DeterminismTestEngine::default_recommended();
        for i in 0..3 {
            engine.register_deterministic_test(
                &format!("det_{}", i),
                Arc::new(move || {
                    let mut r = SingleRunResult::new(i);
                    r.output_hash = 42;
                    r.state_hash = 99;
                    r.response_code = 200;
                    r
                }),
            );
        }

        let certifier = DeterminismCertifier::new(engine);
        let cert = certifier.certify();
        assert!(cert.is_passed());
    }

    #[test]
    fn test_certifier_with_marked_nd() {
        let engine = DeterminismTestEngine::default_recommended();
        let counter = Arc::new(Mutex::new(0u64));

        // One deterministic
        engine.register_deterministic_test("det", Arc::new(|| SingleRunResult::new(1)));

        // One expected nondeterministic
        let c = counter.clone();
        engine.register_nondeterministic_test(
            "nd",
            Arc::new(move || {
                let mut val = c.lock().unwrap();
                *val += 1;
                let mut r = SingleRunResult::new(*val as usize);
                r.output_hash = *val;
                r
            }),
            "timing based",
        );

        let certifier = DeterminismCertifier::new(engine);
        let cert = certifier.certify();
        assert!(cert.is_passed());
    }

    #[test]
    fn test_certifier_fails_on_unmarked() {
        let engine = DeterminismTestEngine::default_recommended();
        let counter = Arc::new(Mutex::new(0u64));

        // Deterministic
        engine.register_deterministic_test("det", Arc::new(|| SingleRunResult::new(1)));

        // Unmarked nondeterminism
        let c = counter.clone();
        engine.register_deterministic_test(
            "unmarked_nd",
            Arc::new(move || {
                let mut val = c.lock().unwrap();
                *val += 1;
                let mut r = SingleRunResult::new(*val as usize);
                r.output_hash = *val;
                r
            }),
        );

        let certifier = DeterminismCertifier::new(engine);
        let cert = certifier.certify();
        assert!(!cert.is_passed());
    }

    // ---- Integration ----

    #[test]
    fn test_integration_deterministic_pipeline() {
        let engine = DeterminismTestEngine::default_recommended();

        // Register multiple deterministic tests
        for i in 0..5 {
            let val = 42u64 + i as u64;
            engine.register_deterministic_test(
                &format!("pipeline_det_{}", i),
                Arc::new(move || {
                    let mut r = SingleRunResult::new(i);
                    r.output_hash = val;
                    r.state_hash = val * 2;
                    r.response_code = 200;
                    r.execution_time_ms = 10;
                    r
                }),
            );
        }

        let results = engine.run_all();
        assert_eq!(results.len(), 5);
        assert!(results.iter().all(|r| r.consistent));

        let stats = engine.get_stats();
        assert_eq!(stats.total_tests, 5);
        assert_eq!(stats.deterministic, 5);
        assert_eq!(stats.pass_rate(), 1.0);
    }

    #[test]
    fn test_integration_mixed_deterministic_and_nd() {
        let engine = DeterminismTestEngine::default_recommended();

        // Deterministic
        engine.register_deterministic_test(
            "det1",
            Arc::new(|| {
                let mut r = SingleRunResult::new(1);
                r.output_hash = 42;
                r
            }),
        );

        // Expected nondeterministic
        let counter = Arc::new(Mutex::new(0u64));
        let c = counter.clone();
        engine.register_nondeterministic_test(
            "nd1",
            Arc::new(move || {
                let mut val = c.lock().unwrap();
                *val += 1;
                let mut r = SingleRunResult::new(*val as usize);
                r.output_hash = *val;
                r
            }),
            "concurrent",
        );

        // Another deterministic
        engine.register_deterministic_test(
            "det2",
            Arc::new(|| {
                let mut r = SingleRunResult::new(1);
                r.output_hash = 99;
                r
            }),
        );

        let results = engine.run_all();
        assert_eq!(results.len(), 3);
        assert!(results[0].consistent);
        assert!(!results[1].consistent);
        assert!(results[1].is_properly_classified());
        assert!(results[2].consistent);

        let stats = engine.get_stats();
        assert_eq!(stats.total_tests, 3);
        assert_eq!(stats.deterministic, 2);
        assert_eq!(stats.properly_marked, 1);
        assert_eq!(stats.pass_rate(), 1.0);
    }

    #[test]
    fn test_integration_certification_workflow() {
        let engine = DeterminismTestEngine::default_recommended();

        // Register tests
        engine.register_deterministic_test("kernel_validate", Arc::new(|| SingleRunResult::new(1)));
        engine.register_deterministic_test("invariant_check", Arc::new(|| SingleRunResult::new(2)));
        engine
            .register_deterministic_test("state_transition", Arc::new(|| SingleRunResult::new(3)));

        let certifier = DeterminismCertifier::new(engine.clone());
        let cert = certifier.certify();
        assert!(cert.is_passed());

        // Verify stats are updated
        let stats = engine.get_stats();
        assert_eq!(stats.total_tests, 3);
        assert_eq!(stats.deterministic, 3);
    }

    #[test]
    fn test_integration_deviation_details() {
        let engine = DeterminismTestEngine::default_recommended();
        let counter = Arc::new(Mutex::new(0u64));

        let c = counter.clone();
        engine.register_deterministic_test(
            "flaky_test",
            Arc::new(move || {
                let mut val = c.lock().unwrap();
                *val += 1;
                let mut r = SingleRunResult::new(*val as usize);
                // Flip between two output hashes
                r.output_hash = if *val % 2 == 0 { 100 } else { 200 };
                r.state_hash = 42;
                r.response_code = 200;
                r
            }),
        );

        let results = engine.run_all();
        assert_eq!(results.len(), 1);
        assert!(!results[0].consistent);
        assert!(!results[0].is_properly_classified());
        assert!(!results[0].deviations.is_empty());
        assert_eq!(results[0].deviations[0].kind, DeviationKind::OutputHash);
    }

    #[test]
    fn test_integration_stop_on_first_deviation() {
        let config = DeterminismConfig {
            runs_per_test: 20,
            stop_on_first_deviation: true,
            ..DeterminismConfig::default()
        };
        let engine = DeterminismTestEngine::new(config);
        let counter = Arc::new(Mutex::new(0u64));

        let c = counter.clone();
        engine.register_deterministic_test(
            "early_stop",
            Arc::new(move || {
                let mut val = c.lock().unwrap();
                *val += 1;
                let mut r = SingleRunResult::new(*val as usize);
                r.output_hash = *val; // Different each time
                r
            }),
        );

        let results = engine.run_all();
        // Should still record deviations but stop comparing early
        assert!(!results[0].consistent);
        // May have fewer deviations than full comparison
    }

    #[test]
    fn test_integration_tolerance_based() {
        let engine = DeterminismTestEngine::new(DeterminismConfig::relaxed());

        // Register a test where execution time varies slightly
        let counter = Arc::new(Mutex::new(0u64));
        let c = counter.clone();
        engine.register_deterministic_test(
            "time_varying",
            Arc::new(move || {
                let mut val = c.lock().unwrap();
                *val += 1;
                let mut r = SingleRunResult::new(*val as usize);
                r.output_hash = 42;
                r.state_hash = 99;
                r.response_code = 200;
                // Time varies by ±2ms, within 5ms tolerance
                r.execution_time_ms = 100 + (*val % 4);
                r
            }),
        );

        let results = engine.run_all();
        assert!(results[0].consistent);
    }
}
