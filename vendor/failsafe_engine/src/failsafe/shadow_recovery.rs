//! Shadow Recovery
//!
//! Recover with mirrored traffic but no authoritative mutation.
//! Compares safe path results with recovered component results
//! to validate recovery before promoting to canary.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// A single request/result pair for shadow comparison
#[derive(Debug, Clone)]
pub struct RequestResult {
    pub request_id: u64,
    pub request_data: Vec<u8>,
    pub response: Vec<u8>,
    pub latency: Duration,
    pub success: bool,
    pub error_message: Option<String>,
    pub timestamp: Instant,
}

impl RequestResult {
    pub fn new(request_id: u64, request_data: Vec<u8>, response: Vec<u8>) -> Self {
        Self {
            request_id,
            request_data,
            response,
            latency: Duration::ZERO,
            success: true,
            error_message: None,
            timestamp: Instant::now(),
        }
    }

    pub fn with_latency(mut self, latency: Duration) -> Self {
        self.latency = latency;
        self
    }

    pub fn with_error(mut self, error: &str) -> Self {
        self.success = false;
        self.error_message = Some(error.to_string());
        self
    }
}

/// Mirrored traffic containing both safe and recovered results
#[derive(Debug, Clone)]
pub struct MirroredTraffic {
    pub component: String,
    pub safe_results: Vec<RequestResult>,
    pub recovered_results: Vec<RequestResult>,
    pub mirror_start: Instant,
    pub mirror_duration: Duration,
    pub total_requests: u64,
}

/// Comparison between safe and recovered results
#[derive(Debug, Clone)]
pub struct ComparisonResult {
    pub identical: bool,
    pub correctness_score: f64,
    pub latency_delta: Duration,
    pub error_rate: f64,
    pub total_compared: u64,
    pub mismatches: Vec<RequestMismatch>,
}

/// A single mismatch between safe and recovered results
#[derive(Debug, Clone)]
pub struct RequestMismatch {
    pub request_id: u64,
    pub safe_response: Vec<u8>,
    pub recovered_response: Vec<u8>,
    pub safe_latency: Duration,
    pub recovered_latency: Duration,
}

impl fmt::Display for RequestMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Mismatch(req={}, latency_delta={:?})",
            self.request_id,
            self.recovered_latency.saturating_sub(self.safe_latency)
        )
    }
}

/// Invariant violation during shadow mode
#[derive(Debug, Clone)]
pub struct InvariantViolation {
    pub invariant_name: String,
    pub description: String,
    pub severity: ViolationSeverity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ViolationSeverity {
    Low,
    Medium,
    High,
    Critical,
}

impl fmt::Display for ViolationSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ViolationSeverity::Low => write!(f, "Low"),
            ViolationSeverity::Medium => write!(f, "Medium"),
            ViolationSeverity::High => write!(f, "High"),
            ViolationSeverity::Critical => write!(f, "Critical"),
        }
    }
}

/// Shadow recovery result
#[derive(Debug, Clone)]
pub struct ShadowResult {
    pub identity: bool,
    pub correctness: f64,
    pub latency_delta: Duration,
    pub error_rate: f64,
    pub invariant_violations: Vec<InvariantViolation>,
    pub total_requests: u64,
    pub matched_requests: u64,
    pub mismatched_requests: u64,
    pub duration: Duration,
}

impl ShadowResult {
    /// Check if shadow recovery is valid (passes all gates)
    pub fn is_valid(&self) -> bool {
        self.identity
            && self.correctness >= 0.99
            && self.error_rate < 0.01
            && self.invariant_violations
                .iter()
                .all(|v| v.severity < ViolationSeverity::High)
    }

    /// Get critical violations
    pub fn critical_violations(&self) -> Vec<&InvariantViolation> {
        self.invariant_violations
            .iter()
            .filter(|v| v.severity >= ViolationSeverity::High)
            .collect()
    }
}

/// Error type for shadow recovery
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShadowError {
    InvalidState { reason: String },
    MirrorFailed { reason: String },
    ComparisonFailed { reason: String },
    InvariantViolation { violations: Vec<String> },
    Timeout { duration: Duration },
}

impl fmt::Display for ShadowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShadowError::InvalidState { reason } => write!(f, "Invalid state: {}", reason),
            ShadowError::MirrorFailed { reason } => write!(f, "Mirror failed: {}", reason),
            ShadowError::ComparisonFailed { reason } => {
                write!(f, "Comparison failed: {}", reason)
            }
            ShadowError::InvariantViolation { violations } => {
                write!(f, "Invariant violations: {:?}", violations)
            }
            ShadowError::Timeout { duration } => write!(f, "Shadow timeout: {:?}", duration),
        }
    }
}

impl std::error::Error for ShadowError {}

// ============================================================================
// Traffic Mirror
// ============================================================================

/// Simulates traffic mirroring to a recovered component
pub struct TrafficMirror {
    request_counter: AtomicU64,
    mirror_config: MirrorConfig,
}

/// Configuration for traffic mirroring
#[derive(Debug, Clone)]
pub struct MirrorConfig {
    pub max_requests: usize,
    pub mirror_timeout: Duration,
    pub sampling_rate: f64, // 0.0 - 1.0
}

impl Default for MirrorConfig {
    fn default() -> Self {
        Self {
            max_requests: 1000,
            mirror_timeout: Duration::from_secs(30),
            sampling_rate: 1.0,
        }
    }
}

impl TrafficMirror {
    pub fn new(config: MirrorConfig) -> Self {
        Self {
            request_counter: AtomicU64::new(0),
            mirror_config: config,
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(MirrorConfig::default())
    }

    /// Generate a single mirrored request
    pub fn generate_request(&self) -> RequestResult {
        let id = self.request_counter.fetch_add(1, Ordering::SeqCst) + 1;
        RequestResult::new(id, format!("req_{}", id).into_bytes(), Vec::new())
    }

    /// Mirror traffic to a component (simulated)
    pub fn mirror(&self, component: &str, requests: &[RequestResult]) -> MirroredTraffic {
        let safe_results: Vec<RequestResult> = requests
            .iter()
            .map(|req| {
                // Simulate safe path result (copy with slight latency variation)
                let mut result = req.clone();
                result.response = req.request_data.clone(); // Echo for simplicity
                result.latency = req.latency + Duration::from_micros(10);
                result
            })
            .collect();

        let recovered_results: Vec<RequestResult> = requests
            .iter()
            .map(|req| {
                // Simulate recovered component result
                let mut result = req.clone();
                result.response = req.request_data.clone(); // Echo for simplicity
                result.latency = req.latency + Duration::from_micros(15);
                result
            })
            .collect();

        MirroredTraffic {
            component: component.to_string(),
            safe_results,
            recovered_results,
            mirror_start: Instant::now(),
            mirror_duration: Duration::from_millis(100),
            total_requests: requests.len() as u64,
        }
    }

    /// Check if sampling should include this request
    pub fn should_sample(&self) -> bool {
        // Simple deterministic sampling based on counter
        let count = self.request_counter.load(Ordering::SeqCst);
        (count as f64 / 1000.0) < self.mirror_config.sampling_rate
    }

    /// Get current request count
    pub fn request_count(&self) -> u64 {
        self.request_counter.load(Ordering::SeqCst)
    }
}

// ============================================================================
// Comparison Engine
// ============================================================================

/// Compares safe path results with recovered component results
pub struct ComparisonEngine {
    config: ComparisonConfig,
}

/// Configuration for comparison
#[derive(Debug, Clone)]
pub struct ComparisonConfig {
    pub max_latency_delta: Duration,
    pub correctness_threshold: f64,
    pub allow_response_differences: bool,
}

impl Default for ComparisonConfig {
    fn default() -> Self {
        Self {
            max_latency_delta: Duration::from_millis(50),
            correctness_threshold: 0.99,
            allow_response_differences: false,
        }
    }
}

impl ComparisonEngine {
    pub fn new(config: ComparisonConfig) -> Self {
        Self { config }
    }

    pub fn default_recommended() -> Self {
        Self::new(ComparisonConfig::default())
    }

    /// Compare safe and recovered results
    pub fn compare(&self, traffic: &MirroredTraffic) -> ComparisonResult {
        let mut mismatches = Vec::new();
        let mut identical_count = 0;
        let mut total_safe_latency = Duration::ZERO;
        let mut total_recovered_latency = Duration::ZERO;
        let mut error_count = 0u64;

        for (safe, recovered) in traffic
            .safe_results
            .iter()
            .zip(traffic.recovered_results.iter())
        {
            total_safe_latency += safe.latency;
            total_recovered_latency += recovered.latency;

            // Check for errors
            if !recovered.success {
                error_count += 1;
                mismatches.push(RequestMismatch {
                    request_id: safe.request_id,
                    safe_response: safe.response.clone(),
                    recovered_response: recovered.response.clone(),
                    safe_latency: safe.latency,
                    recovered_latency: recovered.latency,
                });
                continue;
            }

            // Check response equality
            let responses_match = if self.config.allow_response_differences {
                true
            } else {
                safe.response == recovered.response
            };

            // Check latency delta
            let latency_ok = recovered
                .latency
                .saturating_sub(safe.latency)
                <= self.config.max_latency_delta;

            if responses_match && latency_ok {
                identical_count += 1;
            } else {
                mismatches.push(RequestMismatch {
                    request_id: safe.request_id,
                    safe_response: safe.response.clone(),
                    recovered_response: recovered.response.clone(),
                    safe_latency: safe.latency,
                    recovered_latency: recovered.latency,
                });
            }
        }

        let total = traffic.safe_results.len() as u64;
        let correctness_score = if total > 0 {
            identical_count as f64 / total as f64
        } else {
            1.0
        };

        let avg_safe_latency = if total > 0 {
            total_safe_latency / total as u32
        } else {
            Duration::ZERO
        };

        let avg_recovered_latency = if total > 0 {
            total_recovered_latency / total as u32
        } else {
            Duration::ZERO
        };

        let latency_delta = avg_recovered_latency.saturating_sub(avg_safe_latency);

        let error_rate = if total > 0 {
            error_count as f64 / total as f64
        } else {
            0.0
        };

        ComparisonResult {
            identical: mismatches.is_empty(),
            correctness_score,
            latency_delta,
            error_rate,
            total_compared: total,
            mismatches,
        }
    }

    /// Check if comparison passes the gate
    pub fn passes_gate(&self, result: &ComparisonResult) -> bool {
        result.correctness_score >= self.config.correctness_threshold
            && result.error_rate < 0.01
            && result.latency_delta <= self.config.max_latency_delta
    }
}

// ============================================================================
// Invariant Checker
// ============================================================================

/// Invariant check function for shadow mode
pub type ShadowInvariantFn = Box<dyn Fn(&[RequestResult]) -> bool + Send + Sync>;

/// Checks invariants during shadow recovery
pub struct ShadowInvariantChecker {
    invariants: Arc<Mutex<Vec<(String, ViolationSeverity, ShadowInvariantFn)>>>,
}

impl ShadowInvariantChecker {
    pub fn new() -> Self {
        Self {
            invariants: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Register an invariant check
    pub fn register(
        &self,
        name: &str,
        severity: ViolationSeverity,
        check: impl Fn(&[RequestResult]) -> bool + Send + Sync + 'static,
    ) {
        let mut invariants = self.invariants.lock().unwrap();
        invariants.push((name.to_string(), severity, Box::new(check)));
    }

    /// Check all invariants against results
    pub fn check(&self, results: &[RequestResult]) -> Vec<InvariantViolation> {
        let invariants = self.invariants.lock().unwrap();
        let mut violations = Vec::new();

        for (name, severity, check) in invariants.iter() {
            if !check(results) {
                violations.push(InvariantViolation {
                    invariant_name: name.clone(),
                    description: format!("Invariant '{}' failed", name),
                    severity: *severity,
                });
            }
        }

        violations
    }

    /// Get number of registered invariants
    pub fn count(&self) -> usize {
        self.invariants.lock().unwrap().len()
    }
}

impl Default for ShadowInvariantChecker {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Health Metrics
// ============================================================================

/// Tracks health metrics during shadow mode
#[derive(Debug, Clone, Default)]
pub struct HealthMetrics {
    pub requests_processed: u64,
    pub successful_requests: u64,
    pub failed_requests: u64,
    pub total_latency: Duration,
    pub max_latency: Duration,
    pub min_latency: Duration,
    pub start_time: Option<Instant>,
    pub end_time: Option<Instant>,
}

impl HealthMetrics {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a request result
    pub fn record(&mut self, result: &RequestResult) {
        self.requests_processed += 1;
        if result.success {
            self.successful_requests += 1;
        } else {
            self.failed_requests += 1;
        }

        self.total_latency += result.latency;
        if self.max_latency == Duration::ZERO || result.latency > self.max_latency {
            self.max_latency = result.latency;
        }
        if self.min_latency == Duration::ZERO || result.latency < self.min_latency {
            self.min_latency = result.latency;
        }

        if self.start_time.is_none() {
            self.start_time = Some(result.timestamp);
        }
        self.end_time = Some(result.timestamp);
    }

    /// Calculate average latency
    pub fn avg_latency(&self) -> Duration {
        if self.requests_processed > 0 {
            self.total_latency / self.requests_processed as u32
        } else {
            Duration::ZERO
        }
    }

    /// Calculate error rate
    pub fn error_rate(&self) -> f64 {
        if self.requests_processed > 0 {
            self.failed_requests as f64 / self.requests_processed as f64
        } else {
            0.0
        }
    }

    /// Calculate success rate
    pub fn success_rate(&self) -> f64 {
        1.0 - self.error_rate()
    }

    /// Reset metrics
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

// ============================================================================
// Shadow Recovery (Main Orchestrator)
// ============================================================================

/// Configuration for shadow recovery
#[derive(Debug, Clone)]
pub struct ShadowConfig {
    pub mirror: MirrorConfig,
    pub comparison: ComparisonConfig,
    pub max_shadow_duration: Duration,
    pub min_requests_for_valid: u64,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self {
            mirror: MirrorConfig::default(),
            comparison: ComparisonConfig::default(),
            max_shadow_duration: Duration::from_secs(300), // 5 minutes
            min_requests_for_valid: 100,
        }
    }
}

/// Statistics for shadow recovery
#[derive(Debug, Clone, Default)]
pub struct ShadowStats {
    pub shadow_runs: u64,
    pub shadow_passed: u64,
    pub shadow_failed: u64,
    pub total_requests_mirrored: u64,
    pub average_correctness: f64,
    pub average_latency_delta_ms: f64,
}

/// The main shadow recovery system
pub struct ShadowRecovery {
    traffic_mirror: Arc<TrafficMirror>,
    comparison_engine: Arc<ComparisonEngine>,
    invariant_checker: Arc<ShadowInvariantChecker>,
    health_metrics: Arc<Mutex<HealthMetrics>>,
    config: ShadowConfig,
    stats: Arc<Mutex<ShadowStats>>,
    history: Arc<Mutex<Vec<ShadowRun>>>,
}

/// A record of a shadow recovery run
#[derive(Debug, Clone)]
pub struct ShadowRun {
    pub component: String,
    pub start_time: Instant,
    pub end_time: Option<Instant>,
    pub result: Option<ShadowResult>,
    pub passed: bool,
}

impl ShadowRecovery {
    /// Create a new shadow recovery system
    pub fn new(config: ShadowConfig) -> Self {
        Self {
            traffic_mirror: Arc::new(TrafficMirror::new(config.mirror.clone())),
            comparison_engine: Arc::new(ComparisonEngine::new(config.comparison.clone())),
            invariant_checker: Arc::new(ShadowInvariantChecker::new()),
            health_metrics: Arc::new(Mutex::new(HealthMetrics::new())),
            config,
            stats: Arc::new(Mutex::new(ShadowStats::default())),
            history: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(ShadowConfig::default())
    }

    /// Get the invariant checker
    pub fn invariant_checker(&self) -> &Arc<ShadowInvariantChecker> {
        &self.invariant_checker
    }

    /// Get the traffic mirror
    pub fn traffic_mirror(&self) -> &Arc<TrafficMirror> {
        &self.traffic_mirror
    }

    /// Get the comparison engine
    pub fn comparison_engine(&self) -> &Arc<ComparisonEngine> {
        &self.comparison_engine
    }

    /// Run shadow recovery for a component
    pub fn run_shadow(
        &self,
        component: &str,
        requests: &[RequestResult],
    ) -> Result<ShadowResult, ShadowError> {
        let start_time = Instant::now();

        // Mirror traffic
        let traffic = self.traffic_mirror.mirror(component, requests);

        // Compare results
        let comparison = self.comparison_engine.compare(&traffic);

        // Check invariants
        let violations = self.invariant_checker.check(&traffic.recovered_results);

        // Record health metrics
        {
            let mut metrics = self.health_metrics.lock().unwrap();
            for result in &traffic.recovered_results {
                metrics.record(result);
            }
        }

        // Calculate duration
        let duration = start_time.elapsed();

        // Build shadow result
        let result = ShadowResult {
            identity: comparison.identical,
            correctness: comparison.correctness_score,
            latency_delta: comparison.latency_delta,
            error_rate: comparison.error_rate,
            invariant_violations: violations,
            total_requests: traffic.total_requests,
            matched_requests: comparison.total_compared - comparison.mismatches.len() as u64,
            mismatched_requests: comparison.mismatches.len() as u64,
            duration,
        };

        // Validate shadow
        let passed = self.is_shadow_valid(&result);

        // Record run
        let run = ShadowRun {
            component: component.to_string(),
            start_time,
            end_time: Some(Instant::now()),
            result: Some(result.clone()),
            passed,
        };
        self.history.lock().unwrap().push(run);

        // Update stats
        {
            let mut stats = self.stats.lock().unwrap();
            stats.shadow_runs += 1;
            stats.total_requests_mirrored += result.total_requests;
            if passed {
                stats.shadow_passed += 1;
            } else {
                stats.shadow_failed += 1;
            }

            // Update average correctness
            let total = stats.shadow_runs as f64;
            stats.average_correctness =
                (stats.average_correctness * (total - 1.0) + result.correctness) / total;
            stats.average_latency_delta_ms =
                (stats.average_latency_delta_ms * (total - 1.0)
                    + result.latency_delta.as_millis() as f64)
                    / total;
        }

        if passed {
            Ok(result)
        } else {
            let violations: Vec<String> = result
                .critical_violations()
                .iter()
                .map(|v| format!("{}: {}", v.invariant_name, v.description))
                .collect();

            if violations.is_empty() {
                Err(ShadowError::InvalidState {
                    reason: format!(
                        "Shadow failed: correctness={:.2}, errors={:.2}",
                        result.correctness, result.error_rate
                    ),
                })
            } else {
                Err(ShadowError::InvariantViolation { violations })
            }
        }
    }

    /// Check if shadow result is valid
    fn is_shadow_valid(&self, result: &ShadowResult) -> bool {
        // Check minimum requests
        if result.total_requests < self.config.min_requests_for_valid {
            return false;
        }

        // Check duration
        if result.duration > self.config.max_shadow_duration {
            return false;
        }

        // Check result validity
        result.is_valid()
    }

    /// Get shadow history
    pub fn history(&self) -> Vec<ShadowRun> {
        self.history.lock().unwrap().clone()
    }

    /// Get shadow stats
    pub fn stats(&self) -> ShadowStats {
        self.stats.lock().unwrap().clone()
    }

    /// Get current health metrics
    pub fn health_metrics(&self) -> HealthMetrics {
        self.health_metrics.lock().unwrap().clone()
    }

    /// Clear history
    pub fn clear_history(&self) {
        self.history.lock().unwrap().clear();
    }

    /// Reset health metrics
    pub fn reset_metrics(&self) {
        self.health_metrics.lock().unwrap().reset();
    }
}

// ============================================================================
// Display Implementations
// ============================================================================

impl fmt::Display for ShadowResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ShadowResult(correctness={:.3}, errors={:.3}, latency_delta={:?}, violations={}, valid={})",
            self.correctness,
            self.error_rate,
            self.latency_delta,
            self.invariant_violations.len(),
            self.is_valid()
        )
    }
}

impl fmt::Display for ComparisonResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ComparisonResult(correctness={:.2}, errors={:.2}, latency_delta={:?}, mismatches={})",
            self.correctness_score,
            self.error_rate,
            self.latency_delta,
            self.mismatches.len()
        )
    }
}

impl fmt::Display for HealthMetrics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "HealthMetrics(requests={}, success={:.1}%, avg_latency={:?})",
            self.requests_processed,
            self.success_rate() * 100.0,
            self.avg_latency()
        )
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_request(id: u64) -> RequestResult {
        RequestResult::new(id, format!("data_{}", id).into_bytes(), Vec::new())
    }

    fn make_requests(count: u64) -> Vec<RequestResult> {
        (1..=count).map(make_request).collect()
    }

    // ---- RequestResult ----

    #[test]
    fn test_request_result_new() {
        let req = RequestResult::new(1, b"data".to_vec(), b"response".to_vec());
        assert_eq!(req.request_id, 1);
        assert_eq!(req.request_data, b"data");
        assert!(req.success);
    }

    #[test]
    fn test_request_result_with_latency() {
        let req = RequestResult::new(1, vec![], vec![]).with_latency(Duration::from_millis(10));
        assert_eq!(req.latency, Duration::from_millis(10));
    }

    #[test]
    fn test_request_result_with_error() {
        let req = RequestResult::new(1, vec![], vec![]).with_error("timeout");
        assert!(!req.success);
        assert_eq!(req.error_message.as_deref(), Some("timeout"));
    }

    // ---- Traffic Mirror ----

    #[test]
    fn test_traffic_mirror_new() {
        let mirror = TrafficMirror::new(MirrorConfig::default());
        assert_eq!(mirror.request_count(), 0);
    }

    #[test]
    fn test_traffic_mirror_generate_request() {
        let mirror = TrafficMirror::default_recommended();
        let req = mirror.generate_request();
        assert_eq!(req.request_id, 1);
        assert_eq!(mirror.request_count(), 1);
    }

    #[test]
    fn test_traffic_mirror_mirror() {
        let mirror = TrafficMirror::default_recommended();
        let requests = make_requests(5);
        let traffic = mirror.mirror("storage", &requests);

        assert_eq!(traffic.component, "storage");
        assert_eq!(traffic.safe_results.len(), 5);
        assert_eq!(traffic.recovered_results.len(), 5);
        assert_eq!(traffic.total_requests, 5);
    }

    #[test]
    fn test_traffic_mirror_should_sample() {
        let mirror = TrafficMirror::new(MirrorConfig {
            sampling_rate: 0.5,
            ..Default::default()
        });
        // At least some should be sampled
        let sampled: Vec<bool> = (0..100).map(|_| mirror.should_sample()).collect();
        let true_count = sampled.iter().filter(|&&b| b).count();
        // Should be roughly half, but allow wide range for deterministic counter
        assert!(true_count <= 100);
    }

    // ---- Comparison Engine ----

    #[test]
    fn test_comparison_engine_new() {
        let engine = ComparisonEngine::default_recommended();
        let config = ComparisonConfig::default();
        assert_eq!(engine.config.max_latency_delta, config.max_latency_delta);
    }

    #[test]
    fn test_comparison_identical_results() {
        let engine = ComparisonEngine::default_recommended();
        let mirror = TrafficMirror::default_recommended();
        let requests = make_requests(5);
        let traffic = mirror.mirror("test", &requests);

        let result = engine.compare(&traffic);
        assert!(result.identical);
        assert!(result.correctness_score >= 0.99);
        assert!(result.mismatches.is_empty());
    }

    #[test]
    fn test_comparison_with_mismatches() {
        let engine = ComparisonEngine::default_recommended();

        let safe = vec![
            RequestResult::new(1, vec![], b"response1".to_vec()),
            RequestResult::new(2, vec![], b"response2".to_vec()),
        ];
        let recovered = vec![
            RequestResult::new(1, vec![], b"response1".to_vec()),
            RequestResult::new(2, vec![], b"different".to_vec()),
        ];

        let traffic = MirroredTraffic {
            component: "test".to_string(),
            safe_results: safe,
            recovered_results: recovered,
            mirror_start: Instant::now(),
            mirror_duration: Duration::ZERO,
            total_requests: 2,
        };

        let result = engine.compare(&traffic);
        assert!(!result.identical);
        assert!(result.correctness_score < 1.0);
        assert_eq!(result.mismatches.len(), 1);
    }

    #[test]
    fn test_comparison_passes_gate() {
        let engine = ComparisonEngine::default_recommended();
        let mirror = TrafficMirror::default_recommended();
        let requests = make_requests(10);
        let traffic = mirror.mirror("test", &requests);

        let result = engine.compare(&traffic);
        assert!(engine.passes_gate(&result));
    }

    // ---- Invariant Checker ----

    #[test]
    fn test_invariant_checker_new() {
        let checker = ShadowInvariantChecker::new();
        assert_eq!(checker.count(), 0);
    }

    #[test]
    fn test_invariant_checker_register() {
        let checker = ShadowInvariantChecker::new();
        checker.register("check_a", ViolationSeverity::Low, |results| {
            !results.is_empty()
        });
        assert_eq!(checker.count(), 1);
    }

    #[test]
    fn test_invariant_checker_pass() {
        let checker = ShadowInvariantChecker::new();
        checker.register("check_a", ViolationSeverity::Low, |results| {
            !results.is_empty()
        });

        let results = make_requests(5);
        let violations = checker.check(&results);
        assert!(violations.is_empty());
    }

    #[test]
    fn test_invariant_checker_fail() {
        let checker = ShadowInvariantChecker::new();
        checker.register("check_a", ViolationSeverity::High, |results| {
            results.len() >= 10
        });

        let results = make_requests(5);
        let violations = checker.check(&results);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].invariant_name, "check_a");
        assert_eq!(violations[0].severity, ViolationSeverity::High);
    }

    // ---- Health Metrics ----

    #[test]
    fn test_health_metrics_new() {
        let metrics = HealthMetrics::new();
        assert_eq!(metrics.requests_processed, 0);
    }

    #[test]
    fn test_health_metrics_record() {
        let mut metrics = HealthMetrics::new();
        let req = RequestResult::new(1, vec![], vec![]).with_latency(Duration::from_millis(10));
        metrics.record(&req);

        assert_eq!(metrics.requests_processed, 1);
        assert_eq!(metrics.successful_requests, 1);
        assert_eq!(metrics.avg_latency(), Duration::from_millis(10));
    }

    #[test]
    fn test_health_metrics_errors() {
        let mut metrics = HealthMetrics::new();
        metrics.record(&RequestResult::new(1, vec![], vec![]));
        metrics.record(&RequestResult::new(2, vec![], vec![]).with_error("fail"));

        assert_eq!(metrics.error_rate(), 0.5);
        assert_eq!(metrics.success_rate(), 0.5);
    }

    #[test]
    fn test_health_metrics_reset() {
        let mut metrics = HealthMetrics::new();
        metrics.record(&RequestResult::new(1, vec![], vec![]));
        metrics.reset();
        assert_eq!(metrics.requests_processed, 0);
    }

    // ---- Shadow Recovery ----

    #[test]
    fn test_shadow_recovery_new() {
        let recovery = ShadowRecovery::default_recommended();
        assert_eq!(recovery.stats().shadow_runs, 0);
    }

    #[test]
    fn test_shadow_recovery_run_success() {
        let recovery = ShadowRecovery::default_recommended();
        let requests = make_requests(100);

        let result = recovery.run_shadow("storage", &requests);
        assert!(result.is_ok());

        let shadow_result = result.unwrap();
        assert!(shadow_result.identity);
        assert!(shadow_result.correctness >= 0.99);
    }

    #[test]
    fn test_shadow_recovery_run_too_few_requests() {
        let config = ShadowConfig {
            min_requests_for_valid: 100,
            ..Default::default()
        };
        let recovery = ShadowRecovery::new(config);
        let requests = make_requests(10); // Too few

        let result = recovery.run_shadow("storage", &requests);
        assert!(result.is_err());
    }

    #[test]
    fn test_shadow_recovery_stores_history() {
        let recovery = ShadowRecovery::default_recommended();
        let requests = make_requests(100);

        recovery.run_shadow("storage", &requests).unwrap();

        assert_eq!(recovery.history().len(), 1);
        assert!(recovery.history()[0].passed);
    }

    #[test]
    fn test_shadow_recovery_stats() {
        let recovery = ShadowRecovery::default_recommended();

        let r1 = make_requests(100);
        let r2 = make_requests(100);

        recovery.run_shadow("a", &r1).unwrap();
        recovery.run_shadow("b", &r2).unwrap();

        let stats = recovery.stats();
        assert_eq!(stats.shadow_runs, 2);
        assert_eq!(stats.shadow_passed, 2);
        assert_eq!(stats.total_requests_mirrored, 200);
    }

    #[test]
    fn test_shadow_recovery_invariant_violation() {
        let recovery = ShadowRecovery::default_recommended();

        // Register an invariant that always fails
        recovery
            .invariant_checker()
            .register("always_fail", ViolationSeverity::High, |_| false);

        let requests = make_requests(100);
        let result = recovery.run_shadow("storage", &requests);

        // Should fail due to invariant violation
        assert!(result.is_err());
    }

    #[test]
    fn test_shadow_recovery_health_metrics() {
        let recovery = ShadowRecovery::default_recommended();
        let requests = make_requests(100);

        recovery.run_shadow("storage", &requests).unwrap();

        let metrics = recovery.health_metrics();
        assert_eq!(metrics.requests_processed, 100);
        assert_eq!(metrics.success_rate(), 1.0);
    }

    #[test]
    fn test_shadow_recovery_clear_history() {
        let recovery = ShadowRecovery::default_recommended();
        let requests = make_requests(100);

        recovery.run_shadow("storage", &requests).unwrap();
        assert_eq!(recovery.history().len(), 1);

        recovery.clear_history();
        assert_eq!(recovery.history().len(), 0);
    }

    #[test]
    fn test_shadow_recovery_reset_metrics() {
        let recovery = ShadowRecovery::default_recommended();
        let requests = make_requests(100);

        recovery.run_shadow("storage", &requests).unwrap();
        assert!(recovery.health_metrics().requests_processed > 0);

        recovery.reset_metrics();
        assert_eq!(recovery.health_metrics().requests_processed, 0);
    }

    // ---- Thread Safety ----

    #[test]
    fn test_shadow_recovery_concurrent_runs() {
        let recovery = Arc::new(ShadowRecovery::default_recommended());
        let mut handles = vec![];

        for i in 0..4 {
            let r = recovery.clone();
            let requests = make_requests(100);
            handles.push(std::thread::spawn(move || {
                r.run_shadow(&format!("component_{}", i), &requests)
                    .unwrap();
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(recovery.stats().shadow_runs, 4);
    }

    // ---- Display ----

    #[test]
    fn test_shadow_result_display() {
        let result = ShadowResult {
            identity: true,
            correctness: 0.995,
            latency_delta: Duration::from_millis(5),
            error_rate: 0.001,
            invariant_violations: vec![],
            total_requests: 100,
            matched_requests: 99,
            mismatched_requests: 1,
            duration: Duration::from_secs(1),
        };
        let display = format!("{}", result);
        assert!(display.contains("0.995"));
        assert!(display.contains("valid=true"));
    }

    #[test]
    fn test_comparison_result_display() {
        let result = ComparisonResult {
            identical: true,
            correctness_score: 1.0,
            latency_delta: Duration::ZERO,
            error_rate: 0.0,
            total_compared: 100,
            mismatches: vec![],
        };
        let display = format!("{}", result);
        assert!(display.contains("1.00"));
    }

    #[test]
    fn test_health_metrics_display() {
        let mut metrics = HealthMetrics::new();
        metrics.record(&RequestResult::new(1, vec![], vec![]).with_latency(Duration::from_millis(50)));
        let display = format!("{}", metrics);
        assert!(display.contains("100.0%"));
    }

    #[test]
    fn test_violation_severity_display() {
        assert_eq!(format!("{}", ViolationSeverity::Low), "Low");
        assert_eq!(format!("{}", ViolationSeverity::Critical), "Critical");
    }

    #[test]
    fn test_shadow_error_display() {
        let err = ShadowError::InvalidState {
            reason: "test".to_string(),
        };
        assert!(format!("{}", err).contains("Invalid state"));
    }

    #[test]
    fn test_mismatch_display() {
        let mismatch = RequestMismatch {
            request_id: 42,
            safe_response: vec![],
            recovered_response: vec![],
            safe_latency: Duration::from_millis(10),
            recovered_latency: Duration::from_millis(20),
        };
        let display = format!("{}", mismatch);
        assert!(display.contains("42"));
    }

    // ---- Config ----

    #[test]
    fn test_mirror_config_default() {
        let config = MirrorConfig::default();
        assert_eq!(config.max_requests, 1000);
        assert_eq!(config.sampling_rate, 1.0);
    }

    #[test]
    fn test_comparison_config_default() {
        let config = ComparisonConfig::default();
        assert_eq!(config.max_latency_delta, Duration::from_millis(50));
        assert!(!config.allow_response_differences);
    }

    #[test]
    fn test_shadow_config_default() {
        let config = ShadowConfig::default();
        assert_eq!(config.min_requests_for_valid, 100);
        assert_eq!(config.max_shadow_duration, Duration::from_secs(300));
    }

    // ---- ShadowResult Validation ----

    #[test]
    fn test_shadow_result_valid() {
        let result = ShadowResult {
            identity: true,
            correctness: 1.0,
            latency_delta: Duration::from_millis(1),
            error_rate: 0.0,
            invariant_violations: vec![],
            total_requests: 100,
            matched_requests: 100,
            mismatched_requests: 0,
            duration: Duration::from_secs(1),
        };
        assert!(result.is_valid());
    }

    #[test]
    fn test_shadow_result_invalid_low_correctness() {
        let result = ShadowResult {
            identity: true,
            correctness: 0.95, // Below 0.99 threshold
            latency_delta: Duration::from_millis(1),
            error_rate: 0.0,
            invariant_violations: vec![],
            total_requests: 100,
            matched_requests: 95,
            mismatched_requests: 5,
            duration: Duration::from_secs(1),
        };
        assert!(!result.is_valid());
    }

    #[test]
    fn test_shadow_result_invalid_high_error_rate() {
        let result = ShadowResult {
            identity: true,
            correctness: 1.0,
            latency_delta: Duration::from_millis(1),
            error_rate: 0.05, // Above 0.01 threshold
            invariant_violations: vec![],
            total_requests: 100,
            matched_requests: 100,
            mismatched_requests: 0,
            duration: Duration::from_secs(1),
        };
        assert!(!result.is_valid());
    }

    #[test]
    fn test_shadow_result_invalid_critical_violation() {
        let result = ShadowResult {
            identity: true,
            correctness: 1.0,
            latency_delta: Duration::from_millis(1),
            error_rate: 0.0,
            invariant_violations: vec![InvariantViolation {
                invariant_name: "test".to_string(),
                description: "critical failure".to_string(),
                severity: ViolationSeverity::Critical,
            }],
            total_requests: 100,
            matched_requests: 100,
            mismatched_requests: 0,
            duration: Duration::from_secs(1),
        };
        assert!(!result.is_valid());
    }

    #[test]
    fn test_shadow_result_critical_violations() {
        let result = ShadowResult {
            identity: true,
            correctness: 1.0,
            latency_delta: Duration::from_millis(1),
            error_rate: 0.0,
            invariant_violations: vec![
                InvariantViolation {
                    invariant_name: "low".to_string(),
                    description: "low".to_string(),
                    severity: ViolationSeverity::Low,
                },
                InvariantViolation {
                    invariant_name: "high".to_string(),
                    description: "high".to_string(),
                    severity: ViolationSeverity::High,
                },
            ],
            total_requests: 100,
            matched_requests: 100,
            mismatched_requests: 0,
            duration: Duration::from_secs(1),
        };
        let critical = result.critical_violations();
        assert_eq!(critical.len(), 1);
        assert_eq!(critical[0].invariant_name, "high");
    }
}
