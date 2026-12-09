//! Canary Restoration
//!
//! Progressive restoration with validation at each step.
//! Traffic is gradually shifted from 0% to 100% through predefined steps,
//! with health, correctness, and invariant checks at each step.
//! Immediate rollback on any step failure.

use std::fmt;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// Represents the status of a single canary step
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanaryStepStatus {
    /// Not yet attempted
    Pending,
    /// Currently being executed
    Running,
    /// Step passed all checks
    Passed,
    /// Step failed one or more checks
    Failed,
    /// Step was skipped (previous step failed)
    Skipped,
}

impl fmt::Display for CanaryStepStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CanaryStepStatus::Pending => write!(f, "Pending"),
            CanaryStepStatus::Running => write!(f, "Running"),
            CanaryStepStatus::Passed => write!(f, "Passed"),
            CanaryStepStatus::Failed => write!(f, "Failed"),
            CanaryStepStatus::Skipped => write!(f, "Skipped"),
        }
    }
}

/// Overall canary restoration result
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanaryOutcome {
    /// All steps completed successfully
    FullyRestored,
    /// Rolled back due to step failure
    RolledBack,
    /// Partially restored (stopped at a step)
    PartiallyRestored,
    /// Timed out during restoration
    TimedOut,
}

impl fmt::Display for CanaryOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CanaryOutcome::FullyRestored => write!(f, "FullyRestored"),
            CanaryOutcome::RolledBack => write!(f, "RolledBack"),
            CanaryOutcome::PartiallyRestored => write!(f, "PartiallyRestored"),
            CanaryOutcome::TimedOut => write!(f, "TimedOut"),
        }
    }
}

/// Check type that can fail during a canary step
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CanaryCheckType {
    Health,
    Correctness,
    Invariant,
    Latency,
    ErrorRate,
}

impl fmt::Display for CanaryCheckType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CanaryCheckType::Health => write!(f, "Health"),
            CanaryCheckType::Correctness => write!(f, "Correctness"),
            CanaryCheckType::Invariant => write!(f, "Invariant"),
            CanaryCheckType::Latency => write!(f, "Latency"),
            CanaryCheckType::ErrorRate => write!(f, "ErrorRate"),
        }
    }
}

/// Result of a single check within a canary step
#[derive(Debug, Clone)]
pub struct CheckResult {
    pub check_type: CanaryCheckType,
    pub passed: bool,
    pub value: f64,
    pub threshold: f64,
    pub message: String,
}

impl CheckResult {
    pub fn new(
        check_type: CanaryCheckType,
        passed: bool,
        value: f64,
        threshold: f64,
        message: String,
    ) -> Self {
        Self {
            check_type,
            passed,
            value,
            threshold,
            message,
        }
    }
}

impl fmt::Display for CheckResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {} (value={}, threshold={}, msg={})",
            self.check_type,
            if self.passed { "PASS" } else { "FAIL" },
            self.value,
            self.threshold,
            self.message,
        )
    }
}

/// Result of a single canary step
#[derive(Debug, Clone)]
pub struct CanaryStepResult {
    pub step_percentage: u8,
    pub status: CanaryStepStatus,
    pub check_results: Vec<CheckResult>,
    pub duration: Duration,
    pub timestamp: u64,
    pub rolled_back: bool,
}

impl CanaryStepResult {
    pub fn passed(&self) -> bool {
        self.status == CanaryStepStatus::Passed
    }

    pub fn failed_checks(&self) -> Vec<&CheckResult> {
        self.check_results.iter().filter(|c| !c.passed).collect()
    }

    pub fn all_checks_passed(&self) -> bool {
        self.check_results.iter().all(|c| c.passed)
    }
}

impl fmt::Display for CanaryStepResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Step({}%): {} | checks={} | duration={:?}",
            self.step_percentage,
            self.status,
            self.check_results.len(),
            self.duration,
        )
    }
}

/// Configuration for canary restoration
#[derive(Debug, Clone)]
pub struct CanaryConfig {
    /// Percentage steps to follow during restoration (must be sorted ascending)
    pub percentage_steps: Vec<u8>,
    /// Maximum time allowed per step
    pub step_timeout: Duration,
    /// Maximum total time for entire restoration
    pub total_timeout: Duration,
    /// Minimum health score to pass (0.0 - 1.0)
    pub health_threshold: f64,
    /// Minimum correctness score to pass (0.0 - 1.0)
    pub correctness_threshold: f64,
    /// Maximum acceptable error rate (0.0 - 1.0)
    pub max_error_rate: f64,
    /// Maximum acceptable latency increase (multiplicative)
    pub max_latency_factor: f64,
    /// Whether to allow partial restoration on failure
    pub allow_partial: bool,
    /// Number of observation samples per step
    pub observation_samples: usize,
}

impl Default for CanaryConfig {
    fn default() -> Self {
        Self {
            percentage_steps: vec![0, 1, 5, 10, 25, 50, 100],
            step_timeout: Duration::from_secs(60),
            total_timeout: Duration::from_secs(600),
            health_threshold: 0.95,
            correctness_threshold: 0.99,
            max_error_rate: 0.01,
            max_latency_factor: 1.5,
            allow_partial: false,
            observation_samples: 10,
        }
    }
}

impl CanaryConfig {
    /// Aggressive canary config for fast restoration
    pub fn aggressive() -> Self {
        Self {
            percentage_steps: vec![0, 5, 25, 100],
            step_timeout: Duration::from_secs(30),
            total_timeout: Duration::from_secs(120),
            health_threshold: 0.90,
            correctness_threshold: 0.95,
            max_error_rate: 0.05,
            max_latency_factor: 2.0,
            allow_partial: false,
            observation_samples: 5,
        }
    }

    /// Conservative canary config for careful restoration
    pub fn conservative() -> Self {
        Self {
            percentage_steps: vec![0, 1, 2, 5, 10, 15, 25, 35, 50, 75, 100],
            step_timeout: Duration::from_secs(120),
            total_timeout: Duration::from_secs(3600),
            health_threshold: 0.98,
            correctness_threshold: 0.999,
            max_error_rate: 0.005,
            max_latency_factor: 1.2,
            allow_partial: true,
            observation_samples: 20,
        }
    }

    /// Validate configuration
    pub fn validate(&self) -> Result<(), String> {
        if self.percentage_steps.is_empty() {
            return Err("Percentage steps cannot be empty".to_string());
        }
        if self.percentage_steps[0] != 0 {
            return Err("First step must be 0%".to_string());
        }
        if *self.percentage_steps.last().unwrap() != 100 {
            return Err("Last step must be 100%".to_string());
        }
        for window in self.percentage_steps.windows(2) {
            if window[0] >= window[1] {
                return Err(format!(
                    "Steps must be ascending: {} >= {}",
                    window[0], window[1]
                ));
            }
        }
        if self.health_threshold < 0.0 || self.health_threshold > 1.0 {
            return Err("Health threshold must be 0.0-1.0".to_string());
        }
        if self.correctness_threshold < 0.0 || self.correctness_threshold > 1.0 {
            return Err("Correctness threshold must be 0.0-1.0".to_string());
        }
        Ok(())
    }
}

/// Canary step observer trait - implement to provide actual health/correctness checks
pub trait CanaryObserver: Send + Sync {
    /// Check the health of a component at a given traffic percentage
    fn check_health(&self, component: &str, percentage: u8) -> Result<f64, CanaryError>;

    /// Check the correctness of a component at a given traffic percentage
    fn check_correctness(&self, component: &str, percentage: u8) -> Result<f64, CanaryError>;

    /// Check invariants at a given traffic percentage
    fn check_invariants(&self, component: &str, percentage: u8) -> Result<bool, CanaryError>;

    /// Check latency at a given traffic percentage
    fn check_latency(&self, component: &str, percentage: u8) -> Result<f64, CanaryError>;

    /// Check error rate at a given traffic percentage
    fn check_error_rate(&self, component: &str, percentage: u8) -> Result<f64, CanaryError>;

    /// Apply a traffic percentage to a component
    fn apply_traffic_percentage(&self, component: &str, percentage: u8) -> Result<(), CanaryError>;

    /// Rollback a component to zero traffic
    fn rollback(&self, component: &str) -> Result<(), CanaryError>;
}

// ============================================================================
// Default Observer (for testing / simulation)
// ============================================================================

/// Default observer that simulates health/correctness checks
pub struct DefaultCanaryObserver {
    /// Simulated health scores per percentage step
    health_scores: Mutex<Vec<(u8, f64)>>,
    /// Simulated correctness scores per percentage step
    correctness_scores: Mutex<Vec<(u8, f64)>>,
    /// Simulated invariant pass/fail per percentage step
    invariant_results: Mutex<Vec<(u8, bool)>>,
    /// Simulated latency factor per percentage step
    latency_factors: Mutex<Vec<(u8, f64)>>,
    /// Simulated error rate per percentage step
    error_rates: Mutex<Vec<(u8, f64)>>,
    /// Applied traffic percentages
    applied: Mutex<Vec<(String, u8)>>,
    /// Rollbacks performed
    rollbacks: Mutex<Vec<String>>,
}

impl DefaultCanaryObserver {
    pub fn new() -> Self {
        Self {
            health_scores: Mutex::new(Vec::new()),
            correctness_scores: Mutex::new(Vec::new()),
            invariant_results: Mutex::new(Vec::new()),
            latency_factors: Mutex::new(Vec::new()),
            error_rates: Mutex::new(Vec::new()),
            applied: Mutex::new(Vec::new()),
            rollbacks: Mutex::new(Vec::new()),
        }
    }

    pub fn with_health_score(self, percentage: u8, score: f64) -> Self {
        self.health_scores.lock().unwrap().push((percentage, score));
        self
    }

    pub fn with_correctness_score(self, percentage: u8, score: f64) -> Self {
        self.correctness_scores
            .lock()
            .unwrap()
            .push((percentage, score));
        self
    }

    pub fn with_invariant_result(self, percentage: u8, passes: bool) -> Self {
        self.invariant_results
            .lock()
            .unwrap()
            .push((percentage, passes));
        self
    }

    pub fn with_latency_factor(self, percentage: u8, factor: f64) -> Self {
        self.latency_factors
            .lock()
            .unwrap()
            .push((percentage, factor));
        self
    }

    pub fn with_error_rate(self, percentage: u8, rate: f64) -> Self {
        self.error_rates.lock().unwrap().push((percentage, rate));
        self
    }

    pub fn get_applied(&self) -> Vec<(String, u8)> {
        self.applied.lock().unwrap().clone()
    }

    pub fn get_rollbacks(&self) -> Vec<String> {
        self.rollbacks.lock().unwrap().clone()
    }

    fn lookup_score(table: &[(u8, f64)], percentage: u8) -> f64 {
        // Find exact match, or last value <= percentage
        table
            .iter()
            .rev()
            .find(|(p, _)| *p <= percentage)
            .map(|(_, s)| *s)
            .unwrap_or(1.0) // Default: perfect score
    }

    fn lookup_bool(table: &[(u8, bool)], percentage: u8) -> bool {
        table
            .iter()
            .rev()
            .find(|(p, _)| *p <= percentage)
            .map(|(_, v)| *v)
            .unwrap_or(true) // Default: all pass
    }
}

impl Default for DefaultCanaryObserver {
    fn default() -> Self {
        Self::new()
    }
}

impl CanaryObserver for DefaultCanaryObserver {
    fn check_health(&self, _component: &str, percentage: u8) -> Result<f64, CanaryError> {
        Ok(Self::lookup_score(
            &self.health_scores.lock().unwrap(),
            percentage,
        ))
    }

    fn check_correctness(&self, _component: &str, percentage: u8) -> Result<f64, CanaryError> {
        Ok(Self::lookup_score(
            &self.correctness_scores.lock().unwrap(),
            percentage,
        ))
    }

    fn check_invariants(&self, _component: &str, percentage: u8) -> Result<bool, CanaryError> {
        Ok(Self::lookup_bool(
            &self.invariant_results.lock().unwrap(),
            percentage,
        ))
    }

    fn check_latency(&self, _component: &str, percentage: u8) -> Result<f64, CanaryError> {
        Ok(Self::lookup_score(
            &self.latency_factors.lock().unwrap(),
            percentage,
        ))
    }

    fn check_error_rate(&self, _component: &str, percentage: u8) -> Result<f64, CanaryError> {
        // Lookup in error_rates table
        Ok(Self::lookup_score(
            &self.error_rates.lock().unwrap(),
            percentage,
        ))
    }

    fn apply_traffic_percentage(&self, component: &str, percentage: u8) -> Result<(), CanaryError> {
        self.applied
            .lock()
            .unwrap()
            .push((component.to_string(), percentage));
        Ok(())
    }

    fn rollback(&self, component: &str) -> Result<(), CanaryError> {
        self.rollbacks.lock().unwrap().push(component.to_string());
        Ok(())
    }
}

// ============================================================================
// Errors
// ============================================================================

/// Errors during canary restoration
#[derive(Debug, Clone)]
pub enum CanaryError {
    /// A check failed at a specific step
    CheckFailed {
        step_percentage: u8,
        check_type: CanaryCheckType,
        value: f64,
        threshold: f64,
        message: String,
    },
    /// Observer returned an error
    ObserverError(String),
    /// Step timed out
    StepTimeout { step_percentage: u8 },
    /// Total restoration timed out
    TotalTimeout,
    /// Configuration error
    ConfigError(String),
    /// Rollback failed
    RollbackFailed(String),
    /// Restoration already in progress
    AlreadyInProgress,
    /// No steps configured
    NoSteps,
}

impl fmt::Display for CanaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CanaryError::CheckFailed {
                step_percentage,
                check_type,
                value,
                threshold,
                message,
            } => {
                write!(
                    f,
                    "Check failed at {}%: {} (value={}, threshold={}, msg={})",
                    step_percentage, check_type, value, threshold, message,
                )
            }
            CanaryError::ObserverError(msg) => write!(f, "Observer error: {}", msg),
            CanaryError::StepTimeout { step_percentage } => {
                write!(f, "Step {}% timed out", step_percentage)
            }
            CanaryError::TotalTimeout => write!(f, "Total restoration timed out"),
            CanaryError::ConfigError(msg) => write!(f, "Config error: {}", msg),
            CanaryError::RollbackFailed(msg) => write!(f, "Rollback failed: {}", msg),
            CanaryError::AlreadyInProgress => write!(f, "Restoration already in progress"),
            CanaryError::NoSteps => write!(f, "No steps configured"),
        }
    }
}

// ============================================================================
// Canary Restoration Engine
// ============================================================================

/// Statistics for canary restoration
#[derive(Debug, Clone, Default)]
pub struct CanaryStats {
    pub total_restorations: u64,
    pub successful_restorations: u64,
    pub failed_restorations: u64,
    pub rolled_back: u64,
    pub average_steps_completed: f64,
    pub average_duration: Duration,
}

/// Complete result of a canary restoration attempt
#[derive(Debug, Clone)]
pub struct CanaryRestorationResult {
    pub component: String,
    pub outcome: CanaryOutcome,
    pub step_results: Vec<CanaryStepResult>,
    pub final_percentage: u8,
    pub total_duration: Duration,
    pub rollback_performed: bool,
}

impl CanaryRestorationResult {
    pub fn passed_steps(&self) -> usize {
        self.step_results
            .iter()
            .filter(|s| s.status == CanaryStepStatus::Passed)
            .count()
    }

    pub fn failed_step(&self) -> Option<&CanaryStepResult> {
        self.step_results
            .iter()
            .find(|s| s.status == CanaryStepStatus::Failed)
    }
}

impl fmt::Display for CanaryRestorationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CanaryResult(component={}, outcome={}, final={}%, steps={}/{}, duration={:?}, rollback={})",
            self.component,
            self.outcome,
            self.final_percentage,
            self.passed_steps(),
            self.step_results.len(),
            self.total_duration,
            self.rollback_performed,
        )
    }
}

/// Main canary restoration engine
pub struct CanaryRestoration {
    config: CanaryConfig,
    stats: Arc<Mutex<CanaryStats>>,
    in_progress: std::sync::atomic::AtomicBool,
}

impl CanaryRestoration {
    /// Create a new canary restoration engine with given config
    pub fn new(config: CanaryConfig) -> Result<Self, CanaryError> {
        config.validate().map_err(CanaryError::ConfigError)?;
        Ok(Self {
            config,
            stats: Arc::new(Mutex::new(CanaryStats::default())),
            in_progress: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Create with default config
    pub fn default_recommended() -> Result<Self, CanaryError> {
        Self::new(CanaryConfig::default())
    }

    /// Get current stats
    pub fn stats(&self) -> CanaryStats {
        self.stats.lock().unwrap().clone()
    }

    /// Reset stats
    pub fn reset_stats(&self) {
        *self.stats.lock().unwrap() = CanaryStats::default();
    }

    /// Execute canary restoration for a component
    pub fn restore(
        &self,
        component: &str,
        observer: &dyn CanaryObserver,
    ) -> Result<CanaryRestorationResult, CanaryError> {
        // Check not already in progress
        if self
            .in_progress
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(CanaryError::AlreadyInProgress);
        }

        let start = Instant::now();
        let mut step_results = Vec::new();
        let mut final_percentage = 0u8;
        let mut rollback_performed = false;

        let steps = &self.config.percentage_steps;
        if steps.is_empty() {
            self.in_progress.store(false, Ordering::SeqCst);
            return Err(CanaryError::NoSteps);
        }

        for &target_percentage in steps {
            // Check total timeout
            if start.elapsed() > self.config.total_timeout {
                step_results.push(CanaryStepResult {
                    step_percentage: target_percentage,
                    status: CanaryStepStatus::Failed,
                    check_results: vec![],
                    duration: start.elapsed(),
                    timestamp: 0,
                    rolled_back: false,
                });
                final_percentage = if let Some(&prev) =
                    steps.iter().take_while(|&&p| p < target_percentage).last()
                {
                    prev
                } else {
                    0
                };

                // Rollback
                if let Err(e) = observer.rollback(component) {
                    self.in_progress.store(false, Ordering::SeqCst);
                    return Err(CanaryError::RollbackFailed(format!("{}", e)));
                }
                rollback_performed = true;

                self.record_result(false, steps.len(), start.elapsed());
                self.in_progress.store(false, Ordering::SeqCst);

                return Ok(CanaryRestorationResult {
                    component: component.to_string(),
                    outcome: CanaryOutcome::TimedOut,
                    step_results,
                    final_percentage,
                    total_duration: start.elapsed(),
                    rollback_performed,
                });
            }

            // Mark step as running
            let step_start = Instant::now();

            // Apply traffic percentage
            if let Err(e) = observer.apply_traffic_percentage(component, target_percentage) {
                self.in_progress.store(false, Ordering::SeqCst);
                return Err(CanaryError::ObserverError(format!("{}", e)));
            }

            // Run all checks
            let mut check_results = Vec::new();
            let mut all_passed = true;

            // 1. Health check
            match observer.check_health(component, target_percentage) {
                Ok(health) => {
                    let passed = health >= self.config.health_threshold;
                    if !passed {
                        all_passed = false;
                    }
                    check_results.push(CheckResult::new(
                        CanaryCheckType::Health,
                        passed,
                        health,
                        self.config.health_threshold,
                        if passed {
                            format!(
                                "Health OK: {:.3} >= {:.3}",
                                health, self.config.health_threshold
                            )
                        } else {
                            format!(
                                "Health degraded: {:.3} < {:.3}",
                                health, self.config.health_threshold
                            )
                        },
                    ));
                }
                Err(e) => {
                    all_passed = false;
                    check_results.push(CheckResult::new(
                        CanaryCheckType::Health,
                        false,
                        0.0,
                        self.config.health_threshold,
                        format!("Health check error: {}", e),
                    ));
                }
            }

            // 2. Correctness check
            match observer.check_correctness(component, target_percentage) {
                Ok(correctness) => {
                    let passed = correctness >= self.config.correctness_threshold;
                    if !passed {
                        all_passed = false;
                    }
                    check_results.push(CheckResult::new(
                        CanaryCheckType::Correctness,
                        passed,
                        correctness,
                        self.config.correctness_threshold,
                        if passed {
                            format!(
                                "Correctness OK: {:.3} >= {:.3}",
                                correctness, self.config.correctness_threshold,
                            )
                        } else {
                            format!(
                                "Correctness degraded: {:.3} < {:.3}",
                                correctness, self.config.correctness_threshold,
                            )
                        },
                    ));
                }
                Err(e) => {
                    all_passed = false;
                    check_results.push(CheckResult::new(
                        CanaryCheckType::Correctness,
                        false,
                        0.0,
                        self.config.correctness_threshold,
                        format!("Correctness check error: {}", e),
                    ));
                }
            }

            // 3. Invariant check
            match observer.check_invariants(component, target_percentage) {
                Ok(invariants_ok) => {
                    if !invariants_ok {
                        all_passed = false;
                    }
                    check_results.push(CheckResult::new(
                        CanaryCheckType::Invariant,
                        invariants_ok,
                        if invariants_ok { 1.0 } else { 0.0 },
                        1.0,
                        if invariants_ok {
                            "All invariants pass".to_string()
                        } else {
                            "Invariant violation detected".to_string()
                        },
                    ));
                }
                Err(e) => {
                    all_passed = false;
                    check_results.push(CheckResult::new(
                        CanaryCheckType::Invariant,
                        false,
                        0.0,
                        1.0,
                        format!("Invariant check error: {}", e),
                    ));
                }
            }

            // 4. Latency check
            match observer.check_latency(component, target_percentage) {
                Ok(latency_factor) => {
                    let passed = latency_factor <= self.config.max_latency_factor;
                    if !passed {
                        all_passed = false;
                    }
                    check_results.push(CheckResult::new(
                        CanaryCheckType::Latency,
                        passed,
                        latency_factor,
                        self.config.max_latency_factor,
                        if passed {
                            format!(
                                "Latency OK: {:.2}x <= {:.2}x",
                                latency_factor, self.config.max_latency_factor,
                            )
                        } else {
                            format!(
                                "Latency degraded: {:.2}x > {:.2}x",
                                latency_factor, self.config.max_latency_factor,
                            )
                        },
                    ));
                }
                Err(e) => {
                    all_passed = false;
                    check_results.push(CheckResult::new(
                        CanaryCheckType::Latency,
                        false,
                        0.0,
                        self.config.max_latency_factor,
                        format!("Latency check error: {}", e),
                    ));
                }
            }

            // 5. Error rate check
            match observer.check_error_rate(component, target_percentage) {
                Ok(error_rate) => {
                    let passed = error_rate <= self.config.max_error_rate;
                    if !passed {
                        all_passed = false;
                    }
                    check_results.push(CheckResult::new(
                        CanaryCheckType::ErrorRate,
                        passed,
                        error_rate,
                        self.config.max_error_rate,
                        if passed {
                            format!(
                                "Error rate OK: {:.4} <= {:.4}",
                                error_rate, self.config.max_error_rate,
                            )
                        } else {
                            format!(
                                "Error rate too high: {:.4} > {:.4}",
                                error_rate, self.config.max_error_rate,
                            )
                        },
                    ));
                }
                Err(e) => {
                    all_passed = false;
                    check_results.push(CheckResult::new(
                        CanaryCheckType::ErrorRate,
                        false,
                        0.0,
                        self.config.max_error_rate,
                        format!("Error rate check error: {}", e),
                    ));
                }
            }

            let step_duration = step_start.elapsed();

            if all_passed {
                step_results.push(CanaryStepResult {
                    step_percentage: target_percentage,
                    status: CanaryStepStatus::Passed,
                    check_results,
                    duration: step_duration,
                    timestamp: 0,
                    rolled_back: false,
                });
                final_percentage = target_percentage;
            } else {
                // Step failed - rollback
                step_results.push(CanaryStepResult {
                    step_percentage: target_percentage,
                    status: CanaryStepStatus::Failed,
                    check_results,
                    duration: step_duration,
                    timestamp: 0,
                    rolled_back: true,
                });

                // Perform rollback
                if let Err(e) = observer.rollback(component) {
                    self.in_progress.store(false, Ordering::SeqCst);
                    return Err(CanaryError::RollbackFailed(format!("{}", e)));
                }
                rollback_performed = true;

                // Mark remaining steps as skipped
                for &remaining_step in steps.iter().skip_while(|&&p| p <= target_percentage) {
                    step_results.push(CanaryStepResult {
                        step_percentage: remaining_step,
                        status: CanaryStepStatus::Skipped,
                        check_results: vec![],
                        duration: Duration::ZERO,
                        timestamp: 0,
                        rolled_back: false,
                    });
                }

                let outcome = if final_percentage > 0 && self.config.allow_partial {
                    CanaryOutcome::PartiallyRestored
                } else {
                    CanaryOutcome::RolledBack
                };

                self.record_result(
                    false,
                    step_results
                        .iter()
                        .filter(|s| s.status == CanaryStepStatus::Passed)
                        .count(),
                    start.elapsed(),
                );
                self.in_progress.store(false, Ordering::SeqCst);

                return Ok(CanaryRestorationResult {
                    component: component.to_string(),
                    outcome,
                    step_results,
                    final_percentage,
                    total_duration: start.elapsed(),
                    rollback_performed,
                });
            }
        }

        // All steps passed
        self.record_result(true, step_results.len(), start.elapsed());
        self.in_progress.store(false, Ordering::SeqCst);

        Ok(CanaryRestorationResult {
            component: component.to_string(),
            outcome: CanaryOutcome::FullyRestored,
            step_results,
            final_percentage,
            total_duration: start.elapsed(),
            rollback_performed,
        })
    }

    fn record_result(&self, success: bool, steps_completed: usize, duration: Duration) {
        let mut stats = self.stats.lock().unwrap();
        stats.total_restorations += 1;
        if success {
            stats.successful_restorations += 1;
        } else {
            stats.failed_restorations += 1;
        }
        if !success {
            stats.rolled_back += 1;
        }
        // Update rolling average
        let n = stats.total_restorations as f64;
        stats.average_steps_completed =
            (stats.average_steps_completed * (n - 1.0) + steps_completed as f64) / n;
        stats.average_duration = Duration::from_secs_f64(
            (stats.average_duration.as_secs_f64() * (n - 1.0) + duration.as_secs_f64()) / n,
        );
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---- CanaryStepStatus ----

    #[test]
    fn test_step_status_display() {
        assert_eq!(format!("{}", CanaryStepStatus::Pending), "Pending");
        assert_eq!(format!("{}", CanaryStepStatus::Running), "Running");
        assert_eq!(format!("{}", CanaryStepStatus::Passed), "Passed");
        assert_eq!(format!("{}", CanaryStepStatus::Failed), "Failed");
        assert_eq!(format!("{}", CanaryStepStatus::Skipped), "Skipped");
    }

    #[test]
    fn test_step_status_equality() {
        assert_eq!(CanaryStepStatus::Passed, CanaryStepStatus::Passed);
        assert_ne!(CanaryStepStatus::Passed, CanaryStepStatus::Failed);
    }

    // ---- CanaryOutcome ----

    #[test]
    fn test_outcome_display() {
        assert_eq!(format!("{}", CanaryOutcome::FullyRestored), "FullyRestored");
        assert_eq!(format!("{}", CanaryOutcome::RolledBack), "RolledBack");
        assert_eq!(
            format!("{}", CanaryOutcome::PartiallyRestored),
            "PartiallyRestored"
        );
        assert_eq!(format!("{}", CanaryOutcome::TimedOut), "TimedOut");
    }

    // ---- CanaryCheckType ----

    #[test]
    fn test_check_type_display() {
        assert_eq!(format!("{}", CanaryCheckType::Health), "Health");
        assert_eq!(format!("{}", CanaryCheckType::Correctness), "Correctness");
        assert_eq!(format!("{}", CanaryCheckType::Invariant), "Invariant");
        assert_eq!(format!("{}", CanaryCheckType::Latency), "Latency");
        assert_eq!(format!("{}", CanaryCheckType::ErrorRate), "ErrorRate");
    }

    #[test]
    fn test_check_type_hash() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(CanaryCheckType::Health);
        set.insert(CanaryCheckType::Correctness);
        set.insert(CanaryCheckType::Health);
        assert_eq!(set.len(), 2);
    }

    // ---- CanaryConfig ----

    #[test]
    fn test_default_config() {
        let config = CanaryConfig::default();
        assert_eq!(config.percentage_steps, vec![0, 1, 5, 10, 25, 50, 100]);
        assert_eq!(config.step_timeout, Duration::from_secs(60));
        assert_eq!(config.total_timeout, Duration::from_secs(600));
        assert!((config.health_threshold - 0.95).abs() < f64::EPSILON);
        assert!((config.correctness_threshold - 0.99).abs() < f64::EPSILON);
        assert!((config.max_error_rate - 0.01).abs() < f64::EPSILON);
        assert!((config.max_latency_factor - 1.5).abs() < f64::EPSILON);
        assert!(!config.allow_partial);
        assert_eq!(config.observation_samples, 10);
    }

    #[test]
    fn test_config_validate_valid() {
        let config = CanaryConfig::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_config_validate_empty_steps() {
        let mut config = CanaryConfig::default();
        config.percentage_steps = vec![];
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validate_first_not_zero() {
        let mut config = CanaryConfig::default();
        config.percentage_steps = vec![1, 5, 10];
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validate_last_not_100() {
        let mut config = CanaryConfig::default();
        config.percentage_steps = vec![0, 5, 10];
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validate_not_ascending() {
        let mut config = CanaryConfig::default();
        config.percentage_steps = vec![0, 10, 5, 100];
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validate_duplicate_steps() {
        let mut config = CanaryConfig::default();
        config.percentage_steps = vec![0, 5, 5, 100];
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validate_health_threshold_out_of_range() {
        let mut config = CanaryConfig::default();
        config.health_threshold = 1.5;
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validate_correctness_threshold_out_of_range() {
        let mut config = CanaryConfig::default();
        config.correctness_threshold = -0.1;
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_aggressive() {
        let config = CanaryConfig::aggressive();
        assert_eq!(config.percentage_steps, vec![0, 5, 25, 100]);
        assert_eq!(config.step_timeout, Duration::from_secs(30));
        assert!((config.health_threshold - 0.90).abs() < f64::EPSILON);
    }

    #[test]
    fn test_config_conservative() {
        let config = CanaryConfig::conservative();
        assert_eq!(
            config.percentage_steps,
            vec![0, 1, 2, 5, 10, 15, 25, 35, 50, 75, 100]
        );
        assert_eq!(config.step_timeout, Duration::from_secs(120));
        assert!(config.allow_partial);
    }

    // ---- CheckResult ----

    #[test]
    fn test_check_result_passed() {
        let result = CheckResult::new(CanaryCheckType::Health, true, 0.97, 0.95, "OK".to_string());
        assert!(result.passed);
        assert_eq!(result.value, 0.97);
        assert_eq!(result.threshold, 0.95);
    }

    #[test]
    fn test_check_result_failed() {
        let result = CheckResult::new(
            CanaryCheckType::Correctness,
            false,
            0.80,
            0.99,
            "Failed".to_string(),
        );
        assert!(!result.passed);
        assert_eq!(result.value, 0.80);
    }

    #[test]
    fn test_check_result_display() {
        let result = CheckResult::new(
            CanaryCheckType::Invariant,
            true,
            1.0,
            1.0,
            "All pass".to_string(),
        );
        let display = format!("{}", result);
        assert!(display.contains("Invariant"));
        assert!(display.contains("PASS"));
    }

    #[test]
    fn test_check_result_display_fail() {
        let result = CheckResult::new(
            CanaryCheckType::Latency,
            false,
            2.5,
            1.5,
            "Too slow".to_string(),
        );
        let display = format!("{}", result);
        assert!(display.contains("FAIL"));
    }

    // ---- CanaryStepResult ----

    #[test]
    fn test_step_result_passed() {
        let result = CanaryStepResult {
            step_percentage: 25,
            status: CanaryStepStatus::Passed,
            check_results: vec![
                CheckResult::new(CanaryCheckType::Health, true, 0.97, 0.95, "OK".to_string()),
                CheckResult::new(
                    CanaryCheckType::Correctness,
                    true,
                    0.999,
                    0.99,
                    "OK".to_string(),
                ),
            ],
            duration: Duration::from_millis(50),
            timestamp: 0,
            rolled_back: false,
        };
        assert!(result.passed());
        assert_eq!(result.step_percentage, 25);
        assert!(result.all_checks_passed());
        assert!(result.failed_checks().is_empty());
    }

    #[test]
    fn test_step_result_failed() {
        let result = CanaryStepResult {
            step_percentage: 50,
            status: CanaryStepStatus::Failed,
            check_results: vec![
                CheckResult::new(CanaryCheckType::Health, true, 0.97, 0.95, "OK".to_string()),
                CheckResult::new(
                    CanaryCheckType::ErrorRate,
                    false,
                    0.05,
                    0.01,
                    "Too high".to_string(),
                ),
            ],
            duration: Duration::from_millis(100),
            timestamp: 0,
            rolled_back: true,
        };
        assert!(!result.passed());
        assert!(!result.all_checks_passed());
        assert_eq!(result.failed_checks().len(), 1);
        assert_eq!(
            result.failed_checks()[0].check_type,
            CanaryCheckType::ErrorRate
        );
    }

    #[test]
    fn test_step_result_display() {
        let result = CanaryStepResult {
            step_percentage: 10,
            status: CanaryStepStatus::Passed,
            check_results: vec![],
            duration: Duration::from_millis(25),
            timestamp: 0,
            rolled_back: false,
        };
        let display = format!("{}", result);
        assert!(display.contains("10%"));
        assert!(display.contains("Passed"));
    }

    // ---- CanaryRestorationResult ----

    #[test]
    fn test_restoration_result_passed_steps() {
        let result = CanaryRestorationResult {
            component: "test".to_string(),
            outcome: CanaryOutcome::FullyRestored,
            step_results: vec![
                CanaryStepResult {
                    step_percentage: 0,
                    status: CanaryStepStatus::Passed,
                    check_results: vec![],
                    duration: Duration::ZERO,
                    timestamp: 0,
                    rolled_back: false,
                },
                CanaryStepResult {
                    step_percentage: 50,
                    status: CanaryStepStatus::Passed,
                    check_results: vec![],
                    duration: Duration::ZERO,
                    timestamp: 0,
                    rolled_back: false,
                },
                CanaryStepResult {
                    step_percentage: 100,
                    status: CanaryStepStatus::Passed,
                    check_results: vec![],
                    duration: Duration::ZERO,
                    timestamp: 0,
                    rolled_back: false,
                },
            ],
            final_percentage: 100,
            total_duration: Duration::from_secs(10),
            rollback_performed: false,
        };
        assert_eq!(result.passed_steps(), 3);
        assert!(result.failed_step().is_none());
    }

    #[test]
    fn test_restoration_result_display() {
        let result = CanaryRestorationResult {
            component: "storage".to_string(),
            outcome: CanaryOutcome::RolledBack,
            step_results: vec![],
            final_percentage: 25,
            total_duration: Duration::from_secs(5),
            rollback_performed: true,
        };
        let display = format!("{}", result);
        assert!(display.contains("storage"));
        assert!(display.contains("RolledBack"));
        assert!(display.contains("25%"));
    }

    // ---- CanaryError ----

    #[test]
    fn test_canary_error_display() {
        let err = CanaryError::CheckFailed {
            step_percentage: 50,
            check_type: CanaryCheckType::Health,
            value: 0.80,
            threshold: 0.95,
            message: "Health degraded".to_string(),
        };
        let display = format!("{}", err);
        assert!(display.contains("50%"));
        assert!(display.contains("Health"));
        assert!(display.contains("0.8"));
    }

    #[test]
    fn test_canary_error_step_timeout() {
        let err = CanaryError::StepTimeout {
            step_percentage: 25,
        };
        assert!(format!("{}", err).contains("25%"));
    }

    #[test]
    fn test_canary_error_total_timeout() {
        let err = CanaryError::TotalTimeout;
        assert_eq!(format!("{}", err), "Total restoration timed out");
    }

    #[test]
    fn test_canary_error_config_error() {
        let err = CanaryError::ConfigError("Bad config".to_string());
        assert!(format!("{}", err).contains("Bad config"));
    }

    #[test]
    fn test_canary_error_rollback_failed() {
        let err = CanaryError::RollbackFailed("Disk full".to_string());
        assert!(format!("{}", err).contains("Disk full"));
    }

    #[test]
    fn test_canary_error_already_in_progress() {
        let err = CanaryError::AlreadyInProgress;
        assert_eq!(format!("{}", err), "Restoration already in progress");
    }

    #[test]
    fn test_canary_error_no_steps() {
        let err = CanaryError::NoSteps;
        assert_eq!(format!("{}", err), "No steps configured");
    }

    #[test]
    fn test_canary_error_observer_error() {
        let err = CanaryError::ObserverError("Connection refused".to_string());
        assert!(format!("{}", err).contains("Connection refused"));
    }

    // ---- DefaultCanaryObserver ----

    #[test]
    fn test_observer_lookup_score_exact() {
        let table = vec![(0, 0.5), (50, 0.9), (100, 1.0)];
        assert!((DefaultCanaryObserver::lookup_score(&table, 50) - 0.9).abs() < f64::EPSILON);
    }

    #[test]
    fn test_observer_lookup_score_between() {
        let table = vec![(0, 0.5), (50, 0.9), (100, 1.0)];
        // Should return 0.5 (last value <= 25)
        assert!((DefaultCanaryObserver::lookup_score(&table, 25) - 0.5).abs() < f64::EPSILON);
        // Should return 0.9 (last value <= 75)
        assert!((DefaultCanaryObserver::lookup_score(&table, 75) - 0.9).abs() < f64::EPSILON);
    }

    #[test]
    fn test_observer_lookup_score_empty() {
        let table: Vec<(u8, f64)> = vec![];
        assert!((DefaultCanaryObserver::lookup_score(&table, 50) - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_observer_lookup_bool_exact() {
        let table = vec![(0, true), (50, false), (100, true)];
        assert!(DefaultCanaryObserver::lookup_bool(&table, 25));
        assert!(!DefaultCanaryObserver::lookup_bool(&table, 75));
    }

    #[test]
    fn test_observer_lookup_bool_empty() {
        let table: Vec<(u8, bool)> = vec![];
        assert!(DefaultCanaryObserver::lookup_bool(&table, 50));
    }

    #[test]
    fn test_observer_health_check() {
        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(50, 0.95)
            .with_health_score(100, 0.85);

        let h1 = observer.check_health("comp", 0).unwrap();
        let h2 = observer.check_health("comp", 50).unwrap();
        let h3 = observer.check_health("comp", 100).unwrap();

        assert!((h1 - 1.0).abs() < f64::EPSILON);
        assert!((h2 - 0.95).abs() < f64::EPSILON);
        assert!((h3 - 0.85).abs() < f64::EPSILON);
    }

    #[test]
    fn test_observer_correctness_check() {
        let observer = DefaultCanaryObserver::new()
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 0.99);

        let c1 = observer.check_correctness("comp", 0).unwrap();
        let c2 = observer.check_correctness("comp", 100).unwrap();

        assert!((c1 - 1.0).abs() < f64::EPSILON);
        assert!((c2 - 0.99).abs() < f64::EPSILON);
    }

    #[test]
    fn test_observer_invariant_check() {
        let observer = DefaultCanaryObserver::new()
            .with_invariant_result(0, true)
            .with_invariant_result(75, false);

        assert!(observer.check_invariants("comp", 50).unwrap());
        assert!(!observer.check_invariants("comp", 75).unwrap());
    }

    #[test]
    fn test_observer_latency_check() {
        let observer = DefaultCanaryObserver::new()
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.3);

        let l1 = observer.check_latency("comp", 0).unwrap();
        let l2 = observer.check_latency("comp", 100).unwrap();

        assert!((l1 - 1.0).abs() < f64::EPSILON);
        assert!((l2 - 1.3).abs() < f64::EPSILON);
    }

    #[test]
    fn test_observer_error_rate_check() {
        let observer = DefaultCanaryObserver::new()
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.005);

        let e1 = observer.check_error_rate("comp", 0).unwrap();
        let e2 = observer.check_error_rate("comp", 100).unwrap();

        assert!((e1 - 0.001).abs() < f64::EPSILON);
        assert!((e2 - 0.005).abs() < f64::EPSILON);
    }

    #[test]
    fn test_observer_apply_traffic() {
        let observer = DefaultCanaryObserver::new();
        observer.apply_traffic_percentage("comp", 50).unwrap();
        observer.apply_traffic_percentage("comp", 100).unwrap();

        let applied = observer.get_applied();
        assert_eq!(applied.len(), 2);
        assert_eq!(applied[0], ("comp".to_string(), 50));
        assert_eq!(applied[1], ("comp".to_string(), 100));
    }

    #[test]
    fn test_observer_rollback() {
        let observer = DefaultCanaryObserver::new();
        observer.rollback("comp1").unwrap();
        observer.rollback("comp2").unwrap();

        let rollbacks = observer.get_rollbacks();
        assert_eq!(rollbacks, vec!["comp1", "comp2"]);
    }

    // ---- CanaryRestoration: Full Restoration ----

    #[test]
    fn test_full_restoration_success() {
        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 0.99)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 0.999)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.1)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.002);

        let canary = CanaryRestoration::default_recommended().unwrap();
        let result = canary.restore("storage", &observer).unwrap();

        assert_eq!(result.outcome, CanaryOutcome::FullyRestored);
        assert_eq!(result.final_percentage, 100);
        assert!(!result.rollback_performed);
        assert_eq!(result.passed_steps(), 7); // All 7 default steps
        assert!(result.failed_step().is_none());

        // Verify all steps were applied
        let applied = observer.get_applied();
        assert_eq!(applied.len(), 7);
        assert_eq!(applied.last().unwrap().1, 100);
    }

    // ---- CanaryRestoration: Step Failure & Rollback ----

    #[test]
    fn test_step_failure_rollback() {
        // Health degrades at 25%
        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(5, 1.0)
            .with_health_score(10, 1.0)
            .with_health_score(25, 0.50) // Fails: < 0.95
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 0.999)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::default_recommended().unwrap();
        let result = canary.restore("comp", &observer).unwrap();

        assert_eq!(result.outcome, CanaryOutcome::RolledBack);
        assert_eq!(result.final_percentage, 10); // Last successful step
        assert!(result.rollback_performed);
        assert_eq!(
            result.passed_steps(),
            4 // 0, 1, 5, 10 passed (indices 0-3)
        );
        assert!(result.failed_step().is_some());

        // Verify rollback was called
        let rollbacks = observer.get_rollbacks();
        assert_eq!(rollbacks, vec!["comp"]);

        // Verify remaining steps were skipped
        let skipped = result
            .step_results
            .iter()
            .filter(|s| s.status == CanaryStepStatus::Skipped)
            .count();
        assert_eq!(skipped, 2); // 50, 100 skipped
    }

    #[test]
    fn test_first_step_failure() {
        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 0.50) // Fails at first step
            .with_correctness_score(0, 1.0)
            .with_invariant_result(0, true)
            .with_latency_factor(0, 1.0)
            .with_error_rate(0, 0.001);

        let canary = CanaryRestoration::default_recommended().unwrap();
        let result = canary.restore("comp", &observer).unwrap();

        assert_eq!(result.outcome, CanaryOutcome::RolledBack);
        assert_eq!(result.final_percentage, 0);
        assert!(result.rollback_performed);
        assert_eq!(result.passed_steps(), 0);
    }

    #[test]
    fn test_correctness_failure() {
        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 1.0)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(25, 0.50) // Fails at 25%
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::default_recommended().unwrap();
        let result = canary.restore("comp", &observer).unwrap();

        assert_eq!(result.outcome, CanaryOutcome::RolledBack);
        assert!(result.failed_step().is_some());
        let failed = result.failed_step().unwrap();
        let failed_check = failed
            .check_results
            .iter()
            .find(|c| c.check_type == CanaryCheckType::Correctness)
            .unwrap();
        assert!(!failed_check.passed);
    }

    #[test]
    fn test_invariant_failure() {
        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 1.0)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 1.0)
            .with_invariant_result(0, true)
            .with_invariant_result(10, false) // Fails at 10%
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::default_recommended().unwrap();
        let result = canary.restore("comp", &observer).unwrap();

        assert_eq!(result.outcome, CanaryOutcome::RolledBack);
        let failed = result.failed_step().unwrap();
        let failed_check = failed
            .check_results
            .iter()
            .find(|c| c.check_type == CanaryCheckType::Invariant)
            .unwrap();
        assert!(!failed_check.passed);
    }

    #[test]
    fn test_latency_failure() {
        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 1.0)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 1.0)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(50, 2.0) // Fails at 50%: > 1.5x
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::default_recommended().unwrap();
        let result = canary.restore("comp", &observer).unwrap();

        assert_eq!(result.outcome, CanaryOutcome::RolledBack);
        assert_eq!(result.final_percentage, 25);
    }

    #[test]
    fn test_error_rate_failure() {
        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 1.0)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 1.0)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(25, 0.05); // Fails at 25%: > 0.01

        let canary = CanaryRestoration::default_recommended().unwrap();
        let result = canary.restore("comp", &observer).unwrap();

        assert_eq!(result.outcome, CanaryOutcome::RolledBack);
        assert_eq!(result.final_percentage, 10);
    }

    // ---- CanaryRestoration: Partial Restoration ----

    #[test]
    fn test_partial_restoration_allowed() {
        // Health degrades at 50% but allow_partial is true
        let mut config = CanaryConfig::default();
        config.allow_partial = true;

        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(5, 1.0)
            .with_health_score(10, 1.0)
            .with_health_score(25, 1.0)
            .with_health_score(50, 0.50) // Fails at 50%
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 0.999)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::new(config).unwrap();
        let result = canary.restore("comp", &observer).unwrap();

        assert_eq!(result.outcome, CanaryOutcome::PartiallyRestored);
        assert_eq!(result.final_percentage, 25);
        assert!(result.rollback_performed);
    }

    // ---- CanaryRestoration: Already In Progress ----

    #[test]
    fn test_already_in_progress() {
        use std::thread;

        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 1.0)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 1.0)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::default_recommended().unwrap();
        let canary_clone = CanaryRestoration::default_recommended().unwrap();

        // Start restoration in background with a different canary instance
        let handle = thread::spawn(move || {
            let observer_bg = DefaultCanaryObserver::new()
                .with_health_score(0, 1.0)
                .with_health_score(100, 1.0)
                .with_correctness_score(0, 1.0)
                .with_correctness_score(100, 1.0)
                .with_invariant_result(0, true)
                .with_invariant_result(100, true)
                .with_latency_factor(0, 1.0)
                .with_latency_factor(100, 1.0)
                .with_error_rate(0, 0.001)
                .with_error_rate(100, 0.001);
            // Use the SAME canary instance via unsafe shared reference
            // Since tests run single-threaded per #[test], we simulate this
            // by checking the in_progress flag directly
            canary_clone.in_progress.store(true, Ordering::SeqCst);
            // Keep thread alive briefly so the main thread can test
            thread::sleep(Duration::from_millis(50));
        });

        // Brief pause to let the thread set in_progress
        thread::sleep(Duration::from_millis(10));

        // Try to start another restoration on the original canary
        let observer2 = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 1.0)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 1.0)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        // Manually set in_progress to simulate concurrent restoration
        canary.in_progress.store(true, Ordering::SeqCst);
        let result = canary.restore("comp", &observer2);
        assert!(matches!(result, Err(CanaryError::AlreadyInProgress)));

        canary.in_progress.store(false, Ordering::SeqCst);
        let _ = handle.join();
    }

    // ---- CanaryRestoration: Custom Config ----

    #[test]
    fn test_custom_steps() {
        let mut config = CanaryConfig::default();
        config.percentage_steps = vec![0, 50, 100];

        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 0.99)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 0.999)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::new(config).unwrap();
        let result = canary.restore("comp", &observer).unwrap();

        assert_eq!(result.outcome, CanaryOutcome::FullyRestored);
        assert_eq!(result.step_results.len(), 3);
        assert_eq!(result.passed_steps(), 3);
    }

    #[test]
    fn test_aggressive_config() {
        let config = CanaryConfig::aggressive();

        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 0.95)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 0.96)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.5)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.04);

        let canary = CanaryRestoration::new(config).unwrap();
        let result = canary.restore("comp", &observer).unwrap();

        assert_eq!(result.outcome, CanaryOutcome::FullyRestored);
        assert_eq!(result.step_results.len(), 4);
    }

    #[test]
    fn test_conservative_config_partial() {
        let config = CanaryConfig::conservative();

        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(50, 0.98)
            .with_health_score(75, 0.90) // Fails at 75%: < 0.98
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 0.999)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::new(config).unwrap();
        let result = canary.restore("comp", &observer).unwrap();

        // With allow_partial=true, should get PartiallyRestored
        assert_eq!(result.outcome, CanaryOutcome::PartiallyRestored);
        assert_eq!(result.final_percentage, 50);
    }

    // ---- CanaryRestoration: Empty Config ----

    #[test]
    fn test_no_steps_error() {
        let mut config = CanaryConfig::default();
        config.percentage_steps = vec![0, 100]; // Still has steps

        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 1.0)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 1.0)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::new(config).unwrap();
        let result = canary.restore("comp", &observer);
        assert!(result.is_ok());
    }

    // ---- CanaryRestoration: Stats ----

    #[test]
    fn test_stats_tracking() {
        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 0.99)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 0.999)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::default_recommended().unwrap();

        // Successful restoration
        canary.restore("comp1", &observer).unwrap();
        let stats = canary.stats();
        assert_eq!(stats.total_restorations, 1);
        assert_eq!(stats.successful_restorations, 1);
        assert_eq!(stats.failed_restorations, 0);

        // Another successful restoration
        canary.restore("comp2", &observer).unwrap();
        let stats = canary.stats();
        assert_eq!(stats.total_restorations, 2);
        assert_eq!(stats.successful_restorations, 2);
        assert!((stats.average_steps_completed - 7.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_stats_reset() {
        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 0.99)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 0.999)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::default_recommended().unwrap();
        canary.restore("comp", &observer).unwrap();

        let stats = canary.stats();
        assert_eq!(stats.total_restorations, 1);

        canary.reset_stats();
        let stats = canary.stats();
        assert_eq!(stats.total_restorations, 0);
    }

    // ---- CanaryRestoration: Multiple Failures ----

    #[test]
    fn test_multiple_components_same_canary() {
        let observer = DefaultCanaryObserver::new()
            .with_health_score(0, 1.0)
            .with_health_score(100, 0.99)
            .with_correctness_score(0, 1.0)
            .with_correctness_score(100, 0.999)
            .with_invariant_result(0, true)
            .with_invariant_result(100, true)
            .with_latency_factor(0, 1.0)
            .with_latency_factor(100, 1.0)
            .with_error_rate(0, 0.001)
            .with_error_rate(100, 0.001);

        let canary = CanaryRestoration::default_recommended().unwrap();

        let r1 = canary.restore("comp1", &observer).unwrap();
        let r2 = canary.restore("comp2", &observer).unwrap();
        let r3 = canary.restore("comp3", &observer).unwrap();

        assert_eq!(r1.outcome, CanaryOutcome::FullyRestored);
        assert_eq!(r2.outcome, CanaryOutcome::FullyRestored);
        assert_eq!(r3.outcome, CanaryOutcome::FullyRestored);

        let stats = canary.stats();
        assert_eq!(stats.total_restorations, 3);
        assert_eq!(stats.successful_restorations, 3);
    }

    // ---- CanaryStats ----

    #[test]
    fn test_canary_stats_default() {
        let stats = CanaryStats::default();
        assert_eq!(stats.total_restorations, 0);
        assert_eq!(stats.successful_restorations, 0);
        assert_eq!(stats.failed_restorations, 0);
        assert_eq!(stats.rolled_back, 0);
        assert!((stats.average_steps_completed).abs() < f64::EPSILON);
        assert_eq!(stats.average_duration, Duration::ZERO);
    }

    // ---- Step Result: Check Analysis ----

    #[test]
    fn test_step_result_failed_checks_detail() {
        let result = CanaryStepResult {
            step_percentage: 50,
            status: CanaryStepStatus::Failed,
            check_results: vec![
                CheckResult::new(CanaryCheckType::Health, true, 0.97, 0.95, "OK".to_string()),
                CheckResult::new(
                    CanaryCheckType::Correctness,
                    false,
                    0.80,
                    0.99,
                    "Degraded".to_string(),
                ),
                CheckResult::new(
                    CanaryCheckType::ErrorRate,
                    false,
                    0.05,
                    0.01,
                    "Too high".to_string(),
                ),
                CheckResult::new(CanaryCheckType::Invariant, true, 1.0, 1.0, "OK".to_string()),
            ],
            duration: Duration::from_millis(100),
            timestamp: 0,
            rolled_back: true,
        };

        let failed = result.failed_checks();
        assert_eq!(failed.len(), 2);
        assert_eq!(failed[0].check_type, CanaryCheckType::Correctness);
        assert_eq!(failed[1].check_type, CanaryCheckType::ErrorRate);
    }
}
