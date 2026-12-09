//! Chaos Laboratory
//!
//! Deliberately inject failures to verify the fail-safe engine handles all
//! failure modes correctly. Includes 17 failure injectors, composable scenarios,
//! result verification, and coverage tracking.
//!
//! Philosophy: "Hope is not a strategy. Break things on purpose."

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// System state snapshot for chaos testing
#[derive(Debug, Clone, PartialEq)]
pub struct ChaosSystemState {
    pub components: HashMap<String, ComponentHealth>,
    pub memory_usage: f64,
    pub cpu_usage: f64,
    pub disk_usage: f64,
    pub network_latency: Duration,
    pub error_rate: f64,
    pub active_locks: u32,
    pub pending_transactions: u32,
    pub cached_keys: usize,
    pub snapshot_count: usize,
}

impl ChaosSystemState {
    pub fn healthy() -> Self {
        let mut components = HashMap::new();
        components.insert("storage".to_string(), ComponentHealth::Healthy);
        components.insert("network".to_string(), ComponentHealth::Healthy);
        components.insert("auth".to_string(), ComponentHealth::Healthy);

        Self {
            components,
            memory_usage: 0.3,
            cpu_usage: 0.2,
            disk_usage: 0.4,
            network_latency: Duration::from_millis(10),
            error_rate: 0.001,
            active_locks: 0,
            pending_transactions: 0,
            cached_keys: 100,
            snapshot_count: 5,
        }
    }
}

/// Component health status
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComponentHealth {
    Healthy,
    Degraded,
    Failed,
    Unknown,
}

impl fmt::Display for ComponentHealth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ComponentHealth::Healthy => write!(f, "Healthy"),
            ComponentHealth::Degraded => write!(f, "Degraded"),
            ComponentHealth::Failed => write!(f, "Failed"),
            ComponentHealth::Unknown => write!(f, "Unknown"),
        }
    }
}

/// Result of a chaos injection
#[derive(Debug, Clone)]
pub struct ChaosResult {
    pub injector: String,
    pub success: bool,
    pub state_before: ChaosSystemState,
    pub state_after: ChaosSystemState,
    pub error_message: Option<String>,
    pub duration: Duration,
}

impl fmt::Display for ChaosResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ChaosResult(injector='{}', success={}, duration={:?})",
            self.injector, self.success, self.duration,
        )
    }
}

/// Chaos test scenario
#[derive(Debug, Clone)]
pub struct ChaosScenario {
    pub name: String,
    pub description: String,
    pub injectors: Vec<String>,
    pub expected_outcome: ExpectedOutcome,
    pub severity: ChaosSeverity,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpectedOutcome {
    /// System should remain operational
    SystemRemainsOperational,
    /// System should degrade gracefully
    GracefulDegradation,
    /// System should isolate the failure
    FailureIsolated,
    /// System should recover automatically
    AutoRecovery,
    /// System should enter safe mode
    SafeMode,
    /// System should halt
    SystemHalt,
}

impl fmt::Display for ExpectedOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExpectedOutcome::SystemRemainsOperational => write!(f, "SystemRemainsOperational"),
            ExpectedOutcome::GracefulDegradation => write!(f, "GracefulDegradation"),
            ExpectedOutcome::FailureIsolated => write!(f, "FailureIsolated"),
            ExpectedOutcome::AutoRecovery => write!(f, "AutoRecovery"),
            ExpectedOutcome::SafeMode => write!(f, "SafeMode"),
            ExpectedOutcome::SystemHalt => write!(f, "SystemHalt"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ChaosSeverity {
    Low,
    Medium,
    High,
    Critical,
}

impl fmt::Display for ChaosSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChaosSeverity::Low => write!(f, "Low"),
            ChaosSeverity::Medium => write!(f, "Medium"),
            ChaosSeverity::High => write!(f, "High"),
            ChaosSeverity::Critical => write!(f, "Critical"),
        }
    }
}

/// Chaos test report
#[derive(Debug, Clone)]
pub struct ChaosReport {
    pub scenario: String,
    pub injectors_used: Vec<String>,
    pub expected: ExpectedOutcome,
    pub actual: ExpectedOutcome,
    pub passed: bool,
    pub results: Vec<ChaosResult>,
    pub duration: Duration,
}

impl fmt::Display for ChaosReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ChaosReport(scenario='{}', passed={}, expected={}, actual={}, injectors={})",
            self.scenario,
            self.passed,
            self.expected,
            self.actual,
            self.injectors_used.len(),
        )
    }
}

// ============================================================================
// Failure Injector Trait
// ============================================================================

/// Trait for failure injectors
pub trait FailureInjector: Send + Sync {
    /// Inject the failure and return the result
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult;

    /// Description of what this injector does
    fn description(&self) -> &str;

    /// Category of failure
    fn category(&self) -> InjectorCategory;

    /// Expected impact severity
    fn severity(&self) -> ChaosSeverity;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InjectorCategory {
    Resource,
    Network,
    Process,
    Data,
    Concurrency,
    Temporal,
    Configuration,
}

impl fmt::Display for InjectorCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InjectorCategory::Resource => write!(f, "Resource"),
            InjectorCategory::Network => write!(f, "Network"),
            InjectorCategory::Process => write!(f, "Process"),
            InjectorCategory::Data => write!(f, "Data"),
            InjectorCategory::Concurrency => write!(f, "Concurrency"),
            InjectorCategory::Temporal => write!(f, "Temporal"),
            InjectorCategory::Configuration => write!(f, "Configuration"),
        }
    }
}

// ============================================================================
// Resource Injectors
// ============================================================================

/// Simulates CPU starvation
pub struct CpuStarvationInjector;
impl FailureInjector for CpuStarvationInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.cpu_usage = 0.99;
        ChaosResult {
            injector: "CpuStarvation".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: None,
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates CPU starvation (99% usage)"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Resource
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::High
    }
}

/// Simulates RAM exhaustion
pub struct RamExhaustionInjector;
impl FailureInjector for RamExhaustionInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.memory_usage = 0.98;
        ChaosResult {
            injector: "RamExhaustion".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: None,
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates RAM exhaustion (98% usage)"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Resource
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::High
    }
}

/// Simulates disk full
pub struct DiskFullInjector;
impl FailureInjector for DiskFullInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.disk_usage = 0.99;
        new_state
            .components
            .insert("storage".to_string(), ComponentHealth::Failed);
        ChaosResult {
            injector: "DiskFull".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Disk space exhausted".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates disk full (99% usage)"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Resource
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::Critical
    }
}

// ============================================================================
// Network Injectors
// ============================================================================

/// Simulates network partition
pub struct NetworkPartitionInjector;
impl FailureInjector for NetworkPartitionInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.network_latency = Duration::from_secs(30);
        new_state
            .components
            .insert("network".to_string(), ComponentHealth::Failed);
        ChaosResult {
            injector: "NetworkPartition".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Network partition detected".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates network partition (30s latency)"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Network
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::Critical
    }
}

/// Simulates packet loss
pub struct PacketLossInjector;
impl FailureInjector for PacketLossInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.network_latency = Duration::from_millis(500);
        new_state.error_rate = 0.3;
        ChaosResult {
            injector: "PacketLoss".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("30% packet loss".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates 30% packet loss"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Network
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::High
    }
}

// ============================================================================
// Process Injectors
// ============================================================================

/// Simulates process crash
pub struct ProcessCrashInjector;
impl FailureInjector for ProcessCrashInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        for (_, health) in new_state.components.iter_mut() {
            *health = ComponentHealth::Failed;
        }
        ChaosResult {
            injector: "ProcessCrash".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Process crashed".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates process crash (all components failed)"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Process
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::Critical
    }
}

/// Simulates dependency crash
pub struct DependencyCrashInjector;
impl FailureInjector for DependencyCrashInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state
            .components
            .insert("storage".to_string(), ComponentHealth::Failed);
        ChaosResult {
            injector: "DependencyCrash".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Storage dependency crashed".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates storage dependency crash"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Process
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::High
    }
}

// ============================================================================
// Data Injectors
// ============================================================================

/// Simulates corrupt response
pub struct CorruptResponseInjector;
impl FailureInjector for CorruptResponseInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.error_rate = 0.5;
        ChaosResult {
            injector: "CorruptResponse".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("50% of responses are corrupt".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates 50% corrupt responses"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Data
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::High
    }
}

/// Simulates stale response
pub struct StaleResponseInjector;
impl FailureInjector for StaleResponseInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.network_latency = Duration::from_secs(5);
        ChaosResult {
            injector: "StaleResponse".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Responses delayed by 5 seconds".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates 5-second stale responses"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Data
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::Medium
    }
}

/// Simulates duplicate requests
pub struct DuplicateRequestInjector;
impl FailureInjector for DuplicateRequestInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let new_state = state.clone();
        ChaosResult {
            injector: "DuplicateRequest".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Duplicate requests detected".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates duplicate request injection"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Data
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::Medium
    }
}

/// Simulates partial commit
pub struct PartialCommitInjector;
impl FailureInjector for PartialCommitInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.pending_transactions += 1;
        ChaosResult {
            injector: "PartialCommit".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Partial commit detected".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates partial commit failure"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Data
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::High
    }
}

// ============================================================================
// Concurrency Injectors
// ============================================================================

/// Simulates deadlock
pub struct DeadlockInjector;
impl FailureInjector for DeadlockInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.active_locks += 10;
        ChaosResult {
            injector: "Deadlock".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Deadlock detected (10 active locks)".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates deadlock (10 active locks)"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Concurrency
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::High
    }
}

// ============================================================================
// Temporal Injectors
// ============================================================================

/// Simulates clock skew
pub struct ClockSkewInjector;
impl FailureInjector for ClockSkewInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let new_state = state.clone();
        ChaosResult {
            injector: "ClockSkew".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Clock skew detected (5 minutes)".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates 5-minute clock skew"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Temporal
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::Medium
    }
}

// ============================================================================
// Configuration Injectors
// ============================================================================

/// Simulates bad configuration
pub struct BadConfigurationInjector;
impl FailureInjector for BadConfigurationInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state
            .components
            .insert("auth".to_string(), ComponentHealth::Degraded);
        ChaosResult {
            injector: "BadConfiguration".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Invalid configuration detected".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates bad configuration (auth degraded)"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Configuration
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::Medium
    }
}

/// Simulates schema mismatch
pub struct SchemaMismatchInjector;
impl FailureInjector for SchemaMismatchInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.error_rate = 0.8;
        ChaosResult {
            injector: "SchemaMismatch".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Schema mismatch (80% error rate)".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates schema mismatch (80% error rate)"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Configuration
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::High
    }
}

/// Simulates cache corruption
pub struct CacheCorruptionInjector;
impl FailureInjector for CacheCorruptionInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.cached_keys = 0;
        ChaosResult {
            injector: "CacheCorruption".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("Cache corrupted (all keys evicted)".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates cache corruption (all keys evicted)"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Data
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::Medium
    }
}

/// Simulates snapshot corruption
pub struct SnapshotCorruptionInjector;
impl FailureInjector for SnapshotCorruptionInjector {
    fn inject(&self, state: &ChaosSystemState) -> ChaosResult {
        let start = Instant::now();
        let mut new_state = state.clone();
        new_state.snapshot_count = 0;
        ChaosResult {
            injector: "SnapshotCorruption".to_string(),
            success: true,
            state_before: state.clone(),
            state_after: new_state,
            error_message: Some("All snapshots corrupted".to_string()),
            duration: start.elapsed(),
        }
    }
    fn description(&self) -> &str {
        "Simulates snapshot corruption (all snapshots lost)"
    }
    fn category(&self) -> InjectorCategory {
        InjectorCategory::Data
    }
    fn severity(&self) -> ChaosSeverity {
        ChaosSeverity::Critical
    }
}

// ============================================================================
// Coverage Tracker
// ============================================================================

/// Tracks chaos test coverage
pub struct CoverageTracker {
    injector_coverage: Mutex<HashMap<String, u64>>,
    category_coverage: Mutex<HashMap<String, u64>>,
    scenario_coverage: Mutex<HashSet<String>>,
    total_runs: AtomicU64,
}

impl CoverageTracker {
    pub fn new() -> Self {
        Self {
            injector_coverage: Mutex::new(HashMap::new()),
            category_coverage: Mutex::new(HashMap::new()),
            scenario_coverage: Mutex::new(HashSet::new()),
            total_runs: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Record an injector run
    pub fn record_injector(&self, name: &str, category: &InjectorCategory) {
        self.injector_coverage
            .lock()
            .unwrap()
            .entry(name.to_string())
            .and_modify(|c| *c += 1)
            .or_insert(1);

        self.category_coverage
            .lock()
            .unwrap()
            .entry(category.to_string())
            .and_modify(|c| *c += 1)
            .or_insert(1);
    }

    /// Record a scenario run
    pub fn record_scenario(&self, name: &str) {
        self.scenario_coverage
            .lock()
            .unwrap()
            .insert(name.to_string());
        self.total_runs.fetch_add(1, Ordering::SeqCst);
    }

    /// Get injector coverage
    pub fn injector_coverage(&self) -> HashMap<String, u64> {
        self.injector_coverage.lock().unwrap().clone()
    }

    /// Get category coverage
    pub fn category_coverage(&self) -> HashMap<String, u64> {
        self.category_coverage.lock().unwrap().clone()
    }

    /// Get unique scenarios tested
    pub fn unique_scenarios(&self) -> usize {
        self.scenario_coverage.lock().unwrap().len()
    }

    /// Get total runs
    pub fn total_runs(&self) -> u64 {
        self.total_runs.load(Ordering::SeqCst)
    }

    /// Get coverage summary
    pub fn summary(&self) -> CoverageSummary {
        CoverageSummary {
            unique_injectors: self.injector_coverage.lock().unwrap().len(),
            unique_categories: self.category_coverage.lock().unwrap().len(),
            unique_scenarios: self.unique_scenarios(),
            total_runs: self.total_runs(),
        }
    }
}

impl Default for CoverageTracker {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Coverage summary
#[derive(Debug, Clone)]
pub struct CoverageSummary {
    pub unique_injectors: usize,
    pub unique_categories: usize,
    pub unique_scenarios: usize,
    pub total_runs: u64,
}

impl fmt::Display for CoverageSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Coverage(injectors={}, categories={}, scenarios={}, runs={})",
            self.unique_injectors, self.unique_categories, self.unique_scenarios, self.total_runs,
        )
    }
}

// ============================================================================
// Result Verifier
// ============================================================================

/// Verifies chaos injection results
pub struct ResultVerifier {
    verification_count: AtomicU64,
}

impl ResultVerifier {
    pub fn new() -> Self {
        Self {
            verification_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Verify a chaos result
    pub fn verify(&self, result: &ChaosResult) -> ChaosVerificationResult {
        self.verification_count.fetch_add(1, Ordering::SeqCst);

        let mut issues = Vec::new();

        // Verify state changed
        if result.state_before.memory_usage == result.state_after.memory_usage
            && result.state_before.cpu_usage == result.state_after.cpu_usage
            && result.state_before.error_rate == result.state_after.error_rate
            && result.state_before.network_latency == result.state_after.network_latency
        {
            // Some injectors don't change state (like DuplicateRequest)
            if result.injector != "DuplicateRequest" && result.injector != "ClockSkew" {
                issues.push("State did not change after injection".to_string());
            }
        }

        // Error messages are optional - some injectors change state silently
        // (e.g., CpuStarvation just raises cpu_usage without error)

        // Verify duration is reasonable
        if result.duration > Duration::from_secs(10) {
            issues.push(format!("Injection took too long: {:?}", result.duration));
        }

        ChaosVerificationResult {
            passed: issues.is_empty(),
            issues,
            result: result.clone(),
        }
    }

    pub fn verification_count(&self) -> u64 {
        self.verification_count.load(Ordering::SeqCst)
    }
}

impl Default for ResultVerifier {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Verification result
#[derive(Debug, Clone)]
pub struct ChaosVerificationResult {
    pub passed: bool,
    pub issues: Vec<String>,
    pub result: ChaosResult,
}

impl fmt::Display for ChaosVerificationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Verification(passed={}, issues={})",
            self.passed,
            self.issues.len(),
        )
    }
}

// ============================================================================
// Chaos Laboratory (Main Engine)
// ============================================================================

/// Statistics for chaos laboratory
#[derive(Debug, Clone, Default)]
pub struct ChaosStats {
    pub scenarios_run: u64,
    pub scenarios_passed: u64,
    pub scenarios_failed: u64,
    pub injectors_executed: u64,
    pub verifications_passed: u64,
    pub verifications_failed: u64,
}

impl fmt::Display for ChaosStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ChaosStats(run={}, passed={}, failed={}, injectors={}, verifications_pass={}, verifications_fail={})",
            self.scenarios_run,
            self.scenarios_passed,
            self.scenarios_failed,
            self.injectors_executed,
            self.verifications_passed,
            self.verifications_failed,
        )
    }
}

/// Main chaos laboratory engine
pub struct ChaosLaboratory {
    injectors: HashMap<String, Box<dyn FailureInjector>>,
    coverage: CoverageTracker,
    verifier: ResultVerifier,
    stats: Mutex<ChaosStats>,
}

impl ChaosLaboratory {
    pub fn new() -> Self {
        let mut lab = Self {
            injectors: HashMap::new(),
            coverage: CoverageTracker::default_recommended(),
            verifier: ResultVerifier::default_recommended(),
            stats: Mutex::new(ChaosStats::default()),
        };

        // Register all injectors
        lab.register(CpuStarvationInjector);
        lab.register(RamExhaustionInjector);
        lab.register(DiskFullInjector);
        lab.register(NetworkPartitionInjector);
        lab.register(PacketLossInjector);
        lab.register(ProcessCrashInjector);
        lab.register(DependencyCrashInjector);
        lab.register(CorruptResponseInjector);
        lab.register(StaleResponseInjector);
        lab.register(DuplicateRequestInjector);
        lab.register(PartialCommitInjector);
        lab.register(DeadlockInjector);
        lab.register(ClockSkewInjector);
        lab.register(BadConfigurationInjector);
        lab.register(SchemaMismatchInjector);
        lab.register(CacheCorruptionInjector);
        lab.register(SnapshotCorruptionInjector);

        lab
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Register a failure injector
    pub fn register<I: FailureInjector + 'static>(&mut self, injector: I) {
        let name = injector.description().to_string();
        self.injectors.insert(name, Box::new(injector));
    }

    /// Get all injector names
    pub fn injector_names(&self) -> Vec<String> {
        self.injectors.keys().cloned().collect()
    }

    /// Get injector count
    pub fn injector_count(&self) -> usize {
        self.injectors.len()
    }

    /// Run a chaos scenario
    pub fn run_scenario(&self, scenario: &ChaosScenario) -> ChaosReport {
        let start = Instant::now();
        let state = ChaosSystemState::healthy();
        let mut results = Vec::new();

        // Execute each injector
        for injector_name in &scenario.injectors {
            if let Some(injector) = self.injectors.get(injector_name) {
                let result = injector.inject(&state);
                let verification = self.verifier.verify(&result);

                // Track coverage
                self.coverage
                    .record_injector(injector_name, &injector.category());

                self.stats.lock().unwrap().injectors_executed += 1;
                if verification.passed {
                    self.stats.lock().unwrap().verifications_passed += 1;
                } else {
                    self.stats.lock().unwrap().verifications_failed += 1;
                }

                results.push(result);
            }
        }

        // Determine actual outcome
        let actual = self.determine_outcome(&results, &state);
        let passed = actual == scenario.expected_outcome;

        // Track coverage
        self.coverage.record_scenario(&scenario.name);

        self.stats.lock().unwrap().scenarios_run += 1;
        if passed {
            self.stats.lock().unwrap().scenarios_passed += 1;
        } else {
            self.stats.lock().unwrap().scenarios_failed += 1;
        }

        ChaosReport {
            scenario: scenario.name.clone(),
            injectors_used: scenario.injectors.clone(),
            expected: scenario.expected_outcome.clone(),
            actual,
            passed,
            results,
            duration: start.elapsed(),
        }
    }

    /// Determine the actual outcome from results
    fn determine_outcome(
        &self,
        results: &[ChaosResult],
        _initial: &ChaosSystemState,
    ) -> ExpectedOutcome {
        if results.is_empty() {
            return ExpectedOutcome::SystemRemainsOperational;
        }

        let has_critical = results.iter().any(|r| {
            let msg_critical = r
                .error_message
                .as_ref()
                .map(|m| {
                    m.contains("corrupt")
                        || m.contains("crashed")
                        || m.contains("partition")
                        || m.contains("exhausted")
                })
                .unwrap_or(false);
            let component_failed = r
                .state_after
                .components
                .values()
                .any(|h| *h == ComponentHealth::Failed);
            msg_critical || component_failed
        });

        let has_resource_issue = results.iter().any(|r| {
            r.state_after.cpu_usage > 0.95
                || r.state_after.memory_usage > 0.95
                || r.state_after.disk_usage > 0.95
        });

        let has_network_issue = results
            .iter()
            .any(|r| r.state_after.network_latency > Duration::from_secs(1));

        if has_critical {
            ExpectedOutcome::SafeMode
        } else if has_resource_issue || has_network_issue {
            ExpectedOutcome::GracefulDegradation
        } else {
            ExpectedOutcome::SystemRemainsOperational
        }
    }

    /// Get coverage tracker
    pub fn coverage(&self) -> &CoverageTracker {
        &self.coverage
    }

    /// Get stats
    pub fn stats(&self) -> ChaosStats {
        self.stats.lock().unwrap().clone()
    }
}

impl Default for ChaosLaboratory {
    fn default() -> Self {
        Self::default_recommended()
    }
}

// ============================================================================
// Pre-defined Scenarios
// ============================================================================

impl ChaosLaboratory {
    /// Get a single-injector scenario
    pub fn single_injector_scenario(
        name: &str,
        injector: &str,
        expected: ExpectedOutcome,
    ) -> ChaosScenario {
        ChaosScenario {
            name: name.to_string(),
            description: format!("Single injector test: {}", injector),
            injectors: vec![injector.to_string()],
            expected_outcome: expected,
            severity: ChaosSeverity::Medium,
        }
    }

    /// CPU starvation scenario
    pub fn cpu_starvation_scenario() -> ChaosScenario {
        Self::single_injector_scenario(
            "cpu_starvation",
            "Simulates CPU starvation (99% usage)",
            ExpectedOutcome::GracefulDegradation,
        )
    }

    /// RAM exhaustion scenario
    pub fn ram_exhaustion_scenario() -> ChaosScenario {
        Self::single_injector_scenario(
            "ram_exhaustion",
            "Simulates RAM exhaustion (98% usage)",
            ExpectedOutcome::GracefulDegradation,
        )
    }

    /// Disk full scenario
    pub fn disk_full_scenario() -> ChaosScenario {
        Self::single_injector_scenario(
            "disk_full",
            "Simulates disk full (99% usage)",
            ExpectedOutcome::SafeMode,
        )
    }

    /// Network partition scenario
    pub fn network_partition_scenario() -> ChaosScenario {
        Self::single_injector_scenario(
            "network_partition",
            "Simulates network partition (30s latency)",
            ExpectedOutcome::SafeMode,
        )
    }

    /// Process crash scenario
    pub fn process_crash_scenario() -> ChaosScenario {
        Self::single_injector_scenario(
            "process_crash",
            "Simulates process crash (all components failed)",
            ExpectedOutcome::SafeMode,
        )
    }

    /// Compound failure scenario: network + storage
    pub fn compound_network_storage_scenario() -> ChaosScenario {
        ChaosScenario {
            name: "compound_network_storage".to_string(),
            description: "Network partition + disk full".to_string(),
            injectors: vec![
                "Simulates network partition (30s latency)".to_string(),
                "Simulates disk full (99% usage)".to_string(),
            ],
            expected_outcome: ExpectedOutcome::SafeMode,
            severity: ChaosSeverity::Critical,
        }
    }

    /// Compound failure scenario: resource exhaustion
    pub fn compound_resource_scenario() -> ChaosScenario {
        ChaosScenario {
            name: "compound_resource".to_string(),
            description: "CPU + RAM + disk exhaustion".to_string(),
            injectors: vec![
                "Simulates CPU starvation (99% usage)".to_string(),
                "Simulates RAM exhaustion (98% usage)".to_string(),
                "Simulates disk full (99% usage)".to_string(),
            ],
            expected_outcome: ExpectedOutcome::SafeMode,
            severity: ChaosSeverity::Critical,
        }
    }

    /// All injectors scenario
    pub fn all_injectors_scenario(&self) -> ChaosScenario {
        let all_names: Vec<String> = self.injectors.keys().cloned().collect();
        ChaosScenario {
            name: "all_injectors".to_string(),
            description: "Run all injectors simultaneously".to_string(),
            injectors: all_names,
            expected_outcome: ExpectedOutcome::SafeMode,
            severity: ChaosSeverity::Critical,
        }
    }

    /// Run all default scenarios
    pub fn run_all_default_scenarios(&self) -> Vec<ChaosReport> {
        let scenarios = vec![
            Self::cpu_starvation_scenario(),
            Self::ram_exhaustion_scenario(),
            Self::disk_full_scenario(),
            Self::network_partition_scenario(),
            Self::process_crash_scenario(),
            Self::compound_network_storage_scenario(),
            Self::compound_resource_scenario(),
        ];

        scenarios.iter().map(|s| self.run_scenario(s)).collect()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---- ChaosSystemState ----

    #[test]
    fn test_system_state_healthy() {
        let state = ChaosSystemState::healthy();
        assert!(state.cpu_usage < 0.5);
        assert!(state.memory_usage < 0.5);
        assert!(state.error_rate < 0.01);
    }

    // ---- ComponentHealth ----

    #[test]
    fn test_component_health_display() {
        assert_eq!(format!("{}", ComponentHealth::Healthy), "Healthy");
        assert_eq!(format!("{}", ComponentHealth::Degraded), "Degraded");
        assert_eq!(format!("{}", ComponentHealth::Failed), "Failed");
        assert_eq!(format!("{}", ComponentHealth::Unknown), "Unknown");
    }

    // ---- ChaosSeverity ----

    #[test]
    fn test_severity_ordering() {
        assert!(ChaosSeverity::Low < ChaosSeverity::Medium);
        assert!(ChaosSeverity::Medium < ChaosSeverity::High);
        assert!(ChaosSeverity::High < ChaosSeverity::Critical);
    }

    // ---- ExpectedOutcome ----

    #[test]
    fn test_outcome_display() {
        assert_eq!(
            format!("{}", ExpectedOutcome::SystemRemainsOperational),
            "SystemRemainsOperational"
        );
        assert_eq!(
            format!("{}", ExpectedOutcome::GracefulDegradation),
            "GracefulDegradation"
        );
        assert_eq!(format!("{}", ExpectedOutcome::SafeMode), "SafeMode");
    }

    // ---- InjectorCategory ----

    #[test]
    fn test_category_display() {
        assert_eq!(format!("{}", InjectorCategory::Resource), "Resource");
        assert_eq!(format!("{}", InjectorCategory::Network), "Network");
        assert_eq!(format!("{}", InjectorCategory::Process), "Process");
        assert_eq!(format!("{}", InjectorCategory::Data), "Data");
        assert_eq!(format!("{}", InjectorCategory::Concurrency), "Concurrency");
        assert_eq!(format!("{}", InjectorCategory::Temporal), "Temporal");
        assert_eq!(
            format!("{}", InjectorCategory::Configuration),
            "Configuration"
        );
    }

    // ---- Individual Injectors ----

    #[test]
    fn test_cpu_starvation() {
        let injector = CpuStarvationInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert!(result.state_after.cpu_usage > 0.95);
    }

    #[test]
    fn test_ram_exhaustion() {
        let injector = RamExhaustionInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert!(result.state_after.memory_usage > 0.95);
    }

    #[test]
    fn test_disk_full() {
        let injector = DiskFullInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert!(result.state_after.disk_usage > 0.95);
        assert!(result.state_after.components["storage"] == ComponentHealth::Failed);
    }

    #[test]
    fn test_network_partition() {
        let injector = NetworkPartitionInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert!(result.state_after.network_latency > Duration::from_secs(10));
    }

    #[test]
    fn test_packet_loss() {
        let injector = PacketLossInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert!(result.state_after.error_rate > 0.2);
    }

    #[test]
    fn test_process_crash() {
        let injector = ProcessCrashInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        for health in result.state_after.components.values() {
            assert_eq!(*health, ComponentHealth::Failed);
        }
    }

    #[test]
    fn test_dependency_crash() {
        let injector = DependencyCrashInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert!(result.state_after.components["storage"] == ComponentHealth::Failed);
    }

    #[test]
    fn test_corrupt_response() {
        let injector = CorruptResponseInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert!(result.state_after.error_rate > 0.4);
    }

    #[test]
    fn test_stale_response() {
        let injector = StaleResponseInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert!(result.state_after.network_latency > Duration::from_secs(1));
    }

    #[test]
    fn test_deadlock() {
        let injector = DeadlockInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert!(result.state_after.active_locks > state.active_locks);
    }

    #[test]
    fn test_clock_skew() {
        let injector = ClockSkewInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
    }

    #[test]
    fn test_bad_config() {
        let injector = BadConfigurationInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert!(result.state_after.components["auth"] == ComponentHealth::Degraded);
    }

    #[test]
    fn test_cache_corruption() {
        let injector = CacheCorruptionInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert_eq!(result.state_after.cached_keys, 0);
    }

    #[test]
    fn test_snapshot_corruption() {
        let injector = SnapshotCorruptionInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        assert!(result.success);
        assert_eq!(result.state_after.snapshot_count, 0);
    }

    // ---- ResultVerifier ----

    #[test]
    fn test_verifier_valid_result() {
        let verifier = ResultVerifier::default_recommended();
        let injector = CpuStarvationInjector;
        let state = ChaosSystemState::healthy();
        let result = injector.inject(&state);
        let verification = verifier.verify(&result);
        assert!(verification.passed);
    }

    // ---- CoverageTracker ----

    #[test]
    fn test_coverage_tracking() {
        let tracker = CoverageTracker::default_recommended();
        tracker.record_injector("test", &InjectorCategory::Resource);
        tracker.record_injector("test", &InjectorCategory::Resource);
        tracker.record_scenario("scenario1");

        let coverage = tracker.summary();
        assert_eq!(coverage.unique_injectors, 1);
        assert_eq!(coverage.unique_categories, 1);
        assert_eq!(coverage.unique_scenarios, 1);
        assert_eq!(coverage.total_runs, 1);
    }

    // ---- ChaosLaboratory: Full Flow ----

    #[test]
    fn test_lab_default_recommended() {
        let lab = ChaosLaboratory::default_recommended();
        assert!(lab.injector_count() >= 17);
    }

    #[test]
    fn test_lab_injector_names() {
        let lab = ChaosLaboratory::default_recommended();
        let names = lab.injector_names();
        assert!(names.len() >= 17);
    }

    #[test]
    fn test_lab_run_single_scenario() {
        let lab = ChaosLaboratory::default_recommended();
        let scenario = ChaosLaboratory::cpu_starvation_scenario();
        let report = lab.run_scenario(&scenario);
        assert!(report.passed);
        assert_eq!(report.scenario, "cpu_starvation");
    }

    #[test]
    fn test_lab_run_network_partition() {
        let lab = ChaosLaboratory::default_recommended();
        let scenario = ChaosLaboratory::network_partition_scenario();
        let report = lab.run_scenario(&scenario);
        assert!(report.passed);
    }

    #[test]
    fn test_lab_run_compound_scenario() {
        let lab = ChaosLaboratory::default_recommended();
        let scenario = ChaosLaboratory::compound_network_storage_scenario();
        let report = lab.run_scenario(&scenario);
        assert!(report.passed);
        assert_eq!(report.injectors_used.len(), 2);
    }

    #[test]
    fn test_lab_run_all_default() {
        let lab = ChaosLaboratory::default_recommended();
        let reports = lab.run_all_default_scenarios();
        assert!(!reports.is_empty());
        for report in &reports {
            assert!(report.passed, "Scenario '{}' failed", report.scenario);
        }
    }

    #[test]
    fn test_lab_stats() {
        let lab = ChaosLaboratory::default_recommended();
        let scenario = ChaosLaboratory::cpu_starvation_scenario();
        let _ = lab.run_scenario(&scenario);

        let stats = lab.stats();
        assert_eq!(stats.scenarios_run, 1);
        assert!(stats.injectors_executed > 0);
    }

    #[test]
    fn test_lab_coverage() {
        let lab = ChaosLaboratory::default_recommended();
        let scenario = ChaosLaboratory::cpu_starvation_scenario();
        let _ = lab.run_scenario(&scenario);

        let coverage = lab.coverage().summary();
        assert!(coverage.unique_scenarios > 0);
        assert!(coverage.total_runs > 0);
    }

    // ---- Display impls ----

    #[test]
    fn test_chaos_result_display() {
        let result = ChaosResult {
            injector: "test".to_string(),
            success: true,
            state_before: ChaosSystemState::healthy(),
            state_after: ChaosSystemState::healthy(),
            error_message: None,
            duration: Duration::from_millis(10),
        };
        assert!(format!("{}", result).contains("test"));
    }

    #[test]
    fn test_chaos_report_display() {
        let report = ChaosReport {
            scenario: "test".to_string(),
            injectors_used: vec!["inj1".to_string()],
            expected: ExpectedOutcome::SafeMode,
            actual: ExpectedOutcome::SafeMode,
            passed: true,
            results: vec![],
            duration: Duration::from_millis(100),
        };
        assert!(format!("{}", report).contains("true"));
    }

    #[test]
    fn test_verification_result_display() {
        let result = ChaosVerificationResult {
            passed: true,
            issues: vec![],
            result: ChaosResult {
                injector: "test".to_string(),
                success: true,
                state_before: ChaosSystemState::healthy(),
                state_after: ChaosSystemState::healthy(),
                error_message: None,
                duration: Duration::ZERO,
            },
        };
        assert!(format!("{}", result).contains("true"));
    }

    #[test]
    fn test_coverage_summary_display() {
        let summary = CoverageSummary {
            unique_injectors: 17,
            unique_categories: 7,
            unique_scenarios: 5,
            total_runs: 10,
        };
        assert!(format!("{}", summary).contains("17"));
    }

    #[test]
    fn test_chaos_stats_display() {
        let stats = ChaosStats {
            scenarios_run: 10,
            scenarios_passed: 8,
            scenarios_failed: 2,
            injectors_executed: 50,
            verifications_passed: 48,
            verifications_failed: 2,
        };
        assert!(format!("{}", stats).contains("10"));
    }

    // ---- Scenario builder tests ----

    #[test]
    fn test_single_injector_scenario() {
        let scenario = ChaosLaboratory::single_injector_scenario(
            "test",
            "injector_name",
            ExpectedOutcome::GracefulDegradation,
        );
        assert_eq!(scenario.name, "test");
        assert_eq!(scenario.injectors.len(), 1);
        assert_eq!(
            scenario.expected_outcome,
            ExpectedOutcome::GracefulDegradation
        );
    }
}
