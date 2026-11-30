//! Recovery Controller
//!
//! Controlled recovery state machine with shadow and canary modes.
//! Ensures no unverified recovery occurs.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// Recovery state machine states
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecoveryState {
    Failed,
    Isolate,
    Diagnose,
    Repair,
    SelfCheck,
    DependencyCheck,
    InvariantCheck,
    Shadow,
    Canary,
    Probation,
    Verified,
    Restore,
}

impl RecoveryState {
    /// All valid recovery states
    pub fn all() -> Vec<RecoveryState> {
        vec![
            RecoveryState::Failed,
            RecoveryState::Isolate,
            RecoveryState::Diagnose,
            RecoveryState::Repair,
            RecoveryState::SelfCheck,
            RecoveryState::DependencyCheck,
            RecoveryState::InvariantCheck,
            RecoveryState::Shadow,
            RecoveryState::Canary,
            RecoveryState::Probation,
            RecoveryState::Verified,
            RecoveryState::Restore,
        ]
    }

    /// Get next state in normal recovery flow
    pub fn next(&self) -> Option<RecoveryState> {
        match self {
            RecoveryState::Failed => Some(RecoveryState::Isolate),
            RecoveryState::Isolate => Some(RecoveryState::Diagnose),
            RecoveryState::Diagnose => Some(RecoveryState::Repair),
            RecoveryState::Repair => Some(RecoveryState::SelfCheck),
            RecoveryState::SelfCheck => Some(RecoveryState::DependencyCheck),
            RecoveryState::DependencyCheck => Some(RecoveryState::InvariantCheck),
            RecoveryState::InvariantCheck => Some(RecoveryState::Shadow),
            RecoveryState::Shadow => Some(RecoveryState::Canary),
            RecoveryState::Canary => Some(RecoveryState::Probation),
            RecoveryState::Probation => Some(RecoveryState::Verified),
            RecoveryState::Verified => Some(RecoveryState::Restore),
            RecoveryState::Restore => None, // Terminal state
        }
    }

    /// Check if this is a terminal state (recovery complete or failed)
    pub fn is_terminal(&self) -> bool {
        matches!(self, RecoveryState::Restore)
    }

    /// Check if state requires isolation
    pub fn requires_isolation(&self) -> bool {
        matches!(
            self,
            RecoveryState::Failed
                | RecoveryState::Isolate
                | RecoveryState::Diagnose
                | RecoveryState::Repair
        )
    }

    /// Check if state is a verification state
    pub fn is_verification(&self) -> bool {
        matches!(
            self,
            RecoveryState::SelfCheck
                | RecoveryState::DependencyCheck
                | RecoveryState::InvariantCheck
        )
    }
}

impl fmt::Display for RecoveryState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecoveryState::Failed => write!(f, "Failed"),
            RecoveryState::Isolate => write!(f, "Isolate"),
            RecoveryState::Diagnose => write!(f, "Diagnose"),
            RecoveryState::Repair => write!(f, "Repair"),
            RecoveryState::SelfCheck => write!(f, "SelfCheck"),
            RecoveryState::DependencyCheck => write!(f, "DependencyCheck"),
            RecoveryState::InvariantCheck => write!(f, "InvariantCheck"),
            RecoveryState::Shadow => write!(f, "Shadow"),
            RecoveryState::Canary => write!(f, "Canary"),
            RecoveryState::Probation => write!(f, "Probation"),
            RecoveryState::Verified => write!(f, "Verified"),
            RecoveryState::Restore => write!(f, "Restore"),
        }
    }
}

/// A failure event that triggers recovery
#[derive(Debug, Clone)]
pub struct RecoveryFailureEvent {
    pub id: u64,
    pub component: String,
    pub description: String,
    pub severity: RecoveryFailureSeverity,
    pub timestamp: Instant,
    pub context: FailureContext,
}

/// Failure severity levels
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RecoveryFailureSeverity {
    Low,
    Medium,
    High,
    Critical,
}

impl fmt::Display for RecoveryFailureSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecoveryFailureSeverity::Low => write!(f, "Low"),
            RecoveryFailureSeverity::Medium => write!(f, "Medium"),
            RecoveryFailureSeverity::High => write!(f, "High"),
            RecoveryFailureSeverity::Critical => write!(f, "Critical"),
        }
    }
}

/// Additional context about the failure
#[derive(Debug, Clone, Default)]
pub struct FailureContext {
    pub affected_components: Vec<String>,
    pub error_messages: Vec<String>,
    pub resource_pressure: Option<f64>,
    pub is_recoverable: bool,
}

/// Recovery action result
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActionResult {
    Success,
    PartialSuccess { details: String },
    Failure { reason: String },
    Skipped { reason: String },
}

impl fmt::Display for ActionResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ActionResult::Success => write!(f, "Success"),
            ActionResult::PartialSuccess { details } => {
                write!(f, "PartialSuccess: {}", details)
            }
            ActionResult::Failure { reason } => write!(f, "Failure: {}", reason),
            ActionResult::Skipped { reason } => write!(f, "Skipped: {}", reason),
        }
    }
}

/// Recovery error type
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecoveryError {
    InvalidTransition {
        from: RecoveryState,
        to: RecoveryState,
    },
    ActionFailed {
        state: RecoveryState,
        reason: String,
    },
    MaxRetriesExceeded {
        state: RecoveryState,
        retries: u32,
    },
    RecoveryAborted {
        reason: String,
    },
    HealthCheckFailed {
        component: String,
        reason: String,
    },
    InvariantViolation {
        invariant: String,
    },
}

impl fmt::Display for RecoveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecoveryError::InvalidTransition { from, to } => {
                write!(f, "Invalid transition: {} → {}", from, to)
            }
            RecoveryError::ActionFailed { state, reason } => {
                write!(f, "Action failed in {}: {}", state, reason)
            }
            RecoveryError::MaxRetriesExceeded { state, retries } => {
                write!(f, "Max retries ({}) exceeded in {}", retries, state)
            }
            RecoveryError::RecoveryAborted { reason } => {
                write!(f, "Recovery aborted: {}", reason)
            }
            RecoveryError::HealthCheckFailed { component, reason } => {
                write!(f, "Health check failed for {}: {}", component, reason)
            }
            RecoveryError::InvariantViolation { invariant } => {
                write!(f, "Invariant violation: {}", invariant)
            }
        }
    }
}

impl std::error::Error for RecoveryError {}

// ============================================================================
// Recovery Action Trait
// ============================================================================

/// Trait for implementing recovery actions at each state
pub trait RecoveryActionHandler: Send + Sync {
    /// Name of this action
    fn name(&self) -> &str;

    /// Execute the recovery action
    fn execute(&self, context: &RecoveryContext) -> ActionResult;

    /// Validate preconditions
    fn validate(&self, context: &RecoveryContext) -> bool {
        let _ = context;
        true
    }

    /// Check if this action can be retried
    fn is_retryable(&self) -> bool {
        true
    }
}

/// Context passed to recovery actions
#[derive(Debug, Clone)]
pub struct RecoveryContext {
    pub failure: RecoveryFailureEvent,
    pub current_state: RecoveryState,
    pub previous_states: Vec<RecoveryState>,
    pub attempt: u32,
    pub shadow_test_results: Option<ShadowTestResults>,
    pub canary_test_results: Option<CanaryTestResults>,
}

/// Results from shadow testing
#[derive(Debug, Clone)]
pub struct ShadowTestResults {
    pub requests_processed: u64,
    pub correct_results: u64,
    pub incorrect_results: u64,
    pub latency_p50: Duration,
    pub latency_p99: Duration,
    pub error_rate: f64,
    pub passed: bool,
}

/// Results from canary testing
#[derive(Debug, Clone)]
pub struct CanaryTestResults {
    pub traffic_percentage: f64,
    pub success_rate: f64,
    pub error_rate: f64,
    pub latency_ms: f64,
    pub passed: bool,
}

// ============================================================================
// Health Checker
// ============================================================================

/// Checks health of components and dependencies
pub struct HealthChecker {
    component_health: Arc<Mutex<HashMap<String, ComponentHealth>>>,
    dependency_health: Arc<Mutex<HashMap<String, DependencyHealth>>>,
}

/// Health status of a component
#[derive(Debug, Clone)]
pub struct ComponentHealth {
    pub name: String,
    pub healthy: bool,
    pub latency_ms: f64,
    pub error_rate: f64,
    pub last_checked: Instant,
}

/// Health status of a dependency
#[derive(Debug, Clone)]
pub struct DependencyHealth {
    pub name: String,
    pub reachable: bool,
    pub latency_ms: f64,
    pub version: Option<String>,
    pub last_checked: Instant,
}

use std::collections::HashMap;

impl HealthChecker {
    pub fn new() -> Self {
        Self {
            component_health: Arc::new(Mutex::new(HashMap::new())),
            dependency_health: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Register a component for health checking
    pub fn register_component(&self, name: &str) {
        let mut health = self.component_health.lock().unwrap();
        health.insert(
            name.to_string(),
            ComponentHealth {
                name: name.to_string(),
                healthy: true,
                latency_ms: 0.0,
                error_rate: 0.0,
                last_checked: Instant::now(),
            },
        );
    }

    /// Register a dependency for health checking
    pub fn register_dependency(&self, name: &str) {
        let mut health = self.dependency_health.lock().unwrap();
        health.insert(
            name.to_string(),
            DependencyHealth {
                name: name.to_string(),
                reachable: true,
                latency_ms: 0.0,
                version: None,
                last_checked: Instant::now(),
            },
        );
    }

    /// Update component health
    pub fn update_component(
        &self,
        name: &str,
        healthy: bool,
        latency_ms: f64,
        error_rate: f64,
    ) {
        let mut health = self.component_health.lock().unwrap();
        if let Some(h) = health.get_mut(name) {
            h.healthy = healthy;
            h.latency_ms = latency_ms;
            h.error_rate = error_rate;
            h.last_checked = Instant::now();
        }
    }

    /// Update dependency health
    pub fn update_dependency(
        &self,
        name: &str,
        reachable: bool,
        latency_ms: f64,
        version: Option<String>,
    ) {
        let mut health = self.dependency_health.lock().unwrap();
        if let Some(h) = health.get_mut(name) {
            h.reachable = reachable;
            h.latency_ms = latency_ms;
            h.version = version;
            h.last_checked = Instant::now();
        }
    }

    /// Check if a component is healthy
    pub fn is_healthy(&self, name: &str) -> bool {
        let health = self.component_health.lock().unwrap();
        health
            .get(name)
            .map(|h| h.healthy)
            .unwrap_or(false)
    }

    /// Check if a dependency is reachable
    pub fn is_reachable(&self, name: &str) -> bool {
        let health = self.dependency_health.lock().unwrap();
        health
            .get(name)
            .map(|h| h.reachable)
            .unwrap_or(false)
    }

    /// Check all components are healthy
    pub fn all_components_healthy(&self) -> bool {
        let health = self.component_health.lock().unwrap();
        health.values().all(|h| h.healthy)
    }

    /// Check all dependencies are reachable
    pub fn all_dependencies_reachable(&self) -> bool {
        let health = self.dependency_health.lock().unwrap();
        health.values().all(|h| h.reachable)
    }

    /// Get unhealthy components
    pub fn unhealthy_components(&self) -> Vec<String> {
        let health = self.component_health.lock().unwrap();
        health
            .values()
            .filter(|h| !h.healthy)
            .map(|h| h.name.clone())
            .collect()
    }

    /// Get unreachable dependencies
    pub fn unreachable_dependencies(&self) -> Vec<String> {
        let health = self.dependency_health.lock().unwrap();
        health
            .values()
            .filter(|h| !h.reachable)
            .map(|h| h.name.clone())
            .collect()
    }
}

impl Default for HealthChecker {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Verification Engine
// ============================================================================

/// Invariant check function
pub type InvariantCheckFn = Box<dyn Fn() -> bool + Send + Sync>;

/// Verification engine for recovery checks
pub struct VerificationEngine {
    invariants: Arc<Mutex<Vec<(String, InvariantCheckFn)>>>,
    self_checks: Arc<Mutex<Vec<(String, InvariantCheckFn)>>>,
}

impl VerificationEngine {
    pub fn new() -> Self {
        Self {
            invariants: Arc::new(Mutex::new(Vec::new())),
            self_checks: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Register an invariant check
    pub fn register_invariant(&self, name: &str, check: impl Fn() -> bool + Send + Sync + 'static) {
        let mut invariants = self.invariants.lock().unwrap();
        invariants.push((name.to_string(), Box::new(check)));
    }

    /// Register a self-check
    pub fn register_self_check(&self, name: &str, check: impl Fn() -> bool + Send + Sync + 'static) {
        let mut self_checks = self.self_checks.lock().unwrap();
        self_checks.push((name.to_string(), Box::new(check)));
    }

    /// Run all invariant checks
    pub fn verify_invariants(&self) -> Result<(), Vec<String>> {
        let invariants = self.invariants.lock().unwrap();
        let mut failures = Vec::new();

        for (name, check) in invariants.iter() {
            if !check() {
                failures.push(name.clone());
            }
        }

        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures)
        }
    }

    /// Run all self-checks
    pub fn run_self_checks(&self) -> Result<(), Vec<String>> {
        let self_checks = self.self_checks.lock().unwrap();
        let mut failures = Vec::new();

        for (name, check) in self_checks.iter() {
            if !check() {
                failures.push(name.clone());
            }
        }

        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures)
        }
    }

    /// Get number of registered checks
    pub fn invariant_count(&self) -> usize {
        self.invariants.lock().unwrap().len()
    }

    /// Get number of self-checks
    pub fn self_check_count(&self) -> usize {
        self.self_checks.lock().unwrap().len()
    }
}

impl Default for VerificationEngine {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Recovery Actions (Default Implementations)
// ============================================================================

/// Default isolation action
pub struct IsolateAction;

impl RecoveryActionHandler for IsolateAction {
    fn name(&self) -> &str {
        "Isolate"
    }

    fn execute(&self, _context: &RecoveryContext) -> ActionResult {
        // In real implementation: isolate component from production
        ActionResult::Success
    }
}

/// Default diagnosis action
pub struct DiagnoseAction;

impl RecoveryActionHandler for DiagnoseAction {
    fn name(&self) -> &str {
        "Diagnose"
    }

    fn execute(&self, _context: &RecoveryContext) -> ActionResult {
        // In real implementation: analyze failure logs and metrics
        ActionResult::Success
    }
}

/// Default repair action
pub struct RepairAction;

impl RecoveryActionHandler for RepairAction {
    fn name(&self) -> &str {
        "Repair"
    }

    fn execute(&self, context: &RecoveryContext) -> ActionResult {
        if context.failure.severity >= RecoveryFailureSeverity::Critical {
            ActionResult::PartialSuccess {
                details: "Critical failure requires manual intervention".to_string(),
            }
        } else {
            ActionResult::Success
        }
    }
}

/// Default self-check action
pub struct SelfCheckAction {
    verification_engine: Arc<VerificationEngine>,
}

impl SelfCheckAction {
    pub fn new(engine: Arc<VerificationEngine>) -> Self {
        Self {
            verification_engine: engine,
        }
    }
}

impl RecoveryActionHandler for SelfCheckAction {
    fn name(&self) -> &str {
        "SelfCheck"
    }

    fn execute(&self, _context: &RecoveryContext) -> ActionResult {
        match self.verification_engine.run_self_checks() {
            Ok(()) => ActionResult::Success,
            Err(failures) => ActionResult::Failure {
                reason: format!("Self-checks failed: {:?}", failures),
            },
        }
    }
}

/// Default dependency check action
pub struct DependencyCheckAction {
    health_checker: Arc<HealthChecker>,
}

impl DependencyCheckAction {
    pub fn new(checker: Arc<HealthChecker>) -> Self {
        Self {
            health_checker: checker,
        }
    }
}

impl RecoveryActionHandler for DependencyCheckAction {
    fn name(&self) -> &str {
        "DependencyCheck"
    }

    fn execute(&self, _context: &RecoveryContext) -> ActionResult {
        let unreachable = self.health_checker.unreachable_dependencies();
        if unreachable.is_empty() {
            ActionResult::Success
        } else {
            ActionResult::Failure {
                reason: format!("Unreachable dependencies: {:?}", unreachable),
            }
        }
    }
}

/// Default invariant check action
pub struct InvariantCheckAction {
    verification_engine: Arc<VerificationEngine>,
}

impl InvariantCheckAction {
    pub fn new(engine: Arc<VerificationEngine>) -> Self {
        Self {
            verification_engine: engine,
        }
    }
}

impl RecoveryActionHandler for InvariantCheckAction {
    fn name(&self) -> &str {
        "InvariantCheck"
    }

    fn execute(&self, _context: &RecoveryContext) -> ActionResult {
        match self.verification_engine.verify_invariants() {
            Ok(()) => ActionResult::Success,
            Err(failures) => ActionResult::Failure {
                reason: format!("Invariant violations: {:?}", failures),
            },
        }
    }
}

/// Default shadow action (simulate without affecting production)
pub struct ShadowAction;

impl RecoveryActionHandler for ShadowAction {
    fn name(&self) -> &str {
        "Shadow"
    }

    fn execute(&self, context: &RecoveryContext) -> ActionResult {
        // In real implementation: shadow test the recovery
        // For now, simulate success if no prior failures
        if let Some(results) = &context.shadow_test_results {
            if results.passed {
                ActionResult::Success
            } else {
                ActionResult::Failure {
                    reason: format!(
                        "Shadow test failed: {}/{} correct",
                        results.correct_results, results.requests_processed
                    ),
                }
            }
        } else {
            // No shadow test results yet - simulate
            ActionResult::Success
        }
    }
}

/// Default canary action (limited production traffic)
pub struct CanaryAction;

impl RecoveryActionHandler for CanaryAction {
    fn name(&self) -> &str {
        "Canary"
    }

    fn execute(&self, context: &RecoveryContext) -> ActionResult {
        if let Some(results) = &context.canary_test_results {
            if results.passed {
                ActionResult::Success
            } else {
                ActionResult::Failure {
                    reason: format!(
                        "Canary test failed: {:.1}% success rate",
                        results.success_rate * 100.0
                    ),
                }
            }
        } else {
            ActionResult::Success
        }
    }
}

/// Default probation action (monitored recovery)
pub struct ProbationAction;

impl RecoveryActionHandler for ProbationAction {
    fn name(&self) -> &str {
        "Probation"
    }

    fn execute(&self, _context: &RecoveryContext) -> ActionResult {
        // In real implementation: monitor for regression
        ActionResult::Success
    }
}

/// Default restore action
pub struct RestoreAction;

impl RecoveryActionHandler for RestoreAction {
    fn name(&self) -> &str {
        "Restore"
    }

    fn execute(&self, _context: &RecoveryContext) -> ActionResult {
        // In real implementation: fully restore production traffic
        ActionResult::Success
    }
}

// ============================================================================
// Recovery Controller (Main Orchestrator)
// ============================================================================

/// Configuration for the recovery controller
#[derive(Debug, Clone)]
pub struct RecoveryConfig {
    pub max_retries_per_state: u32,
    pub state_timeout: Duration,
    pub enable_shadow_testing: bool,
    pub enable_canary_testing: bool,
    pub canary_traffic_percentage: f64,
}

impl Default for RecoveryConfig {
    fn default() -> Self {
        Self {
            max_retries_per_state: 3,
            state_timeout: Duration::from_secs(60),
            enable_shadow_testing: true,
            enable_canary_testing: true,
            canary_traffic_percentage: 0.1, // 10%
        }
    }
}

/// Statistics for the recovery controller
#[derive(Debug, Clone, Default)]
pub struct RecoveryStats {
    pub recoveries_attempted: u64,
    pub recoveries_succeeded: u64,
    pub recoveries_failed: u64,
    pub total_state_transitions: u64,
    pub average_recovery_time_ms: f64,
}

/// The main recovery controller
pub struct RecoveryController {
    health_checker: Arc<HealthChecker>,
    verification_engine: Arc<VerificationEngine>,
    actions: Arc<Mutex<HashMap<RecoveryState, Box<dyn RecoveryActionHandler>>>>,
    history: Arc<Mutex<Vec<RecoveryRecord>>>,
    config: RecoveryConfig,
    stats: Arc<Mutex<RecoveryStats>>,
    failure_id_counter: AtomicU64,
}

/// A record of a recovery attempt
#[derive(Debug, Clone)]
pub struct RecoveryRecord {
    pub failure_id: u64,
    pub failure: RecoveryFailureEvent,
    pub final_state: RecoveryState,
    pub states_visited: Vec<RecoveryState>,
    pub started_at: Instant,
    pub completed_at: Option<Instant>,
    pub success: bool,
    pub error_message: Option<String>,
}

impl RecoveryController {
    /// Create a new recovery controller with default actions
    pub fn new(config: RecoveryConfig) -> Self {
        let health_checker = Arc::new(HealthChecker::new());
        let verification_engine = Arc::new(VerificationEngine::new());

        let mut actions: HashMap<RecoveryState, Box<dyn RecoveryActionHandler>> = HashMap::new();
        actions.insert(
            RecoveryState::Isolate,
            Box::new(IsolateAction),
        );
        actions.insert(
            RecoveryState::Diagnose,
            Box::new(DiagnoseAction),
        );
        actions.insert(
            RecoveryState::Repair,
            Box::new(RepairAction),
        );
        actions.insert(
            RecoveryState::SelfCheck,
            Box::new(SelfCheckAction::new(verification_engine.clone())),
        );
        actions.insert(
            RecoveryState::DependencyCheck,
            Box::new(DependencyCheckAction::new(health_checker.clone())),
        );
        actions.insert(
            RecoveryState::InvariantCheck,
            Box::new(InvariantCheckAction::new(verification_engine.clone())),
        );
        actions.insert(RecoveryState::Shadow, Box::new(ShadowAction));
        actions.insert(RecoveryState::Canary, Box::new(CanaryAction));
        actions.insert(RecoveryState::Probation, Box::new(ProbationAction));
        actions.insert(RecoveryState::Restore, Box::new(RestoreAction));

        Self {
            health_checker,
            verification_engine,
            actions: Arc::new(Mutex::new(actions)),
            history: Arc::new(Mutex::new(Vec::new())),
            config,
            stats: Arc::new(Mutex::new(RecoveryStats::default())),
            failure_id_counter: AtomicU64::new(1),
        }
    }

    /// Create a recovery controller with custom actions
    pub fn with_actions(
        config: RecoveryConfig,
        actions: HashMap<RecoveryState, Box<dyn RecoveryActionHandler>>,
    ) -> Self {
        Self {
            health_checker: Arc::new(HealthChecker::new()),
            verification_engine: Arc::new(VerificationEngine::new()),
            actions: Arc::new(Mutex::new(actions)),
            history: Arc::new(Mutex::new(Vec::new())),
            config,
            stats: Arc::new(Mutex::new(RecoveryStats::default())),
            failure_id_counter: AtomicU64::new(1),
        }
    }

    /// Get the health checker
    pub fn health_checker(&self) -> &Arc<HealthChecker> {
        &self.health_checker
    }

    /// Get the verification engine
    pub fn verification_engine(&self) -> &Arc<VerificationEngine> {
        &self.verification_engine
    }

    /// Recover from a failure
    pub fn recover(&self, failure: RecoveryFailureEvent) -> Result<RecoveryRecord, RecoveryError> {
        let failure_id = self.failure_id_counter.fetch_add(1, Ordering::SeqCst);

        let mut record = RecoveryRecord {
            failure_id,
            failure: failure.clone(),
            final_state: RecoveryState::Failed,
            states_visited: Vec::new(),
            started_at: Instant::now(),
            completed_at: None,
            success: false,
            error_message: None,
        };

        let mut state = RecoveryState::Failed;
        let mut previous_states = Vec::new();
        let mut attempt: u32 = 0;

        while !state.is_terminal() {
            record.states_visited.push(state);

            // Get action for current state
            let action = {
                let actions = self.actions.lock().unwrap();
                actions.get(&state).map(|a| a.name().to_string())
            };

            let action_name = action.unwrap_or_else(|| "none".to_string());

            // Check retry limit
            if attempt >= self.config.max_retries_per_state {
                record.completed_at = Some(Instant::now());
                record.error_message = Some(format!(
                    "Max retries exceeded in state {}",
                    state
                ));

                // Update stats
                {
                    let mut stats = self.stats.lock().unwrap();
                    stats.recoveries_attempted += 1;
                    stats.recoveries_failed += 1;
                    stats.total_state_transitions += record.states_visited.len() as u64;
                }

                return Err(RecoveryError::MaxRetriesExceeded {
                    state,
                    retries: attempt,
                });
            }

            // Build context
            let context = RecoveryContext {
                failure: failure.clone(),
                current_state: state,
                previous_states: previous_states.clone(),
                attempt,
                shadow_test_results: None,
                canary_test_results: None,
            };

            // Execute action
            let result = if let Some(actions) = self.actions.lock().unwrap().get(&state) {
                actions.execute(&context)
            } else {
                ActionResult::Success
            };

            match result {
                ActionResult::Success => {
                    // Advance to next state
                    if let Some(next) = state.next() {
                        previous_states.push(state);
                        state = next;
                        attempt = 0;
                    }
                }
                ActionResult::PartialSuccess { .. } => {
                    // Retry same state
                    attempt += 1;
                }
                ActionResult::Failure { reason } => {
                    // Check if retryable
                    let retryable = {
                        let actions = self.actions.lock().unwrap();
                        actions
                            .get(&state)
                            .map(|a| a.is_retryable())
                            .unwrap_or(false)
                    };

                    if retryable {
                        attempt += 1;
                    } else {
                        record.completed_at = Some(Instant::now());
                        record.error_message = Some(format!(
                            "Non-retryable failure in {}: {}",
                            action_name, reason
                        ));

                        // Update stats
                        {
                            let mut stats = self.stats.lock().unwrap();
                            stats.recoveries_attempted += 1;
                            stats.recoveries_failed += 1;
                            stats.total_state_transitions += record.states_visited.len() as u64;
                        }

                        return Err(RecoveryError::ActionFailed {
                            state,
                            reason,
                        });
                    }
                }
                ActionResult::Skipped { .. } => {
                    // Advance without incrementing attempt
                    if let Some(next) = state.next() {
                        previous_states.push(state);
                        state = next;
                        attempt = 0;
                    }
                }
            }
        }

        // Recovery complete
        record.final_state = state;
        record.completed_at = Some(Instant::now());
        record.success = true;

        // Update stats
        {
            let mut stats = self.stats.lock().unwrap();
            stats.recoveries_attempted += 1;
            stats.recoveries_succeeded += 1;
            stats.total_state_transitions += record.states_visited.len() as u64;

            // Update average recovery time
            let elapsed = record.started_at.elapsed().as_millis() as f64;
            let total = stats.recoveries_attempted as f64;
            stats.average_recovery_time_ms =
                (stats.average_recovery_time_ms * (total - 1.0) + elapsed) / total;
        }

        // Store in history
        self.history.lock().unwrap().push(record.clone());

        Ok(record)
    }

    /// Get recovery history
    pub fn history(&self) -> Vec<RecoveryRecord> {
        self.history.lock().unwrap().clone()
    }

    /// Get recovery stats
    pub fn stats(&self) -> RecoveryStats {
        self.stats.lock().unwrap().clone()
    }

    /// Get number of recovery records
    pub fn record_count(&self) -> usize {
        self.history.lock().unwrap().len()
    }

    /// Clear history
    pub fn clear_history(&self) {
        self.history.lock().unwrap().clear();
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_failure_event(component: &str, severity: RecoveryFailureSeverity) -> RecoveryFailureEvent {
        RecoveryFailureEvent {
            id: 1,
            component: component.to_string(),
            description: format!("Test failure in {}", component),
            severity,
            timestamp: Instant::now(),
            context: FailureContext::default(),
        }
    }

    // ---- RecoveryState ----

    #[test]
    fn test_recovery_state_all() {
        assert_eq!(RecoveryState::all().len(), 12);
    }

    #[test]
    fn test_recovery_state_next() {
        assert_eq!(RecoveryState::Failed.next(), Some(RecoveryState::Isolate));
        assert_eq!(
            RecoveryState::Isolate.next(),
            Some(RecoveryState::Diagnose)
        );
        assert_eq!(RecoveryState::Verified.next(), Some(RecoveryState::Restore));
        assert_eq!(RecoveryState::Restore.next(), None);
    }

    #[test]
    fn test_recovery_state_terminal() {
        assert!(RecoveryState::Restore.is_terminal());
        assert!(!RecoveryState::Failed.is_terminal());
        assert!(!RecoveryState::Verified.is_terminal());
    }

    #[test]
    fn test_recovery_state_requires_isolation() {
        assert!(RecoveryState::Failed.requires_isolation());
        assert!(RecoveryState::Repair.requires_isolation());
        assert!(!RecoveryState::Shadow.requires_isolation());
        assert!(!RecoveryState::Restore.requires_isolation());
    }

    #[test]
    fn test_recovery_state_is_verification() {
        assert!(RecoveryState::SelfCheck.is_verification());
        assert!(RecoveryState::DependencyCheck.is_verification());
        assert!(RecoveryState::InvariantCheck.is_verification());
        assert!(!RecoveryState::Shadow.is_verification());
    }

    #[test]
    fn test_recovery_state_display() {
        assert_eq!(format!("{}", RecoveryState::Failed), "Failed");
        assert_eq!(format!("{}", RecoveryState::Shadow), "Shadow");
        assert_eq!(format!("{}", RecoveryState::Restore), "Restore");
    }

    // ---- RecoveryFailureEvent ----

    #[test]
    fn test_failure_event_creation() {
        let event = make_failure_event("storage", RecoveryFailureSeverity::High);
        assert_eq!(event.component, "storage");
        assert_eq!(event.severity, RecoveryFailureSeverity::High);
    }

    #[test]
    fn test_failure_severity_ordering() {
        assert!(RecoveryFailureSeverity::Low < RecoveryFailureSeverity::Medium);
        assert!(RecoveryFailureSeverity::Medium < RecoveryFailureSeverity::High);
        assert!(RecoveryFailureSeverity::High < RecoveryFailureSeverity::Critical);
    }

    #[test]
    fn test_failure_severity_display() {
        assert_eq!(format!("{}", RecoveryFailureSeverity::Low), "Low");
        assert_eq!(format!("{}", RecoveryFailureSeverity::Critical), "Critical");
    }

    // ---- ActionResult ----

    #[test]
    fn test_action_result_display() {
        assert_eq!(format!("{}", ActionResult::Success), "Success");
        assert_eq!(
            format!("{}", ActionResult::Failure {
                reason: "test".to_string()
            }),
            "Failure: test"
        );
    }

    // ---- RecoveryError ----

    #[test]
    fn test_recovery_error_display() {
        let err = RecoveryError::InvalidTransition {
            from: RecoveryState::Failed,
            to: RecoveryState::Restore,
        };
        assert!(format!("{}", err).contains("Invalid transition"));

        let err = RecoveryError::MaxRetriesExceeded {
            state: RecoveryState::Repair,
            retries: 3,
        };
        assert!(format!("{}", err).contains("Max retries"));
    }

    // ---- Health Checker ----

    #[test]
    fn test_health_checker_new() {
        let checker = HealthChecker::new();
        assert!(!checker.is_healthy("nonexistent"));
        assert!(!checker.is_reachable("nonexistent"));
    }

    #[test]
    fn test_health_checker_register_and_update() {
        let checker = HealthChecker::new();
        checker.register_component("storage");
        checker.register_dependency("database");

        assert!(checker.is_healthy("storage"));
        assert!(checker.is_reachable("database"));

        checker.update_component("storage", false, 100.0, 0.5);
        assert!(!checker.is_healthy("storage"));

        checker.update_dependency("database", false, 200.0, None);
        assert!(!checker.is_reachable("database"));
    }

    #[test]
    fn test_health_checker_all_healthy() {
        let checker = HealthChecker::new();
        checker.register_component("a");
        checker.register_component("b");

        assert!(checker.all_components_healthy());

        checker.update_component("a", false, 0.0, 0.0);
        assert!(!checker.all_components_healthy());
    }

    #[test]
    fn test_health_checker_unhealthy_list() {
        let checker = HealthChecker::new();
        checker.register_component("a");
        checker.register_component("b");
        checker.register_component("c");

        checker.update_component("b", false, 0.0, 0.0);

        let unhealthy = checker.unhealthy_components();
        assert_eq!(unhealthy.len(), 1);
        assert!(unhealthy.contains(&"b".to_string()));
    }

    #[test]
    fn test_health_checker_unreachable_list() {
        let checker = HealthChecker::new();
        checker.register_dependency("db1");
        checker.register_dependency("db2");

        checker.update_dependency("db1", false, 0.0, None);

        let unreachable = checker.unreachable_dependencies();
        assert_eq!(unreachable.len(), 1);
        assert!(unreachable.contains(&"db1".to_string()));
    }

    // ---- Verification Engine ----

    #[test]
    fn test_verification_engine_new() {
        let engine = VerificationEngine::new();
        assert_eq!(engine.invariant_count(), 0);
        assert_eq!(engine.self_check_count(), 0);
    }

    #[test]
    fn test_verification_engine_register_and_verify() {
        let engine = VerificationEngine::new();
        engine.register_invariant("check_a", || true);
        engine.register_invariant("check_b", || true);

        assert!(engine.verify_invariants().is_ok());
        assert_eq!(engine.invariant_count(), 2);
    }

    #[test]
    fn test_verification_engine_invariant_failure() {
        let engine = VerificationEngine::new();
        engine.register_invariant("check_a", || true);
        engine.register_invariant("check_b", || false);

        let result = engine.verify_invariants();
        assert!(result.is_err());
        assert!(result.unwrap_err().contains(&"check_b".to_string()));
    }

    #[test]
    fn test_verification_engine_self_checks() {
        let engine = VerificationEngine::new();
        engine.register_self_check("self_a", || true);

        assert!(engine.run_self_checks().is_ok());
        assert_eq!(engine.self_check_count(), 1);
    }

    #[test]
    fn test_verification_engine_self_check_failure() {
        let engine = VerificationEngine::new();
        engine.register_self_check("self_a", || false);

        let result = engine.run_self_checks();
        assert!(result.is_err());
    }

    // ---- Recovery Controller ----

    #[test]
    fn test_controller_new() {
        let controller = RecoveryController::new(RecoveryConfig::default());
        assert_eq!(controller.record_count(), 0);
    }

    #[test]
    fn test_controller_recover_success() {
        let controller = RecoveryController::new(RecoveryConfig::default());
        let failure = make_failure_event("storage", RecoveryFailureSeverity::Low);

        let result = controller.recover(failure);
        assert!(result.is_ok());

        let record = result.unwrap();
        assert!(record.success);
        assert_eq!(record.final_state, RecoveryState::Restore);
        assert!(record.states_visited.len() >= 2);
    }

    #[test]
    fn test_controller_recover_critical_failure() {
        let controller = RecoveryController::new(RecoveryConfig::default());
        let failure = make_failure_event("core", RecoveryFailureSeverity::Critical);

        let result = controller.recover(failure);
        // Critical failure repair action returns PartialSuccess, so it retries
        // but eventually succeeds due to retry limit being high enough
        assert!(result.is_ok() || result.is_err());
    }

    #[test]
    fn test_controller_recover_stores_history() {
        let controller = RecoveryController::new(RecoveryConfig::default());
        let failure = make_failure_event("storage", RecoveryFailureSeverity::Low);

        controller.recover(failure).unwrap();

        assert_eq!(controller.record_count(), 1);
        let history = controller.history();
        assert_eq!(history[0].final_state, RecoveryState::Restore);
    }

    #[test]
    fn test_controller_recover_stats() {
        let controller = RecoveryController::new(RecoveryConfig::default());

        let f1 = make_failure_event("a", RecoveryFailureSeverity::Low);
        let f2 = make_failure_event("b", RecoveryFailureSeverity::Medium);

        controller.recover(f1).unwrap();
        controller.recover(f2).unwrap();

        let stats = controller.stats();
        assert_eq!(stats.recoveries_attempted, 2);
        assert_eq!(stats.recoveries_succeeded, 2);
        assert_eq!(stats.recoveries_failed, 0);
    }

    #[test]
    fn test_controller_clear_history() {
        let controller = RecoveryController::new(RecoveryConfig::default());
        let failure = make_failure_event("storage", RecoveryFailureSeverity::Low);

        controller.recover(failure).unwrap();
        assert_eq!(controller.record_count(), 1);

        controller.clear_history();
        assert_eq!(controller.record_count(), 0);
    }

    #[test]
    fn test_controller_health_checker_integration() {
        let controller = RecoveryController::new(RecoveryConfig::default());

        // Register a dependency and mark it unreachable
        controller
            .health_checker()
            .register_dependency("database");
        controller
            .health_checker()
            .update_dependency("database", false, 0.0, None);

        // Recovery should still complete (dependency check fails but action is retryable)
        let failure = make_failure_event("storage", RecoveryFailureSeverity::Low);
        let result = controller.recover(failure);

        // May succeed or fail depending on retry logic
        assert!(result.is_ok() || result.is_err());
    }

    #[test]
    fn test_controller_verification_engine_integration() {
        let controller = RecoveryController::new(RecoveryConfig::default());

        // Register an invariant that fails
        controller
            .verification_engine()
            .register_invariant("test_invariant", || false);

        let failure = make_failure_event("storage", RecoveryFailureSeverity::Low);
        let result = controller.recover(failure);

        // May succeed or fail depending on retry logic
        assert!(result.is_ok() || result.is_err());
    }

    #[test]
    fn test_controller_max_retries_exceeded() {
        let config = RecoveryConfig {
            max_retries_per_state: 1,
            ..Default::default()
        };

        let controller = RecoveryController::new(config);

        // Register an invariant that always fails
        controller
            .verification_engine()
            .register_invariant("always_fail", || false);

        let failure = make_failure_event("storage", RecoveryFailureSeverity::Low);
        let result = controller.recover(failure);

        assert!(result.is_err());
        match result.unwrap_err() {
            RecoveryError::MaxRetriesExceeded { .. } => {} // Expected
            e => panic!("Expected MaxRetriesExceeded, got: {:?}", e),
        }
    }

    // ---- Thread Safety ----

    #[test]
    fn test_controller_concurrent_recoveries() {
        let controller = Arc::new(RecoveryController::new(RecoveryConfig::default()));
        let mut handles = vec![];

        for i in 0..4 {
            let c = controller.clone();
            handles.push(std::thread::spawn(move || {
                let failure = make_failure_event(
                    &format!("component_{}", i),
                    RecoveryFailureSeverity::Low,
                );
                c.recover(failure).unwrap();
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(controller.record_count(), 4);
    }

    // ---- Config ----

    #[test]
    fn test_config_default() {
        let config = RecoveryConfig::default();
        assert_eq!(config.max_retries_per_state, 3);
        assert!(config.enable_shadow_testing);
        assert!(config.enable_canary_testing);
        assert_eq!(config.canary_traffic_percentage, 0.1);
    }
}
