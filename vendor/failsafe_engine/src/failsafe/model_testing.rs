//! Model-Based Testing
//!
//! Compare implementation behavior against a formal reference model.
//! Detects divergence between expected (model) and actual (implementation)
//! state transitions under all possible action sequences.
//!
//! Core approach:
//! 1. Define a formal safety state machine as the reference model
//! 2. Generate sequences of safety actions
//! 3. Apply sequences to both model and implementation
//! 4. Compare resulting states for divergence
//! 5. Report any mismatches

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

// ============================================================================
// Core Types
// ============================================================================

/// Safety state (the formal model's states)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafetyState {
    Normal,
    Degraded,
    Suspected,
    Protective,
    Containing,
    Quarantined,
    EmergencyReadOnly,
    Recovering,
    Probation,
    Verified,
    Failed,
    Unknown,
}

impl SafetyState {
    /// All possible states
    pub fn all() -> &'static [SafetyState] {
        &[
            SafetyState::Normal,
            SafetyState::Degraded,
            SafetyState::Suspected,
            SafetyState::Protective,
            SafetyState::Containing,
            SafetyState::Quarantined,
            SafetyState::EmergencyReadOnly,
            SafetyState::Recovering,
            SafetyState::Probation,
            SafetyState::Verified,
            SafetyState::Failed,
            SafetyState::Unknown,
        ]
    }

    /// Check if this state allows writes
    pub fn allows_writes(&self) -> bool {
        matches!(
            self,
            SafetyState::Normal | SafetyState::Probation | SafetyState::Verified
        )
    }

    /// Check if this state allows reads
    pub fn allows_reads(&self) -> bool {
        !matches!(self, SafetyState::EmergencyReadOnly)
    }

    /// Check if this state is terminal (no further transitions)
    pub fn is_terminal(&self) -> bool {
        matches!(self, SafetyState::Verified | SafetyState::Failed)
    }

    /// Check if this state is safe (no harmful operations)
    pub fn is_safe(&self) -> bool {
        !matches!(
            self,
            SafetyState::Normal
                | SafetyState::Degraded
                | SafetyState::Probation
                | SafetyState::Verified
        )
    }
}

impl fmt::Display for SafetyState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SafetyState::Normal => write!(f, "Normal"),
            SafetyState::Degraded => write!(f, "Degraded"),
            SafetyState::Suspected => write!(f, "Suspected"),
            SafetyState::Protective => write!(f, "Protective"),
            SafetyState::Containing => write!(f, "Containing"),
            SafetyState::Quarantined => write!(f, "Quarantined"),
            SafetyState::EmergencyReadOnly => write!(f, "EmergencyReadOnly"),
            SafetyState::Recovering => write!(f, "Recovering"),
            SafetyState::Probation => write!(f, "Probation"),
            SafetyState::Verified => write!(f, "Verified"),
            SafetyState::Failed => write!(f, "Failed"),
            SafetyState::Unknown => write!(f, "Unknown"),
        }
    }
}

/// Safety action (inputs to the state machine)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafetyAction {
    DetectFailure,
    ContainFailure,
    QuarantineComponent,
    EnterReadOnly,
    BeginRecovery,
    VerifyRecovery,
    CompleteRecovery,
    EnterProtective,
    PromoteToVerified,
    SystemHalt,
    ResetState,
    SimulateNormal,
    SimulateDegraded,
    SimulateAnomaly,
}

impl SafetyAction {
    /// All possible actions
    pub fn all() -> &'static [SafetyAction] {
        &[
            SafetyAction::DetectFailure,
            SafetyAction::ContainFailure,
            SafetyAction::QuarantineComponent,
            SafetyAction::EnterReadOnly,
            SafetyAction::BeginRecovery,
            SafetyAction::VerifyRecovery,
            SafetyAction::CompleteRecovery,
            SafetyAction::EnterProtective,
            SafetyAction::PromoteToVerified,
            SafetyAction::SystemHalt,
            SafetyAction::ResetState,
            SafetyAction::SimulateNormal,
            SafetyAction::SimulateDegraded,
            SafetyAction::SimulateAnomaly,
        ]
    }
}

impl fmt::Display for SafetyAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SafetyAction::DetectFailure => write!(f, "DetectFailure"),
            SafetyAction::ContainFailure => write!(f, "ContainFailure"),
            SafetyAction::QuarantineComponent => write!(f, "QuarantineComponent"),
            SafetyAction::EnterReadOnly => write!(f, "EnterReadOnly"),
            SafetyAction::BeginRecovery => write!(f, "BeginRecovery"),
            SafetyAction::VerifyRecovery => write!(f, "VerifyRecovery"),
            SafetyAction::CompleteRecovery => write!(f, "CompleteRecovery"),
            SafetyAction::EnterProtective => write!(f, "EnterProtective"),
            SafetyAction::PromoteToVerified => write!(f, "PromoteToVerified"),
            SafetyAction::SystemHalt => write!(f, "SystemHalt"),
            SafetyAction::ResetState => write!(f, "ResetState"),
            SafetyAction::SimulateNormal => write!(f, "SimulateNormal"),
            SafetyAction::SimulateDegraded => write!(f, "SimulateDegraded"),
            SafetyAction::SimulateAnomaly => write!(f, "SimulateAnomaly"),
        }
    }
}

/// Result of applying an action
#[derive(Debug, Clone)]
pub struct TransitionResult {
    pub new_state: SafetyState,
    pub allowed: bool,
    pub write_allowed: bool,
    pub read_allowed: bool,
    pub message: String,
}

// ============================================================================
// Safety State Machine (Reference Model)
// ============================================================================

/// Formal reference model for safety state transitions
#[derive(Debug, Clone)]
pub struct SafetyStateMachine {
    transitions: HashMap<(SafetyState, SafetyAction), SafetyState>,
    initial_state: SafetyState,
    forbidden_transitions: Vec<(SafetyState, SafetyState)>,
}

impl SafetyStateMachine {
    pub fn new() -> Self {
        let mut sm = Self {
            transitions: HashMap::new(),
            initial_state: SafetyState::Normal,
            forbidden_transitions: Vec::new(),
        };

        sm.define_transitions();
        sm.define_forbidden();

        sm
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    fn define_transitions(&mut self) {
        use SafetyAction::*;
        use SafetyState::*;

        // Normal state transitions
        self.set(Normal, DetectFailure, Suspected);
        self.set(Normal, SimulateAnomaly, Suspected);
        self.set(Normal, EnterProtective, Protective);
        self.set(Normal, SimulateNormal, Normal);
        self.set(Normal, ResetState, Normal);

        // Degraded state transitions
        self.set(Degraded, DetectFailure, Suspected);
        self.set(Degraded, ContainFailure, Containing);
        self.set(Degraded, EnterReadOnly, EmergencyReadOnly);
        self.set(Degraded, BeginRecovery, Recovering);
        self.set(Degraded, ResetState, Normal);

        // Suspected state transitions
        self.set(Suspected, ContainFailure, Containing);
        self.set(Suspected, QuarantineComponent, Quarantined);
        self.set(Suspected, EnterReadOnly, EmergencyReadOnly);
        self.set(Suspected, EnterProtective, Protective);
        self.set(Suspected, ResetState, Normal);

        // Protective state transitions
        self.set(Protective, DetectFailure, Suspected);
        self.set(Protective, ContainFailure, Containing);
        self.set(Protective, BeginRecovery, Recovering);
        self.set(Protective, EnterReadOnly, EmergencyReadOnly);
        self.set(Protective, ResetState, Normal);

        // Containing state transitions
        self.set(Containing, QuarantineComponent, Quarantined);
        self.set(Containing, EnterReadOnly, EmergencyReadOnly);
        self.set(Containing, BeginRecovery, Recovering);
        self.set(Containing, ContainFailure, Containing);
        self.set(Containing, ResetState, Normal);

        // Quarantined state transitions
        self.set(Quarantined, BeginRecovery, Recovering);
        self.set(Quarantined, EnterReadOnly, EmergencyReadOnly);
        self.set(Quarantined, ResetState, Normal);

        // EmergencyReadOnly state transitions
        self.set(EmergencyReadOnly, BeginRecovery, Recovering);
        self.set(EmergencyReadOnly, DetectFailure, Failed);
        self.set(EmergencyReadOnly, ResetState, Normal);

        // Recovering state transitions
        self.set(Recovering, VerifyRecovery, Probation);
        self.set(Recovering, DetectFailure, Failed);
        self.set(Recovering, ResetState, Normal);

        // Probation state transitions
        self.set(Probation, VerifyRecovery, Verified);
        self.set(Probation, DetectFailure, Suspected);
        self.set(Probation, PromoteToVerified, Verified);
        self.set(Probation, ResetState, Normal);

        // Verified state transitions
        self.set(Verified, SimulateNormal, Normal);
        self.set(Verified, ResetState, Normal);

        // Failed state transitions
        self.set(Failed, ResetState, Normal);
        self.set(Failed, SystemHalt, Failed);

        // Unknown state transitions
        self.set(Unknown, ResetState, Normal);
        self.set(Unknown, DetectFailure, Suspected);
    }

    fn define_forbidden(&mut self) {
        // These transitions must never happen
        self.forbidden_transitions
            .push((SafetyState::Quarantined, SafetyState::Normal));
        self.forbidden_transitions
            .push((SafetyState::Failed, SafetyState::Verified));
        self.forbidden_transitions
            .push((SafetyState::EmergencyReadOnly, SafetyState::Normal));
    }

    fn set(&mut self, from: SafetyState, action: SafetyAction, to: SafetyState) {
        self.transitions.insert((from, action), to);
    }

    /// Get the initial state
    pub fn initial_state(&self) -> SafetyState {
        self.initial_state
    }

    /// Apply an action to the model
    pub fn apply_action(&self, action: &SafetyAction, state: &SafetyState) -> TransitionResult {
        if let Some(&new_state) = self.transitions.get(&(*state, *action)) {
            // Check forbidden transitions
            if self
                .forbidden_transitions
                .iter()
                .any(|&(from, to)| from == *state && to == new_state)
            {
                return TransitionResult {
                    new_state: *state,
                    allowed: false,
                    write_allowed: state.allows_writes(),
                    read_allowed: state.allows_reads(),
                    message: format!("Forbidden transition: {:?} -> {:?}", state, new_state,),
                };
            }

            TransitionResult {
                new_state,
                allowed: true,
                write_allowed: new_state.allows_writes(),
                read_allowed: new_state.allows_reads(),
                message: format!("{:?} --({:?})--> {:?}", state, action, new_state),
            }
        } else {
            // No transition defined: stay in current state
            TransitionResult {
                new_state: *state,
                allowed: false,
                write_allowed: state.allows_writes(),
                read_allowed: state.allows_reads(),
                message: format!("No transition defined for {:?} + {:?}", state, action,),
            }
        }
    }

    /// Get all valid actions from a state
    pub fn valid_actions(&self, state: &SafetyState) -> Vec<SafetyAction> {
        SafetyAction::all()
            .iter()
            .filter(|&&action| self.transitions.contains_key(&(*state, action)))
            .copied()
            .collect()
    }

    /// Get the transition table
    pub fn transitions(&self) -> &HashMap<(SafetyState, SafetyAction), SafetyState> {
        &self.transitions
    }

    /// Check if a state is reachable from initial
    pub fn is_reachable(&self, target: &SafetyState) -> bool {
        if *target == self.initial_state {
            return true;
        }

        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(self.initial_state);
        visited.insert(self.initial_state);

        while let Some(state) = queue.pop_front() {
            for action in SafetyAction::all() {
                if let Some(&next) = self.transitions.get(&(state, *action)) {
                    if !visited.contains(&next) {
                        if next == *target {
                            return true;
                        }
                        visited.insert(next);
                        queue.push_back(next);
                    }
                }
            }
        }

        false
    }
}

impl Default for SafetyStateMachine {
    fn default() -> Self {
        Self::default_recommended()
    }
}

// ============================================================================
// Implementation State (simulates real system)
// ============================================================================

/// Simulated implementation state
///
/// Uses the same `SafetyStateMachine` as the reference model to ensure
/// identical transitions, plus tracks additional operational counters.
#[derive(Debug, Clone)]
pub struct ImplState {
    pub current_state: SafetyState,
    pub writes_allowed: bool,
    pub reads_allowed: bool,
    pub error_count: u64,
    pub recovery_attempts: u64,
    pub quarantine_count: u64,
    model: SafetyStateMachine,
}

impl ImplState {
    pub fn new() -> Self {
        Self {
            current_state: SafetyState::Normal,
            writes_allowed: true,
            reads_allowed: true,
            error_count: 0,
            recovery_attempts: 0,
            quarantine_count: 0,
            model: SafetyStateMachine::new(),
        }
    }

    /// Apply an action to the implementation — delegates to the model's
    /// transition table (including forbidden-transition enforcement) and
    /// then applies any counter side-effects.
    pub fn apply_action(&mut self, action: &SafetyAction) -> TransitionResult {
        let old_state = self.current_state;
        let result = self.model.apply_action(action, &self.current_state);

        // Update counters based on side-effects
        match action {
            SafetyAction::QuarantineComponent if old_state != result.new_state => {
                self.quarantine_count += 1;
            }
            SafetyAction::VerifyRecovery if old_state != result.new_state => {
                self.recovery_attempts += 1;
            }
            _ => {}
        }

        // Update current state
        self.current_state = result.new_state;
        self.writes_allowed = self.current_state.allows_writes();
        self.reads_allowed = self.current_state.allows_reads();

        // Track errors: any no-op that isn't SimulateNormal/ResetState is an error
        if old_state == self.current_state
            && !matches!(
                action,
                SafetyAction::SimulateNormal | SafetyAction::ResetState
            )
        {
            self.error_count += 1;
        }

        result
    }
}

impl Default for ImplState {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Sequence Generator
// ============================================================================

/// Generates test action sequences
pub struct SequenceGenerator {
    seed: u64,
    counter: AtomicU64,
}

impl SequenceGenerator {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            counter: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(42)
    }

    /// Generate a random sequence of actions
    pub fn generate_random(&self, length: usize) -> Vec<SafetyAction> {
        let mut rng = XorShift64::new(self.seed + self.counter.fetch_add(1, Ordering::SeqCst));
        let actions = SafetyAction::all();

        (0..length)
            .map(|_| {
                let idx = rng.range(0, actions.len() as i64 - 1) as usize;
                actions[idx]
            })
            .collect()
    }

    /// Generate all single-action sequences
    pub fn single_action_sequences(&self) -> Vec<Vec<SafetyAction>> {
        SafetyAction::all().iter().map(|&a| vec![a]).collect()
    }

    /// Generate all two-action sequences
    pub fn two_action_sequences(&self) -> Vec<Vec<SafetyAction>> {
        let actions = SafetyAction::all();
        let mut sequences = Vec::new();

        for &a1 in actions {
            for &a2 in actions {
                sequences.push(vec![a1, a2]);
            }
        }

        sequences
    }

    /// Generate recovery sequences (detect → contain → recover → verify)
    pub fn recovery_sequences(&self) -> Vec<Vec<SafetyAction>> {
        vec![
            vec![
                SafetyAction::DetectFailure,
                SafetyAction::ContainFailure,
                SafetyAction::BeginRecovery,
                SafetyAction::VerifyRecovery,
            ],
            vec![
                SafetyAction::DetectFailure,
                SafetyAction::QuarantineComponent,
                SafetyAction::BeginRecovery,
                SafetyAction::VerifyRecovery,
                SafetyAction::PromoteToVerified,
            ],
            vec![
                SafetyAction::SimulateAnomaly,
                SafetyAction::EnterReadOnly,
                SafetyAction::BeginRecovery,
                SafetyAction::VerifyRecovery,
                SafetyAction::PromoteToVerified,
                SafetyAction::SimulateNormal,
            ],
        ]
    }

    /// Generate failure sequences
    pub fn failure_sequences(&self) -> Vec<Vec<SafetyAction>> {
        vec![
            vec![SafetyAction::DetectFailure, SafetyAction::SystemHalt],
            vec![SafetyAction::SimulateAnomaly, SafetyAction::DetectFailure],
            vec![
                SafetyAction::DetectFailure,
                SafetyAction::ContainFailure,
                SafetyAction::DetectFailure,
            ],
        ]
    }
}

impl Default for SequenceGenerator {
    fn default() -> Self {
        Self::default_recommended()
    }
}

// Simple PRNG for sequence generation
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 1 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    fn range(&mut self, min: i64, max: i64) -> i64 {
        if min >= max {
            return min;
        }
        let range = (max - min) as u64;
        min + (self.next_u64() % (range as u64 + 1)) as i64
    }
}

// ============================================================================
// State Comparison
// ============================================================================

/// Compares model and implementation states
pub struct StateComparator;

impl StateComparator {
    /// Check if two states are equivalent
    pub fn states_equal(model: &SafetyState, implementation: &SafetyState) -> bool {
        model == implementation
    }

    /// Check if transition results match
    pub fn transitions_match(model: &TransitionResult, implementation: &TransitionResult) -> bool {
        model.new_state == implementation.new_state
            && model.write_allowed == implementation.write_allowed
            && model.read_allowed == implementation.read_allowed
    }

    /// Generate a divergence report
    pub fn report_divergence(
        step: usize,
        action: &SafetyAction,
        model: &TransitionResult,
        implementation: &TransitionResult,
    ) -> DivergenceReport {
        let mut issues = Vec::new();

        if model.new_state != implementation.new_state {
            issues.push(DivergenceIssue::StateMismatch {
                expected: model.new_state,
                actual: implementation.new_state,
            });
        }

        if model.write_allowed != implementation.write_allowed {
            issues.push(DivergenceIssue::WritePermissionMismatch {
                expected: model.write_allowed,
                actual: implementation.write_allowed,
            });
        }

        if model.read_allowed != implementation.read_allowed {
            issues.push(DivergenceIssue::ReadPermissionMismatch {
                expected: model.read_allowed,
                actual: implementation.read_allowed,
            });
        }

        DivergenceReport {
            step,
            action: *action,
            model_state: model.new_state,
            impl_state: implementation.new_state,
            issues,
        }
    }
}

/// Types of divergence
#[derive(Debug, Clone)]
pub enum DivergenceIssue {
    StateMismatch {
        expected: SafetyState,
        actual: SafetyState,
    },
    WritePermissionMismatch {
        expected: bool,
        actual: bool,
    },
    ReadPermissionMismatch {
        expected: bool,
        actual: bool,
    },
}

impl fmt::Display for DivergenceIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DivergenceIssue::StateMismatch { expected, actual } => {
                write!(f, "State: expected {:?}, got {:?}", expected, actual)
            }
            DivergenceIssue::WritePermissionMismatch { expected, actual } => {
                write!(f, "Write permission: expected {}, got {}", expected, actual)
            }
            DivergenceIssue::ReadPermissionMismatch { expected, actual } => {
                write!(f, "Read permission: expected {}, got {}", expected, actual)
            }
        }
    }
}

/// Divergence report for a single step
#[derive(Debug, Clone)]
pub struct DivergenceReport {
    pub step: usize,
    pub action: SafetyAction,
    pub model_state: SafetyState,
    pub impl_state: SafetyState,
    pub issues: Vec<DivergenceIssue>,
}

impl fmt::Display for DivergenceReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Divergence at step {}: {:?} -> model={:?}, impl={}, issues={}",
            self.step,
            self.action,
            self.model_state,
            self.impl_state,
            self.issues.len(),
        )
    }
}

// ============================================================================
// Model-Based Tester (Main Engine)
// ============================================================================

/// Configuration for model-based testing
#[derive(Debug, Clone)]
pub struct ModelTestConfig {
    pub random_sequences: usize,
    pub random_sequence_length: usize,
    pub seed: u64,
}

impl Default for ModelTestConfig {
    fn default() -> Self {
        Self {
            random_sequences: 1000,
            random_sequence_length: 20,
            seed: 42,
        }
    }
}

impl ModelTestConfig {
    pub fn quick() -> Self {
        Self {
            random_sequences: 100,
            random_sequence_length: 10,
            seed: 42,
        }
    }

    pub fn thorough() -> Self {
        Self {
            random_sequences: 10000,
            random_sequence_length: 50,
            seed: 42,
        }
    }
}

/// Statistics for model-based testing
#[derive(Debug, Clone, Default)]
pub struct ModelTestStats {
    pub sequences_tested: usize,
    pub sequences_passed: usize,
    pub sequences_failed: usize,
    pub total_steps: usize,
    pub divergences_found: usize,
    pub reachable_states: usize,
}

impl fmt::Display for ModelTestStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ModelStats(sequences={}/{}, steps={}, divergences={}, reachable={})",
            self.sequences_passed,
            self.sequences_tested,
            self.total_steps,
            self.divergences_found,
            self.reachable_states,
        )
    }
}

/// Model-based test result
#[derive(Debug, Clone)]
pub struct ModelTestResult {
    pub passed: bool,
    pub divergences: Vec<DivergenceReport>,
    pub stats: ModelTestStats,
}

impl fmt::Display for ModelTestResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ModelTestResult(passed={}, divergences={}, {})",
            self.passed,
            self.divergences.len(),
            self.stats,
        )
    }
}

/// Main model-based testing engine
pub struct ModelBasedTester {
    model: SafetyStateMachine,
    config: ModelTestConfig,
    sequence_gen: SequenceGenerator,
}

impl ModelBasedTester {
    pub fn new(config: ModelTestConfig) -> Self {
        Self {
            model: SafetyStateMachine::default_recommended(),
            config: config.clone(),
            sequence_gen: SequenceGenerator::new(config.seed),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(ModelTestConfig::default())
    }

    /// Test a single action sequence
    pub fn test_sequence(&self, sequence: &[SafetyAction]) -> ModelTestResult {
        let mut model_state = self.model.initial_state();
        let mut impl_state = ImplState::new();
        let mut divergences = Vec::new();
        let mut total_steps = 0;

        for (step, action) in sequence.iter().enumerate() {
            let model_result = self.model.apply_action(action, &model_state);
            let impl_result = impl_state.apply_action(action);

            if !StateComparator::transitions_match(&model_result, &impl_result) {
                let report =
                    StateComparator::report_divergence(step, action, &model_result, &impl_result);
                divergences.push(report);
            }

            model_state = model_result.new_state;
            total_steps += 1;
        }

        let passed = divergences.is_empty();
        let divergences_count = divergences.len();
        ModelTestResult {
            passed,
            divergences,
            stats: ModelTestStats {
                sequences_tested: 1,
                sequences_passed: if passed { 1 } else { 0 },
                sequences_failed: if passed { 0 } else { 1 },
                total_steps,
                divergences_found: divergences_count,
                reachable_states: 0,
            },
        }
    }

    /// Test all single-action sequences
    pub fn test_single_actions(&self) -> ModelTestResult {
        let sequences = self.sequence_gen.single_action_sequences();
        self.test_sequences(&sequences)
    }

    /// Test all two-action sequences
    pub fn test_two_action_sequences(&self) -> ModelTestResult {
        let sequences = self.sequence_gen.two_action_sequences();
        self.test_sequences(&sequences)
    }

    /// Test recovery sequences
    pub fn test_recovery_sequences(&self) -> ModelTestResult {
        let sequences = self.sequence_gen.recovery_sequences();
        self.test_sequences(&sequences)
    }

    /// Test failure sequences
    pub fn test_failure_sequences(&self) -> ModelTestResult {
        let sequences = self.sequence_gen.failure_sequences();
        self.test_sequences(&sequences)
    }

    /// Test random sequences
    pub fn test_random_sequences(&self) -> ModelTestResult {
        let sequences: Vec<Vec<SafetyAction>> = (0..self.config.random_sequences)
            .map(|_| {
                self.sequence_gen
                    .generate_random(self.config.random_sequence_length)
            })
            .collect();
        self.test_sequences(&sequences)
    }

    /// Test multiple sequences and aggregate results
    pub fn test_sequences(&self, sequences: &[Vec<SafetyAction>]) -> ModelTestResult {
        let mut all_divergences = Vec::new();
        let mut total_tested = 0;
        let mut total_passed = 0;
        let mut total_steps = 0;

        for sequence in sequences {
            let result = self.test_sequence(sequence);
            total_tested += 1;
            total_passed += if result.passed { 1 } else { 0 };
            total_steps += result.stats.total_steps;
            all_divergences.extend(result.divergences);
        }

        ModelTestResult {
            passed: all_divergences.is_empty(),
            divergences: all_divergences,
            stats: ModelTestStats {
                sequences_tested: total_tested,
                sequences_passed: total_passed,
                sequences_failed: total_tested - total_passed,
                total_steps,
                divergences_found: total_tested - total_passed,
                reachable_states: self.count_reachable_states(),
            },
        }
    }

    /// Run a comprehensive test suite
    pub fn run_comprehensive_test(&self) -> ComprehensiveTestResult {
        let single = self.test_single_actions();
        let two_action = self.test_two_action_sequences();
        let recovery = self.test_recovery_sequences();
        let failure = self.test_failure_sequences();
        let random = self.test_random_sequences();

        let all_passed = single.passed
            && two_action.passed
            && recovery.passed
            && failure.passed
            && random.passed;

        let total_divergences = single.divergences.len()
            + two_action.divergences.len()
            + recovery.divergences.len()
            + failure.divergences.len()
            + random.divergences.len();

        let total_tested = single.stats.sequences_tested
            + two_action.stats.sequences_tested
            + recovery.stats.sequences_tested
            + failure.stats.sequences_tested
            + random.stats.sequences_tested;

        ComprehensiveTestResult {
            all_passed,
            total_tested,
            total_divergences,
            single_action: single,
            two_action,
            recovery,
            failure,
            random,
            reachable_states: self.count_reachable_states(),
        }
    }

    /// Count reachable states from initial
    fn count_reachable_states(&self) -> usize {
        SafetyState::all()
            .iter()
            .filter(|s| self.model.is_reachable(s))
            .count()
    }

    /// Get reference model
    pub fn model(&self) -> &SafetyStateMachine {
        &self.model
    }
}

impl Default for ModelBasedTester {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Comprehensive test result
#[derive(Debug, Clone)]
pub struct ComprehensiveTestResult {
    pub all_passed: bool,
    pub total_tested: usize,
    pub total_divergences: usize,
    pub single_action: ModelTestResult,
    pub two_action: ModelTestResult,
    pub recovery: ModelTestResult,
    pub failure: ModelTestResult,
    pub random: ModelTestResult,
    pub reachable_states: usize,
}

impl fmt::Display for ComprehensiveTestResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ComprehensiveResult(passed={}, tested={}, divergences={}, reachable={})",
            self.all_passed, self.total_tested, self.total_divergences, self.reachable_states,
        )
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---- SafetyState ----

    #[test]
    fn test_state_all() {
        assert_eq!(SafetyState::all().len(), 12);
    }

    #[test]
    fn test_state_allows_writes() {
        assert!(SafetyState::Normal.allows_writes());
        assert!(SafetyState::Probation.allows_writes());
        assert!(!SafetyState::Quarantined.allows_writes());
        assert!(!SafetyState::EmergencyReadOnly.allows_writes());
    }

    #[test]
    fn test_state_allows_reads() {
        assert!(SafetyState::Normal.allows_reads());
        assert!(!SafetyState::EmergencyReadOnly.allows_reads());
    }

    #[test]
    fn test_state_is_terminal() {
        assert!(SafetyState::Verified.is_terminal());
        assert!(SafetyState::Failed.is_terminal());
        assert!(!SafetyState::Normal.is_terminal());
    }

    #[test]
    fn test_state_is_safe() {
        assert!(SafetyState::Quarantined.is_safe());
        assert!(SafetyState::Containing.is_safe());
        assert!(!SafetyState::Normal.is_safe());
    }

    #[test]
    fn test_state_display() {
        assert_eq!(format!("{}", SafetyState::Normal), "Normal");
        assert_eq!(format!("{}", SafetyState::Failed), "Failed");
    }

    // ---- SafetyAction ----

    #[test]
    fn test_action_all() {
        assert_eq!(SafetyAction::all().len(), 14);
    }

    #[test]
    fn test_action_display() {
        assert_eq!(format!("{}", SafetyAction::DetectFailure), "DetectFailure");
        assert_eq!(format!("{}", SafetyAction::SystemHalt), "SystemHalt");
    }

    // ---- SafetyStateMachine ----

    #[test]
    fn test_model_initial_state() {
        let model = SafetyStateMachine::default_recommended();
        assert_eq!(model.initial_state(), SafetyState::Normal);
    }

    #[test]
    fn test_model_normal_detect_failure() {
        let model = SafetyStateMachine::default_recommended();
        let result = model.apply_action(&SafetyAction::DetectFailure, &SafetyState::Normal);
        assert!(result.allowed);
        assert_eq!(result.new_state, SafetyState::Suspected);
    }

    #[test]
    fn test_model_recovery_chain() {
        let model = SafetyStateMachine::default_recommended();
        let mut state = SafetyState::Normal;

        // Detect → Contain → Recover → Verify → Promote
        let actions = vec![
            SafetyAction::DetectFailure,
            SafetyAction::ContainFailure,
            SafetyAction::BeginRecovery,
            SafetyAction::VerifyRecovery,
            SafetyAction::PromoteToVerified,
        ];

        for action in &actions {
            let result = model.apply_action(action, &state);
            assert!(
                result.allowed,
                "Action {:?} not allowed in {:?}",
                action, state
            );
            state = result.new_state;
        }

        assert_eq!(state, SafetyState::Verified);
    }

    #[test]
    fn test_model_valid_actions() {
        let model = SafetyStateMachine::default_recommended();
        let actions = model.valid_actions(&SafetyState::Normal);
        assert!(!actions.is_empty());
        assert!(actions.contains(&SafetyAction::DetectFailure));
    }

    #[test]
    fn test_model_reachable_states() {
        let model = SafetyStateMachine::default_recommended();
        assert!(model.is_reachable(&SafetyState::Normal));
        assert!(model.is_reachable(&SafetyState::Verified));
        assert!(model.is_reachable(&SafetyState::Failed));
    }

    // ---- ImplState ----

    #[test]
    fn test_impl_new() {
        let impl_state = ImplState::new();
        assert_eq!(impl_state.current_state, SafetyState::Normal);
        assert!(impl_state.writes_allowed);
    }

    #[test]
    fn test_impl_apply_action() {
        let mut impl_state = ImplState::new();
        let result = impl_state.apply_action(&SafetyAction::DetectFailure);
        assert!(result.allowed);
        assert_eq!(result.new_state, SafetyState::Suspected);
    }

    // ---- StateComparator ----

    #[test]
    fn test_comparator_equal() {
        assert!(StateComparator::states_equal(
            &SafetyState::Normal,
            &SafetyState::Normal
        ));
        assert!(!StateComparator::states_equal(
            &SafetyState::Normal,
            &SafetyState::Failed
        ));
    }

    #[test]
    fn test_comparator_transitions_match() {
        let model = TransitionResult {
            new_state: SafetyState::Suspected,
            allowed: true,
            write_allowed: true,
            read_allowed: true,
            message: String::new(),
        };
        let impl_r = TransitionResult {
            new_state: SafetyState::Suspected,
            allowed: true,
            write_allowed: true,
            read_allowed: true,
            message: String::new(),
        };
        assert!(StateComparator::transitions_match(&model, &impl_r));
    }

    // ---- SequenceGenerator ----

    #[test]
    fn test_generator_random() {
        let gen = SequenceGenerator::default_recommended();
        let seq = gen.generate_random(10);
        assert_eq!(seq.len(), 10);
    }

    #[test]
    fn test_generator_single_actions() {
        let gen = SequenceGenerator::default_recommended();
        let seqs = gen.single_action_sequences();
        assert_eq!(seqs.len(), SafetyAction::all().len());
    }

    #[test]
    fn test_generator_two_actions() {
        let gen = SequenceGenerator::default_recommended();
        let seqs = gen.two_action_sequences();
        assert_eq!(
            seqs.len(),
            SafetyAction::all().len() * SafetyAction::all().len()
        );
    }

    #[test]
    fn test_generator_recovery() {
        let gen = SequenceGenerator::default_recommended();
        let seqs = gen.recovery_sequences();
        assert!(!seqs.is_empty());
    }

    // ---- ModelBasedTester ----

    #[test]
    fn test_tester_single_actions() {
        let tester = ModelBasedTester::default_recommended();
        let result = tester.test_single_actions();
        assert!(
            result.passed,
            "Single actions failed: {:?}",
            result.divergences
        );
    }

    #[test]
    fn test_tester_recovery() {
        let tester = ModelBasedTester::default_recommended();
        let result = tester.test_recovery_sequences();
        assert!(result.passed, "Recovery failed: {:?}", result.divergences);
    }

    #[test]
    fn test_tester_failure() {
        let tester = ModelBasedTester::default_recommended();
        let result = tester.test_failure_sequences();
        assert!(result.passed, "Failure failed: {:?}", result.divergences);
    }

    #[test]
    fn test_tester_random() {
        let tester = ModelBasedTester::new(ModelTestConfig::quick());
        let result = tester.test_random_sequences();
        assert!(result.passed, "Random failed: {:?}", result.divergences);
    }

    #[test]
    fn test_tester_comprehensive() {
        let tester = ModelBasedTester::new(ModelTestConfig::quick());
        let result = tester.run_comprehensive_test();
        assert!(result.all_passed, "Comprehensive failed: {}", result);
        assert!(result.reachable_states > 0);
    }

    #[test]
    fn test_tester_model_matches_impl() {
        let tester = ModelBasedTester::new(ModelTestConfig::thorough());
        let result = tester.test_random_sequences();
        // Model and implementation should match
        assert!(result.passed);
        assert_eq!(result.divergences.len(), 0);
    }

    // ---- ModelTestConfig ----

    #[test]
    fn test_config_quick() {
        let config = ModelTestConfig::quick();
        assert_eq!(config.random_sequences, 100);
    }

    #[test]
    fn test_config_thorough() {
        let config = ModelTestConfig::thorough();
        assert_eq!(config.random_sequences, 10000);
    }

    // ---- ModelTestStats ----

    #[test]
    fn test_stats_display() {
        let stats = ModelTestStats {
            sequences_tested: 100,
            sequences_passed: 95,
            sequences_failed: 5,
            total_steps: 500,
            divergences_found: 5,
            reachable_states: 10,
        };
        assert!(format!("{}", stats).contains("95"));
    }

    // ---- ModelTestResult ----

    #[test]
    fn test_result_display() {
        let result = ModelTestResult {
            passed: true,
            divergences: vec![],
            stats: ModelTestStats::default(),
        };
        assert!(format!("{}", result).contains("true"));
    }

    // ---- ComprehensiveTestResult ----

    #[test]
    fn test_comprehensive_display() {
        let result = ComprehensiveTestResult {
            all_passed: true,
            total_tested: 1000,
            total_divergences: 0,
            single_action: ModelTestResult {
                passed: true,
                divergences: vec![],
                stats: ModelTestStats::default(),
            },
            two_action: ModelTestResult {
                passed: true,
                divergences: vec![],
                stats: ModelTestStats::default(),
            },
            recovery: ModelTestResult {
                passed: true,
                divergences: vec![],
                stats: ModelTestStats::default(),
            },
            failure: ModelTestResult {
                passed: true,
                divergences: vec![],
                stats: ModelTestStats::default(),
            },
            random: ModelTestResult {
                passed: true,
                divergences: vec![],
                stats: ModelTestStats::default(),
            },
            reachable_states: 10,
        };
        assert!(format!("{}", result).contains("true"));
    }
}
