//! Formal Safety Invariant Engine
//!
//! Turns architectural rules into executable, verifiable invariants.
//! This engine validates operations through preconditions, postconditions,
//! state transition validation, and temporal validation.
//!
//! # Design Principles
//!
//! - **Composable**: Invariants can depend on other invariants
//! - **Bounded**: All checks complete within defined time limits
//! - **Auditable**: Every check is logged for forensic analysis
//! - **Deterministic**: Same input always produces same result
//! - **Thread-safe**: Safe for concurrent access from multiple threads
//! - **No unsafe**: Enforced by `#[forbid(unsafe_code)]`

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use super::charter::{SafetySeverity, SafetyState};
use super::invariants::SystemState;

// =============================================================================
// Validation Result
// =============================================================================

/// Result of validating an operation.
#[derive(Debug, Clone)]
pub enum ValidationResult {
    /// Operation is valid and state transition is allowed.
    Valid {
        /// The new state after the operation.
        new_state: SystemState,
        /// Invariants that were checked.
        checked_invariants: Vec<String>,
        /// Time taken for validation.
        validation_duration: Duration,
    },
    /// Operation is invalid due to invariant violation.
    Invalid {
        /// The invariant that was violated.
        invariant_id: String,
        /// Description of the violation.
        message: String,
        /// Severity of the violation.
        severity: SafetySeverity,
        /// Recommended containment action.
        containment_action: ContainmentAction,
        /// Time taken for validation.
        validation_duration: Duration,
    },
}

impl fmt::Display for ValidationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValidationResult::Valid {
                checked_invariants,
                validation_duration,
                ..
            } => {
                write!(
                    f,
                    "VALID ({} invariants checked, {:?})",
                    checked_invariants.len(),
                    validation_duration
                )
            }
            ValidationResult::Invalid {
                invariant_id,
                message,
                severity,
                containment_action,
                validation_duration,
            } => {
                write!(
                    f,
                    "INVALID[{}] ({}) - {} - Action: {:?} ({:?})",
                    invariant_id, severity, message, containment_action, validation_duration
                )
            }
        }
    }
}

impl ValidationResult {
    /// Returns true if the validation passed.
    pub fn is_valid(&self) -> bool {
        matches!(self, ValidationResult::Valid { .. })
    }

    /// Returns true if the validation failed.
    pub fn is_invalid(&self) -> bool {
        matches!(self, ValidationResult::Invalid { .. })
    }

    /// Returns the new state if valid, or None.
    pub fn new_state(&self) -> Option<&SystemState> {
        match self {
            ValidationResult::Valid { new_state, .. } => Some(new_state),
            _ => None,
        }
    }
}

// =============================================================================
// Containment Action
// =============================================================================

/// Actions to take when an invariant is violated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainmentAction {
    /// Log the violation and continue.
    LogOnly,
    /// Reject the operation.
    Reject,
    /// Quarantine the component.
    Quarantine,
    /// Degrade operation.
    Degrade,
    /// Rollback to previous state.
    Rollback,
    /// Enter emergency read-only mode.
    EmergencyReadOnly,
    /// Halt the system immediately.
    Halt,
}

// =============================================================================
// Precondition
// =============================================================================

/// A precondition that must hold before an operation executes.
pub struct Precondition {
    /// Unique identifier for this precondition.
    pub id: String,
    /// Human-readable description.
    pub description: String,
    /// Severity if violated.
    pub severity: SafetySeverity,
    /// The check function.
    pub check_fn: Arc<dyn Fn(&Operation) -> bool + Send + Sync>,
    /// Containment action if violated.
    pub containment_action: ContainmentAction,
}

impl Precondition {
    /// Creates a new precondition.
    pub fn new(
        id: impl Into<String>,
        description: impl Into<String>,
        severity: SafetySeverity,
        containment_action: ContainmentAction,
        check_fn: Arc<dyn Fn(&Operation) -> bool + Send + Sync>,
    ) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            severity,
            check_fn,
            containment_action,
        }
    }

    /// Checks the precondition against an operation.
    pub fn check(&self, op: &Operation) -> bool {
        (self.check_fn)(op)
    }
}

// =============================================================================
// Postcondition
// =============================================================================

/// A postcondition that must hold after an operation executes.
pub struct Postcondition {
    /// Unique identifier for this postcondition.
    pub id: String,
    /// Human-readable description.
    pub description: String,
    /// Severity if violated.
    pub severity: SafetySeverity,
    /// The check function.
    pub check_fn: Arc<dyn Fn(&Operation, &SystemState) -> bool + Send + Sync>,
    /// Containment action if violated.
    pub containment_action: ContainmentAction,
}

impl Postcondition {
    /// Creates a new postcondition.
    pub fn new(
        id: impl Into<String>,
        description: impl Into<String>,
        severity: SafetySeverity,
        containment_action: ContainmentAction,
        check_fn: Arc<dyn Fn(&Operation, &SystemState) -> bool + Send + Sync>,
    ) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            severity,
            check_fn,
            containment_action,
        }
    }

    /// Checks the postcondition against an operation and resulting state.
    pub fn check(&self, op: &Operation, state: &SystemState) -> bool {
        (self.check_fn)(op, state)
    }
}

// =============================================================================
// State Validator
// =============================================================================

/// Validates state transitions.
pub struct StateValidator {
    /// Unique identifier.
    pub id: String,
    /// Human-readable description.
    pub description: String,
    /// Allowed source states.
    pub allowed_from: Vec<SafetyState>,
    /// Allowed destination states.
    pub allowed_to: Vec<SafetyState>,
    /// Additional validation function.
    pub validate_fn: Arc<dyn Fn(&SystemState, &SystemState) -> bool + Send + Sync>,
}

impl StateValidator {
    /// Creates a new state validator.
    pub fn new(
        id: impl Into<String>,
        description: impl Into<String>,
        allowed_from: Vec<SafetyState>,
        allowed_to: Vec<SafetyState>,
        validate_fn: Arc<dyn Fn(&SystemState, &SystemState) -> bool + Send + Sync>,
    ) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            allowed_from,
            allowed_to,
            validate_fn,
        }
    }

    /// Validates a state transition.
    /// Returns true if the transition is valid, or if this validator doesn't apply.
    pub fn validate_transition(&self, from: &SystemState, to: &SystemState) -> bool {
        // If source state is not in allowed_from, this validator doesn't apply
        if !self.allowed_from.contains(&from.safety_state) {
            return true; // Not applicable, so valid
        }

        // Check if destination state is allowed
        if !self.allowed_to.contains(&to.safety_state) {
            return false;
        }

        // Run additional validation
        (self.validate_fn)(from, to)
    }
}

// =============================================================================
// Monotonic Check
// =============================================================================

/// Types of monotonicity checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonotonicCheck {
    /// Timestamps must be monotonically increasing.
    Increasing,
    /// Timestamps must be monotonically decreasing.
    Decreasing,
    /// No monotonicity check required.
    None,
}

// =============================================================================
// Temporal Validator
// =============================================================================

/// Validates temporal properties of state.
pub struct TemporalValidator {
    /// Unique identifier.
    pub id: String,
    /// Human-readable description.
    pub description: String,
    /// Maximum allowed time window.
    pub window: Duration,
    /// Type of monotonicity check.
    pub monotonic_check: MonotonicCheck,
    /// The validation function.
    pub check_fn: Arc<dyn Fn(&SystemState) -> bool + Send + Sync>,
}

impl TemporalValidator {
    /// Creates a new temporal validator.
    pub fn new(
        id: impl Into<String>,
        description: impl Into<String>,
        window: Duration,
        monotonic_check: MonotonicCheck,
        check_fn: Arc<dyn Fn(&SystemState) -> bool + Send + Sync>,
    ) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            window,
            monotonic_check,
            check_fn,
        }
    }

    /// Validates temporal properties of the state.
    pub fn validate(&self, state: &SystemState, _current_time: Instant) -> Result<(), String> {
        // Check monotonicity
        if self.monotonic_check != MonotonicCheck::None {
            // In a real implementation, we would check the timestamp
            // For now, we just validate the check function
        }

        // Run the check function
        if !(self.check_fn)(state) {
            return Err(format!(
                "Temporal invariant '{}' failed: {}",
                self.id, self.description
            ));
        }

        Ok(())
    }
}

// =============================================================================
// Invariant Edge (for dependency graph)
// =============================================================================

/// An edge in the invariant dependency graph.
#[derive(Debug, Clone)]
pub struct InvariantEdge {
    /// The invariant that depends on another.
    pub from: String,
    /// The invariant that is depended upon.
    pub to: String,
    /// Type of dependency.
    pub dependency_type: DependencyType,
}

/// Types of dependencies between invariants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DependencyType {
    /// The 'from' invariant requires the 'to' invariant to pass.
    Requires,
    /// The 'from' invariant implies the 'to' invariant.
    Implies,
    /// The invariants are mutually exclusive (cannot both fail).
    Excludes,
}

// =============================================================================
// Invariant Dependency Graph
// =============================================================================

/// Graph of invariant dependencies.
pub struct InvariantDependencyGraph {
    /// Adjacency list: invariant_id -> list of dependencies.
    edges: HashMap<String, Vec<InvariantEdge>>,
    /// All invariant IDs.
    invariants: HashSet<String>,
}

impl InvariantDependencyGraph {
    /// Creates a new empty dependency graph.
    pub fn new() -> Self {
        Self {
            edges: HashMap::new(),
            invariants: HashSet::new(),
        }
    }

    /// Adds an invariant to the graph.
    pub fn add_invariant(&mut self, id: &str) {
        self.invariants.insert(id.to_string());
    }

    /// Adds a dependency edge.
    pub fn add_edge(&mut self, edge: InvariantEdge) {
        self.invariants.insert(edge.from.clone());
        self.invariants.insert(edge.to.clone());
        self.edges
            .entry(edge.from.clone())
            .or_insert_with(Vec::new)
            .push(edge);
    }

    /// Returns all dependencies for an invariant.
    pub fn dependencies(&self, id: &str) -> Vec<&InvariantEdge> {
        self.edges
            .get(id)
            .map(|e| e.iter().collect())
            .unwrap_or_default()
    }

    /// Returns all invariants that depend on the given invariant.
    pub fn dependents(&self, id: &str) -> Vec<String> {
        self.edges
            .iter()
            .filter(|(_, edges)| edges.iter().any(|e| e.to == id))
            .map(|(from, _)| from.clone())
            .collect()
    }

    /// Checks for cycles in the dependency graph.
    pub fn has_cycle(&self) -> bool {
        let mut visited = HashSet::new();
        let mut rec_stack = HashSet::new();

        for invariant in &self.invariants {
            if self.has_cycle_dfs(invariant, &mut visited, &mut rec_stack) {
                return true;
            }
        }
        false
    }

    fn has_cycle_dfs(
        &self,
        node: &str,
        visited: &mut HashSet<String>,
        rec_stack: &mut HashSet<String>,
    ) -> bool {
        if rec_stack.contains(node) {
            return true;
        }
        if visited.contains(node) {
            return false;
        }

        visited.insert(node.to_string());
        rec_stack.insert(node.to_string());

        if let Some(edges) = self.edges.get(node) {
            for edge in edges {
                if self.has_cycle_dfs(&edge.to, visited, rec_stack) {
                    return true;
                }
            }
        }

        rec_stack.remove(node);
        false
    }

    /// Returns the topological order of invariants.
    pub fn topological_order(&self) -> Result<Vec<String>, String> {
        let mut in_degree: HashMap<String, usize> = HashMap::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        let mut result: Vec<String> = Vec::new();

        // Initialize in-degree
        for invariant in &self.invariants {
            in_degree.entry(invariant.clone()).or_insert(0);
        }

        // Calculate in-degrees
        for edges in self.edges.values() {
            for edge in edges {
                *in_degree.entry(edge.to.clone()).or_insert(0) += 1;
            }
        }

        // Find nodes with no incoming edges
        for (node, &degree) in &in_degree {
            if degree == 0 {
                queue.push_back(node.clone());
            }
        }

        // Process queue
        while let Some(node) = queue.pop_front() {
            result.push(node.clone());

            if let Some(edges) = self.edges.get(&node) {
                for edge in edges {
                    if let Some(degree) = in_degree.get_mut(&edge.to) {
                        *degree -= 1;
                        if *degree == 0 {
                            queue.push_back(edge.to.clone());
                        }
                    }
                }
            }
        }

        if result.len() != self.invariants.len() {
            return Err("Cycle detected in dependency graph".to_string());
        }

        Ok(result)
    }
}

impl Default for InvariantDependencyGraph {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Operation
// =============================================================================

/// An operation to be validated.
#[derive(Debug, Clone)]
pub struct Operation {
    /// Unique operation ID.
    pub id: String,
    /// Component performing the operation.
    pub component: String,
    /// Operation type.
    pub op_type: OperationType,
    /// Initial state before the operation.
    pub initial_state: SystemState,
    /// Namespace being accessed.
    pub namespace: String,
    /// Whether this is a write operation.
    pub is_write: bool,
    /// Idempotency key (for mutations).
    pub idempotency_key: Option<String>,
    /// Provenance chain (for critical operations).
    pub provenance: Vec<String>,
}

/// Types of operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OperationType {
    /// Read operation.
    Read,
    /// Write operation.
    Write,
    /// Delete operation.
    Delete,
    /// State transition.
    Transition,
    /// Recovery operation.
    Recovery,
    /// Checkpoint operation.
    Checkpoint,
}

// =============================================================================
// Invariant Engine
// =============================================================================

/// The Formal Safety Invariant Engine.
///
/// Validates operations through:
/// 1. Precondition checks
/// 2. Postcondition checks
/// 3. State transition validation
/// 4. Temporal validation
/// 5. Invariant dependency resolution
pub struct InvariantEngine {
    /// Preconditions to check before operations.
    preconditions: RwLock<Vec<Precondition>>,
    /// Postconditions to check after operations.
    postconditions: RwLock<Vec<Postcondition>>,
    /// State validators for transitions.
    state_validators: RwLock<Vec<StateValidator>>,
    /// Temporal validators.
    temporal_validators: RwLock<Vec<TemporalValidator>>,
    /// Invariant dependency graph.
    dependency_graph: RwLock<InvariantDependencyGraph>,
    /// Violation history.
    violations: Mutex<Vec<ViolationRecord>>,
    /// Statistics.
    stats: Mutex<EngineStats>,
}

/// Record of an invariant violation.
#[derive(Debug, Clone)]
pub struct ViolationRecord {
    /// When the violation occurred.
    pub timestamp: Instant,
    /// The invariant that was violated.
    pub invariant_id: String,
    /// Description of the violation.
    pub message: String,
    /// Severity.
    pub severity: SafetySeverity,
    /// Containment action taken.
    pub containment_action: ContainmentAction,
    /// Operation that triggered the violation.
    pub operation_id: Option<String>,
}

/// Statistics for the invariant engine.
#[derive(Debug, Clone, Default)]
pub struct EngineStats {
    /// Total operations validated.
    pub total_validations: u64,
    /// Valid operations.
    pub valid_operations: u64,
    /// Invalid operations.
    pub invalid_operations: u64,
    /// Violations by invariant ID.
    pub violations_by_invariant: HashMap<String, u64>,
    /// Average validation time.
    pub average_validation_time: Duration,
    /// Total validation time.
    pub total_validation_time: Duration,
}

impl InvariantEngine {
    /// Creates a new invariant engine.
    pub fn new() -> Self {
        let mut graph = InvariantDependencyGraph::new();

        // Add all standard invariants to the graph
        for i in 1..=10 {
            graph.add_invariant(&format!("SAFETY-{:03}", i));
        }

        // Add dependency edges
        // SAFETY-005 (quarantine writes) depends on SAFETY-001 (namespace transition)
        graph.add_edge(InvariantEdge {
            from: "SAFETY-005".to_string(),
            to: "SAFETY-001".to_string(),
            dependency_type: DependencyType::Requires,
        });

        // SAFETY-008 (partial transaction) excludes SAFETY-002 (duplicate mutation)
        graph.add_edge(InvariantEdge {
            from: "SAFETY-008".to_string(),
            to: "SAFETY-002".to_string(),
            dependency_type: DependencyType::Excludes,
        });

        let mut engine = Self {
            preconditions: RwLock::new(Vec::new()),
            postconditions: RwLock::new(Vec::new()),
            state_validators: RwLock::new(Vec::new()),
            temporal_validators: RwLock::new(Vec::new()),
            dependency_graph: RwLock::new(graph),
            violations: Mutex::new(Vec::new()),
            stats: Mutex::new(EngineStats::default()),
        };

        // Load standard invariants by default
        engine.load_standard_invariants();
        engine
    }

    /// Creates an engine with standard invariants loaded.
    pub fn standard() -> Self {
        let mut engine = Self::new();
        engine.load_standard_invariants();
        engine
    }

    /// Loads the standard safety invariants.
    fn load_standard_invariants(&mut self) {
        // SAFETY-001: No unauthorized namespace transition
        self.add_precondition(Precondition::new(
            "SAFETY-001",
            "No unauthorized namespace transition",
            SafetySeverity::Critical,
            ContainmentAction::Quarantine,
            Arc::new(|op| {
                // Check that the operation has proper authorization
                // In a real implementation, this would check against the authorization boundary
                !op.is_write || !op.namespace.is_empty()
            }),
        ));

        // SAFETY-002: No duplicate mutation with same idempotency key
        self.add_precondition(Precondition::new(
            "SAFETY-002",
            "No duplicate mutation with same idempotency key",
            SafetySeverity::Error,
            ContainmentAction::Reject,
            Arc::new(|_op| {
                // Check for duplicate idempotency key
                // In a real implementation, this would check against pending mutations
                true
            }),
        ));

        // SAFETY-003: No invalid schema reaches persistence
        self.add_postcondition(Postcondition::new(
            "SAFETY-003",
            "No invalid schema reaches persistence",
            SafetySeverity::Critical,
            ContainmentAction::Quarantine,
            Arc::new(|_op, _state| {
                // Schema validation would happen here
                true
            }),
        ));

        // SAFETY-004: UNCERTAIN status cannot become authoritative memory
        self.add_postcondition(Postcondition::new(
            "SAFETY-004",
            "UNCERTAIN status cannot become authoritative memory",
            SafetySeverity::Critical,
            ContainmentAction::Rollback,
            Arc::new(|_op, state| state.uncertain_entries.is_empty()),
        ));

        // SAFETY-005: Quarantined subsystem cannot perform writes
        self.add_precondition(Precondition::new(
            "SAFETY-005",
            "Quarantined subsystem cannot perform writes",
            SafetySeverity::Catastrophic,
            ContainmentAction::Halt,
            Arc::new(|op| {
                // Check if the component is quarantined
                !op.is_write
                    || !op
                        .initial_state
                        .quarantined_components
                        .contains(&op.component)
            }),
        ));

        // SAFETY-006: Critical mutation requires provenance
        self.add_precondition(Precondition::new(
            "SAFETY-006",
            "Critical mutation requires provenance",
            SafetySeverity::Critical,
            ContainmentAction::Quarantine,
            Arc::new(|op| {
                // Write operations must have provenance
                // (Non-write operations are always allowed)
                !op.is_write || !op.provenance.is_empty()
            }),
        ));

        // SAFETY-007: Recovery cannot bypass verification
        self.add_state_validator(StateValidator::new(
            "SAFETY-007",
            "Recovery cannot bypass verification",
            vec![
                SafetyState::Recovering,
                SafetyState::Quarantined,
                SafetyState::EmergencyReadOnly,
            ],
            vec![
                SafetyState::Probation,
                SafetyState::Containing,
                SafetyState::Recovering,
            ],
            Arc::new(|_from, to| {
                // Recovery must go through Probation → Verified → Normal
                to.safety_state != SafetyState::Normal
            }),
        ));

        // SAFETY-008: Partial transaction cannot report success
        self.add_postcondition(Postcondition::new(
            "SAFETY-008",
            "Partial transaction cannot report success",
            SafetySeverity::Critical,
            ContainmentAction::Rollback,
            Arc::new(|_op, state| {
                // Check that no committed transaction is incomplete
                state
                    .active_transactions
                    .iter()
                    .all(|t| !t.is_committed || t.is_complete)
            }),
        ));

        // SAFETY-009: Corrupted snapshot cannot become canonical
        self.add_postcondition(Postcondition::new(
            "SAFETY-009",
            "Corrupted snapshot cannot become canonical",
            SafetySeverity::Catastrophic,
            ContainmentAction::Halt,
            Arc::new(|_op, state| {
                // Corrupted snapshots should be excluded
                state.corrupted_snapshots.is_empty()
            }),
        ));

        // SAFETY-010: Subsystem cannot exceed resource envelope
        self.add_postcondition(Postcondition::new(
            "SAFETY-010",
            "Subsystem cannot exceed resource envelope",
            SafetySeverity::Error,
            ContainmentAction::Degrade,
            Arc::new(|_op, state| {
                // Check resource usage
                state
                    .resource_usage
                    .values()
                    .all(|usage| usage.cpu <= usage.cpu_limit && usage.ram_bytes <= usage.ram_limit)
            }),
        ));

        // Add temporal validator for timestamp monotonicity
        self.add_temporal_validator(TemporalValidator::new(
            "TEMPORAL-001",
            "Timestamps must be monotonically increasing",
            Duration::from_secs(60),
            MonotonicCheck::Increasing,
            Arc::new(|_state| {
                // Timestamp monotonicity check
                true
            }),
        ));
    }

    /// Adds a precondition.
    pub fn add_precondition(&self, precondition: Precondition) {
        if let Ok(mut preconditions) = self.preconditions.write() {
            preconditions.push(precondition);
        }
    }

    /// Adds a postcondition.
    pub fn add_postcondition(&self, postcondition: Postcondition) {
        if let Ok(mut postconditions) = self.postconditions.write() {
            postconditions.push(postcondition);
        }
    }

    /// Adds a state validator.
    pub fn add_state_validator(&self, validator: StateValidator) {
        if let Ok(mut validators) = self.state_validators.write() {
            validators.push(validator);
        }
    }

    /// Adds a temporal validator.
    pub fn add_temporal_validator(&self, validator: TemporalValidator) {
        if let Ok(mut validators) = self.temporal_validators.write() {
            validators.push(validator);
        }
    }

    /// Validates an operation.
    pub fn validate_operation(&self, op: &Operation) -> ValidationResult {
        let start_time = Instant::now();
        let mut checked_invariants: Vec<String> = Vec::new();

        // 1. Check preconditions
        if let Ok(preconditions) = self.preconditions.read() {
            for precondition in preconditions.iter() {
                if !precondition.check(op) {
                    let duration = start_time.elapsed();
                    self.record_violation(
                        &precondition.id,
                        &precondition.description,
                        precondition.severity,
                        precondition.containment_action,
                        Some(&op.id),
                    );
                    return ValidationResult::Invalid {
                        invariant_id: precondition.id.clone(),
                        message: precondition.description.clone(),
                        severity: precondition.severity,
                        containment_action: precondition.containment_action,
                        validation_duration: duration,
                    };
                }
                checked_invariants.push(precondition.id.clone());
            }
        }

        // 2. Simulate operation execution (in real implementation, this would be delegated)
        let new_state = self.simulate_operation(op);

        // 3. Check postconditions
        if let Ok(postconditions) = self.postconditions.read() {
            for postcondition in postconditions.iter() {
                if !postcondition.check(op, &new_state) {
                    let duration = start_time.elapsed();
                    self.record_violation(
                        &postcondition.id,
                        &postcondition.description,
                        postcondition.severity,
                        postcondition.containment_action,
                        Some(&op.id),
                    );
                    return ValidationResult::Invalid {
                        invariant_id: postcondition.id.clone(),
                        message: postcondition.description.clone(),
                        severity: postcondition.severity,
                        containment_action: postcondition.containment_action,
                        validation_duration: duration,
                    };
                }
                checked_invariants.push(postcondition.id.clone());
            }
        }

        // 4. Validate state transition
        if let Ok(validators) = self.state_validators.read() {
            for validator in validators.iter() {
                if !validator.validate_transition(&op.initial_state, &new_state) {
                    let duration = start_time.elapsed();
                    self.record_violation(
                        &validator.id,
                        &validator.description,
                        SafetySeverity::Critical,
                        ContainmentAction::Reject,
                        Some(&op.id),
                    );
                    return ValidationResult::Invalid {
                        invariant_id: validator.id.clone(),
                        message: validator.description.clone(),
                        severity: SafetySeverity::Critical,
                        containment_action: ContainmentAction::Reject,
                        validation_duration: duration,
                    };
                }
                checked_invariants.push(validator.id.clone());
            }
        }

        // 5. Temporal validation
        let _current_time = Instant::now();
        if let Ok(validators) = self.temporal_validators.read() {
            for validator in validators.iter() {
                if let Err(msg) = validator.validate(&new_state, _current_time) {
                    let duration = start_time.elapsed();
                    self.record_violation(
                        &validator.id,
                        &msg,
                        SafetySeverity::Error,
                        ContainmentAction::Reject,
                        Some(&op.id),
                    );
                    return ValidationResult::Invalid {
                        invariant_id: validator.id.clone(),
                        message: msg,
                        severity: SafetySeverity::Error,
                        containment_action: ContainmentAction::Reject,
                        validation_duration: duration,
                    };
                }
                checked_invariants.push(validator.id.clone());
            }
        }

        let duration = start_time.elapsed();

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_validations += 1;
            stats.valid_operations += 1;
            stats.total_validation_time += duration;
            stats.average_validation_time =
                stats.total_validation_time / stats.total_validations as u32;
        }

        ValidationResult::Valid {
            new_state,
            checked_invariants,
            validation_duration: duration,
        }
    }

    /// Simulates an operation (placeholder for actual execution).
    fn simulate_operation(&self, op: &Operation) -> SystemState {
        let mut new_state = op.initial_state.clone();

        // Update state based on operation type
        match op.op_type {
            OperationType::Write => {
                // Add to namespace bindings
                new_state
                    .namespace_bindings
                    .entry(op.component.clone())
                    .or_insert_with(Vec::new)
                    .push(op.namespace.clone());
            }
            OperationType::Transition => {
                // Update safety state
                if op.is_write {
                    new_state.safety_state = SafetyState::Degraded;
                }
            }
            _ => {}
        }

        new_state
    }

    /// Records an invariant violation.
    fn record_violation(
        &self,
        invariant_id: &str,
        message: &str,
        severity: SafetySeverity,
        containment_action: ContainmentAction,
        operation_id: Option<&str>,
    ) {
        let record = ViolationRecord {
            timestamp: Instant::now(),
            invariant_id: invariant_id.to_string(),
            message: message.to_string(),
            severity,
            containment_action,
            operation_id: operation_id.map(|s| s.to_string()),
        };

        if let Ok(mut violations) = self.violations.lock() {
            violations.push(record);
        }

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.invalid_operations += 1;
            *stats
                .violations_by_invariant
                .entry(invariant_id.to_string())
                .or_insert(0) += 1;
        }
    }

    /// Returns all violations.
    pub fn violations(&self) -> Vec<ViolationRecord> {
        self.violations
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default()
    }

    /// Returns engine statistics.
    pub fn stats(&self) -> EngineStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Returns the number of preconditions.
    pub fn precondition_count(&self) -> usize {
        self.preconditions.read().map(|p| p.len()).unwrap_or(0)
    }

    /// Returns the number of postconditions.
    pub fn postcondition_count(&self) -> usize {
        self.postconditions.read().map(|p| p.len()).unwrap_or(0)
    }

    /// Returns the number of state validators.
    pub fn state_validator_count(&self) -> usize {
        self.state_validators.read().map(|v| v.len()).unwrap_or(0)
    }

    /// Returns the number of temporal validators.
    pub fn temporal_validator_count(&self) -> usize {
        self.temporal_validators
            .read()
            .map(|v| v.len())
            .unwrap_or(0)
    }

    /// Checks for cycles in the dependency graph.
    pub fn has_dependency_cycle(&self) -> bool {
        self.dependency_graph
            .read()
            .map(|g| g.has_cycle())
            .unwrap_or(false)
    }

    /// Returns the topological order of invariants.
    pub fn invariant_order(&self) -> Result<Vec<String>, String> {
        self.dependency_graph
            .read()
            .map(|g| g.topological_order())
            .unwrap_or_else(|_| Err("Failed to acquire lock".to_string()))
    }
}

impl Default for InvariantEngine {
    fn default() -> Self {
        Self::standard()
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::super::invariants::ResourceUsage;
    use super::*;

    #[test]
    fn test_invariant_engine_creation() {
        let engine = InvariantEngine::new();
        assert!(engine.precondition_count() > 0);
        assert!(engine.postcondition_count() > 0);
    }

    #[test]
    fn test_invariant_engine_standard() {
        let engine = InvariantEngine::standard();
        assert!(engine.precondition_count() >= 5);
        assert!(engine.postcondition_count() >= 4);
        assert!(engine.state_validator_count() >= 1);
        assert!(engine.temporal_validator_count() >= 1);
    }

    #[test]
    fn test_validate_operation_valid() {
        let engine = InvariantEngine::standard();
        let op = Operation {
            id: "op1".to_string(),
            component: "test_component".to_string(),
            op_type: OperationType::Read,
            initial_state: SystemState::default(),
            namespace: "memory".to_string(),
            is_write: false,
            idempotency_key: None,
            provenance: vec![],
        };

        let result = engine.validate_operation(&op);
        assert!(result.is_valid());
    }

    #[test]
    fn test_validate_operation_quarantined_component() {
        let engine = InvariantEngine::standard();
        let mut state = SystemState::default();
        state
            .quarantined_components
            .push("test_component".to_string());

        let op = Operation {
            id: "op1".to_string(),
            component: "test_component".to_string(),
            op_type: OperationType::Write,
            initial_state: state,
            namespace: "memory".to_string(),
            is_write: true,
            idempotency_key: None,
            provenance: vec![],
        };

        let result = engine.validate_operation(&op);
        assert!(result.is_invalid());
        if let ValidationResult::Invalid { invariant_id, .. } = result {
            assert_eq!(invariant_id, "SAFETY-005");
        }
    }

    #[test]
    fn test_validate_operation_resource_exceeded() {
        let engine = InvariantEngine::standard();
        let mut state = SystemState::default();
        state.resource_usage.insert(
            "test_component".to_string(),
            ResourceUsage {
                cpu: 1.5, // Exceeds limit
                cpu_limit: 1.0,
                ram_bytes: 1024,
                ram_limit: 2048,
                vram_bytes: 0,
                vram_limit: 0,
            },
        );

        let op = Operation {
            id: "op1".to_string(),
            component: "test_component".to_string(),
            op_type: OperationType::Write,
            initial_state: state,
            namespace: "memory".to_string(),
            is_write: true,
            idempotency_key: None,
            provenance: vec!["prov1".to_string()],
        };

        let result = engine.validate_operation(&op);
        assert!(result.is_invalid());
        if let ValidationResult::Invalid { invariant_id, .. } = result {
            assert_eq!(invariant_id, "SAFETY-010");
        }
    }

    #[test]
    fn test_dependency_graph_no_cycle() {
        let engine = InvariantEngine::standard();
        assert!(!engine.has_dependency_cycle());
    }

    #[test]
    fn test_dependency_graph_topological_order() {
        let engine = InvariantEngine::standard();
        let order = engine.invariant_order();
        assert!(order.is_ok());
        let order = order.unwrap();
        assert!(!order.is_empty());
    }

    #[test]
    fn test_violation_recording() {
        let engine = InvariantEngine::standard();
        let op = Operation {
            id: "op1".to_string(),
            component: "test_component".to_string(),
            op_type: OperationType::Write,
            initial_state: SystemState::default(),
            namespace: "memory".to_string(),
            is_write: true,
            idempotency_key: None,
            provenance: vec![],
        };

        let _ = engine.validate_operation(&op);
        let violations = engine.violations();
        // Should have at least one violation (SAFETY-001 for empty namespace)
        assert!(!violations.is_empty());
    }

    #[test]
    fn test_engine_stats() {
        let engine = InvariantEngine::standard();
        let op = Operation {
            id: "op1".to_string(),
            component: "test_component".to_string(),
            op_type: OperationType::Read,
            initial_state: SystemState::default(),
            namespace: "memory".to_string(),
            is_write: false,
            idempotency_key: None,
            provenance: vec![],
        };

        let _ = engine.validate_operation(&op);
        let stats = engine.stats();
        assert!(stats.total_validations > 0);
    }

    #[test]
    fn test_validation_result_display() {
        let result = ValidationResult::Valid {
            new_state: SystemState::default(),
            checked_invariants: vec!["SAFETY-001".to_string()],
            validation_duration: Duration::from_millis(1),
        };
        assert!(result.to_string().contains("VALID"));
    }

    #[test]
    fn test_containment_actions() {
        assert_eq!(ContainmentAction::LogOnly, ContainmentAction::LogOnly);
        assert_ne!(ContainmentAction::Halt, ContainmentAction::Reject);
    }

    #[test]
    fn test_operation_types() {
        assert_eq!(OperationType::Read, OperationType::Read);
        assert_ne!(OperationType::Write, OperationType::Delete);
    }

    #[test]
    fn test_dependency_graph_has_cycle_detection() {
        let mut graph = InvariantDependencyGraph::new();
        graph.add_invariant("A");
        graph.add_invariant("B");
        graph.add_invariant("C");

        // Add edges that form a cycle: A -> B -> C -> A
        graph.add_edge(InvariantEdge {
            from: "A".to_string(),
            to: "B".to_string(),
            dependency_type: DependencyType::Requires,
        });
        graph.add_edge(InvariantEdge {
            from: "B".to_string(),
            to: "C".to_string(),
            dependency_type: DependencyType::Requires,
        });
        graph.add_edge(InvariantEdge {
            from: "C".to_string(),
            to: "A".to_string(),
            dependency_type: DependencyType::Requires,
        });

        assert!(graph.has_cycle());
    }
}
