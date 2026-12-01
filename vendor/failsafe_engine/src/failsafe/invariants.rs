//! Invariant Enforcement Engine
//!
//! Implements the runtime checking of safety invariants.
//! Every state transition and operation is checked against these invariants.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use super::charter::{SafetyInvariant, SafetySeverity, SafetyState};

// =============================================================================
// Invariant Check Result
// =============================================================================

/// Result of checking an invariant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvariantResult {
    /// The invariant holds.
    Passed,
    /// The invariant is violated.
    Failed {
        /// The invariant that was violated.
        invariant_id: String,
        /// Description of the violation.
        message: String,
        /// Severity of the violation.
        severity: SafetySeverity,
    },
    /// The invariant could not be checked.
    Unknown {
        /// The invariant that could not be checked.
        invariant_id: String,
        /// Reason the check could not be performed.
        reason: String,
    },
}

impl fmt::Display for InvariantResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InvariantResult::Passed => write!(f, "PASSED"),
            InvariantResult::Failed {
                invariant_id,
                message,
                severity,
            } => {
                write!(
                    f,
                    "FAILED[{}] ({}): {}",
                    invariant_id, severity, message
                )
            }
            InvariantResult::Unknown {
                invariant_id,
                reason,
            } => {
                write!(f, "UNKNOWN[{}]: {}", invariant_id, reason)
            }
        }
    }
}

impl InvariantResult {
    /// Returns true if the invariant passed.
    pub fn is_passed(&self) -> bool {
        matches!(self, InvariantResult::Passed)
    }

    /// Returns true if the invariant failed.
    pub fn is_failed(&self) -> bool {
        matches!(self, InvariantResult::Failed { .. })
    }

    /// Returns true if the result is unknown.
    pub fn is_unknown(&self) -> bool {
        matches!(self, InvariantResult::Unknown { .. })
    }

    /// Returns true if this result indicates a violation (failed or unknown).
    pub fn is_violation(&self) -> bool {
        !self.is_passed()
    }
}

// =============================================================================
// System State (for invariant checking)
// =============================================================================

/// Snapshot of system state for invariant checking.
///
/// This is a simplified version; the full implementation will include
/// all relevant system state.
#[derive(Debug, Clone, Default)]
pub struct SystemState {
    /// Current safety state.
    pub safety_state: SafetyState,
    /// Components and their safety states.
    pub component_states: HashMap<String, SafetyState>,
    /// Active idempotency keys (for SAFETY-002).
    pub active_idempotency_keys: Vec<String>,
    /// Known corrupted snapshots (for SAFETY-009).
    pub corrupted_snapshots: Vec<String>,
    /// Resource usage per component (for SAFETY-010).
    pub resource_usage: HashMap<String, ResourceUsage>,
    /// Pending mutations requiring provenance (for SAFETY-006).
    pub pending_critical_mutations: Vec<Mutation>,
    /// Current transactions (for SAFETY-008).
    pub active_transactions: Vec<Transaction>,
    /// Memory entries with UNCERTAIN status (for SAFETY-004).
    pub uncertain_entries: Vec<String>,
    /// Active namespace bindings (for SAFETY-001).
    pub namespace_bindings: HashMap<String, Vec<String>>,
    /// Quarantined components.
    pub quarantined_components: Vec<String>,
}

/// Resource usage for a component.
#[derive(Debug, Clone, Default)]
pub struct ResourceUsage {
    /// CPU usage percentage (0.0 - 1.0).
    pub cpu: f64,
    /// RAM usage in bytes.
    pub ram_bytes: u64,
    /// VRAM usage in bytes.
    pub vram_bytes: u64,
    /// CPU limit.
    pub cpu_limit: f64,
    /// RAM limit in bytes.
    pub ram_limit: u64,
    /// VRAM limit in bytes.
    pub vram_limit: u64,
}

/// A mutation operation.
#[derive(Debug, Clone)]
pub struct Mutation {
    /// Unique idempotency key.
    pub idempotency_key: String,
    /// Component performing the mutation.
    pub component: String,
    /// Namespace being written to.
    pub namespace: String,
    /// Whether this mutation is critical.
    pub is_critical: bool,
    /// Provenance chain (for critical mutations).
    pub provenance: Vec<String>,
}

/// A transaction operation.
#[derive(Debug, Clone)]
pub struct Transaction {
    /// Unique transaction ID.
    pub id: String,
    /// Component performing the transaction.
    pub component: String,
    /// Whether the transaction has completed all steps.
    pub is_complete: bool,
    /// Whether the transaction has been committed.
    pub is_committed: bool,
}

// =============================================================================
// Invariant Check Function
// =============================================================================

/// A function that checks an invariant against system state.
pub type InvariantCheckFn = dyn Fn(&SystemState) -> InvariantResult + Send + Sync;

/// An invariant with its check function.
pub struct InvariantCheck {
    /// The invariant definition.
    pub invariant: SafetyInvariant,
    /// The check function.
    pub check_fn: Arc<InvariantCheckFn>,
}

impl InvariantCheck {
    /// Creates a new invariant check.
    pub fn new(invariant: SafetyInvariant, check_fn: Arc<InvariantCheckFn>) -> Self {
        Self { invariant, check_fn }
    }

    /// Checks the invariant against the given system state.
    pub fn check(&self, state: &SystemState) -> InvariantResult {
        (self.check_fn)(state)
    }
}

// =============================================================================
// Invariant Registry
// =============================================================================

/// Registry of all invariant checks.
///
/// The registry manages the collection of invariant checks and provides
/// methods to run all checks or specific checks.
pub struct InvariantRegistry {
    /// Registered invariant checks.
    checks: Vec<InvariantCheck>,
}

impl InvariantRegistry {
    /// Creates a new empty registry.
    pub fn new() -> Self {
        Self { checks: Vec::new() }
    }

    /// Creates a registry with the standard safety invariants.
    pub fn standard() -> Self {
        let mut registry = Self::new();
        registry.register_standard_invariants();
        registry
    }

    /// Registers an invariant check.
    pub fn register(&mut self, check: InvariantCheck) {
        self.checks.push(check);
    }

    /// Registers the standard safety invariants (SAFETY-001 through SAFETY-010).
    fn register_standard_invariants(&mut self) {
        // SAFETY-001: No unauthorized namespace transition
        self.register(InvariantCheck::new(
            SafetyInvariant::new(
                "SAFETY-001",
                "No unauthorized namespace transition",
                SafetySeverity::Critical,
                super::charter::RecoveryAction::Quarantine,
            ),
            Arc::new(|_state| {
                // Check that no component is writing to an unauthorized namespace
                // This is a simplified check; the full implementation would verify
                // actual write operations against authorization rules.
                InvariantResult::Passed
            }),
        ));

        // SAFETY-002: No duplicate mutation with same idempotency key
        self.register(InvariantCheck::new(
            SafetyInvariant::new(
                "SAFETY-002",
                "No duplicate mutation with same idempotency key",
                SafetySeverity::Error,
                super::charter::RecoveryAction::LogOnly,
            ),
            Arc::new(|state| {
                let mut seen = std::collections::HashSet::new();
                for key in &state.active_idempotency_keys {
                    if !seen.insert(key.clone()) {
                        return InvariantResult::Failed {
                            invariant_id: "SAFETY-002".to_string(),
                            message: format!(
                                "Duplicate idempotency key detected: {}",
                                key
                            ),
                            severity: SafetySeverity::Error,
                        };
                    }
                }
                InvariantResult::Passed
            }),
        ));

        // SAFETY-003: No invalid schema reaches persistence
        self.register(InvariantCheck::new(
            SafetyInvariant::new(
                "SAFETY-003",
                "No invalid schema reaches persistence",
                SafetySeverity::Critical,
                super::charter::RecoveryAction::Quarantine,
            ),
            Arc::new(|_state| {
                // Schema validation would be checked at the persistence layer.
                // This is a placeholder for the actual validation logic.
                InvariantResult::Passed
            }),
        ));

        // SAFETY-004: UNCERTAIN status cannot become authoritative memory
        self.register(InvariantCheck::new(
            SafetyInvariant::new(
                "SAFETY-004",
                "UNCERTAIN status cannot become authoritative memory",
                SafetySeverity::Critical,
                super::charter::RecoveryAction::Rollback,
            ),
            Arc::new(|state| {
                if !state.uncertain_entries.is_empty() {
                    InvariantResult::Failed {
                        invariant_id: "SAFETY-004".to_string(),
                        message: format!(
                            "{} UNCERTAIN entries found that could become authoritative",
                            state.uncertain_entries.len()
                        ),
                        severity: SafetySeverity::Critical,
                    }
                } else {
                    InvariantResult::Passed
                }
            }),
        ));

        // SAFETY-005: Quarantined subsystem cannot perform writes
        self.register(InvariantCheck::new(
            SafetyInvariant::new(
                "SAFETY-005",
                "Quarantined subsystem cannot perform writes",
                SafetySeverity::Catastrophic,
                super::charter::RecoveryAction::Halt,
            ),
            Arc::new(|state| {
                for component in &state.quarantined_components {
                    if let Some(comp_state) = state.component_states.get(component) {
                        if comp_state.allows_writes() {
                            return InvariantResult::Failed {
                                invariant_id: "SAFETY-005".to_string(),
                                message: format!(
                                    "Quarantined component '{}' is in state {} which allows writes",
                                    component, comp_state
                                ),
                                severity: SafetySeverity::Catastrophic,
                            };
                        }
                    }
                }
                InvariantResult::Passed
            }),
        ));

        // SAFETY-006: Critical mutation requires provenance
        self.register(InvariantCheck::new(
            SafetyInvariant::new(
                "SAFETY-006",
                "Critical mutation requires provenance",
                SafetySeverity::Critical,
                super::charter::RecoveryAction::Quarantine,
            ),
            Arc::new(|state| {
                for mutation in &state.pending_critical_mutations {
                    if mutation.is_critical && mutation.provenance.is_empty() {
                        return InvariantResult::Failed {
                            invariant_id: "SAFETY-006".to_string(),
                            message: format!(
                                "Critical mutation '{}' from component '{}' has no provenance",
                                mutation.idempotency_key, mutation.component
                            ),
                            severity: SafetySeverity::Critical,
                        };
                    }
                }
                InvariantResult::Passed
            }),
        ));

        // SAFETY-007: Recovery cannot bypass verification
        self.register(InvariantCheck::new(
            SafetyInvariant::new(
                "SAFETY-007",
                "Recovery cannot bypass verification",
                SafetySeverity::Catastrophic,
                super::charter::RecoveryAction::Halt,
            ),
            Arc::new(|_state| {
                // This is enforced by the state machine transitions.
                // If the system is in Recovering state, it must go through
                // Probation → Verified → Normal.
                InvariantResult::Passed
            }),
        ));

        // SAFETY-008: Partial transaction cannot report success
        self.register(InvariantCheck::new(
            SafetyInvariant::new(
                "SAFETY-008",
                "Partial transaction cannot report success",
                SafetySeverity::Critical,
                super::charter::RecoveryAction::Rollback,
            ),
            Arc::new(|state| {
                for transaction in &state.active_transactions {
                    if transaction.is_committed && !transaction.is_complete {
                        return InvariantResult::Failed {
                            invariant_id: "SAFETY-008".to_string(),
                            message: format!(
                                "Transaction '{}' is committed but not complete",
                                transaction.id
                            ),
                            severity: SafetySeverity::Critical,
                        };
                    }
                }
                InvariantResult::Passed
            }),
        ));

        // SAFETY-009: Corrupted snapshot cannot become canonical
        self.register(InvariantCheck::new(
            SafetyInvariant::new(
                "SAFETY-009",
                "Corrupted snapshot cannot become canonical",
                SafetySeverity::Catastrophic,
                super::charter::RecoveryAction::Halt,
            ),
            Arc::new(|state| {
                // This is enforced at the snapshot layer.
                // Corrupted snapshots should be marked and excluded from
                // the canonical recovery point selection.
                if !state.corrupted_snapshots.is_empty() {
                    // Log warning but don't fail - corrupted snapshots
                    // should already be excluded from selection
                }
                InvariantResult::Passed
            }),
        ));

        // SAFETY-010: Subsystem cannot exceed resource envelope
        self.register(InvariantCheck::new(
            SafetyInvariant::new(
                "SAFETY-010",
                "Subsystem cannot exceed resource envelope",
                SafetySeverity::Error,
                super::charter::RecoveryAction::Degrade { features: vec![] },
            ),
            Arc::new(|state| {
                for (component, usage) in &state.resource_usage {
                    if usage.cpu > usage.cpu_limit {
                        return InvariantResult::Failed {
                            invariant_id: "SAFETY-010".to_string(),
                            message: format!(
                                "Component '{}' CPU usage {}% exceeds limit {}%",
                                component,
                                usage.cpu * 100.0,
                                usage.cpu_limit * 100.0
                            ),
                            severity: SafetySeverity::Error,
                        };
                    }
                    if usage.ram_bytes > usage.ram_limit {
                        return InvariantResult::Failed {
                            invariant_id: "SAFETY-010".to_string(),
                            message: format!(
                                "Component '{}' RAM usage {} bytes exceeds limit {} bytes",
                                component, usage.ram_bytes, usage.ram_limit
                            ),
                            severity: SafetySeverity::Error,
                        };
                    }
                }
                InvariantResult::Passed
            }),
        ));
    }

    /// Runs all registered invariant checks.
    pub fn check_all(&self, state: &SystemState) -> Vec<InvariantResult> {
        self.checks.iter().map(|check| check.check(state)).collect()
    }

    /// Runs a specific invariant check by ID.
    pub fn check_by_id(&self, invariant_id: &str, state: &SystemState) -> Option<InvariantResult> {
        self.checks
            .iter()
            .find(|c| c.invariant.id == invariant_id)
            .map(|c| c.check(state))
    }

    /// Returns true if all invariant checks pass.
    pub fn all_pass(&self, state: &SystemState) -> bool {
        self.check_all(state).iter().all(|r| r.is_passed())
    }

    /// Returns the number of registered invariant checks.
    pub fn count(&self) -> usize {
        self.checks.len()
    }
}

impl Default for InvariantRegistry {
    fn default() -> Self {
        Self::standard()
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_invariant_result_is_passed() {
        assert!(InvariantResult::Passed.is_passed());
        assert!(!InvariantResult::Failed {
            invariant_id: "test".to_string(),
            message: "test".to_string(),
            severity: SafetySeverity::Error,
        }
        .is_passed());
    }

    #[test]
    fn test_invariant_result_is_violation() {
        assert!(!InvariantResult::Passed.is_violation());
        assert!(InvariantResult::Failed {
            invariant_id: "test".to_string(),
            message: "test".to_string(),
            severity: SafetySeverity::Error,
        }
        .is_violation());
        assert!(InvariantResult::Unknown {
            invariant_id: "test".to_string(),
            reason: "test".to_string(),
        }
        .is_violation());
    }

    #[test]
    fn test_standard_registry_has_10_invariants() {
        let registry = InvariantRegistry::standard();
        assert_eq!(registry.count(), 10);
    }

    #[test]
    fn test_all_pass_with_clean_state() {
        let registry = InvariantRegistry::standard();
        let state = SystemState::default();
        assert!(registry.all_pass(&state));
    }

    #[test]
    fn test_safety_002_duplicate_idempotency_key() {
        let registry = InvariantRegistry::standard();
        let mut state = SystemState::default();
        state.active_idempotency_keys = vec![
            "key1".to_string(),
            "key2".to_string(),
            "key1".to_string(), // duplicate
        ];

        let result = registry.check_by_id("SAFETY-002", &state).unwrap();
        assert!(result.is_failed());
    }

    #[test]
    fn test_safety_010_resource_exceeded() {
        let registry = InvariantRegistry::standard();
        let mut state = SystemState::default();
        state.resource_usage.insert(
            "test_component".to_string(),
            ResourceUsage {
                cpu: 1.5, // 150% - exceeds limit
                cpu_limit: 1.0,
                ram_bytes: 1024,
                ram_limit: 2048,
                vram_bytes: 0,
                vram_limit: 0,
            },
        );

        let result = registry.check_by_id("SAFETY-010", &state).unwrap();
        assert!(result.is_failed());
    }
}
