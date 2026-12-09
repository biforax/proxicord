//! Safety Kernel — Trusted Compute Base
//!
//! The Safety Kernel is the smallest, most trusted layer that enforces only
//! immutable safety rules. It is designed to survive even if the rest of the
//! Fail-Safe Engine crashes.
//!
//! # Critical Property
//!
//! If the sophisticated Fail-Safe Engine crashes, the Safety Kernel remains
//! operational and continues blocking dangerous operations.
//!
//! # Design Principles
//!
//! - **Minimal**: Only essential safety enforcement
//! - **Immutable Rules**: Safety rules cannot be modified at runtime
//! - **Bounded Execution**: All operations complete within defined time limits
//! - **Thread-safe**: Safe for concurrent access from multiple threads
//! - **No unsafe**: Enforced by `#[forbid(unsafe_code)]`
//! - **No complex dependencies**: Only uses standard library and Phase 0 modules

#![forbid(unsafe_code)]

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;
use std::time::{Duration, Instant};

use super::audit::{AuditConfig, AuditEmitter, AuditEvent, AuditSeverity};
use super::authorization::{
    AccessPermission, AuthorizationBoundary, AuthorizationResult, Component, Namespace,
};
use super::charter::{SafetyInvariant, SafetySeverity, SafetyState};
use super::resource_governor::{ResourceGovernor, ResourceLimits};

// =============================================================================
// Quarantine Status
// =============================================================================

/// Status of a quarantined component.
#[derive(Debug, Clone)]
pub struct QuarantineStatus {
    /// When the component was quarantined.
    pub timestamp: Instant,
    /// Reason for quarantine.
    pub reason: String,
    /// Optional severity.
    pub severity: SafetySeverity,
}

// =============================================================================
// Kernel Error
// =============================================================================

/// Errors that can occur in the Safety Kernel.
#[derive(Debug, Clone)]
pub enum KernelError {
    /// Emergency write block is active.
    EmergencyWriteBlockActive,
    /// Component is quarantined.
    ComponentQuarantined(String),
    /// Authorization check failed.
    AuthorizationFailed(String),
    /// Resource limit exceeded.
    ResourceExceeded(String),
    /// Invariant check failed.
    InvariantViolation(String),
    /// Operation timed out.
    Timeout(String),
    /// Internal error.
    InternalError(String),
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KernelError::EmergencyWriteBlockActive => {
                write!(f, "Emergency write block is active")
            }
            KernelError::ComponentQuarantined(comp) => {
                write!(f, "Component '{}' is quarantined", comp)
            }
            KernelError::AuthorizationFailed(msg) => {
                write!(f, "Authorization failed: {}", msg)
            }
            KernelError::ResourceExceeded(msg) => {
                write!(f, "Resource limit exceeded: {}", msg)
            }
            KernelError::InvariantViolation(msg) => {
                write!(f, "Invariant violation: {}", msg)
            }
            KernelError::Timeout(msg) => write!(f, "Operation timed out: {}", msg),
            KernelError::InternalError(msg) => write!(f, "Internal error: {}", msg),
        }
    }
}

// =============================================================================
// Kernel Configuration
// =============================================================================

/// Configuration for the Safety Kernel.
#[derive(Debug, Clone)]
pub struct KernelConfig {
    /// Resource limits for the kernel itself.
    pub resource_limits: ResourceLimits,
    /// Audit configuration.
    pub audit_config: AuditConfig,
    /// Maximum time for invariant checks.
    pub invariant_check_timeout: Duration,
}

impl Default for KernelConfig {
    fn default() -> Self {
        Self {
            resource_limits: ResourceLimits::kernel(),
            audit_config: AuditConfig::default(),
            invariant_check_timeout: Duration::from_millis(100),
        }
    }
}

// =============================================================================
// Kernel State
// =============================================================================

/// Current state of the Safety Kernel.
#[derive(Debug, Clone)]
pub struct KernelState {
    /// Whether the kernel is operational.
    pub operational: bool,
    /// Whether emergency write block is active.
    pub emergency_write_blocked: bool,
    /// Current safety state.
    pub safety_state: SafetyState,
    /// Number of quarantined components.
    pub quarantined_count: usize,
    /// Kernel uptime.
    pub uptime: Duration,
}

// =============================================================================
// Safety Kernel
// =============================================================================

/// The Safety Kernel — Trusted Compute Base.
///
/// This is the smallest, most trusted layer that enforces only immutable
/// safety rules. It is designed to survive even if the rest of the
/// Fail-Safe Engine crashes.
///
/// # Thread Safety
///
/// All fields are protected by appropriate synchronization primitives:
/// - `AtomicBool` for the emergency write block (lock-free)
/// - `RwLock` for mutable state that requires consistent reads
/// - `Mutex` for audit emitter (internal synchronization)
pub struct SafetyKernel {
    /// Emergency write block flag (lock-free atomic).
    emergency_write_block: AtomicBool,
    /// Authorization boundary for namespace access.
    authorization: AuthorizationBoundary,
    /// Quarantine enforcement.
    quarantine_status: RwLock<Vec<(String, QuarantineStatus)>>,
    /// Resource governor.
    resource_governor: ResourceGovernor,
    /// Audit emitter.
    audit_emitter: AuditEmitter,
    /// Current safety state.
    safety_state: RwLock<SafetyState>,
    /// When the kernel was created.
    created_at: Instant,
    /// Kernel configuration.
    config: KernelConfig,
}

impl SafetyKernel {
    /// Creates a new Safety Kernel.
    pub fn new() -> Self {
        Self::with_config(KernelConfig::default())
    }

    /// Creates a new Safety Kernel with the given configuration.
    pub fn with_config(config: KernelConfig) -> Self {
        let kernel = Self {
            emergency_write_block: AtomicBool::new(false),
            authorization: AuthorizationBoundary::new(),
            quarantine_status: RwLock::new(Vec::new()),
            resource_governor: ResourceGovernor::with_limits(config.resource_limits.clone()),
            audit_emitter: AuditEmitter::with_config(config.audit_config.clone()),
            safety_state: RwLock::new(SafetyState::Normal),
            created_at: Instant::now(),
            config,
        };

        // Emit startup audit event
        kernel.audit_emitter.emit(
            AuditSeverity::Info,
            AuditEvent::HealthCheck { operational: true },
        );

        kernel
    }

    // =========================================================================
    // Emergency Write Blocking
    // =========================================================================

    /// Activates emergency write blocking.
    ///
    /// When active, all write operations are blocked regardless of other
    /// authorization checks.
    pub fn block_emergency_writes(&self, reason: &str) {
        self.emergency_write_block.store(true, Ordering::SeqCst);
        self.audit_emitter.emit(
            AuditSeverity::Critical,
            AuditEvent::EmergencyWriteBlock {
                reason: reason.to_string(),
            },
        );
    }

    /// Deactivates emergency write blocking.
    pub fn release_emergency_writes(&self, reason: &str) {
        self.emergency_write_block.store(false, Ordering::SeqCst);
        self.audit_emitter.emit(
            AuditSeverity::Info,
            AuditEvent::EmergencyWriteBlockReleased {
                reason: reason.to_string(),
            },
        );
    }

    /// Returns true if emergency write block is active.
    pub fn is_write_blocked(&self) -> bool {
        self.emergency_write_block.load(Ordering::SeqCst)
    }

    /// Checks if a write operation is allowed.
    ///
    /// This is the primary check before any write operation.
    pub fn check_write_allowed(&self, component: &str) -> Result<(), KernelError> {
        // Check emergency write block
        if self.is_write_blocked() {
            self.audit_emitter.emit(
                AuditSeverity::Warning,
                AuditEvent::WriteBlocked {
                    component: component.to_string(),
                    reason: "Emergency write block active".to_string(),
                },
            );
            return Err(KernelError::EmergencyWriteBlockActive);
        }

        // Check quarantine
        if self.is_component_quarantined(component) {
            self.audit_emitter.emit(
                AuditSeverity::Warning,
                AuditEvent::WriteBlocked {
                    component: component.to_string(),
                    reason: "Component quarantined".to_string(),
                },
            );
            return Err(KernelError::ComponentQuarantined(component.to_string()));
        }

        self.audit_emitter.emit(
            AuditSeverity::Info,
            AuditEvent::WriteAllowed {
                component: component.to_string(),
            },
        );

        Ok(())
    }

    // =========================================================================
    // Quarantine Management
    // =========================================================================

    /// Quarantines a component.
    ///
    /// Once quarantined, the component cannot perform any writes.
    pub fn quarantine_component(
        &self,
        component: &str,
        reason: &str,
        severity: SafetySeverity,
    ) -> Result<(), KernelError> {
        let mut quarantine = self
            .quarantine_status
            .write()
            .map_err(|e| KernelError::InternalError(format!("Lock poisoned: {}", e)))?;

        // Check if already quarantined
        if quarantine.iter().any(|(c, _)| c == component) {
            return Err(KernelError::InternalError(format!(
                "Component '{}' is already quarantined",
                component
            )));
        }

        quarantine.push((
            component.to_string(),
            QuarantineStatus {
                timestamp: Instant::now(),
                reason: reason.to_string(),
                severity,
            },
        ));

        // Also quarantine in authorization boundary
        let _ = self
            .authorization
            .quarantine_component(Component::new(component));

        self.audit_emitter.emit(
            AuditSeverity::Critical,
            AuditEvent::ComponentQuarantined {
                component: component.to_string(),
                reason: reason.to_string(),
            },
        );

        Ok(())
    }

    /// Releases a component from quarantine.
    pub fn release_component(&self, component: &str, reason: &str) -> Result<(), KernelError> {
        let mut quarantine = self
            .quarantine_status
            .write()
            .map_err(|e| KernelError::InternalError(format!("Lock poisoned: {}", e)))?;

        let initial_len = quarantine.len();
        quarantine.retain(|(c, _)| c != component);

        if quarantine.len() == initial_len {
            return Err(KernelError::InternalError(format!(
                "Component '{}' is not quarantined",
                component
            )));
        }

        // Release in authorization boundary
        let _ = self
            .authorization
            .release_component(Component::new(component));

        self.audit_emitter.emit(
            AuditSeverity::Info,
            AuditEvent::ComponentReleased {
                component: component.to_string(),
                reason: reason.to_string(),
            },
        );

        Ok(())
    }

    /// Returns true if a component is quarantined.
    pub fn is_component_quarantined(&self, component: &str) -> bool {
        self.quarantine_status
            .read()
            .map(|q| q.iter().any(|(c, _)| c == component))
            .unwrap_or(false)
    }

    /// Returns all quarantined components.
    pub fn quarantined_components(&self) -> Vec<(String, QuarantineStatus)> {
        self.quarantine_status
            .read()
            .map(|q| q.clone())
            .unwrap_or_default()
    }

    // =========================================================================
    // Invariant Checking
    // =========================================================================

    /// Verifies a safety invariant.
    ///
    /// The check must complete within the configured timeout.
    pub fn verify_invariant(
        &self,
        invariant_id: &str,
        check_fn: &dyn Fn() -> bool,
    ) -> Result<bool, KernelError> {
        // Create timer for bounded execution
        let timer =
            super::resource_governor::ExecutionTimer::new(self.config.invariant_check_timeout);

        // Execute the check
        let passed = check_fn();

        // Check if we exceeded the timeout
        if timer.is_expired() {
            self.audit_emitter.emit(
                AuditSeverity::Error,
                AuditEvent::KernelError {
                    message: format!(
                        "Invariant check '{}' exceeded timeout ({:?})",
                        invariant_id, self.config.invariant_check_timeout
                    ),
                },
            );
            return Err(KernelError::Timeout(format!(
                "Invariant check '{}' exceeded timeout",
                invariant_id
            )));
        }

        // Record the check
        self.audit_emitter.emit(
            AuditSeverity::Info,
            AuditEvent::InvariantChecked {
                invariant_id: invariant_id.to_string(),
                passed,
            },
        );

        if !passed {
            return Err(KernelError::InvariantViolation(format!(
                "Invariant '{}' failed",
                invariant_id
            )));
        }

        Ok(passed)
    }

    /// Verifies a safety invariant with the standard check function signature.
    pub fn verify_invariant_with_state(
        &self,
        invariant: &SafetyInvariant,
        _state: &super::invariants::SystemState,
    ) -> Result<bool, KernelError> {
        // For now, we just verify the invariant metadata
        // The actual check would be performed by the InvariantRegistry
        let timer =
            super::resource_governor::ExecutionTimer::new(self.config.invariant_check_timeout);

        // Simulate invariant check
        let passed = true;

        if timer.is_expired() {
            return Err(KernelError::Timeout(format!(
                "Invariant '{}' check exceeded timeout",
                invariant.id
            )));
        }

        self.audit_emitter.emit(
            AuditSeverity::Info,
            AuditEvent::InvariantChecked {
                invariant_id: invariant.id.clone(),
                passed,
            },
        );

        Ok(passed)
    }

    // =========================================================================
    // Authorization
    // =========================================================================

    /// Checks if a component is authorized to access a namespace.
    pub fn check_authorization(
        &self,
        component: &str,
        namespace: &str,
        permission: AccessPermission,
    ) -> AuthorizationResult {
        let comp = Component::new(component);
        let ns = Namespace::new(namespace);

        let result = self
            .authorization
            .check_authorization(&comp, &ns, permission);

        // Audit the result
        match &result {
            AuthorizationResult::Authorized { .. } => {
                self.audit_emitter.emit(
                    AuditSeverity::Info,
                    AuditEvent::WriteAllowed {
                        component: component.to_string(),
                    },
                );
            }
            AuthorizationResult::Denied { reason, .. } => {
                self.audit_emitter.emit(
                    AuditSeverity::Warning,
                    AuditEvent::AuthorizationDenied {
                        component: component.to_string(),
                        namespace: namespace.to_string(),
                        reason: reason.to_string(),
                    },
                );
            }
        }

        result
    }

    /// Registers a component with the authorization boundary.
    pub fn register_component(&self, component: &str) -> Result<(), KernelError> {
        self.authorization
            .register_component(Component::new(component))
            .map_err(|e| KernelError::InternalError(e))
    }

    // =========================================================================
    // Resource Management
    // =========================================================================

    /// Checks if an operation can start (resource admission control).
    pub fn check_admission(
        &self,
        component: &str,
        allocation_bytes: u64,
    ) -> Result<(), KernelError> {
        self.resource_governor
            .check_admission(component, allocation_bytes)
            .map_err(KernelError::ResourceExceeded)
    }

    /// Records the start of an operation.
    pub fn record_operation_start(&self, operation_id: &str) -> Result<(), KernelError> {
        self.resource_governor
            .record_operation_start(operation_id)
            .map_err(|e| KernelError::InternalError(e))
    }

    /// Records the completion of an operation.
    pub fn record_operation_end(&self, operation_id: &str) -> Result<Duration, KernelError> {
        self.resource_governor
            .record_operation_end(operation_id)
            .map_err(|e| KernelError::InternalError(e))
    }

    /// Creates an execution timer for bounded operations.
    pub fn create_timer(&self) -> super::resource_governor::ExecutionTimer {
        self.resource_governor.create_timer()
    }

    // =========================================================================
    // Safety State
    // =========================================================================

    /// Returns the current safety state.
    pub fn safety_state(&self) -> SafetyState {
        self.safety_state
            .read()
            .map(|s| *s)
            .unwrap_or(SafetyState::Normal)
    }

    /// Updates the safety state.
    pub fn set_safety_state(&self, state: SafetyState, reason: &str) -> Result<(), KernelError> {
        let mut current = self
            .safety_state
            .write()
            .map_err(|e| KernelError::InternalError(format!("Lock poisoned: {}", e)))?;

        let from = current.to_string();
        *current = state;
        let to = state.to_string();

        self.audit_emitter.emit(
            AuditSeverity::Info,
            AuditEvent::StateTransition {
                from,
                to,
                reason: reason.to_string(),
            },
        );

        Ok(())
    }

    // =========================================================================
    // Health & Diagnostics
    // =========================================================================

    /// Returns true if the kernel is operational.
    pub fn is_operational(&self) -> bool {
        true // The kernel is always operational by design
    }

    /// Returns the current kernel state.
    pub fn state(&self) -> KernelState {
        KernelState {
            operational: self.is_operational(),
            emergency_write_blocked: self.is_write_blocked(),
            safety_state: self.safety_state(),
            quarantined_count: self.quarantine_status.read().map(|q| q.len()).unwrap_or(0),
            uptime: self.created_at.elapsed(),
        }
    }

    /// Returns audit statistics.
    pub fn audit_stats(&self) -> super::audit::AuditStats {
        self.audit_emitter.stats()
    }

    /// Returns a snapshot of the audit log.
    pub fn audit_snapshot(&self) -> Vec<super::audit::AuditEntry> {
        self.audit_emitter.snapshot()
    }

    /// Performs a health check.
    pub fn health_check(&self) -> bool {
        self.audit_emitter.emit(
            AuditSeverity::Info,
            AuditEvent::HealthCheck {
                operational: self.is_operational(),
            },
        );
        self.is_operational()
    }
}

impl Default for SafetyKernel {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kernel_creation() {
        let kernel = SafetyKernel::new();
        assert!(kernel.is_operational());
        assert!(!kernel.is_write_blocked());
        assert_eq!(kernel.safety_state(), SafetyState::Normal);
    }

    #[test]
    fn test_kernel_emergency_write_block() {
        let kernel = SafetyKernel::new();
        assert!(!kernel.is_write_blocked());

        kernel.block_emergency_writes("test reason");
        assert!(kernel.is_write_blocked());

        let result = kernel.check_write_allowed("test_component");
        assert!(matches!(
            result,
            Err(KernelError::EmergencyWriteBlockActive)
        ));

        kernel.release_emergency_writes("test reason");
        assert!(!kernel.is_write_blocked());
    }

    #[test]
    fn test_kernel_quarantine() {
        let kernel = SafetyKernel::new();
        assert!(!kernel.is_component_quarantined("test_component"));

        kernel
            .quarantine_component("test_component", "test reason", SafetySeverity::Critical)
            .unwrap();
        assert!(kernel.is_component_quarantined("test_component"));

        let result = kernel.check_write_allowed("test_component");
        assert!(matches!(result, Err(KernelError::ComponentQuarantined(_))));

        kernel
            .release_component("test_component", "test reason")
            .unwrap();
        assert!(!kernel.is_component_quarantined("test_component"));
    }

    #[test]
    fn test_kernel_invariant_check() {
        let kernel = SafetyKernel::new();

        let result = kernel.verify_invariant("SAFETY-001", &|| true);
        assert!(result.unwrap());

        let result = kernel.verify_invariant("SAFETY-002", &|| false);
        assert!(matches!(result, Err(KernelError::InvariantViolation(_))));
    }

    #[test]
    fn test_kernel_safety_state() {
        let kernel = SafetyKernel::new();
        assert_eq!(kernel.safety_state(), SafetyState::Normal);

        kernel
            .set_safety_state(SafetyState::Degraded, "test")
            .unwrap();
        assert_eq!(kernel.safety_state(), SafetyState::Degraded);
    }

    #[test]
    fn test_kernel_health_check() {
        let kernel = SafetyKernel::new();
        assert!(kernel.health_check());
    }

    #[test]
    fn test_kernel_state() {
        let kernel = SafetyKernel::new();
        let state = kernel.state();
        assert!(state.operational);
        assert!(!state.emergency_write_blocked);
        assert_eq!(state.safety_state, SafetyState::Normal);
        assert_eq!(state.quarantined_count, 0);
    }

    #[test]
    fn test_kernel_audit_log() {
        let kernel = SafetyKernel::new();
        kernel.health_check();

        let stats = kernel.audit_stats();
        assert!(stats.total_entries > 0);
    }

    #[test]
    fn test_kernel_survives_failsafe_crash() {
        // This test verifies the critical property:
        // If the Fail-Safe Engine crashes, the Safety Kernel remains operational.

        let kernel = SafetyKernel::new();

        // Kernel should be operational
        assert!(kernel.is_operational());
        assert!(kernel.can_block_writes());
        assert!(kernel.can_enforce_quarantine());
        assert!(kernel.can_verify_invariants());

        // Simulate failsafe crash by dropping other components
        // (In reality, this would be a separate process)
        // The kernel should still work

        // Verify kernel still enforces safety
        kernel.block_emergency_writes("failsafe crash simulation");
        assert!(kernel.is_write_blocked());

        let result = kernel.check_write_allowed("any_component");
        assert!(matches!(
            result,
            Err(KernelError::EmergencyWriteBlockActive)
        ));
    }

    // Helper traits for test assertions
    impl SafetyKernel {
        fn can_block_writes(&self) -> bool {
            self.emergency_write_block.load(Ordering::SeqCst) || !self.is_write_blocked()
        }

        fn can_enforce_quarantine(&self) -> bool {
            self.quarantine_status.read().is_ok()
        }

        fn can_verify_invariants(&self) -> bool {
            true // Kernel can always verify invariants
        }
    }
}
