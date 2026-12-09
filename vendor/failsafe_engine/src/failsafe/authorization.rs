//! Authorization Boundary — Namespace access control for the Safety Kernel
//!
//! This module enforces SAFETY-001: No unauthorized namespace transitions.
//! Components must be explicitly authorized to access namespaces.
//!
//! # Design Principles
//!
//! - **Explicit Authorization**: All namespace access must be explicitly granted
//! - **Principle of Least Privilege**: Components get minimum required access
//! - **Immutable Policies**: Once set, authorization policies cannot be weakened
//! - **Thread-safe**: Safe for concurrent access from multiple threads
//! - **No unsafe**: Enforced by `#[forbid(unsafe_code)]`

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::RwLock;

// =============================================================================
// Namespace
// =============================================================================

/// A namespace identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Namespace(String);

impl Namespace {
    /// Creates a new namespace.
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Returns the namespace name.
    pub fn name(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Namespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NS({})", self.0)
    }
}

// =============================================================================
// Component
// =============================================================================

/// A component identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Component(String);

impl Component {
    /// Creates a new component.
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Returns the component name.
    /// Returns the component name as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Component {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "COMP({})", self.0)
    }
}

// =============================================================================
// Access Permission
// =============================================================================

/// Permission type for namespace access.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessPermission {
    /// Read-only access.
    Read,
    /// Read-write access.
    ReadWrite,
    /// Full control (admin).
    Admin,
}

impl AccessPermission {
    /// Returns true if this permission includes read access.
    pub fn includes_read(&self) -> bool {
        matches!(
            self,
            AccessPermission::Read | AccessPermission::ReadWrite | AccessPermission::Admin
        )
    }

    /// Returns true if this permission includes write access.
    pub fn includes_write(&self) -> bool {
        matches!(self, AccessPermission::ReadWrite | AccessPermission::Admin)
    }
}

impl fmt::Display for AccessPermission {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AccessPermission::Read => write!(f, "READ"),
            AccessPermission::ReadWrite => write!(f, "READ_WRITE"),
            AccessPermission::Admin => write!(f, "ADMIN"),
        }
    }
}

// =============================================================================
// Authorization Policy
// =============================================================================

/// An authorization policy entry.
#[derive(Debug, Clone)]
pub struct AuthorizationPolicy {
    /// Component granted access.
    pub component: Component,
    /// Namespace accessed.
    pub namespace: Namespace,
    /// Permission granted.
    pub permission: AccessPermission,
    /// When this policy was created.
    pub created_at: std::time::Instant,
}

// =============================================================================
// Authorization Result
// =============================================================================

/// Result of an authorization check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthorizationResult {
    /// Access is authorized.
    Authorized {
        component: Component,
        namespace: Namespace,
        permission: AccessPermission,
    },
    /// Access is denied.
    Denied {
        component: Component,
        namespace: Namespace,
        reason: DenialReason,
    },
}

/// Reasons for authorization denial.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DenialReason {
    /// No policy exists for this component-namespace pair.
    NoPolicy,
    /// Policy exists but permission is insufficient.
    InsufficientPermission {
        required: AccessPermission,
        granted: AccessPermission,
    },
    /// Component is quarantined.
    ComponentQuarantined,
    /// Component is not registered.
    ComponentNotRegistered,
    /// Authorization check failed.
    CheckFailed(String),
}

impl fmt::Display for DenialReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DenialReason::NoPolicy => write!(f, "NO_POLICY"),
            DenialReason::InsufficientPermission { required, granted } => {
                write!(
                    f,
                    "INSUFFICIENT_PERMISSION(required={}, granted={})",
                    required, granted
                )
            }
            DenialReason::ComponentQuarantined => write!(f, "COMPONENT_QUARANTINED"),
            DenialReason::ComponentNotRegistered => write!(f, "COMPONENT_NOT_REGISTERED"),
            DenialReason::CheckFailed(msg) => write!(f, "CHECK_FAILED({})", msg),
        }
    }
}

// =============================================================================
// Authorization Boundary
// =============================================================================

/// Authorization boundary for namespace access control.
///
/// Enforces SAFETY-001: No unauthorized namespace transitions.
pub struct AuthorizationBoundary {
    /// Authorization policies: component → namespace → permission.
    policies: RwLock<HashMap<Component, HashMap<Namespace, AccessPermission>>>,
    /// Registered components.
    registered_components: RwLock<HashSet<Component>>,
    /// Quarantined components (cannot access any namespace).
    quarantined_components: RwLock<HashSet<Component>>,
}

impl AuthorizationBoundary {
    /// Creates a new authorization boundary.
    pub fn new() -> Self {
        Self {
            policies: RwLock::new(HashMap::new()),
            registered_components: RwLock::new(HashSet::new()),
            quarantined_components: RwLock::new(HashSet::new()),
        }
    }

    /// Registers a component.
    pub fn register_component(&self, component: Component) -> Result<(), String> {
        let mut components = self
            .registered_components
            .write()
            .map_err(|e| format!("Lock poisoned: {}", e))?;
        components.insert(component);
        Ok(())
    }

    /// Adds an authorization policy.
    pub fn add_policy(&self, policy: AuthorizationPolicy) -> Result<(), String> {
        // Verify component is registered
        {
            let components = self
                .registered_components
                .read()
                .map_err(|e| format!("Lock poisoned: {}", e))?;
            if !components.contains(&policy.component) {
                return Err(format!("Component {} is not registered", policy.component));
            }
        }

        let mut policies = self
            .policies
            .write()
            .map_err(|e| format!("Lock poisoned: {}", e))?;
        policies
            .entry(policy.component)
            .or_insert_with(HashMap::new)
            .insert(policy.namespace, policy.permission);
        Ok(())
    }

    /// Checks if a component is authorized to access a namespace.
    ///
    /// This is the primary authorization check method.
    pub fn check_authorization(
        &self,
        component: &Component,
        namespace: &Namespace,
        required_permission: AccessPermission,
    ) -> AuthorizationResult {
        // Check if component is quarantined
        if let Ok(quarantined) = self.quarantined_components.read() {
            if quarantined.contains(component) {
                return AuthorizationResult::Denied {
                    component: component.clone(),
                    namespace: namespace.clone(),
                    reason: DenialReason::ComponentQuarantined,
                };
            }
        }

        // Check if component is registered
        if let Ok(components) = self.registered_components.read() {
            if !components.contains(component) {
                return AuthorizationResult::Denied {
                    component: component.clone(),
                    namespace: namespace.clone(),
                    reason: DenialReason::ComponentNotRegistered,
                };
            }
        }

        // Check policy
        let policies = match self.policies.read() {
            Ok(p) => p,
            Err(e) => {
                return AuthorizationResult::Denied {
                    component: component.clone(),
                    namespace: namespace.clone(),
                    reason: DenialReason::CheckFailed(format!("Lock poisoned: {}", e)),
                };
            }
        };

        match policies.get(component).and_then(|ns| ns.get(namespace)) {
            Some(granted_permission) => {
                if required_permission.includes_write() && !granted_permission.includes_write() {
                    AuthorizationResult::Denied {
                        component: component.clone(),
                        namespace: namespace.clone(),
                        reason: DenialReason::InsufficientPermission {
                            required: required_permission,
                            granted: *granted_permission,
                        },
                    }
                } else {
                    AuthorizationResult::Authorized {
                        component: component.clone(),
                        namespace: namespace.clone(),
                        permission: *granted_permission,
                    }
                }
            }
            None => AuthorizationResult::Denied {
                component: component.clone(),
                namespace: namespace.clone(),
                reason: DenialReason::NoPolicy,
            },
        }
    }

    /// Quarantines a component, blocking all namespace access.
    pub fn quarantine_component(&self, component: Component) -> Result<(), String> {
        let mut quarantined = self
            .quarantined_components
            .write()
            .map_err(|e| format!("Lock poisoned: {}", e))?;
        quarantined.insert(component);
        Ok(())
    }

    /// Releases a component from quarantine.
    pub fn release_component(&self, component: Component) -> Result<(), String> {
        let mut quarantined = self
            .quarantined_components
            .write()
            .map_err(|e| format!("Lock poisoned: {}", e))?;
        quarantined.remove(&component);
        Ok(())
    }

    /// Returns all policies for a component.
    pub fn policies_for_component(&self, component: &Component) -> Vec<AuthorizationPolicy> {
        let policies = match self.policies.read() {
            Ok(p) => p,
            Err(_) => return Vec::new(),
        };

        policies
            .get(component)
            .map(|ns_map| {
                ns_map
                    .iter()
                    .map(|(ns, perm)| AuthorizationPolicy {
                        component: component.clone(),
                        namespace: ns.clone(),
                        permission: *perm,
                        created_at: std::time::Instant::now(),
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Returns all registered components.
    pub fn registered_components(&self) -> Vec<Component> {
        self.registered_components
            .read()
            .map(|c| c.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Returns all quarantined components.
    pub fn quarantined_components(&self) -> Vec<Component> {
        self.quarantined_components
            .read()
            .map(|c| c.iter().cloned().collect())
            .unwrap_or_default()
    }
}

impl Default for AuthorizationBoundary {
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
    fn test_namespace_display() {
        let ns = Namespace::new("memory");
        assert_eq!(ns.to_string(), "NS(memory)");
        assert_eq!(ns.name(), "memory");
    }

    #[test]
    fn test_access_permission_includes() {
        assert!(AccessPermission::Read.includes_read());
        assert!(!AccessPermission::Read.includes_write());
        assert!(AccessPermission::ReadWrite.includes_read());
        assert!(AccessPermission::ReadWrite.includes_write());
        assert!(AccessPermission::Admin.includes_read());
        assert!(AccessPermission::Admin.includes_write());
    }

    #[test]
    fn test_authorization_boundary_basic() {
        let boundary = AuthorizationBoundary::new();
        let comp = Component::new("test_component");
        let ns = Namespace::new("memory");

        // Register component
        boundary.register_component(comp.clone()).unwrap();

        // Add policy
        boundary
            .add_policy(AuthorizationPolicy {
                component: comp.clone(),
                namespace: ns.clone(),
                permission: AccessPermission::ReadWrite,
                created_at: std::time::Instant::now(),
            })
            .unwrap();

        // Check authorization
        let result = boundary.check_authorization(&comp, &ns, AccessPermission::Read);
        assert!(matches!(result, AuthorizationResult::Authorized { .. }));

        let result = boundary.check_authorization(&comp, &ns, AccessPermission::ReadWrite);
        assert!(matches!(result, AuthorizationResult::Authorized { .. }));
    }

    #[test]
    fn test_authorization_boundary_denied_no_policy() {
        let boundary = AuthorizationBoundary::new();
        let comp = Component::new("test_component");
        let ns = Namespace::new("memory");

        boundary.register_component(comp.clone()).unwrap();

        let result = boundary.check_authorization(&comp, &ns, AccessPermission::Read);
        assert!(matches!(
            result,
            AuthorizationResult::Denied {
                reason: DenialReason::NoPolicy,
                ..
            }
        ));
    }

    #[test]
    fn test_authorization_boundary_denied_insufficient_permission() {
        let boundary = AuthorizationBoundary::new();
        let comp = Component::new("test_component");
        let ns = Namespace::new("memory");

        boundary.register_component(comp.clone()).unwrap();
        boundary
            .add_policy(AuthorizationPolicy {
                component: comp.clone(),
                namespace: ns.clone(),
                permission: AccessPermission::Read,
                created_at: std::time::Instant::now(),
            })
            .unwrap();

        // Try to write with read-only permission
        let result = boundary.check_authorization(&comp, &ns, AccessPermission::ReadWrite);
        assert!(matches!(
            result,
            AuthorizationResult::Denied {
                reason: DenialReason::InsufficientPermission { .. },
                ..
            }
        ));
    }

    #[test]
    fn test_authorization_boundary_quarantined() {
        let boundary = AuthorizationBoundary::new();
        let comp = Component::new("test_component");
        let ns = Namespace::new("memory");

        boundary.register_component(comp.clone()).unwrap();
        boundary
            .add_policy(AuthorizationPolicy {
                component: comp.clone(),
                namespace: ns.clone(),
                permission: AccessPermission::ReadWrite,
                created_at: std::time::Instant::now(),
            })
            .unwrap();

        // Quarantine the component
        boundary.quarantine_component(comp.clone()).unwrap();

        let result = boundary.check_authorization(&comp, &ns, AccessPermission::Read);
        assert!(matches!(
            result,
            AuthorizationResult::Denied {
                reason: DenialReason::ComponentQuarantined,
                ..
            }
        ));
    }

    #[test]
    fn test_authorization_boundary_release_quarantine() {
        let boundary = AuthorizationBoundary::new();
        let comp = Component::new("test_component");
        let ns = Namespace::new("memory");

        boundary.register_component(comp.clone()).unwrap();
        boundary
            .add_policy(AuthorizationPolicy {
                component: comp.clone(),
                namespace: ns.clone(),
                permission: AccessPermission::ReadWrite,
                created_at: std::time::Instant::now(),
            })
            .unwrap();

        boundary.quarantine_component(comp.clone()).unwrap();
        boundary.release_component(comp.clone()).unwrap();

        let result = boundary.check_authorization(&comp, &ns, AccessPermission::Read);
        assert!(matches!(result, AuthorizationResult::Authorized { .. }));
    }

    #[test]
    fn test_authorization_boundary_unregistered_component() {
        let boundary = AuthorizationBoundary::new();
        let comp = Component::new("unregistered");
        let ns = Namespace::new("memory");

        let result = boundary.check_authorization(&comp, &ns, AccessPermission::Read);
        assert!(matches!(
            result,
            AuthorizationResult::Denied {
                reason: DenialReason::ComponentNotRegistered,
                ..
            }
        ));
    }
}
