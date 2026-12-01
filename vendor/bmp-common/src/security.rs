//! Canonical security context and tenant context types.
//!
//! Every request entering Core must carry a validated security context.
//! Core propagates tenant/namespace identity to downstream engines.
//!
//! ## Security Invariant
//!
//! USER A CANNOT ACCESS USER B'S data unless explicitly authorized.
//! This invariant must be enforced at the storage boundary, not merely at API entry.

use std::collections::HashMap;

/// Tenant context — identifies the organizational unit.
///
/// This is the primary isolation boundary. All storage, caching, and
/// state must be scoped to the tenant.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TenantContext {
    /// Globally unique tenant identifier.
    pub tenant_id: String,
    /// Organization identifier (optional, for hierarchical tenancy).
    pub organization_id: Option<String>,
    /// Project identifier (optional, for project-level scoping).
    pub project_id: Option<String>,
}

impl TenantContext {
    pub fn new(tenant_id: impl Into<String>) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            organization_id: None,
            project_id: None,
        }
    }

    pub fn with_organization(mut self, org_id: impl Into<String>) -> Self {
        self.organization_id = Some(org_id.into());
        self
    }

    pub fn with_project(mut self, project_id: impl Into<String>) -> Self {
        self.project_id = Some(project_id.into());
        self
    }

    /// Get the effective namespace for storage isolation.
    pub fn effective_namespace(&self) -> String {
        if let Some(ref org) = self.organization_id {
            if let Some(ref project) = self.project_id {
                return format!("{}:{}", org, project);
            }
            return org.clone();
        }
        self.tenant_id.clone()
    }
}

/// Security context — carries authentication and authorization state.
///
/// This is attached to every request and must be validated before
/// any engine operation executes.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SecurityContext {
    /// Tenant context.
    pub tenant: TenantContext,

    /// Identity of the requesting principal.
    pub identity_id: String,

    /// Authentication method used: "jwt", "api_key", "oauth2", "session".
    pub auth_method: String,

    /// Authentication token (hashed or reference — never raw).
    pub auth_token_ref: Option<String>,

    /// Roles assigned to this principal.
    pub roles: Vec<String>,

    /// Explicit permissions granted.
    pub permissions: Vec<String>,

    /// Scopes (e.g., "read:memories", "write:memories").
    pub scopes: Vec<String>,

    /// Request ID for tracing.
    pub request_id: String,

    /// Trace ID for distributed tracing.
    pub trace_id: String,

    /// Additional context.
    pub metadata: HashMap<String, String>,
}

impl SecurityContext {
    /// Create a new security context.
    pub fn new(
        tenant: TenantContext,
        identity_id: impl Into<String>,
        auth_method: impl Into<String>,
    ) -> Self {
        Self {
            tenant,
            identity_id: identity_id.into(),
            auth_method: auth_method.into(),
            auth_token_ref: None,
            roles: Vec::new(),
            permissions: Vec::new(),
            scopes: Vec::new(),
            request_id: String::new(),
            trace_id: String::new(),
            metadata: HashMap::new(),
        }
    }

    /// Check if the principal has a specific role.
    pub fn has_role(&self, role: &str) -> bool {
        self.roles.iter().any(|r| r == role)
    }

    /// Check if the principal has a specific permission.
    pub fn has_permission(&self, permission: &str) -> bool {
        self.permissions.iter().any(|p| p == permission)
    }

    /// Check if the principal has a specific scope.
    pub fn has_scope(&self, scope: &str) -> bool {
        self.scopes.iter().any(|s| s == scope)
    }

    /// Check if the principal can access data in a given namespace.
    pub fn can_access_namespace(&self, namespace_id: &str) -> bool {
        // For now, simple namespace matching
        self.tenant.tenant_id == namespace_id
            || self
                .tenant
                .organization_id
                .as_deref()
                .map(|org| namespace_id.starts_with(org))
                .unwrap_or(false)
    }
}
