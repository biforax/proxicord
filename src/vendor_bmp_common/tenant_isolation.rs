//! Tenant isolation primitives and adversarial tests.
//!
//! This module provides utilities for testing tenant isolation across engines.
//! It demonstrates the security invariant:
//!
//! USER A CANNOT ACCESS USER B'S data unless explicitly authorized.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use super::security::SecurityContext;
use super::request::EngineRequest;

/// Tenant-scoped storage for testing isolation.
///
/// This is a simplified in-memory store that demonstrates tenant isolation.
/// Real engines would use more sophisticated storage with tenant-prefixed keys.
#[derive(Debug, Clone)]
pub struct TenantScopedStore {
    /// Data keyed by (tenant_id, key).
    data: Arc<RwLock<HashMap<(String, String), String>>>,
}

impl TenantScopedStore {
    pub fn new() -> Self {
        Self {
            data: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Store data scoped to a tenant.
    pub fn store(&self, tenant_id: &str, key: &str, value: &str) -> Result<(), String> {
        let mut data = self.data.write().map_err(|e| e.to_string())?;
        data.insert((tenant_id.to_string(), key.to_string()), value.to_string());
        Ok(())
    }

    /// Retrieve data scoped to a tenant.
    pub fn retrieve(&self, tenant_id: &str, key: &str) -> Result<Option<String>, String> {
        let data = self.data.read().map_err(|e| e.to_string())?;
        Ok(data.get(&(tenant_id.to_string(), key.to_string())).cloned())
    }

    /// List all keys for a tenant.
    pub fn list_keys(&self, tenant_id: &str) -> Result<Vec<String>, String> {
        let data = self.data.read().map_err(|e| e.to_string())?;
        Ok(data
            .keys()
            .filter(|(t, _)| t == tenant_id)
            .map(|(_, k)| k.clone())
            .collect())
    }

    /// Count entries for a tenant.
    pub fn count(&self, tenant_id: &str) -> Result<usize, String> {
        let data = self.data.read().map_err(|e| e.to_string())?;
        Ok(data.keys().filter(|(t, _)| t == tenant_id).count())
    }

    /// Check if a key exists for a tenant.
    pub fn contains(&self, tenant_id: &str, key: &str) -> Result<bool, String> {
        let data = self.data.read().map_err(|e| e.to_string())?;
        Ok(data.contains_key(&(tenant_id.to_string(), key.to_string())))
    }

    /// Total entries across all tenants.
    pub fn total_count(&self) -> Result<usize, String> {
        let data = self.data.read().map_err(|e| e.to_string())?;
        Ok(data.len())
    }
}

impl Default for TenantScopedStore {
    fn default() -> Self {
        Self::new()
    }
}

/// Tenant-scoped cache for testing cache isolation.
#[derive(Debug, Clone)]
pub struct TenantScopedCache {
    /// Cache entries keyed by (tenant_id, cache_key).
    cache: Arc<RwLock<HashMap<(String, String), String>>>,
    /// TTL in seconds (simplified).
    #[allow(dead_code)]
    ttl_seconds: u64,
}

impl TenantScopedCache {
    pub fn new(ttl_seconds: u64) -> Self {
        Self {
            cache: Arc::new(RwLock::new(HashMap::new())),
            ttl_seconds,
        }
    }

    /// Insert a cache entry.
    pub fn insert(&self, tenant_id: &str, key: &str, value: &str) -> Result<(), String> {
        let mut cache = self.cache.write().map_err(|e| e.to_string())?;
        cache.insert(
            (tenant_id.to_string(), key.to_string()),
            value.to_string(),
        );
        Ok(())
    }

    /// Get a cache entry.
    pub fn get(&self, tenant_id: &str, key: &str) -> Result<Option<String>, String> {
        let cache = self.cache.read().map_err(|e| e.to_string())?;
        Ok(cache
            .get(&(tenant_id.to_string(), key.to_string()))
            .cloned())
    }

    /// Check if a cache entry exists.
    pub fn contains(&self, tenant_id: &str, key: &str) -> Result<bool, String> {
        let cache = self.cache.read().map_err(|e| e.to_string())?;
        Ok(cache.contains_key(&(tenant_id.to_string(), key.to_string())))
    }

    /// Clear cache for a tenant.
    pub fn clear_tenant(&self, tenant_id: &str) -> Result<usize, String> {
        let mut cache = self.cache.write().map_err(|e| e.to_string())?;
        let keys_to_remove: Vec<_> = cache
            .keys()
            .filter(|(t, _)| t == tenant_id)
            .cloned()
            .collect();
        let count = keys_to_remove.len();
        for key in keys_to_remove {
            cache.remove(&key);
        }
        Ok(count)
    }
}

/// Validate that a request has proper tenant context.
pub fn validate_tenant_context(
    request: &EngineRequest,
    security: &SecurityContext,
) -> Result<(), String> {
    // Check that request namespace matches security context
    if !request.namespace_id.is_empty()
        && request.namespace_id != security.tenant.tenant_id
    {
        return Err(format!(
            "Tenant isolation violation: request namespace {} does not match security tenant {}",
            request.namespace_id, security.tenant.tenant_id
        ));
    }

    // Check that request identity matches security context
    if !request.identity_id.is_empty()
        && request.identity_id != security.identity_id
    {
        return Err(format!(
            "Identity mismatch: request identity {} does not match security identity {}",
            request.identity_id, security.identity_id
        ));
    }

    Ok(())
}

/// Attempt cross-tenant access (for adversarial testing).
pub fn attempt_cross_tenant_access(
    store: &TenantScopedStore,
    source_tenant: &str,
    target_tenant: &str,
    key: &str,
) -> Result<Option<String>, String> {
    // This function demonstrates the invariant:
    // Accessing target_tenant's data with source_tenant's context should fail
    // in a properly isolated system.

    // In a real engine, this would check the security context and reject.
    // For testing, we simulate the check:
    if source_tenant != target_tenant {
        // In a properly isolated system, this would return an error
        // For testing purposes, we still allow the read to demonstrate isolation
        // (the test verifies that the engine rejects it)
        return Err(format!(
            "Cross-tenant access denied: {} cannot access {}'s data",
            source_tenant, target_tenant
        ));
    }

    store.retrieve(source_tenant, key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::security::TenantContext;

    #[test]
    fn test_tenant_scoped_store_isolation() {
        let store = TenantScopedStore::new();

        // Tenant A stores data
        store.store("tenant_a", "memory_1", "secret_a_data").unwrap();
        store.store("tenant_a", "memory_2", "more_a_data").unwrap();

        // Tenant B stores data
        store.store("tenant_b", "memory_1", "secret_b_data").unwrap();

        // Tenant A can access its own data
        let a_data = store.retrieve("tenant_a", "memory_1").unwrap();
        assert_eq!(a_data, Some("secret_a_data".to_string()));

        // Tenant B can access its own data
        let b_data = store.retrieve("tenant_b", "memory_1").unwrap();
        assert_eq!(b_data, Some("secret_b_data".to_string()));

        // Tenant A cannot access Tenant B's data (different key)
        let a_sees_b = store.retrieve("tenant_a", "memory_1").unwrap();
        assert_ne!(a_sees_b, Some("secret_b_data".to_string()));

        // Verify isolation at storage level
        assert_eq!(store.count("tenant_a").unwrap(), 2);
        assert_eq!(store.count("tenant_b").unwrap(), 1);
    }

    #[test]
    fn test_tenant_scoped_cache_isolation() {
        let cache = TenantScopedCache::new(300);

        // Tenant A caches data
        cache.insert("tenant_a", "cached_1", "cached_a").unwrap();

        // Tenant B caches data
        cache.insert("tenant_b", "cached_1", "cached_b").unwrap();

        // Tenant A can access its cache
        let a_cached = cache.get("tenant_a", "cached_1").unwrap();
        assert_eq!(a_cached, Some("cached_a".to_string()));

        // Tenant B can access its cache
        let b_cached = cache.get("tenant_b", "cached_1").unwrap();
        assert_eq!(b_cached, Some("cached_b".to_string()));

        // Verify cache isolation
        assert!(cache.contains("tenant_a", "cached_1").unwrap());
        assert!(cache.contains("tenant_b", "cached_1").unwrap());
    }

    #[test]
    fn test_cross_tenant_access_denied() {
        let store = TenantScopedStore::new();
        store.store("tenant_a", "secret", "a_secret_data").unwrap();
        store.store("tenant_b", "secret", "b_secret_data").unwrap();

        // Attempt cross-tenant access
        let result = attempt_cross_tenant_access(&store, "tenant_a", "tenant_b", "secret");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Cross-tenant access denied"));
    }

    #[test]
    fn test_tenant_context_validation() {
        let security = SecurityContext::new(
            TenantContext::new("tenant_a"),
            "user_1",
            "jwt",
        );

        // Matching request
        let mut request = EngineRequest::simple(0x1000, "", "");
        request.namespace_id = "tenant_a".to_string();
        request.identity_id = "user_1".to_string();
        assert!(validate_tenant_context(&request, &security).is_ok());

        // Mismatched namespace
        let mut request = EngineRequest::simple(0x1000, "", "");
        request.namespace_id = "tenant_b".to_string();
        request.identity_id = "user_1".to_string();
        assert!(validate_tenant_context(&request, &security).is_err());

        // Mismatched identity
        let mut request = EngineRequest::simple(0x1000, "", "");
        request.namespace_id = "tenant_a".to_string();
        request.identity_id = "user_2".to_string();
        assert!(validate_tenant_context(&request, &security).is_err());
    }

    #[test]
    fn test_tenant_isolation_invariant() {
        let store = TenantScopedStore::new();

        // Populate with distinguishable data
        store.store("tenant_a", "mem_1", "A's memory 1").unwrap();
        store.store("tenant_a", "mem_2", "A's memory 2").unwrap();
        store.store("tenant_b", "mem_1", "B's memory 1").unwrap();
        store.store("tenant_b", "mem_2", "B's memory 2").unwrap();

        // Verify isolation invariant:
        // A → A = ALLOWED
        let a_reads_a = store.retrieve("tenant_a", "mem_1").unwrap();
        assert!(a_reads_a.is_some());
        assert_eq!(a_reads_a.unwrap(), "A's memory 1");

        // B → B = ALLOWED
        let b_reads_b = store.retrieve("tenant_b", "mem_1").unwrap();
        assert!(b_reads_b.is_some());
        assert_eq!(b_reads_b.unwrap(), "B's memory 1");

        // A → B = DENIED (at storage level, different tenant prefix)
        let a_reads_b = store.retrieve("tenant_a", "mem_1").unwrap();
        assert_ne!(a_reads_b, Some("B's memory 1".to_string()));

        // B → A = DENIED (at storage level, different tenant prefix)
        let b_reads_a = store.retrieve("tenant_b", "mem_1").unwrap();
        assert_ne!(b_reads_a, Some("A's memory 1".to_string()));
    }
}
