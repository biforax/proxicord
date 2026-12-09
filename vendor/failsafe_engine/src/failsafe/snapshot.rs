//! Snapshot & Recovery Architecture
//!
//! Creates trusted recovery points with integrity verification,
//! atomic publication, and post-restore validation.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// Simple unique ID using atomic counter
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SnapshotId(pub u64);

/// Snapshot integrity status
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntegrityStatus {
    Pending,
    Verified,
    Failed,
    Corrupted,
}

impl fmt::Display for IntegrityStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IntegrityStatus::Pending => write!(f, "Pending"),
            IntegrityStatus::Verified => write!(f, "Verified"),
            IntegrityStatus::Failed => write!(f, "Failed"),
            IntegrityStatus::Corrupted => write!(f, "Corrupted"),
        }
    }
}

/// Snapshot version info for incremental snapshots
#[derive(Debug, Clone)]
pub struct SnapshotVersion {
    pub version: u64,
    pub parent_id: Option<SnapshotId>,
    pub is_incremental: bool,
    pub diff_from_parent: Option<Vec<u8>>,
}

/// A point-in-time recovery snapshot
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub id: SnapshotId,
    pub version: u64,
    pub timestamp: Instant,
    pub checksum: u64,
    pub signature: u64,
    pub state_data: Vec<u8>,
    pub version_info: SnapshotVersion,
    pub integrity: IntegrityStatus,
    pub metadata: SnapshotMetadata,
}

impl Snapshot {
    /// Create a new full snapshot
    pub fn new_full(version: u64, state_data: Vec<u8>, metadata: SnapshotMetadata) -> Self {
        let checksum = Self::compute_checksum(&state_data);
        let signature = Self::compute_signature(&state_data);
        Self {
            id: SnapshotId(version),
            version,
            timestamp: Instant::now(),
            checksum,
            signature,
            state_data,
            version_info: SnapshotVersion {
                version,
                parent_id: None,
                is_incremental: false,
                diff_from_parent: None,
            },
            integrity: IntegrityStatus::Pending,
            metadata,
        }
    }

    /// Create a new incremental snapshot
    pub fn new_incremental(
        version: u64,
        parent_id: SnapshotId,
        diff_data: Vec<u8>,
        full_state_data: Vec<u8>,
        metadata: SnapshotMetadata,
    ) -> Self {
        let checksum = Self::compute_checksum(&full_state_data);
        let signature = Self::compute_signature(&full_state_data);
        Self {
            id: SnapshotId(version),
            version,
            timestamp: Instant::now(),
            checksum,
            signature,
            state_data: full_state_data,
            version_info: SnapshotVersion {
                version,
                parent_id: Some(parent_id),
                is_incremental: true,
                diff_from_parent: Some(diff_data),
            },
            integrity: IntegrityStatus::Pending,
            metadata,
        }
    }

    /// Compute a simple checksum (FNV-1a style)
    pub fn compute_checksum(data: &[u8]) -> u64 {
        let mut hash: u64 = 0xcbf29ce484222325; // FNV offset basis
        for byte in data {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x100000001b3); // FNV prime
        }
        hash
    }

    /// Compute a simple signature (checksum of checksum with salt)
    pub fn compute_signature(data: &[u8]) -> u64 {
        let checksum = Self::compute_checksum(data);
        // Simple signature: checksum with different salt
        checksum
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add(0x517cc1b727220a95)
    }

    /// Verify this snapshot's integrity
    pub fn verify_integrity(&self) -> bool {
        let expected_checksum = Self::compute_checksum(&self.state_data);
        let expected_signature = Self::compute_signature(&self.state_data);
        self.checksum == expected_checksum && self.signature == expected_signature
    }

    /// Mark as verified
    pub fn mark_verified(&mut self) {
        if self.verify_integrity() {
            self.integrity = IntegrityStatus::Verified;
        } else {
            self.integrity = IntegrityStatus::Failed;
        }
    }

    /// Age of this snapshot
    pub fn age(&self) -> Duration {
        self.timestamp.elapsed()
    }

    /// Size of snapshot data
    pub fn data_size(&self) -> usize {
        self.state_data.len()
            + self
                .version_info
                .diff_from_parent
                .as_ref()
                .map_or(0, |d| d.len())
    }
}

/// Metadata associated with a snapshot
#[derive(Debug, Clone, Default)]
pub struct SnapshotMetadata {
    pub source: String,
    pub reason: String,
    pub tags: Vec<String>,
    pub compressed: bool,
}

// ============================================================================
// Snapshot Store
// ============================================================================

/// Error type for snapshot operations
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    NotFound(SnapshotId),
    Corrupted(SnapshotId),
    IntegrityFailure(String),
    VersionConflict { expected: u64, actual: u64 },
    ParentNotFound(SnapshotId),
    RestoreFailed(String),
    PublishFailed(String),
    StoreFull(usize),
    AlreadyExists(SnapshotId),
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SnapshotError::NotFound(id) => write!(f, "Snapshot not found: {:?}", id),
            SnapshotError::Corrupted(id) => write!(f, "Snapshot corrupted: {:?}", id),
            SnapshotError::IntegrityFailure(msg) => write!(f, "Integrity failure: {}", msg),
            SnapshotError::VersionConflict { expected, actual } => {
                write!(f, "Version conflict: expected {}, got {}", expected, actual)
            }
            SnapshotError::ParentNotFound(id) => {
                write!(f, "Parent snapshot not found: {:?}", id)
            }
            SnapshotError::RestoreFailed(msg) => write!(f, "Restore failed: {}", msg),
            SnapshotError::PublishFailed(msg) => write!(f, "Publish failed: {}", msg),
            SnapshotError::StoreFull(capacity) => write!(f, "Snapshot store full: {}", capacity),
            SnapshotError::AlreadyExists(id) => write!(f, "Snapshot already exists: {:?}", id),
        }
    }
}

impl std::error::Error for SnapshotError {}

/// Configuration for the snapshot store
#[derive(Debug, Clone)]
pub struct SnapshotStoreConfig {
    pub max_snapshots: usize,
    pub max_total_size: usize,
    pub enable_incremental: bool,
    pub incremental_threshold: usize,
}

impl Default for SnapshotStoreConfig {
    fn default() -> Self {
        Self {
            max_snapshots: 100,
            max_total_size: 1024 * 1024 * 100, // 100MB
            enable_incremental: true,
            incremental_threshold: 1024, // 1KB minimum diff for incremental
        }
    }
}

/// Storage backend for snapshots
pub struct SnapshotStore {
    snapshots: HashMap<SnapshotId, Snapshot>,
    version_index: HashMap<u64, SnapshotId>,
    config: SnapshotStoreConfig,
    total_size: usize,
}

impl SnapshotStore {
    pub fn new(config: SnapshotStoreConfig) -> Self {
        Self {
            snapshots: HashMap::new(),
            version_index: HashMap::new(),
            config,
            total_size: 0,
        }
    }

    /// Store a snapshot, evicting old ones if necessary
    pub fn store(&mut self, snapshot: Snapshot) -> Result<(), SnapshotError> {
        // Check capacity
        while self.total_size + snapshot.data_size() > self.config.max_total_size
            || self.snapshots.len() >= self.config.max_snapshots
        {
            if self.evict_oldest().is_none() {
                break;
            }
        }

        let id = snapshot.id;
        let version = snapshot.version;
        let size = snapshot.data_size();

        self.total_size += size;
        self.version_index.insert(version, id);
        self.snapshots.insert(id, snapshot);

        Ok(())
    }

    /// Get a snapshot by ID
    pub fn get(&self, id: SnapshotId) -> Result<&Snapshot, SnapshotError> {
        self.snapshots.get(&id).ok_or(SnapshotError::NotFound(id))
    }

    /// Get a mutable snapshot by ID
    pub fn get_mut(&mut self, id: SnapshotId) -> Result<&mut Snapshot, SnapshotError> {
        self.snapshots
            .get_mut(&id)
            .ok_or(SnapshotError::NotFound(id))
    }

    /// Get the latest snapshot
    pub fn latest(&self) -> Option<&Snapshot> {
        self.snapshots.values().max_by_key(|s| s.version)
    }

    /// Get snapshot by version
    pub fn get_by_version(&self, version: u64) -> Result<&Snapshot, SnapshotError> {
        let id = self
            .version_index
            .get(&version)
            .ok_or(SnapshotError::VersionConflict {
                expected: version,
                actual: 0,
            })?;
        self.get(*id)
    }

    /// Get all snapshots for a chain (from a given snapshot back to the base)
    pub fn get_chain(&self, from_id: SnapshotId) -> Result<Vec<&Snapshot>, SnapshotError> {
        let mut chain = Vec::new();
        let mut current_id = from_id;

        loop {
            let snapshot = self.get(current_id)?;
            chain.push(snapshot);

            match snapshot.version_info.parent_id {
                Some(parent_id) => {
                    if !self.snapshots.contains_key(&parent_id) {
                        return Err(SnapshotError::ParentNotFound(parent_id));
                    }
                    current_id = parent_id;
                }
                None => break, // Reached base snapshot
            }
        }

        Ok(chain)
    }

    /// Remove a snapshot
    pub fn remove(&mut self, id: SnapshotId) -> Result<Snapshot, SnapshotError> {
        let snapshot = self
            .snapshots
            .remove(&id)
            .ok_or(SnapshotError::NotFound(id))?;

        self.total_size -= snapshot.data_size();
        self.version_index.remove(&snapshot.version);

        Ok(snapshot)
    }

    /// Evict the oldest snapshot
    fn evict_oldest(&mut self) -> Option<SnapshotId> {
        let oldest_id = self
            .snapshots
            .values()
            .min_by_key(|s| s.timestamp)
            .map(|s| s.id)?;

        let _ = self.remove(oldest_id);
        Some(oldest_id)
    }

    /// Number of stored snapshots
    pub fn count(&self) -> usize {
        self.snapshots.len()
    }

    /// Total storage used
    pub fn total_size(&self) -> usize {
        self.total_size
    }

    /// List all snapshot IDs
    pub fn list_ids(&self) -> Vec<SnapshotId> {
        self.snapshots.keys().copied().collect()
    }

    /// Purge all snapshots with failed integrity
    pub fn purge_corrupted(&mut self) -> Vec<SnapshotId> {
        let corrupted: Vec<SnapshotId> = self
            .snapshots
            .values()
            .filter(|s| {
                s.integrity == IntegrityStatus::Failed || s.integrity == IntegrityStatus::Corrupted
            })
            .map(|s| s.id)
            .collect();

        for id in &corrupted {
            let _ = self.remove(*id);
        }

        corrupted
    }
}

// ============================================================================
// Integrity Verifier
// ============================================================================

/// Verifies snapshot integrity through multiple checks
pub struct IntegrityVerifier {
    max_age: Duration,
    required_metadata: bool,
}

impl IntegrityVerifier {
    pub fn new(max_age: Duration, required_metadata: bool) -> Self {
        Self {
            max_age,
            required_metadata,
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(Duration::from_secs(3600 * 24 * 7), true) // 7 days
    }

    /// Verify snapshot integrity
    pub fn verify_snapshot(&self, snapshot: &Snapshot) -> Result<(), SnapshotError> {
        // Check integrity status
        if snapshot.integrity == IntegrityStatus::Corrupted {
            return Err(SnapshotError::Corrupted(snapshot.id));
        }

        // Verify checksum
        if !snapshot.verify_integrity() {
            return Err(SnapshotError::IntegrityFailure(format!(
                "Checksum/signature mismatch for snapshot {:?}",
                snapshot.id
            )));
        }

        // Check age
        if snapshot.age() > self.max_age {
            return Err(SnapshotError::IntegrityFailure(format!(
                "Snapshot {:?} is too old: {:?}",
                snapshot.id,
                snapshot.age()
            )));
        }

        // Check metadata
        if self.required_metadata && snapshot.metadata.source.is_empty() {
            return Err(SnapshotError::IntegrityFailure(format!(
                "Snapshot {:?} missing required metadata",
                snapshot.id
            )));
        }

        Ok(())
    }

    /// Verify restored state
    pub fn verify_restored_state(
        &self,
        snapshot: &Snapshot,
        restored_data: &[u8],
    ) -> Result<(), SnapshotError> {
        // Compare checksum
        let restored_checksum = Snapshot::compute_checksum(restored_data);
        if restored_checksum != snapshot.checksum {
            return Err(SnapshotError::IntegrityFailure(format!(
                "Restored data checksum mismatch: expected {:x}, got {:x}",
                snapshot.checksum, restored_checksum
            )));
        }

        Ok(())
    }
}

// ============================================================================
// Atomic Publisher
// ============================================================================

/// Manages atomic snapshot publication with rollback capability
pub struct AtomicPublisher {
    store: Arc<Mutex<SnapshotStore>>,
    published: HashMap<SnapshotId, Instant>,
}

impl AtomicPublisher {
    pub fn new(store: Arc<Mutex<SnapshotStore>>) -> Self {
        Self {
            store,
            published: HashMap::new(),
        }
    }

    /// Atomically publish a snapshot (store and mark as published)
    pub fn publish(&mut self, snapshot: Snapshot) -> Result<Snapshot, SnapshotError> {
        let id = snapshot.id;
        let mut store = self.store.lock().map_err(|_| {
            SnapshotError::PublishFailed("Failed to acquire store lock".to_string())
        })?;

        // Store the snapshot
        store.store(snapshot)?;

        // Mark as published
        self.published.insert(id, Instant::now());

        // Return the published snapshot
        store.get(id).cloned()
    }

    /// Rollback (unpublish and remove) a snapshot
    pub fn rollback(&mut self, id: SnapshotId) -> Result<(), SnapshotError> {
        let mut store = self.store.lock().map_err(|_| {
            SnapshotError::PublishFailed("Failed to acquire store lock".to_string())
        })?;

        store.remove(id)?;
        self.published.remove(&id);

        Ok(())
    }

    /// Check if a snapshot is published
    pub fn is_published(&self, id: SnapshotId) -> bool {
        self.published.contains_key(&id)
    }

    /// Get all published snapshot IDs
    pub fn published_ids(&self) -> Vec<SnapshotId> {
        self.published.keys().copied().collect()
    }
}

// ============================================================================
// Snapshot System (Main Orchestrator)
// ============================================================================

/// Statistics for the snapshot system
#[derive(Debug, Clone, Default)]
pub struct SnapshotStats {
    pub snapshots_created: u64,
    pub snapshots_restored: u64,
    pub snapshots_verified: u64,
    pub snapshots_failed: u64,
    pub incremental_snapshots: u64,
    pub full_snapshots: u64,
    pub total_bytes_stored: u64,
    pub total_restores: u64,
}

/// The main snapshot and recovery system
pub struct SnapshotSystem {
    store: Arc<Mutex<SnapshotStore>>,
    verifier: IntegrityVerifier,
    publisher: Arc<Mutex<AtomicPublisher>>,
    state_version: AtomicU64,
    stats: Arc<Mutex<SnapshotStats>>,
}

impl SnapshotSystem {
    /// Create a new snapshot system
    pub fn new(store_config: SnapshotStoreConfig) -> Self {
        let store = Arc::new(Mutex::new(SnapshotStore::new(store_config)));
        let publisher = Arc::new(Mutex::new(AtomicPublisher::new(store.clone())));

        Self {
            store,
            verifier: IntegrityVerifier::default_recommended(),
            publisher,
            state_version: AtomicU64::new(0),
            stats: Arc::new(Mutex::new(SnapshotStats::default())),
        }
    }

    /// Create a snapshot from state data
    pub fn create_snapshot(
        &self,
        state_data: Vec<u8>,
        metadata: SnapshotMetadata,
    ) -> Result<Snapshot, SnapshotError> {
        let version = self.state_version.fetch_add(1, Ordering::SeqCst) + 1;

        // Determine if we should create an incremental snapshot
        let snapshot = if let Some((parent_id, _)) = self.get_latest_snapshot_info() {
            if state_data.len() > 1024 {
                // Create incremental snapshot
                let diff = self.compute_diff(&parent_id, &state_data)?;
                Snapshot::new_incremental(version, parent_id, diff, state_data, metadata)
            } else {
                Snapshot::new_full(version, state_data, metadata)
            }
        } else {
            // First snapshot - must be full
            Snapshot::new_full(version, state_data, metadata)
        };

        // Verify integrity
        self.verifier.verify_snapshot(&snapshot)?;

        // Publish atomically
        let mut publisher = self
            .publisher
            .lock()
            .map_err(|_| SnapshotError::PublishFailed("Lock poisoned".to_string()))?;
        let published = publisher.publish(snapshot)?;

        // Update stats
        {
            let mut stats = self
                .stats
                .lock()
                .map_err(|_| SnapshotError::PublishFailed("Lock poisoned".to_string()))?;
            stats.snapshots_created += 1;
            stats.total_bytes_stored += published.data_size() as u64;
            if published.version_info.is_incremental {
                stats.incremental_snapshots += 1;
            } else {
                stats.full_snapshots += 1;
            }
        }

        Ok(published)
    }

    /// Restore from a snapshot
    pub fn restore_snapshot(&self, snapshot_id: SnapshotId) -> Result<Vec<u8>, SnapshotError> {
        let snapshot = {
            let store = self
                .store
                .lock()
                .map_err(|_| SnapshotError::RestoreFailed("Lock poisoned".to_string()))?;
            store.get(snapshot_id)?.clone()
        };

        // Verify integrity before restore
        self.verifier.verify_snapshot(&snapshot)?;

        // If incremental, reconstruct from chain
        let state_data = if snapshot.version_info.is_incremental {
            self.restore_from_chain(&snapshot)?
        } else {
            snapshot.state_data.clone()
        };

        // Post-restore verification
        self.verifier
            .verify_restored_state(&snapshot, &state_data)?;

        // Update stats
        {
            let mut stats = self
                .stats
                .lock()
                .map_err(|_| SnapshotError::RestoreFailed("Lock poisoned".to_string()))?;
            stats.snapshots_restored += 1;
            stats.total_restores += 1;
        }

        Ok(state_data)
    }

    /// Verify a specific snapshot
    pub fn verify_snapshot(&self, snapshot_id: SnapshotId) -> Result<(), SnapshotError> {
        let snapshot = {
            let store = self
                .store
                .lock()
                .map_err(|_| SnapshotError::IntegrityFailure("Lock poisoned".to_string()))?;
            store.get(snapshot_id)?.clone()
        };

        self.verifier.verify_snapshot(&snapshot)?;

        {
            let mut stats = self
                .stats
                .lock()
                .map_err(|_| SnapshotError::IntegrityFailure("Lock poisoned".to_string()))?;
            stats.snapshots_verified += 1;
        }

        Ok(())
    }

    /// Verify all snapshots
    pub fn verify_all(&self) -> Result<Vec<SnapshotId>, SnapshotError> {
        let ids = {
            let store = self
                .store
                .lock()
                .map_err(|_| SnapshotError::IntegrityFailure("Lock poisoned".to_string()))?;
            store.list_ids()
        };

        let mut failed = Vec::new();
        for id in &ids {
            if self.verify_snapshot(*id).is_err() {
                failed.push(*id);
            }
        }

        Ok(failed)
    }

    /// Purge corrupted snapshots
    pub fn purge_corrupted(&self) -> Result<Vec<SnapshotId>, SnapshotError> {
        let mut store = self
            .store
            .lock()
            .map_err(|_| SnapshotError::PublishFailed("Lock poisoned".to_string()))?;

        let corrupted = store.purge_corrupted();
        Ok(corrupted)
    }

    /// Get system statistics
    pub fn stats(&self) -> Result<SnapshotStats, SnapshotError> {
        self.stats
            .lock()
            .map(|s| s.clone())
            .map_err(|_| SnapshotError::PublishFailed("Lock poisoned".to_string()))
    }

    /// Get current state version
    pub fn current_version(&self) -> u64 {
        self.state_version.load(Ordering::SeqCst)
    }

    /// Get number of stored snapshots
    pub fn snapshot_count(&self) -> Result<usize, SnapshotError> {
        let store = self
            .store
            .lock()
            .map_err(|_| SnapshotError::PublishFailed("Lock poisoned".to_string()))?;
        Ok(store.count())
    }

    /// Get total storage size
    pub fn total_size(&self) -> Result<usize, SnapshotError> {
        let store = self
            .store
            .lock()
            .map_err(|_| SnapshotError::PublishFailed("Lock poisoned".to_string()))?;
        Ok(store.total_size())
    }

    // -- Private Helpers --

    fn get_latest_snapshot_info(&self) -> Option<(SnapshotId, u64)> {
        let store = self.store.lock().ok()?;
        let latest = store.latest()?;
        Some((latest.id, latest.version))
    }

    /// Compute a simple diff (placeholder - real impl would use proper diff algorithm)
    fn compute_diff(
        &self,
        _parent_id: &SnapshotId,
        _new_data: &[u8],
    ) -> Result<Vec<u8>, SnapshotError> {
        // Simplified: just store a marker that this is incremental
        // Real implementation would compute proper binary diff
        Ok(vec![0x01]) // Incremental marker
    }

    /// Restore full state from an incremental chain
    fn restore_from_chain(&self, snapshot: &Snapshot) -> Result<Vec<u8>, SnapshotError> {
        let store = self
            .store
            .lock()
            .map_err(|_| SnapshotError::RestoreFailed("Lock poisoned".to_string()))?;

        let chain = store.get_chain(snapshot.id)?;

        // Find the base (first full) snapshot
        let base = chain
            .last()
            .ok_or_else(|| SnapshotError::RestoreFailed("No base snapshot in chain".to_string()))?;

        if base.version_info.is_incremental {
            return Err(SnapshotError::RestoreFailed(
                "Base snapshot is incremental - chain is broken".to_string(),
            ));
        }

        // For now, return the base snapshot's data
        // Real implementation would apply incremental diffs
        Ok(base.state_data.clone())
    }
}

// ============================================================================
// Display Implementations
// ============================================================================

impl fmt::Display for Snapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Snapshot(v{}, {:?}, {}B, {:?})",
            self.version,
            self.integrity,
            self.data_size(),
            if self.version_info.is_incremental {
                "incremental"
            } else {
                "full"
            }
        )
    }
}

impl fmt::Display for SnapshotStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Snapshots: {} created ({} full, {} incremental), {} restored, {} verified, {} failed",
            self.snapshots_created,
            self.full_snapshots,
            self.incremental_snapshots,
            self.snapshots_restored,
            self.snapshots_verified,
            self.snapshots_failed,
        )
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_state(version: u64) -> Vec<u8> {
        format!("state_version_{}", version).into_bytes()
    }

    fn make_test_metadata(source: &str) -> SnapshotMetadata {
        SnapshotMetadata {
            source: source.to_string(),
            reason: "test".to_string(),
            tags: vec!["test".to_string()],
            compressed: false,
        }
    }

    // ---- Snapshot Creation ----

    #[test]
    fn test_snapshot_new_full() {
        let data = make_test_state(1);
        let meta = make_test_metadata("test");
        let snap = Snapshot::new_full(1, data.clone(), meta);

        assert_eq!(snap.version, 1);
        assert_eq!(snap.state_data, data);
        assert!(!snap.version_info.is_incremental);
        assert!(snap.version_info.parent_id.is_none());
        assert_eq!(snap.integrity, IntegrityStatus::Pending);
    }

    #[test]
    fn test_snapshot_new_incremental() {
        let parent_id = SnapshotId(1);
        let diff = vec![0x01, 0x02];
        let full_data = make_test_state(2);
        let meta = make_test_metadata("test");

        let snap = Snapshot::new_incremental(2, parent_id, diff, full_data, meta);

        assert_eq!(snap.version, 2);
        assert!(snap.version_info.is_incremental);
        assert_eq!(snap.version_info.parent_id, Some(parent_id));
        assert!(snap.version_info.diff_from_parent.is_some());
    }

    #[test]
    fn test_snapshot_checksum_deterministic() {
        let data = make_test_state(1);
        let c1 = Snapshot::compute_checksum(&data);
        let c2 = Snapshot::compute_checksum(&data);
        assert_eq!(c1, c2);
    }

    #[test]
    fn test_snapshot_checksum_differs_for_different_data() {
        let c1 = Snapshot::compute_checksum(&make_test_state(1));
        let c2 = Snapshot::compute_checksum(&make_test_state(2));
        assert_ne!(c1, c2);
    }

    #[test]
    fn test_snapshot_signature_deterministic() {
        let data = make_test_state(1);
        let s1 = Snapshot::compute_signature(&data);
        let s2 = Snapshot::compute_signature(&data);
        assert_eq!(s1, s2);
    }

    #[test]
    fn test_snapshot_verify_integrity_valid() {
        let snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        assert!(snap.verify_integrity());
    }

    #[test]
    fn test_snapshot_verify_integrity_corrupted() {
        let mut snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        snap.checksum = 0xDEADBEEF;
        assert!(!snap.verify_integrity());
    }

    #[test]
    fn test_snapshot_mark_verified() {
        let mut snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        snap.mark_verified();
        assert_eq!(snap.integrity, IntegrityStatus::Verified);
    }

    #[test]
    fn test_snapshot_mark_verified_corrupted() {
        let mut snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        snap.checksum = 0xBAD;
        snap.mark_verified();
        assert_eq!(snap.integrity, IntegrityStatus::Failed);
    }

    #[test]
    fn test_snapshot_age() {
        let snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        assert!(snap.age() < Duration::from_secs(1));
    }

    #[test]
    fn test_snapshot_data_size_full() {
        let data = make_test_state(1);
        let snap = Snapshot::new_full(1, data.clone(), make_test_metadata("test"));
        assert_eq!(snap.data_size(), data.len());
    }

    #[test]
    fn test_snapshot_data_size_incremental() {
        let data = make_test_state(1);
        let diff = vec![0u8; 100];
        let snap = Snapshot::new_incremental(
            2,
            SnapshotId(1),
            diff.clone(),
            data.clone(),
            make_test_metadata("test"),
        );
        assert_eq!(snap.data_size(), data.len() + diff.len());
    }

    // ---- Snapshot Store ----

    #[test]
    fn test_store_new() {
        let store = SnapshotStore::new(SnapshotStoreConfig::default());
        assert_eq!(store.count(), 0);
        assert_eq!(store.total_size(), 0);
    }

    #[test]
    fn test_store_insert_and_get() {
        let mut store = SnapshotStore::new(SnapshotStoreConfig::default());
        let snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        let id = snap.id;

        store.store(snap).unwrap();
        let retrieved = store.get(id).unwrap();
        assert_eq!(retrieved.version, 1);
    }

    #[test]
    fn test_store_get_not_found() {
        let store = SnapshotStore::new(SnapshotStoreConfig::default());
        let result = store.get(SnapshotId(999));
        assert!(result.is_err());
    }

    #[test]
    fn test_store_get_by_version() {
        let mut store = SnapshotStore::new(SnapshotStoreConfig::default());
        let snap = Snapshot::new_full(42, make_test_state(42), make_test_metadata("test"));
        let version = snap.version;

        store.store(snap).unwrap();
        let retrieved = store.get_by_version(version).unwrap();
        assert_eq!(retrieved.version, 42);
    }

    #[test]
    fn test_store_get_by_version_not_found() {
        let store = SnapshotStore::new(SnapshotStoreConfig::default());
        let result = store.get_by_version(99);
        assert!(result.is_err());
    }

    #[test]
    fn test_store_latest() {
        let mut store = SnapshotStore::new(SnapshotStoreConfig::default());

        store
            .store(Snapshot::new_full(
                1,
                make_test_state(1),
                make_test_metadata("a"),
            ))
            .unwrap();
        store
            .store(Snapshot::new_full(
                2,
                make_test_state(2),
                make_test_metadata("b"),
            ))
            .unwrap();
        store
            .store(Snapshot::new_full(
                3,
                make_test_state(3),
                make_test_metadata("c"),
            ))
            .unwrap();

        let latest = store.latest().unwrap();
        assert_eq!(latest.version, 3);
    }

    #[test]
    fn test_store_remove() {
        let mut store = SnapshotStore::new(SnapshotStoreConfig::default());
        let snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        let id = snap.id;

        store.store(snap).unwrap();
        assert_eq!(store.count(), 1);

        store.remove(id).unwrap();
        assert_eq!(store.count(), 0);
    }

    #[test]
    fn test_store_capacity_eviction() {
        let config = SnapshotStoreConfig {
            max_snapshots: 3,
            ..Default::default()
        };
        let mut store = SnapshotStore::new(config);

        for i in 0..5 {
            std::thread::sleep(Duration::from_millis(10)); // Ensure different timestamps
            store
                .store(Snapshot::new_full(
                    i,
                    make_test_state(i),
                    make_test_metadata(&format!("s{}", i)),
                ))
                .unwrap();
        }

        assert!(store.count() <= 3);
    }

    #[test]
    fn test_store_size_eviction() {
        let config = SnapshotStoreConfig {
            max_total_size: 200, // Very small
            max_snapshots: 1000,
            ..Default::default()
        };
        let mut store = SnapshotStore::new(config);

        // Each snapshot is ~17 bytes ("state_version_X")
        for i in 0..20 {
            store
                .store(Snapshot::new_full(
                    i,
                    make_test_state(i),
                    make_test_metadata(&format!("s{}", i)),
                ))
                .unwrap();
        }

        // Should have evicted some
        assert!(store.total_size() <= 300);
    }

    #[test]
    fn test_store_get_chain() {
        let mut store = SnapshotStore::new(SnapshotStoreConfig::default());

        let base = Snapshot::new_full(1, make_test_state(1), make_test_metadata("base"));
        let base_id = base.id;
        store.store(base).unwrap();

        let inc = Snapshot::new_incremental(
            2,
            base_id,
            vec![0x01],
            make_test_state(2),
            make_test_metadata("inc"),
        );
        let inc_id = inc.id;
        store.store(inc).unwrap();

        let chain = store.get_chain(inc_id).unwrap();
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[0].version, 2); // Most recent first
        assert_eq!(chain[1].version, 1); // Base last
    }

    #[test]
    fn test_store_get_chain_broken() {
        let mut store = SnapshotStore::new(SnapshotStoreConfig::default());

        let inc = Snapshot::new_incremental(
            1,
            SnapshotId(999), // Non-existent parent
            vec![0x01],
            make_test_state(1),
            make_test_metadata("inc"),
        );
        let id = inc.id;
        store.store(inc).unwrap();

        let result = store.get_chain(id);
        assert!(result.is_err());
    }

    #[test]
    fn test_store_purge_corrupted() {
        let mut store = SnapshotStore::new(SnapshotStoreConfig::default());

        let mut good = Snapshot::new_full(1, make_test_state(1), make_test_metadata("good"));
        good.integrity = IntegrityStatus::Verified;
        store.store(good).unwrap();

        let mut bad = Snapshot::new_full(2, make_test_state(2), make_test_metadata("bad"));
        bad.integrity = IntegrityStatus::Failed;
        store.store(bad).unwrap();

        let mut corrupted =
            Snapshot::new_full(3, make_test_state(3), make_test_metadata("corrupted"));
        corrupted.integrity = IntegrityStatus::Corrupted;
        store.store(corrupted).unwrap();

        let purged = store.purge_corrupted();
        assert_eq!(purged.len(), 2);
        assert_eq!(store.count(), 1);
    }

    #[test]
    fn test_store_list_ids() {
        let mut store = SnapshotStore::new(SnapshotStoreConfig::default());

        let s1 = Snapshot::new_full(1, make_test_state(1), make_test_metadata("a"));
        let s2 = Snapshot::new_full(2, make_test_state(2), make_test_metadata("b"));

        let id1 = s1.id;
        let id2 = s2.id;

        store.store(s1).unwrap();
        store.store(s2).unwrap();

        let ids = store.list_ids();
        assert_eq!(ids.len(), 2);
        assert!(ids.contains(&id1));
        assert!(ids.contains(&id2));
    }

    // ---- Integrity Verifier ----

    #[test]
    fn test_verifier_passes_valid() {
        let verifier = IntegrityVerifier::default_recommended();
        let snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        assert!(verifier.verify_snapshot(&snap).is_ok());
    }

    #[test]
    fn test_verifier_rejects_corrupted() {
        let verifier = IntegrityVerifier::default_recommended();
        let mut snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        snap.integrity = IntegrityStatus::Corrupted;
        assert!(verifier.verify_snapshot(&snap).is_err());
    }

    #[test]
    fn test_verifier_rejects_bad_checksum() {
        let verifier = IntegrityVerifier::default_recommended();
        let mut snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        snap.checksum = 0xBAD;
        assert!(verifier.verify_snapshot(&snap).is_err());
    }

    #[test]
    fn test_verifier_rejects_empty_source() {
        let verifier = IntegrityVerifier::new(Duration::from_secs(3600), true);
        let meta = SnapshotMetadata {
            source: "".to_string(),
            reason: "test".to_string(),
            tags: vec![],
            compressed: false,
        };
        let snap = Snapshot::new_full(1, make_test_state(1), meta);
        assert!(verifier.verify_snapshot(&snap).is_err());
    }

    #[test]
    fn test_verifier_passes_empty_source_when_not_required() {
        let verifier = IntegrityVerifier::new(Duration::from_secs(3600), false);
        let meta = SnapshotMetadata {
            source: "".to_string(),
            reason: "test".to_string(),
            tags: vec![],
            compressed: false,
        };
        let snap = Snapshot::new_full(1, make_test_state(1), meta);
        assert!(verifier.verify_snapshot(&snap).is_ok());
    }

    #[test]
    fn test_verifier_restored_state_valid() {
        let verifier = IntegrityVerifier::default_recommended();
        let data = make_test_state(1);
        let snap = Snapshot::new_full(1, data.clone(), make_test_metadata("test"));

        assert!(verifier.verify_restored_state(&snap, &data).is_ok());
    }

    #[test]
    fn test_verifier_restored_state_invalid() {
        let verifier = IntegrityVerifier::default_recommended();
        let snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));

        let bad_data = b"different data";
        assert!(verifier.verify_restored_state(&snap, bad_data).is_err());
    }

    // ---- Atomic Publisher ----

    #[test]
    fn test_publisher_publish() {
        let store = Arc::new(Mutex::new(SnapshotStore::new(
            SnapshotStoreConfig::default(),
        )));
        let mut publisher = AtomicPublisher::new(store);

        let snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        let id = snap.id;

        let published = publisher.publish(snap).unwrap();
        assert_eq!(published.id, id);
        assert!(publisher.is_published(id));
    }

    #[test]
    fn test_publisher_rollback() {
        let store = Arc::new(Mutex::new(SnapshotStore::new(
            SnapshotStoreConfig::default(),
        )));
        let mut publisher = AtomicPublisher::new(store.clone());

        let snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        let id = snap.id;

        publisher.publish(snap).unwrap();
        assert!(publisher.is_published(id));

        publisher.rollback(id).unwrap();
        assert!(!publisher.is_published(id));

        // Verify it's removed from store too
        let store = store.lock().unwrap();
        assert!(store.get(id).is_err());
    }

    #[test]
    fn test_publisher_published_ids() {
        let store = Arc::new(Mutex::new(SnapshotStore::new(
            SnapshotStoreConfig::default(),
        )));
        let mut publisher = AtomicPublisher::new(store);

        let s1 = Snapshot::new_full(1, make_test_state(1), make_test_metadata("a"));
        let id1 = s1.id;
        let s2 = Snapshot::new_full(2, make_test_state(2), make_test_metadata("b"));
        let id2 = s2.id;

        publisher.publish(s1).unwrap();
        publisher.publish(s2).unwrap();

        let ids = publisher.published_ids();
        assert_eq!(ids.len(), 2);
        assert!(ids.contains(&id1));
        assert!(ids.contains(&id2));
    }

    // ---- Snapshot System ----

    #[test]
    fn test_system_create_and_restore() {
        let system = SnapshotSystem::new(SnapshotStoreConfig::default());

        let state = make_test_state(1);
        let meta = make_test_metadata("test");
        let snap = system.create_snapshot(state.clone(), meta).unwrap();

        assert!(snap.verify_integrity());
        assert_eq!(snap.version, 1);

        let restored = system.restore_snapshot(snap.id).unwrap();
        assert_eq!(restored, state);
    }

    #[test]
    fn test_system_multiple_snapshots() {
        let system = SnapshotSystem::new(SnapshotStoreConfig::default());

        let snap1 = system
            .create_snapshot(make_test_state(1), make_test_metadata("s1"))
            .unwrap();
        let snap2 = system
            .create_snapshot(make_test_state(2), make_test_metadata("s2"))
            .unwrap();
        let snap3 = system
            .create_snapshot(make_test_state(3), make_test_metadata("s3"))
            .unwrap();

        assert_eq!(snap1.version, 1);
        assert_eq!(snap2.version, 2);
        assert_eq!(snap3.version, 3);

        let restored = system.restore_snapshot(snap2.id).unwrap();
        assert_eq!(restored, make_test_state(2));
    }

    #[test]
    fn test_system_verify_all() {
        let system = SnapshotSystem::new(SnapshotStoreConfig::default());

        system
            .create_snapshot(make_test_state(1), make_test_metadata("s1"))
            .unwrap();
        system
            .create_snapshot(make_test_state(2), make_test_metadata("s2"))
            .unwrap();

        let failed = system.verify_all().unwrap();
        assert!(failed.is_empty());
    }

    #[test]
    fn test_system_purge_corrupted() {
        let system = SnapshotSystem::new(SnapshotStoreConfig::default());

        let snap = system
            .create_snapshot(make_test_state(1), make_test_metadata("s1"))
            .unwrap();

        // Manually corrupt it
        {
            let mut store = system.store.lock().unwrap();
            let s = store.get_mut(snap.id).unwrap();
            s.integrity = IntegrityStatus::Corrupted;
        }

        let purged = system.purge_corrupted().unwrap();
        assert_eq!(purged.len(), 1);
        assert_eq!(system.snapshot_count().unwrap(), 0);
    }

    #[test]
    fn test_system_stats() {
        let system = SnapshotSystem::new(SnapshotStoreConfig::default());

        system
            .create_snapshot(make_test_state(1), make_test_metadata("s1"))
            .unwrap();
        system
            .create_snapshot(make_test_state(2), make_test_metadata("s2"))
            .unwrap();

        let stats = system.stats().unwrap();
        assert_eq!(stats.snapshots_created, 2);
    }

    #[test]
    fn test_system_version_increments() {
        let system = SnapshotSystem::new(SnapshotStoreConfig::default());

        let v1 = system.current_version();
        system
            .create_snapshot(make_test_state(1), make_test_metadata("s1"))
            .unwrap();
        let v2 = system.current_version();

        assert!(v2 > v1);
    }

    #[test]
    fn test_system_total_size() {
        let system = SnapshotSystem::new(SnapshotStoreConfig::default());

        system
            .create_snapshot(make_test_state(1), make_test_metadata("s1"))
            .unwrap();

        let total = system.total_size().unwrap();
        assert!(total > 0);
    }

    #[test]
    fn test_system_restore_nonexistent() {
        let system = SnapshotSystem::new(SnapshotStoreConfig::default());
        let result = system.restore_snapshot(SnapshotId(999));
        assert!(result.is_err());
    }

    // ---- Display ----

    #[test]
    fn test_snapshot_display() {
        let snap = Snapshot::new_full(1, make_test_state(1), make_test_metadata("test"));
        let display = format!("{}", snap);
        assert!(display.contains("v1"));
        assert!(display.contains("full"));
    }

    #[test]
    fn test_stats_display() {
        let stats = SnapshotStats {
            snapshots_created: 10,
            full_snapshots: 7,
            incremental_snapshots: 3,
            snapshots_restored: 2,
            snapshots_verified: 8,
            ..Default::default()
        };
        let display = format!("{}", stats);
        assert!(display.contains("10 created"));
        assert!(display.contains("7 full"));
        assert!(display.contains("3 incremental"));
    }

    #[test]
    fn test_integrity_status_display() {
        assert_eq!(format!("{}", IntegrityStatus::Pending), "Pending");
        assert_eq!(format!("{}", IntegrityStatus::Verified), "Verified");
        assert_eq!(format!("{}", IntegrityStatus::Failed), "Failed");
        assert_eq!(format!("{}", IntegrityStatus::Corrupted), "Corrupted");
    }

    #[test]
    fn test_snapshot_error_display() {
        let id = SnapshotId(42);
        assert_eq!(
            format!("{}", SnapshotError::NotFound(id)),
            "Snapshot not found: SnapshotId(42)"
        );
        assert_eq!(
            format!(
                "{}",
                SnapshotError::VersionConflict {
                    expected: 5,
                    actual: 3
                }
            ),
            "Version conflict: expected 5, got 3"
        );
    }

    // ---- Thread Safety ----

    #[test]
    fn test_system_concurrent_creates() {
        let system = Arc::new(SnapshotSystem::new(SnapshotStoreConfig::default()));
        let mut handles = vec![];

        for i in 0..8 {
            let s = system.clone();
            handles.push(std::thread::spawn(move || {
                s.create_snapshot(
                    make_test_state(i),
                    make_test_metadata(&format!("thread_{}", i)),
                )
                .unwrap();
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(system.snapshot_count().unwrap(), 8);
    }

    #[test]
    fn test_store_config_default() {
        let config = SnapshotStoreConfig::default();
        assert_eq!(config.max_snapshots, 100);
        assert!(config.enable_incremental);
    }

    #[test]
    fn test_integrity_verifier_default() {
        let verifier = IntegrityVerifier::default_recommended();
        assert_eq!(verifier.max_age, Duration::from_secs(3600 * 24 * 7));
        assert!(verifier.required_metadata);
    }
}
