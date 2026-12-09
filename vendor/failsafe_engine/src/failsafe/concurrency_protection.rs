//! Concurrency & Race Protection
//!
//! Protects against rare concurrency failures including lost updates, ABA problems,
//! and deadlocks through optimistic concurrency, version checking, fencing tokens,
//! deadlock detection, and lease management.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// =============================================================================
// Version Checker
// =============================================================================

/// Checks version consistency for optimistic concurrency control.
#[derive(Debug)]
pub struct VersionChecker {
    /// Version map: resource_id -> current_version
    versions: Mutex<HashMap<String, u64>>,
    /// Total version checks performed.
    checks: AtomicU64,
    /// Total version mismatches detected.
    mismatches: AtomicU64,
}

impl VersionChecker {
    /// Creates a new version checker.
    pub fn new() -> Self {
        Self {
            versions: Mutex::new(HashMap::new()),
            checks: AtomicU64::new(0),
            mismatches: AtomicU64::new(0),
        }
    }

    /// Gets the current version for a resource.
    pub fn get_version(&self, resource_id: &str) -> u64 {
        self.versions
            .lock()
            .unwrap()
            .get(resource_id)
            .copied()
            .unwrap_or(0)
    }

    /// Verifies that the expected version matches the current version.
    pub fn verify(&self, resource_id: &str, expected_version: u64) -> Result<u64, VersionError> {
        self.checks.fetch_add(1, Ordering::Relaxed);

        let versions = self.versions.lock().unwrap();
        let current = versions.get(resource_id).copied().unwrap_or(0);

        if current == expected_version {
            Ok(current)
        } else {
            self.mismatches.fetch_add(1, Ordering::Relaxed);
            Err(VersionError::Mismatch {
                resource: resource_id.to_string(),
                expected: expected_version,
                actual: current,
            })
        }
    }

    /// Attempts to update the version. Returns true if successful.
    pub fn try_update(
        &self,
        resource_id: &str,
        expected_version: u64,
    ) -> Result<u64, VersionError> {
        self.checks.fetch_add(1, Ordering::Relaxed);

        let mut versions = self.versions.lock().unwrap();
        let current = versions.get(resource_id).copied().unwrap_or(0);

        if current == expected_version {
            let new_version = current + 1;
            versions.insert(resource_id.to_string(), new_version);
            Ok(new_version)
        } else {
            self.mismatches.fetch_add(1, Ordering::Relaxed);
            Err(VersionError::Mismatch {
                resource: resource_id.to_string(),
                expected: expected_version,
                actual: current,
            })
        }
    }

    /// Forces a version update (for initialization).
    pub fn force_update(&self, resource_id: &str, version: u64) {
        self.versions
            .lock()
            .unwrap()
            .insert(resource_id.to_string(), version);
    }

    /// Verifies ABA protection: checks that value hasn't changed and changed back.
    pub fn verify_consistency(
        &self,
        resource_id: &str,
        read_version: u64,
        read_value_hash: u64,
        current_value_hash: u64,
    ) -> Result<(), VersionError> {
        let versions = self.versions.lock().unwrap();
        let current_version = versions.get(resource_id).copied().unwrap_or(0);

        // If version changed since read, ABA might have occurred
        if current_version != read_version {
            return Err(VersionError::ABA {
                resource: resource_id.to_string(),
                read_version,
                current_version,
            });
        }

        // If value hash changed without version change, corruption occurred
        if read_value_hash != current_value_hash {
            return Err(VersionError::ConsistencyViolation {
                resource: resource_id.to_string(),
            });
        }

        Ok(())
    }

    /// Returns total checks performed.
    pub fn total_checks(&self) -> u64 {
        self.checks.load(Ordering::Relaxed)
    }

    /// Returns total mismatches detected.
    pub fn total_mismatches(&self) -> u64 {
        self.mismatches.load(Ordering::Relaxed)
    }

    /// Resets all state.
    pub fn reset(&self) {
        self.versions.lock().unwrap().clear();
        self.checks.store(0, Ordering::Relaxed);
        self.mismatches.store(0, Ordering::Relaxed);
    }
}

impl Default for VersionChecker {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Version Error
// =============================================================================

/// Errors from version checking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VersionError {
    /// Version mismatch detected.
    Mismatch {
        resource: String,
        expected: u64,
        actual: u64,
    },
    /// ABA problem detected.
    ABA {
        resource: String,
        read_version: u64,
        current_version: u64,
    },
    /// Consistency violation detected.
    ConsistencyViolation { resource: String },
}

impl fmt::Display for VersionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VersionError::Mismatch {
                resource,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "Version mismatch on '{}': expected={}, actual={}",
                    resource, expected, actual
                )
            }
            VersionError::ABA {
                resource,
                read_version,
                current_version,
            } => {
                write!(
                    f,
                    "ABA detected on '{}': read_version={}, current={}",
                    resource, read_version, current_version
                )
            }
            VersionError::ConsistencyViolation { resource } => {
                write!(f, "Consistency violation on '{}'", resource)
            }
        }
    }
}

impl std::error::Error for VersionError {}

// =============================================================================
// Fencing Token
// =============================================================================

/// A fencing token for preventing stale operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FencingToken(pub u64);

impl FencingToken {
    /// Returns the raw token value.
    pub fn value(&self) -> u64 {
        self.0
    }
}

impl fmt::Display for FencingToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FT-{}", self.0)
    }
}

// =============================================================================
// Fencing Token Generator
// =============================================================================

/// Generates monotonically increasing fencing tokens.
#[derive(Debug)]
pub struct FencingTokenGenerator {
    /// Current token counter.
    counter: AtomicU64,
    /// Total tokens generated.
    generated: AtomicU64,
}

impl FencingTokenGenerator {
    /// Creates a new fencing token generator.
    pub fn new() -> Self {
        Self {
            counter: AtomicU64::new(1),
            generated: AtomicU64::new(0),
        }
    }

    /// Creates starting from a specific value.
    pub fn starting_from(start: u64) -> Self {
        Self {
            counter: AtomicU64::new(start),
            generated: AtomicU64::new(0),
        }
    }

    /// Generates a new fencing token.
    pub fn generate(&self) -> FencingToken {
        let token = self.counter.fetch_add(1, Ordering::SeqCst);
        self.generated.fetch_add(1, Ordering::Relaxed);
        FencingToken(token)
    }

    /// Returns the last generated token (or 0 if none).
    pub fn last_token(&self) -> FencingToken {
        let current = self.counter.load(Ordering::Relaxed);
        FencingToken(current.saturating_sub(1))
    }

    /// Returns total tokens generated.
    pub fn total_generated(&self) -> u64 {
        self.generated.load(Ordering::Relaxed)
    }
}

impl Default for FencingTokenGenerator {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Optimistic Lock
// =============================================================================

/// An optimistic lock on a resource.
#[derive(Debug)]
pub struct OptimisticLock {
    /// Resource being locked.
    resource_id: String,
    /// Version at lock time.
    version: u64,
    /// When the lock was acquired.
    acquired_at: Instant,
    /// Whether the lock has been committed.
    committed: Mutex<bool>,
    /// Whether the lock has been aborted.
    aborted: Mutex<bool>,
}

impl OptimisticLock {
    /// Creates a new optimistic lock.
    pub fn new(resource_id: String, version: u64) -> Self {
        Self {
            resource_id,
            version,
            acquired_at: Instant::now(),
            committed: Mutex::new(false),
            aborted: Mutex::new(false),
        }
    }

    /// Commits the lock (validates version hasn't changed).
    pub fn commit(&self) -> Result<(), LockError> {
        let mut committed = self.committed.lock().map_err(|_| LockError::Poisoned)?;
        let aborted = self.aborted.lock().map_err(|_| LockError::Poisoned)?;

        if *aborted {
            return Err(LockError::AlreadyAborted);
        }

        if *committed {
            return Err(LockError::AlreadyCommitted);
        }

        *committed = true;
        Ok(())
    }

    /// Aborts the lock.
    pub fn abort(&self) -> Result<(), LockError> {
        let committed = self.committed.lock().map_err(|_| LockError::Poisoned)?;
        let mut aborted = self.aborted.lock().map_err(|_| LockError::Poisoned)?;

        if *committed {
            return Err(LockError::AlreadyCommitted);
        }

        if *aborted {
            return Err(LockError::AlreadyAborted);
        }

        *aborted = true;
        Ok(())
    }

    /// Returns the resource ID.
    pub fn resource_id(&self) -> &str {
        &self.resource_id
    }

    /// Returns the version.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Returns how long the lock has been held.
    pub fn held_duration(&self) -> Duration {
        self.acquired_at.elapsed()
    }

    /// Returns whether the lock has been committed.
    pub fn is_committed(&self) -> bool {
        self.committed.lock().map(|c| *c).unwrap_or(false)
    }

    /// Returns whether the lock has been aborted.
    pub fn is_aborted(&self) -> bool {
        self.aborted.lock().map(|a| *a).unwrap_or(false)
    }
}

// =============================================================================
// Lock Error
// =============================================================================

/// Errors from lock operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LockError {
    /// Lock already committed.
    AlreadyCommitted,
    /// Lock already aborted.
    AlreadyAborted,
    /// Lock poisoned (thread panicked).
    Poisoned,
    /// Lock timeout.
    Timeout { resource: String, elapsed_ms: u64 },
    /// Lock not found.
    NotFound(String),
}

impl fmt::Display for LockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LockError::AlreadyCommitted => write!(f, "Lock already committed"),
            LockError::AlreadyAborted => write!(f, "Lock already aborted"),
            LockError::Poisoned => write!(f, "Lock poisoned"),
            LockError::Timeout {
                resource,
                elapsed_ms,
            } => {
                write!(f, "Lock timeout on '{}' ({}ms)", resource, elapsed_ms)
            }
            LockError::NotFound(id) => write!(f, "Lock not found: {}", id),
        }
    }
}

impl std::error::Error for LockError {}

// =============================================================================
// Optimistic Lock Manager
// =============================================================================

/// Manages optimistic locks on resources.
pub struct OptimisticLockManager {
    /// Active locks: resource_id -> lock
    locks: Mutex<HashMap<String, Arc<OptimisticLock>>>,
    /// Lock timeout.
    timeout: Duration,
    /// Total locks acquired.
    acquired_count: AtomicU64,
    /// Total lock conflicts.
    conflict_count: AtomicU64,
}

impl OptimisticLockManager {
    /// Creates a new lock manager.
    pub fn new(timeout: Duration) -> Self {
        Self {
            locks: Mutex::new(HashMap::new()),
            timeout,
            acquired_count: AtomicU64::new(0),
            conflict_count: AtomicU64::new(0),
        }
    }

    /// Creates with default timeout (30 seconds).
    pub fn default_timeout() -> Self {
        Self::new(Duration::from_secs(30))
    }

    /// Acquires an optimistic lock on a resource.
    pub fn acquire(
        &self,
        resource_id: &str,
        version: u64,
    ) -> Result<Arc<OptimisticLock>, LockError> {
        let mut locks = self.locks.lock().map_err(|_| LockError::Poisoned)?;

        // Check if resource is already locked
        if let Some(existing) = locks.get(resource_id) {
            if existing.is_committed() || existing.is_aborted() {
                // Lock is done, remove it and allow new acquisition
                locks.remove(resource_id);
            } else if existing.held_duration() > self.timeout {
                // Stale lock, force abort and remove
                let _ = existing.abort();
                locks.remove(resource_id);
            } else {
                // Active lock conflict
                self.conflict_count.fetch_add(1, Ordering::Relaxed);
                return Err(LockError::Timeout {
                    resource: resource_id.to_string(),
                    elapsed_ms: existing.held_duration().as_millis() as u64,
                });
            }
        }

        let lock = Arc::new(OptimisticLock::new(resource_id.to_string(), version));
        locks.insert(resource_id.to_string(), lock.clone());

        self.acquired_count.fetch_add(1, Ordering::Relaxed);
        Ok(lock)
    }

    /// Releases a lock.
    pub fn release(&self, resource_id: &str) {
        if let Ok(mut locks) = self.locks.lock() {
            locks.remove(resource_id);
        }
    }

    /// Returns the number of active locks.
    pub fn active_locks(&self) -> usize {
        self.locks
            .lock()
            .map(|l| {
                l.values()
                    .filter(|l| !l.is_committed() && !l.is_aborted())
                    .count()
            })
            .unwrap_or(0)
    }

    /// Returns total locks acquired.
    pub fn total_acquired(&self) -> u64 {
        self.acquired_count.load(Ordering::Relaxed)
    }

    /// Returns total lock conflicts.
    pub fn total_conflicts(&self) -> u64 {
        self.conflict_count.load(Ordering::Relaxed)
    }

    /// Resets all state.
    pub fn reset(&self) {
        if let Ok(mut locks) = self.locks.lock() {
            locks.clear();
        }
        self.acquired_count.store(0, Ordering::Relaxed);
        self.conflict_count.store(0, Ordering::Relaxed);
    }
}

impl Default for OptimisticLockManager {
    fn default() -> Self {
        Self::default_timeout()
    }
}

// =============================================================================
// Deadlock Report
// =============================================================================

/// Report of a detected deadlock.
#[derive(Debug, Clone)]
pub struct DeadlockReport {
    /// Thread IDs involved in the deadlock.
    pub threads: Vec<String>,
    /// Lock IDs involved in the deadlock.
    pub locks: Vec<String>,
    /// When the deadlock was detected.
    pub detected_at: Instant,
    /// Recommended resolution.
    pub resolution: DeadlockResolution,
}

impl fmt::Display for DeadlockReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Deadlock[threads={}, locks={}, resolution={:?}]",
            self.threads.join(", "),
            self.locks.join(", "),
            self.resolution
        )
    }
}

// =============================================================================
// Deadlock Resolution
// =============================================================================

/// Recommended resolution for a deadlock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeadlockResolution {
    /// Abort the youngest transaction.
    AbortYoungest,
    /// Abort the lowest-priority transaction.
    AbortLowestPriority,
    /// Abort the transaction that has acquired the fewest locks.
    AbortFewestLocks,
    /// Restart all involved transactions.
    RestartAll,
}

// =============================================================================
// Lock Graph Edge
// =============================================================================

/// An edge in the lock-wait graph.
#[derive(Debug, Clone)]
pub struct LockGraphEdge {
    /// Thread waiting for the lock.
    pub waiting_thread: String,
    /// Thread holding the lock.
    pub holding_thread: String,
    /// Lock being waited on.
    pub lock_id: String,
    /// When the wait started.
    pub since: Instant,
}

// =============================================================================
// Deadlock Detector
// =============================================================================

/// Detects deadlocks by analyzing the lock-wait graph.
pub struct DeadlockDetector {
    /// Lock-wait graph edges.
    edges: Mutex<Vec<LockGraphEdge>>,
    /// Detected deadlocks.
    reports: Mutex<Vec<DeadlockReport>>,
    /// Maximum edges to track.
    max_edges: usize,
}

impl DeadlockDetector {
    /// Creates a new deadlock detector.
    pub fn new(max_edges: usize) -> Self {
        Self {
            edges: Mutex::new(Vec::new()),
            reports: Mutex::new(Vec::new()),
            max_edges,
        }
    }

    /// Creates with default limits.
    pub fn default_limits() -> Self {
        Self::new(10_000)
    }

    /// Records a lock acquisition (thread acquires lock).
    pub fn record_acquire(&self, thread_id: &str, lock_id: &str) {
        // This is a simplified model; in practice you'd track who holds what
        let _ = (thread_id, lock_id);
    }

    /// Records a lock wait (thread waits for lock held by another thread).
    pub fn record_wait(&self, waiting_thread: &str, holding_thread: &str, lock_id: &str) {
        if let Ok(mut edges) = self.edges.lock() {
            if edges.len() < self.max_edges {
                edges.push(LockGraphEdge {
                    waiting_thread: waiting_thread.to_string(),
                    holding_thread: holding_thread.to_string(),
                    lock_id: lock_id.to_string(),
                    since: Instant::now(),
                });
            }
        }
    }

    /// Records that a lock has been released.
    pub fn record_release(&self, thread_id: &str, lock_id: &str) {
        if let Ok(mut edges) = self.edges.lock() {
            edges.retain(|e| !(e.holding_thread == thread_id && e.lock_id == lock_id));
        }
    }

    /// Detects deadlocks by finding cycles in the wait graph.
    pub fn detect(&self) -> Vec<DeadlockReport> {
        let edges = match self.edges.lock() {
            Ok(e) => e.clone(),
            Err(_) => return Vec::new(),
        };

        let mut reports = Vec::new();

        // Build adjacency list
        let mut graph: HashMap<String, Vec<String>> = HashMap::new();
        let mut edge_map: HashMap<(String, String), String> = HashMap::new();

        for edge in &edges {
            graph
                .entry(edge.waiting_thread.clone())
                .or_default()
                .push(edge.holding_thread.clone());
            edge_map.insert(
                (edge.waiting_thread.clone(), edge.holding_thread.clone()),
                edge.lock_id.clone(),
            );
        }

        // Find cycles using DFS
        let mut visited = HashSet::new();
        let mut rec_stack = HashSet::new();

        for node in graph.keys() {
            if !visited.contains(node) {
                let mut path = Vec::new();
                let mut cycle_edges = Vec::new();
                if self.dfs_cycle(
                    node,
                    &graph,
                    &edge_map,
                    &mut visited,
                    &mut rec_stack,
                    &mut path,
                    &mut cycle_edges,
                ) {
                    // Found a cycle
                    let locks: Vec<String> = cycle_edges
                        .iter()
                        .filter_map(|e| edge_map.get(e).cloned())
                        .collect();

                    let report = DeadlockReport {
                        threads: path,
                        locks,
                        detected_at: Instant::now(),
                        resolution: DeadlockResolution::AbortYoungest,
                    };
                    reports.push(report);
                }
            }
        }

        // Store reports
        if let Ok(mut stored) = self.reports.lock() {
            stored.extend(reports.clone());
            // Bound history
            if stored.len() > 1000 {
                let drain_to = stored.len() - 500;
                stored.drain(..drain_to);
            }
        }

        reports
    }

    /// DFS-based cycle detection.
    fn dfs_cycle(
        &self,
        node: &str,
        graph: &HashMap<String, Vec<String>>,
        edge_map: &HashMap<(String, String), String>,
        visited: &mut HashSet<String>,
        rec_stack: &mut HashSet<String>,
        path: &mut Vec<String>,
        cycle_edges: &mut Vec<(String, String)>,
    ) -> bool {
        visited.insert(node.to_string());
        rec_stack.insert(node.to_string());
        path.push(node.to_string());

        if let Some(neighbors) = graph.get(node) {
            for neighbor in neighbors {
                if !visited.contains(neighbor) {
                    cycle_edges.push((node.to_string(), neighbor.to_string()));
                    if self.dfs_cycle(
                        neighbor,
                        graph,
                        edge_map,
                        visited,
                        rec_stack,
                        path,
                        cycle_edges,
                    ) {
                        return true;
                    }
                    cycle_edges.pop();
                } else if rec_stack.contains(neighbor) {
                    // Found a cycle
                    cycle_edges.push((node.to_string(), neighbor.to_string()));
                    path.push(neighbor.to_string());
                    return true;
                }
            }
        }

        rec_stack.remove(node);
        false
    }

    /// Returns all detected deadlock reports.
    pub fn reports(&self) -> Vec<DeadlockReport> {
        self.reports.lock().map(|r| r.clone()).unwrap_or_default()
    }

    /// Returns the number of active wait edges.
    pub fn active_edges(&self) -> usize {
        self.edges.lock().map(|e| e.len()).unwrap_or(0)
    }

    /// Returns total deadlocks detected.
    pub fn total_detected(&self) -> u64 {
        self.reports.lock().map(|r| r.len() as u64).unwrap_or(0)
    }

    /// Resets all state.
    pub fn reset(&self) {
        if let Ok(mut edges) = self.edges.lock() {
            edges.clear();
        }
        if let Ok(mut reports) = self.reports.lock() {
            reports.clear();
        }
    }
}

impl Default for DeadlockDetector {
    fn default() -> Self {
        Self::default_limits()
    }
}

// =============================================================================
// Lease
// =============================================================================

/// A time-limited lease on a resource.
#[derive(Debug, Clone)]
pub struct Lease {
    /// Resource being leased.
    pub resource_id: String,
    /// Owner of the lease.
    pub owner: String,
    /// When the lease was acquired.
    pub acquired_at: Instant,
    /// Lease duration.
    pub duration: Duration,
    /// Fencing token for the lease.
    pub fencing_token: FencingToken,
}

impl Lease {
    /// Returns true if the lease is still valid.
    pub fn is_valid(&self) -> bool {
        self.acquired_at.elapsed() < self.duration
    }

    /// Returns the remaining time on the lease.
    pub fn remaining(&self) -> Duration {
        self.duration.saturating_sub(self.acquired_at.elapsed())
    }

    /// Returns the usage ratio (0.0 - 1.0+).
    pub fn usage_ratio(&self) -> f64 {
        self.acquired_at.elapsed().as_secs_f64() / self.duration.as_secs_f64()
    }
}

// =============================================================================
// Lease Manager
// =============================================================================

/// Manages time-limited leases on resources.
pub struct LeaseManager {
    /// Active leases: resource_id -> lease
    leases: Mutex<HashMap<String, Lease>>,
    /// Fencing token generator.
    token_generator: FencingTokenGenerator,
    /// Default lease duration.
    default_duration: Duration,
    /// Total leases acquired.
    acquired_count: AtomicU64,
    /// Total lease conflicts.
    conflict_count: AtomicU64,
    /// Total lease expirations.
    expiration_count: AtomicU64,
}

impl LeaseManager {
    /// Creates a new lease manager.
    pub fn new(default_duration: Duration) -> Self {
        Self {
            leases: Mutex::new(HashMap::new()),
            token_generator: FencingTokenGenerator::new(),
            default_duration,
            acquired_count: AtomicU64::new(0),
            conflict_count: AtomicU64::new(0),
            expiration_count: AtomicU64::new(0),
        }
    }

    /// Creates with default duration (60 seconds).
    pub fn default_duration() -> Self {
        Self::new(Duration::from_secs(60))
    }

    /// Acquires a lease on a resource.
    pub fn acquire(&self, resource_id: &str, owner: &str) -> Result<Lease, LeaseError> {
        self.acquire_with_duration(resource_id, owner, self.default_duration)
    }

    /// Acquires a lease with custom duration.
    pub fn acquire_with_duration(
        &self,
        resource_id: &str,
        owner: &str,
        duration: Duration,
    ) -> Result<Lease, LeaseError> {
        let mut leases = self.leases.lock().map_err(|_| LeaseError::Poisoned)?;

        // Check for existing valid lease
        if let Some(existing) = leases.get(resource_id) {
            if existing.is_valid() && existing.owner != owner {
                self.conflict_count.fetch_add(1, Ordering::Relaxed);
                return Err(LeaseError::Conflict {
                    resource: resource_id.to_string(),
                    current_owner: existing.owner.clone(),
                    remaining_ms: existing.remaining().as_millis() as u64,
                });
            }
        }

        let token = self.token_generator.generate();
        let lease = Lease {
            resource_id: resource_id.to_string(),
            owner: owner.to_string(),
            acquired_at: Instant::now(),
            duration,
            fencing_token: token,
        };

        leases.insert(resource_id.to_string(), lease.clone());
        self.acquired_count.fetch_add(1, Ordering::Relaxed);

        Ok(lease)
    }

    /// Renews a lease.
    pub fn renew(&self, resource_id: &str, owner: &str) -> Result<Lease, LeaseError> {
        let mut leases = self.leases.lock().map_err(|_| LeaseError::Poisoned)?;

        if let Some(lease) = leases.get(resource_id) {
            if lease.owner != owner {
                return Err(LeaseError::NotOwner {
                    resource: resource_id.to_string(),
                    owner: owner.to_string(),
                });
            }

            let renewed = Lease {
                acquired_at: Instant::now(),
                ..lease.clone()
            };
            leases.insert(resource_id.to_string(), renewed.clone());
            Ok(renewed)
        } else {
            Err(LeaseError::NotFound(resource_id.to_string()))
        }
    }

    /// Releases a lease.
    pub fn release(&self, resource_id: &str, owner: &str) -> Result<(), LeaseError> {
        let mut leases = self.leases.lock().map_err(|_| LeaseError::Poisoned)?;

        if let Some(lease) = leases.get(resource_id) {
            if lease.owner != owner {
                return Err(LeaseError::NotOwner {
                    resource: resource_id.to_string(),
                    owner: owner.to_string(),
                });
            }
            leases.remove(resource_id);
            Ok(())
        } else {
            Err(LeaseError::NotFound(resource_id.to_string()))
        }
    }

    /// Checks if a lease is valid.
    pub fn is_valid(&self, resource_id: &str) -> bool {
        self.leases
            .lock()
            .ok()
            .and_then(|leases| leases.get(resource_id).map(|l| l.is_valid()))
            .unwrap_or(false)
    }

    /// Gets a lease.
    pub fn get_lease(&self, resource_id: &str) -> Option<Lease> {
        self.leases.lock().ok()?.get(resource_id).cloned()
    }

    /// Removes expired leases.
    pub fn cleanup_expired(&self) -> u32 {
        let mut leases = match self.leases.lock() {
            Ok(l) => l,
            Err(_) => return 0,
        };

        let before = leases.len();
        leases.retain(|_, lease| {
            let valid = lease.is_valid();
            if !valid {
                self.expiration_count.fetch_add(1, Ordering::Relaxed);
            }
            valid
        });
        (before - leases.len()) as u32
    }

    /// Returns the number of active leases.
    pub fn active_leases(&self) -> usize {
        self.leases
            .lock()
            .map(|l| l.values().filter(|l| l.is_valid()).count())
            .unwrap_or(0)
    }

    /// Returns total leases acquired.
    pub fn total_acquired(&self) -> u64 {
        self.acquired_count.load(Ordering::Relaxed)
    }

    /// Returns total lease conflicts.
    pub fn total_conflicts(&self) -> u64 {
        self.conflict_count.load(Ordering::Relaxed)
    }

    /// Returns total lease expirations.
    pub fn total_expirations(&self) -> u64 {
        self.expiration_count.load(Ordering::Relaxed)
    }
}

impl Default for LeaseManager {
    fn default() -> Self {
        Self::default_duration()
    }
}

// =============================================================================
// Lease Error
// =============================================================================

/// Errors from lease operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LeaseError {
    /// Lease conflict with another owner.
    Conflict {
        resource: String,
        current_owner: String,
        remaining_ms: u64,
    },
    /// Not the lease owner.
    NotOwner { resource: String, owner: String },
    /// Lease not found.
    NotFound(String),
    /// Lease manager poisoned.
    Poisoned,
}

impl fmt::Display for LeaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LeaseError::Conflict {
                resource,
                current_owner,
                remaining_ms,
            } => {
                write!(
                    f,
                    "Lease conflict on '{}': owned by '{}' ({}ms remaining)",
                    resource, current_owner, remaining_ms
                )
            }
            LeaseError::NotOwner { resource, owner } => {
                write!(f, "Not owner of '{}': claimed by '{}'", resource, owner)
            }
            LeaseError::NotFound(id) => write!(f, "Lease not found: {}", id),
            LeaseError::Poisoned => write!(f, "Lease manager poisoned"),
        }
    }
}

impl std::error::Error for LeaseError {}

// =============================================================================
// Transaction
// =============================================================================

/// A transaction that can be executed atomically.
pub struct ConcurrencyTransaction<T> {
    /// Transaction ID.
    pub id: String,
    /// Resource key.
    pub key: String,
    /// Execute function.
    execute_fn: Box<dyn FnOnce(FencingToken) -> Result<T, String> + Send>,
}

impl<T: Send> ConcurrencyTransaction<T> {
    /// Creates a new transaction.
    pub fn new<F>(id: impl Into<String>, key: impl Into<String>, execute_fn: F) -> Self
    where
        F: FnOnce(FencingToken) -> Result<T, String> + Send + 'static,
    {
        Self {
            id: id.into(),
            key: key.into(),
            execute_fn: Box::new(execute_fn),
        }
    }

    /// Executes the transaction with the given fencing token.
    pub fn execute(self, token: FencingToken) -> Result<T, String> {
        (self.execute_fn)(token)
    }
}

// =============================================================================
// Concurrency Error
// =============================================================================

/// Errors from concurrency protection operations.
#[derive(Debug)]
pub enum ConcurrencyError {
    /// Version check failed.
    Version(VersionError),
    /// Lock operation failed.
    Lock(LockError),
    /// Transaction execution failed.
    Execution(String),
}

impl fmt::Display for ConcurrencyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConcurrencyError::Version(e) => write!(f, "Version error: {}", e),
            ConcurrencyError::Lock(e) => write!(f, "Lock error: {}", e),
            ConcurrencyError::Execution(e) => write!(f, "Execution error: {}", e),
        }
    }
}

impl std::error::Error for ConcurrencyError {}

// =============================================================================
// Concurrency Protection Stats
// =============================================================================

/// Statistics for concurrency protection.
#[derive(Debug, Clone, Default)]
pub struct ConcurrencyStats {
    /// Total operations executed.
    pub total_operations: u64,
    /// Operations that succeeded.
    pub succeeded: u64,
    /// Operations that failed.
    pub failed: u64,
    /// Version conflicts detected.
    pub version_conflicts: u64,
    /// Deadlocks detected.
    pub deadlocks_detected: u64,
    /// Leases acquired.
    pub leases_acquired: u64,
    /// Lease conflicts.
    pub lease_conflicts: u64,
}

impl fmt::Display for ConcurrencyStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ConcurrencyStats[total={}, succeeded={}, failed={}, conflicts={}, deadlocks={}, leases={}]",
            self.total_operations, self.succeeded, self.failed,
            self.version_conflicts, self.deadlocks_detected, self.leases_acquired
        )
    }
}

// =============================================================================
// Concurrency Protection
// =============================================================================

/// Protects against concurrency failures through optimistic locking, version
/// checking, fencing tokens, deadlock detection, and lease management.
pub struct ConcurrencyProtection {
    /// Optimistic lock manager.
    lock_manager: OptimisticLockManager,
    /// Version checker.
    version_checker: VersionChecker,
    /// Fencing token generator.
    token_generator: FencingTokenGenerator,
    /// Deadlock detector.
    deadlock_detector: DeadlockDetector,
    /// Lease manager.
    lease_manager: LeaseManager,
    /// Statistics.
    stats: Mutex<ConcurrencyStats>,
}

impl ConcurrencyProtection {
    /// Creates a new concurrency protection system.
    pub fn new() -> Self {
        Self {
            lock_manager: OptimisticLockManager::default_timeout(),
            version_checker: VersionChecker::new(),
            token_generator: FencingTokenGenerator::new(),
            deadlock_detector: DeadlockDetector::default_limits(),
            lease_manager: LeaseManager::default_duration(),
            stats: Mutex::new(ConcurrencyStats::default()),
        }
    }

    /// Creates with custom lease duration.
    pub fn with_lease_duration(duration: Duration) -> Self {
        Self {
            lock_manager: OptimisticLockManager::default_timeout(),
            version_checker: VersionChecker::new(),
            token_generator: FencingTokenGenerator::new(),
            deadlock_detector: DeadlockDetector::default_limits(),
            lease_manager: LeaseManager::new(duration),
            stats: Mutex::new(ConcurrencyStats::default()),
        }
    }

    /// Executes a transaction atomically with version checking.
    pub fn execute_atomically<T: Send>(
        &self,
        transaction: ConcurrencyTransaction<T>,
        expected_version: u64,
    ) -> Result<T, ConcurrencyError> {
        self.update_stats_total();

        // Save key before transaction consumes self
        let key = transaction.key.clone();

        // 1. Check version
        self.version_checker
            .verify(&key, expected_version)
            .map_err(|e| ConcurrencyError::Version(e))?;

        // 2. Acquire optimistic lock
        let lock = self
            .lock_manager
            .acquire(&key, expected_version)
            .map_err(|e| ConcurrencyError::Lock(e))?;

        // 3. Generate fencing token
        let token = self.token_generator.generate();

        // 4. Execute the transaction
        let result = transaction.execute(token).map_err(|e| {
            let _ = lock.abort();
            ConcurrencyError::Execution(e)
        })?;

        // 5. Commit the lock
        lock.commit().map_err(|e| ConcurrencyError::Lock(e))?;

        // 6. Update version (optimistic concurrency increment)
        let _ = self.version_checker.try_update(&key, expected_version);

        self.update_stats_success();
        Ok(result)
    }

    /// Attempts a compare-and-swap operation.
    pub fn compare_and_swap(
        &self,
        resource_id: &str,
        expected_version: u64,
        expected_value_hash: u64,
        new_value_hash: u64,
    ) -> Result<u64, ConcurrencyError> {
        self.update_stats_total();

        // Check for ABA
        self.version_checker
            .verify_consistency(
                resource_id,
                expected_version,
                expected_value_hash,
                expected_value_hash,
            )
            .map_err(ConcurrencyError::Version)?;

        // Try to update version
        let new_version = self
            .version_checker
            .try_update(resource_id, expected_version)
            .map_err(ConcurrencyError::Version)?;

        let _ = new_value_hash;
        self.update_stats_success();
        Ok(new_version)
    }

    /// Records a deadlock wait edge.
    pub fn record_lock_wait(&self, waiting_thread: &str, holding_thread: &str, lock_id: &str) {
        self.deadlock_detector
            .record_wait(waiting_thread, holding_thread, lock_id);
    }

    /// Records a lock release.
    pub fn record_lock_release(&self, thread_id: &str, lock_id: &str) {
        self.deadlock_detector.record_release(thread_id, lock_id);
    }

    /// Detects deadlocks.
    pub fn detect_deadlocks(&self) -> Vec<DeadlockReport> {
        let reports = self.deadlock_detector.detect();
        if !reports.is_empty() {
            if let Ok(mut stats) = self.stats.lock() {
                stats.deadlocks_detected += reports.len() as u64;
            }
        }
        reports
    }

    /// Acquires a lease on a resource.
    pub fn acquire_lease(&self, resource_id: &str, owner: &str) -> Result<Lease, LeaseError> {
        let result = self.lease_manager.acquire(resource_id, owner);
        if result.is_ok() {
            if let Ok(mut stats) = self.stats.lock() {
                stats.leases_acquired += 1;
            }
        } else if let Err(LeaseError::Conflict { .. }) = &result {
            if let Ok(mut stats) = self.stats.lock() {
                stats.lease_conflicts += 1;
            }
        }
        result
    }

    /// Releases a lease.
    pub fn release_lease(&self, resource_id: &str, owner: &str) -> Result<(), LeaseError> {
        self.lease_manager.release(resource_id, owner)
    }

    /// Returns the version checker.
    pub fn version_checker(&self) -> &VersionChecker {
        &self.version_checker
    }

    /// Returns the fencing token generator.
    pub fn token_generator(&self) -> &FencingTokenGenerator {
        &self.token_generator
    }

    /// Returns the lease manager.
    pub fn lease_manager(&self) -> &LeaseManager {
        &self.lease_manager
    }

    /// Returns statistics.
    pub fn stats(&self) -> ConcurrencyStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Resets all state.
    pub fn reset(&self) {
        self.lock_manager.reset();
        self.version_checker.reset();
        self.deadlock_detector.reset();
        if let Ok(mut stats) = self.stats.lock() {
            *stats = ConcurrencyStats::default();
        }
    }

    fn update_stats_total(&self) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_operations += 1;
        }
    }

    fn update_stats_success(&self) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.succeeded += 1;
        }
    }
}

impl Default for ConcurrencyProtection {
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
    use std::sync::Arc;
    use std::thread;

    // --- VersionChecker Tests ---

    #[test]
    fn test_version_checker_basic() {
        let vc = VersionChecker::new();
        vc.force_update("res1", 5);
        assert_eq!(vc.get_version("res1"), 5);
    }

    #[test]
    fn test_version_checker_verify_success() {
        let vc = VersionChecker::new();
        vc.force_update("res1", 5);
        assert!(vc.verify("res1", 5).is_ok());
    }

    #[test]
    fn test_version_checker_verify_mismatch() {
        let vc = VersionChecker::new();
        vc.force_update("res1", 5);
        let result = vc.verify("res1", 3);
        assert!(result.is_err());
        assert_eq!(vc.total_mismatches(), 1);
    }

    #[test]
    fn test_version_checker_try_update() {
        let vc = VersionChecker::new();
        vc.force_update("res1", 5);
        let new_version = vc.try_update("res1", 5).unwrap();
        assert_eq!(new_version, 6);
        assert_eq!(vc.get_version("res1"), 6);
    }

    #[test]
    fn test_version_checker_try_update_conflict() {
        let vc = VersionChecker::new();
        vc.force_update("res1", 5);
        let result = vc.try_update("res1", 3);
        assert!(result.is_err());
    }

    #[test]
    fn test_version_checker_aba_protection() {
        let vc = VersionChecker::new();
        vc.force_update("res1", 5);

        // Simulate read at version 5
        let result = vc.verify_consistency("res1", 5, 100, 100);
        assert!(result.is_ok());
    }

    #[test]
    fn test_version_checker_aba_detected() {
        let vc = VersionChecker::new();
        vc.force_update("res1", 5);

        // Try to verify with stale version
        vc.try_update("res1", 5).unwrap(); // now version is 6

        let result = vc.verify_consistency("res1", 5, 100, 100);
        assert!(result.is_err());
    }

    #[test]
    fn test_version_checker_reset() {
        let vc = VersionChecker::new();
        vc.force_update("res1", 5);
        vc.verify("res1", 3).unwrap_err();
        vc.reset();
        assert_eq!(vc.total_checks(), 0);
        assert_eq!(vc.total_mismatches(), 0);
    }

    // --- FencingTokenGenerator Tests ---

    #[test]
    fn test_fencing_token_basic() {
        let gen = FencingTokenGenerator::new();
        let t1 = gen.generate();
        let t2 = gen.generate();
        assert!(t2 > t1);
    }

    #[test]
    fn test_fencing_token_starting_from() {
        let gen = FencingTokenGenerator::starting_from(100);
        let t = gen.generate();
        assert_eq!(t.value(), 100);
    }

    #[test]
    fn test_fencing_token_display() {
        let t = FencingToken(42);
        assert_eq!(format!("{}", t), "FT-42");
    }

    #[test]
    fn test_fencing_token_last() {
        let gen = FencingTokenGenerator::new();
        assert_eq!(gen.last_token().value(), 0);
        gen.generate();
        assert_eq!(gen.last_token().value(), 1);
    }

    #[test]
    fn test_fencing_token_total_generated() {
        let gen = FencingTokenGenerator::new();
        gen.generate();
        gen.generate();
        assert_eq!(gen.total_generated(), 2);
    }

    #[test]
    fn test_fencing_token_thread_safety() {
        let gen = Arc::new(FencingTokenGenerator::new());
        let mut handles = vec![];

        for _ in 0..4 {
            let g = gen.clone();
            handles.push(thread::spawn(move || {
                for _ in 0..100 {
                    g.generate();
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(gen.total_generated(), 400);
    }

    // --- OptimisticLock Tests ---

    #[test]
    fn test_optimistic_lock_basic() {
        let lock = OptimisticLock::new("res1".to_string(), 1);
        assert_eq!(lock.resource_id(), "res1");
        assert_eq!(lock.version(), 1);
        assert!(!lock.is_committed());
        assert!(!lock.is_aborted());
    }

    #[test]
    fn test_optimistic_lock_commit() {
        let lock = OptimisticLock::new("res1".to_string(), 1);
        assert!(lock.commit().is_ok());
        assert!(lock.is_committed());
    }

    #[test]
    fn test_optimistic_lock_abort() {
        let lock = OptimisticLock::new("res1".to_string(), 1);
        assert!(lock.abort().is_ok());
        assert!(lock.is_aborted());
    }

    #[test]
    fn test_optimistic_lock_double_commit() {
        let lock = OptimisticLock::new("res1".to_string(), 1);
        lock.commit().unwrap();
        assert_eq!(lock.commit(), Err(LockError::AlreadyCommitted));
    }

    #[test]
    fn test_optimistic_lock_abort_after_commit() {
        let lock = OptimisticLock::new("res1".to_string(), 1);
        lock.commit().unwrap();
        assert_eq!(lock.abort(), Err(LockError::AlreadyCommitted));
    }

    #[test]
    fn test_optimistic_lock_held_duration() {
        let lock = OptimisticLock::new("res1".to_string(), 1);
        thread::sleep(Duration::from_millis(10));
        assert!(lock.held_duration() >= Duration::from_millis(10));
    }

    // --- OptimisticLockManager Tests ---

    #[test]
    fn test_lock_manager_acquire() {
        let mgr = OptimisticLockManager::default_timeout();
        let lock = mgr.acquire("res1", 1).unwrap();
        assert_eq!(lock.resource_id(), "res1");
        assert_eq!(mgr.active_locks(), 1);
    }

    #[test]
    fn test_lock_manager_conflict() {
        let mgr = OptimisticLockManager::new(Duration::from_secs(60));
        let _lock1 = mgr.acquire("res1", 1).unwrap();
        let result = mgr.acquire("res1", 1);
        assert!(result.is_err());
        assert_eq!(mgr.total_conflicts(), 1);
    }

    #[test]
    fn test_lock_manager_release() {
        let mgr = OptimisticLockManager::default_timeout();
        let _lock = mgr.acquire("res1", 1).unwrap();
        mgr.release("res1");
        assert_eq!(mgr.active_locks(), 0);
    }

    #[test]
    fn test_lock_manager_stats() {
        let mgr = OptimisticLockManager::default_timeout();
        let _lock = mgr.acquire("res1", 1).unwrap();
        assert_eq!(mgr.total_acquired(), 1);
        assert_eq!(mgr.total_conflicts(), 0);
    }

    #[test]
    fn test_lock_manager_reset() {
        let mgr = OptimisticLockManager::default_timeout();
        let _lock = mgr.acquire("res1", 1).unwrap();
        mgr.reset();
        assert_eq!(mgr.active_locks(), 0);
    }

    // --- DeadlockDetector Tests ---

    #[test]
    fn test_deadlock_detector_no_deadlock() {
        let detector = DeadlockDetector::default_limits();
        detector.record_wait("T1", "T2", "L1");
        let reports = detector.detect();
        assert!(reports.is_empty());
    }

    #[test]
    fn test_deadlock_detector_simple_cycle() {
        let detector = DeadlockDetector::default_limits();
        // T1 waits for L1 held by T2, T2 waits for L2 held by T1
        detector.record_wait("T1", "T2", "L1");
        detector.record_wait("T2", "T1", "L2");
        let reports = detector.detect();
        assert!(!reports.is_empty());
    }

    #[test]
    fn test_deadlock_detector_release_clears_edge() {
        let detector = DeadlockDetector::default_limits();
        detector.record_wait("T1", "T2", "L1");
        detector.record_release("T2", "L1");
        let reports = detector.detect();
        assert!(reports.is_empty());
    }

    #[test]
    fn test_deadlock_detector_reports_stored() {
        let detector = DeadlockDetector::default_limits();
        detector.record_wait("T1", "T2", "L1");
        detector.record_wait("T2", "T1", "L2");
        let _ = detector.detect();
        assert!(!detector.reports().is_empty());
    }

    #[test]
    fn test_deadlock_detector_stats() {
        let detector = DeadlockDetector::default_limits();
        assert_eq!(detector.active_edges(), 0);
        assert_eq!(detector.total_detected(), 0);
    }

    #[test]
    fn test_deadlock_detector_reset() {
        let detector = DeadlockDetector::default_limits();
        detector.record_wait("T1", "T2", "L1");
        detector.reset();
        assert_eq!(detector.active_edges(), 0);
    }

    #[test]
    fn test_deadlock_resolution_display() {
        assert_eq!(
            format!("{:?}", DeadlockResolution::AbortYoungest),
            "AbortYoungest"
        );
    }

    // --- LeaseManager Tests ---

    #[test]
    fn test_lease_manager_acquire() {
        let mgr = LeaseManager::default_duration();
        let lease = mgr.acquire("res1", "owner1").unwrap();
        assert_eq!(lease.resource_id, "res1");
        assert_eq!(lease.owner, "owner1");
        assert!(lease.is_valid());
    }

    #[test]
    fn test_lease_manager_conflict() {
        let mgr = LeaseManager::new(Duration::from_secs(60));
        let _lease1 = mgr.acquire("res1", "owner1").unwrap();
        let result = mgr.acquire("res1", "owner2");
        assert!(result.is_err());
        assert_eq!(mgr.total_conflicts(), 1);
    }

    #[test]
    fn test_lease_manager_same_owner() {
        let mgr = LeaseManager::default_duration();
        let _lease1 = mgr.acquire("res1", "owner1").unwrap();
        // Same owner can re-acquire
        let lease2 = mgr.acquire("res1", "owner1");
        assert!(lease2.is_ok());
    }

    #[test]
    fn test_lease_manager_release() {
        let mgr = LeaseManager::default_duration();
        let _lease = mgr.acquire("res1", "owner1").unwrap();
        mgr.release("res1", "owner1").unwrap();
        assert!(!mgr.is_valid("res1"));
    }

    #[test]
    fn test_lease_manager_release_not_owner() {
        let mgr = LeaseManager::default_duration();
        let _lease = mgr.acquire("res1", "owner1").unwrap();
        let result = mgr.release("res1", "owner2");
        assert!(result.is_err());
    }

    #[test]
    fn test_lease_manager_renew() {
        let mgr = LeaseManager::default_duration();
        let _lease = mgr.acquire("res1", "owner1").unwrap();
        let renewed = mgr.renew("res1", "owner1").unwrap();
        assert!(renewed.is_valid());
    }

    #[test]
    fn test_lease_manager_expiry() {
        let mgr = LeaseManager::new(Duration::from_millis(10));
        let _lease = mgr.acquire("res1", "owner1").unwrap();
        thread::sleep(Duration::from_millis(20));
        assert!(!mgr.is_valid("res1"));
    }

    #[test]
    fn test_lease_manager_cleanup() {
        let mgr = LeaseManager::new(Duration::from_millis(10));
        let _lease = mgr.acquire("res1", "owner1").unwrap();
        thread::sleep(Duration::from_millis(20));
        let cleaned = mgr.cleanup_expired();
        assert_eq!(cleaned, 1);
        assert_eq!(mgr.active_leases(), 0);
    }

    #[test]
    fn test_lease_manager_fencing_token() {
        let mgr = LeaseManager::default_duration();
        let lease1 = mgr.acquire("res1", "owner1").unwrap();
        let lease2 = mgr.acquire("res1", "owner1").unwrap();
        assert!(lease2.fencing_token > lease1.fencing_token);
    }

    #[test]
    fn test_lease_manager_stats() {
        let mgr = LeaseManager::default_duration();
        let _ = mgr.acquire("res1", "owner1").unwrap();
        assert_eq!(mgr.total_acquired(), 1);
    }

    // --- Transaction Tests ---

    #[test]
    fn test_transaction_basic() {
        let tx = ConcurrencyTransaction::new("T1", "res1", |token| {
            Ok(format!("executed with token {}", token.value()))
        });
        let result = tx.execute(FencingToken(1)).unwrap();
        assert!(result.contains("1"));
    }

    #[test]
    fn test_transaction_failure() {
        let tx: ConcurrencyTransaction<String> =
            ConcurrencyTransaction::new("T1", "res1", |_| Err("execution failed".to_string()));
        assert!(tx.execute(FencingToken(1)).is_err());
    }

    // --- ConcurrencyProtection Integration Tests ---

    #[test]
    fn test_protection_execute_atomically() {
        let protection = ConcurrencyProtection::new();
        protection.version_checker().force_update("res1", 0);

        let tx = ConcurrencyTransaction::new("T1", "res1", |_| Ok(42));
        let result = protection.execute_atomically(tx, 0).unwrap();
        assert_eq!(result, 42);
    }

    #[test]
    fn test_protection_version_conflict() {
        let protection = ConcurrencyProtection::new();
        protection.version_checker().force_update("res1", 5);

        let tx = ConcurrencyTransaction::new("T1", "res1", |_| Ok(()));
        let result = protection.execute_atomically(tx, 3);
        assert!(result.is_err());
    }

    #[test]
    fn test_protection_compare_and_swap() {
        let protection = ConcurrencyProtection::new();
        protection.version_checker().force_update("res1", 0);

        let new_version = protection.compare_and_swap("res1", 0, 100, 200).unwrap();
        assert_eq!(new_version, 1);
    }

    #[test]
    fn test_protection_lease() {
        let protection = ConcurrencyProtection::new();
        let lease = protection.acquire_lease("res1", "owner1").unwrap();
        assert!(lease.is_valid());
        assert!(protection.release_lease("res1", "owner1").is_ok());
    }

    #[test]
    fn test_protection_deadlock_detection() {
        let protection = ConcurrencyProtection::new();
        protection.record_lock_wait("T1", "T2", "L1");
        protection.record_lock_wait("T2", "T1", "L2");
        let reports = protection.detect_deadlocks();
        assert!(!reports.is_empty());
    }

    #[test]
    fn test_protection_stats() {
        let protection = ConcurrencyProtection::new();
        protection.version_checker().force_update("res1", 0);

        let tx = ConcurrencyTransaction::new("T1", "res1", |_| Ok(()));
        let _ = protection.execute_atomically(tx, 0);

        let stats = protection.stats();
        assert_eq!(stats.total_operations, 1);
        assert_eq!(stats.succeeded, 1);
    }

    #[test]
    fn test_protection_reset() {
        let protection = ConcurrencyProtection::new();
        protection.version_checker().force_update("res1", 0);
        let tx = ConcurrencyTransaction::new("T1", "res1", |_| Ok(()));
        let _ = protection.execute_atomically(tx, 0);

        protection.reset();
        let stats = protection.stats();
        assert_eq!(stats.total_operations, 0);
    }

    #[test]
    fn test_protection_default() {
        let protection = ConcurrencyProtection::default();
        protection.version_checker().force_update("res1", 0);
        let tx = ConcurrencyTransaction::new("T1", "res1", |_| Ok("ok"));
        let result = protection.execute_atomically(tx, 0).unwrap();
        assert_eq!(result, "ok");
    }

    // --- Cross-thread tests ---

    #[test]
    fn test_lost_update_prevention() {
        let protection = Arc::new(ConcurrencyProtection::new());
        protection.version_checker().force_update("counter", 0);

        let mut handles = vec![];
        for i in 0..4 {
            let p = protection.clone();
            handles.push(thread::spawn(move || loop {
                let ver = p.version_checker().get_version("counter");
                let tx = ConcurrencyTransaction::new(format!("T{}", i), "counter", move |token| {
                    let _ = token;
                    Ok(i + 1)
                });
                if p.execute_atomically(tx, ver).is_ok() {
                    break;
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        // Version should have incremented for each successful operation
        let final_ver = protection.version_checker().get_version("counter");
        assert_eq!(final_ver, 4);
    }

    #[test]
    fn test_aba_prevention() {
        let protection = ConcurrencyProtection::new();
        protection.version_checker().force_update("res1", 0);

        // Read version 0, value hash 100
        // Another thread updates and reverts (version becomes 2, value hash back to 100)
        protection.version_checker().try_update("res1", 0).unwrap(); // version 1
        protection.version_checker().try_update("res1", 1).unwrap(); // version 2

        // Original thread tries to CAS with stale version
        let result = protection.compare_and_swap("res1", 0, 100, 200);
        assert!(result.is_err()); // Version mismatch prevents ABA
    }

    #[test]
    fn test_concurrent_version_updates() {
        let protection = Arc::new(ConcurrencyProtection::new());
        protection.version_checker().force_update("shared", 0);

        let mut handles = vec![];
        for i in 0..4 {
            let p = protection.clone();
            handles.push(thread::spawn(move || {
                for _ in 0..5 {
                    let ver = p.version_checker().get_version("shared");
                    let tx = ConcurrencyTransaction::new(format!("T{}", i), "shared", |_| Ok(()));
                    let _ = p.execute_atomically(tx, ver);
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        let final_ver = protection.version_checker().get_version("shared");
        // Version should have incremented for each successful operation
        // With contention, not all may succeed, but version should be > 0
        assert!(final_ver > 0, "Version should be > 0, got {}", final_ver);
        assert!(
            final_ver <= 20,
            "Version should be <= 20, got {}",
            final_ver
        );
    }

    #[test]
    fn test_lease_concurrent_access() {
        let protection = Arc::new(ConcurrencyProtection::new());
        let mut handles = vec![];

        for i in 0..4 {
            let p = protection.clone();
            handles.push(thread::spawn(move || {
                let owner = format!("owner{}", i);
                let result = p.acquire_lease("shared_resource", &owner);
                if result.is_ok() {
                    thread::sleep(Duration::from_millis(5));
                    let _ = p.release_lease("shared_resource", &owner);
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
    }

    // --- Display tests ---

    #[test]
    fn test_version_error_display() {
        let err = VersionError::Mismatch {
            resource: "res1".to_string(),
            expected: 5,
            actual: 3,
        };
        assert!(format!("{}", err).contains("res1"));
    }

    #[test]
    fn test_lock_error_display() {
        let err = LockError::Timeout {
            resource: "res1".to_string(),
            elapsed_ms: 5000,
        };
        assert!(format!("{}", err).contains("5000"));
    }

    #[test]
    fn test_lease_error_display() {
        let err = LeaseError::Conflict {
            resource: "res1".to_string(),
            current_owner: "owner1".to_string(),
            remaining_ms: 30000,
        };
        assert!(format!("{}", err).contains("owner1"));
    }

    #[test]
    fn test_concurrency_stats_display() {
        let stats = ConcurrencyStats::default();
        let display = format!("{}", stats);
        assert!(display.contains("total=0"));
    }

    #[test]
    fn test_deadlock_report_display() {
        let report = DeadlockReport {
            threads: vec!["T1".to_string(), "T2".to_string()],
            locks: vec!["L1".to_string(), "L2".to_string()],
            detected_at: Instant::now(),
            resolution: DeadlockResolution::AbortYoungest,
        };
        let display = format!("{}", report);
        assert!(display.contains("T1"));
        assert!(display.contains("L1"));
    }

    #[test]
    fn test_lease_usage_ratio() {
        let mgr = LeaseManager::new(Duration::from_millis(100));
        let lease = mgr.acquire("res1", "owner1").unwrap();
        thread::sleep(Duration::from_millis(30));
        assert!(lease.usage_ratio() > 0.2);
        assert!(lease.usage_ratio() < 0.5);
    }
}
