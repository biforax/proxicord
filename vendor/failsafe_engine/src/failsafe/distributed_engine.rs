//! Distributed Failure Engine
//!
//! Handles distributed system failures gracefully including network partitions,
//! split-brain scenarios, stale state detection, conflict resolution, and
//! state reconciliation.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// =============================================================================
// Node ID
// =============================================================================

/// Unique identifier for a distributed node.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NodeId(pub String);

impl NodeId {
    /// Creates a new node ID.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the raw ID string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

// =============================================================================
// Partition Status
// =============================================================================

/// Status of network connectivity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionStatus {
    /// All nodes can communicate.
    Normal,
    /// Complete network partition.
    NetworkPartition,
    /// Some nodes cannot reach others.
    PartialPartition,
    /// Split-brain: multiple leaders elected.
    SplitBrain,
}

impl fmt::Display for PartitionStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PartitionStatus::Normal => write!(f, "NORMAL"),
            PartitionStatus::NetworkPartition => write!(f, "NETWORK_PARTITION"),
            PartitionStatus::PartialPartition => write!(f, "PARTIAL_PARTITION"),
            PartitionStatus::SplitBrain => write!(f, "SPLIT_BRAIN"),
        }
    }
}

// =============================================================================
// Safety Action
// =============================================================================

/// Actions taken in response to distributed failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetyAction {
    /// Normal operation.
    Normal,
    /// Degraded mode: reduced functionality.
    DegradedMode,
    /// Read-only mode: no writes allowed.
    ReadOnly,
    /// Isolate the affected partition.
    IsolatePartition,
    /// Emergency read-only for split-brain.
    EmergencyReadOnly,
    /// Fence a node (prevent it from acting as leader).
    FenceNode { node: NodeId },
    /// Trigger reconciliation of divergent states.
    Reconcile { nodes: Vec<NodeId> },
    /// Halt the system.
    Halt,
}

impl fmt::Display for SafetyAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SafetyAction::Normal => write!(f, "NORMAL"),
            SafetyAction::DegradedMode => write!(f, "DEGRADED_MODE"),
            SafetyAction::ReadOnly => write!(f, "READ_ONLY"),
            SafetyAction::IsolatePartition => write!(f, "ISOLATE_PARTITION"),
            SafetyAction::EmergencyReadOnly => write!(f, "EMERGENCY_READ_ONLY"),
            SafetyAction::FenceNode { node } => write!(f, "FENCE_NODE({})", node),
            SafetyAction::Reconcile { nodes } => {
                write!(
                    f,
                    "RECONCILE({})",
                    nodes
                        .iter()
                        .map(|n| n.0.as_str())
                        .collect::<Vec<_>>()
                        .join(",")
                )
            }
            SafetyAction::Halt => write!(f, "HALT"),
        }
    }
}

// =============================================================================
// Vector Clock
// =============================================================================

/// Vector clock for causality tracking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorClock {
    /// Node ID -> logical timestamp.
    clocks: HashMap<String, u64>,
}

impl VectorClock {
    /// Creates an empty vector clock.
    pub fn new() -> Self {
        Self {
            clocks: HashMap::new(),
        }
    }

    /// Increments the clock for a node.
    pub fn increment(&mut self, node_id: &str) {
        *self.clocks.entry(node_id.to_string()).or_insert(0) += 1;
    }

    /// Gets the timestamp for a node.
    pub fn get(&self, node_id: &str) -> u64 {
        self.clocks.get(node_id).copied().unwrap_or(0)
    }

    /// Merges another vector clock into this one (takes element-wise max).
    pub fn merge(&mut self, other: &VectorClock) {
        for (node, &ts) in &other.clocks {
            let entry = self.clocks.entry(node.clone()).or_insert(0);
            *entry = (*entry).max(ts);
        }
    }

    /// Checks if this clock happened-before another.
    pub fn happened_before(&self, other: &VectorClock) -> bool {
        // self <= other for all elements, and self != other
        let mut dominated = false;
        for (node, &ts) in &self.clocks {
            let other_ts = other.get(node);
            if ts > other_ts {
                return false;
            }
            if ts < other_ts {
                dominated = true;
            }
        }
        // Check nodes in other that aren't in self
        for (node, &ts) in &other.clocks {
            if !self.clocks.contains_key(node) && ts > 0 {
                dominated = true;
            }
        }
        dominated
    }

    /// Checks if two clocks are concurrent (neither happened-before the other).
    pub fn is_concurrent(&self, other: &VectorClock) -> bool {
        !self.happened_before(other) && !other.happened_before(self)
    }

    /// Returns the maximum timestamp across all nodes.
    pub fn max_timestamp(&self) -> u64 {
        self.clocks.values().copied().max().unwrap_or(0)
    }

    /// Returns the node IDs.
    pub fn nodes(&self) -> Vec<String> {
        self.clocks.keys().cloned().collect()
    }
}

impl Default for VectorClock {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Versioned State
// =============================================================================

/// State with vector clock versioning.
#[derive(Debug, Clone)]
pub struct VersionedState<T: Clone> {
    /// The state value.
    pub value: T,
    /// Vector clock when this state was last modified.
    pub clock: VectorClock,
    /// Node that last modified this state.
    pub modified_by: String,
    /// When this state was created/modified.
    pub timestamp: Instant,
}

impl<T: Clone> VersionedState<T> {
    /// Creates a new versioned state.
    pub fn new(value: T, node_id: &str) -> Self {
        let mut clock = VectorClock::new();
        clock.increment(node_id);
        Self {
            value,
            clock,
            modified_by: node_id.to_string(),
            timestamp: Instant::now(),
        }
    }

    /// Updates the state with a new value.
    pub fn update(&mut self, value: T, node_id: &str) {
        self.value = value;
        self.clock.increment(node_id);
        self.modified_by = node_id.to_string();
        self.timestamp = Instant::now();
    }
}

// =============================================================================
// Conflict
// =============================================================================

/// A write conflict between two versions.
#[derive(Debug, Clone)]
pub struct Conflict<T: Clone> {
    /// First version.
    pub version_a: VersionedState<T>,
    /// Second version.
    pub version_b: VersionedState<T>,
    /// When the conflict was detected.
    pub detected_at: Instant,
}

impl<T: Clone> Conflict<T> {
    /// Creates a new conflict.
    pub fn new(version_a: VersionedState<T>, version_b: VersionedState<T>) -> Self {
        Self {
            version_a,
            version_b,
            detected_at: Instant::now(),
        }
    }
}

// =============================================================================
// Conflict Resolution Strategy
// =============================================================================

/// Strategy for resolving write conflicts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConflictResolutionStrategy {
    /// Use the version with the higher vector clock timestamp.
    LastWriterWins,
    /// Use the version from the node with the higher node ID.
    HighestNodeId,
    /// Use the version that happened-before the other.
    CausalOrder,
    /// Manual resolution required.
    Manual,
    /// Merge the two versions.
    Merge,
}

impl fmt::Display for ConflictResolutionStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConflictResolutionStrategy::LastWriterWins => write!(f, "LAST_WRITER_WINS"),
            ConflictResolutionStrategy::HighestNodeId => write!(f, "HIGHEST_NODE_ID"),
            ConflictResolutionStrategy::CausalOrder => write!(f, "CAUSAL_ORDER"),
            ConflictResolutionStrategy::Manual => write!(f, "MANUAL"),
            ConflictResolutionStrategy::Merge => write!(f, "MERGE"),
        }
    }
}

// =============================================================================
// Node Health
// =============================================================================

/// Health status of a distributed node.
#[derive(Debug, Clone)]
pub struct NodeHealth {
    /// Node identifier.
    pub node_id: NodeId,
    /// Whether the node is reachable.
    pub reachable: bool,
    /// When the node was last seen.
    pub last_seen: Instant,
    /// Fencing token for the node.
    pub fencing_token: u64,
    /// Whether the node is a leader.
    pub is_leader: bool,
    /// Node's vector clock.
    pub vector_clock: VectorClock,
    /// Number of failed heartbeats.
    pub missed_heartbeats: u32,
}

impl NodeHealth {
    /// Creates a new node health entry.
    pub fn new(node_id: NodeId) -> Self {
        Self {
            node_id,
            reachable: true,
            last_seen: Instant::now(),
            fencing_token: 0,
            is_leader: false,
            vector_clock: VectorClock::new(),
            missed_heartbeats: 0,
        }
    }

    /// Returns true if the node is considered alive.
    pub fn is_alive(&self, timeout: Duration) -> bool {
        self.reachable && self.last_seen.elapsed() < timeout
    }

    /// Records a heartbeat.
    pub fn heartbeat(&mut self) {
        self.reachable = true;
        self.last_seen = Instant::now();
        self.missed_heartbeats = 0;
    }

    /// Records a missed heartbeat.
    pub fn miss_heartbeat(&mut self) {
        self.missed_heartbeats += 1;
    }
}

// =============================================================================
// Partition Detector
// =============================================================================

/// Detects network partitions between nodes.
pub struct PartitionDetector {
    /// Known nodes.
    nodes: Mutex<HashMap<String, NodeHealth>>,
    /// Connectivity matrix: (node_a, node_b) -> is_connected.
    connectivity: Mutex<HashMap<(String, String), bool>>,
    /// Heartbeat timeout.
    heartbeat_timeout: Duration,
    /// Maximum missed heartbeats before marking unreachable.
    max_missed_heartbeats: u32,
    /// Total partitions detected.
    partitions_detected: AtomicU64,
}

impl PartitionDetector {
    /// Creates a new partition detector.
    pub fn new(heartbeat_timeout: Duration, max_missed: u32) -> Self {
        Self {
            nodes: Mutex::new(HashMap::new()),
            connectivity: Mutex::new(HashMap::new()),
            heartbeat_timeout,
            max_missed_heartbeats: max_missed,
            partitions_detected: AtomicU64::new(0),
        }
    }

    /// Creates with default settings (5s timeout, 3 missed heartbeats).
    pub fn default_settings() -> Self {
        Self::new(Duration::from_secs(5), 3)
    }

    /// Registers a node.
    pub fn register_node(&self, node_id: &str) {
        let mut nodes = self.nodes.lock().unwrap();
        nodes
            .entry(node_id.to_string())
            .or_insert_with(|| NodeHealth::new(NodeId::new(node_id)));
    }

    /// Records a heartbeat from a node.
    pub fn record_heartbeat(&self, node_id: &str) {
        let mut nodes = self.nodes.lock().unwrap();
        if let Some(health) = nodes.get_mut(node_id) {
            health.heartbeat();
        }
    }

    /// Records a missed heartbeat for a node.
    pub fn record_missed_heartbeat(&self, node_id: &str) {
        let mut nodes = self.nodes.lock().unwrap();
        if let Some(health) = nodes.get_mut(node_id) {
            health.miss_heartbeat();
            if health.missed_heartbeats >= self.max_missed_heartbeats {
                health.reachable = false;
            }
        }
    }

    /// Updates connectivity between two nodes.
    pub fn update_connectivity(&self, node_a: &str, node_b: &str, connected: bool) {
        let mut connectivity = self.connectivity.lock().unwrap();
        connectivity.insert((node_a.to_string(), node_b.to_string()), connected);
        connectivity.insert((node_b.to_string(), node_a.to_string()), connected);
    }

    /// Detects the current partition status.
    pub fn detect_partition(&self) -> PartitionStatus {
        let nodes = self.nodes.lock().unwrap();
        let connectivity = self.connectivity.lock().unwrap();

        let node_ids: Vec<String> = nodes.keys().cloned().collect();
        if node_ids.is_empty() {
            return PartitionStatus::Normal;
        }

        // Count unreachable nodes
        let unreachable: Vec<&str> = nodes
            .values()
            .filter(|n| !n.is_alive(self.heartbeat_timeout))
            .map(|n| n.node_id.as_str())
            .collect();

        // Check connectivity
        let mut disconnected_pairs = 0;
        let mut total_pairs = 0;

        for i in 0..node_ids.len() {
            for j in (i + 1)..node_ids.len() {
                total_pairs += 1;
                let key = (node_ids[i].clone(), node_ids[j].clone());
                if let Some(&connected) = connectivity.get(&key) {
                    if !connected {
                        disconnected_pairs += 1;
                    }
                } else {
                    // Default: assume connected if both alive
                    let a_alive = nodes
                        .get(&node_ids[i])
                        .map_or(false, |n| n.is_alive(self.heartbeat_timeout));
                    let b_alive = nodes
                        .get(&node_ids[j])
                        .map_or(false, |n| n.is_alive(self.heartbeat_timeout));
                    if !a_alive || !b_alive {
                        disconnected_pairs += 1;
                    }
                }
            }
        }

        // Determine partition status
        if unreachable.is_empty() && disconnected_pairs == 0 {
            PartitionStatus::Normal
        } else if disconnected_pairs > 0 {
            // Check for split-brain: multiple leaders among reachable nodes
            let leaders: Vec<&str> = nodes
                .values()
                .filter(|n| n.is_leader && n.is_alive(self.heartbeat_timeout))
                .map(|n| n.node_id.as_str())
                .collect();

            if leaders.len() > 1 {
                self.partitions_detected.fetch_add(1, Ordering::Relaxed);
                PartitionStatus::SplitBrain
            } else if disconnected_pairs == total_pairs {
                PartitionStatus::NetworkPartition
            } else {
                PartitionStatus::PartialPartition
            }
        } else {
            PartitionStatus::Normal
        }
    }

    /// Returns the number of unreachable nodes.
    pub fn unreachable_count(&self) -> usize {
        self.nodes
            .lock()
            .unwrap()
            .values()
            .filter(|n| !n.is_alive(self.heartbeat_timeout))
            .count()
    }

    /// Returns all node health entries.
    pub fn node_health(&self) -> Vec<NodeHealth> {
        self.nodes.lock().unwrap().values().cloned().collect()
    }

    /// Returns total partitions detected.
    pub fn total_partitions_detected(&self) -> u64 {
        self.partitions_detected.load(Ordering::Relaxed)
    }

    /// Resets all state.
    pub fn reset(&self) {
        self.nodes.lock().unwrap().clear();
        self.connectivity.lock().unwrap().clear();
        self.partitions_detected.store(0, Ordering::Relaxed);
    }
}

// =============================================================================
// Stale State Detector
// =============================================================================

/// Detects stale state across distributed nodes.
pub struct StaleStateDetector {
    /// Maximum age before state is considered stale.
    max_staleness: Duration,
    /// States: resource_id -> (node_id, versioned_state)
    states: Mutex<HashMap<String, HashMap<String, (VectorClock, Instant)>>>,
    /// Total stale detections.
    stale_detections: AtomicU64,
}

impl StaleStateDetector {
    /// Creates a new stale state detector.
    pub fn new(max_staleness: Duration) -> Self {
        Self {
            max_staleness,
            states: Mutex::new(HashMap::new()),
            stale_detections: AtomicU64::new(0),
        }
    }

    /// Creates with default staleness (30 seconds).
    pub fn default_settings() -> Self {
        Self::new(Duration::from_secs(30))
    }

    /// Records a state update from a node.
    pub fn record_state(&self, resource_id: &str, node_id: &str, clock: VectorClock) {
        let mut states = self.states.lock().unwrap();
        let resource = states
            .entry(resource_id.to_string())
            .or_insert_with(HashMap::new);
        resource.insert(node_id.to_string(), (clock, Instant::now()));
    }

    /// Checks for stale states and returns which nodes are stale.
    pub fn detect_stale(&self) -> Vec<StaleReport> {
        let states = self.states.lock().unwrap();
        let mut reports = Vec::new();

        for (resource_id, node_states) in states.iter() {
            // Find the latest clock across all nodes
            let latest_clock = node_states
                .values()
                .map(|(clock, _)| clock)
                .max_by_key(|c| c.max_timestamp())
                .cloned();

            if let Some(latest) = latest_clock {
                for (node_id, (clock, last_update)) in node_states.iter() {
                    let staleness = last_update.elapsed();

                    if staleness > self.max_staleness {
                        self.stale_detections.fetch_add(1, Ordering::Relaxed);
                        reports.push(StaleReport {
                            resource_id: resource_id.clone(),
                            node_id: node_id.clone(),
                            staleness,
                            node_clock: clock.clone(),
                            latest_clock: latest.clone(),
                            is_behind: clock.happened_before(&latest),
                        });
                    }
                }
            }
        }

        reports
    }

    /// Returns the maximum staleness duration.
    pub fn max_staleness(&self) -> Duration {
        self.max_staleness
    }

    /// Returns total stale detections.
    pub fn total_stale_detections(&self) -> u64 {
        self.stale_detections.load(Ordering::Relaxed)
    }

    /// Resets all state.
    pub fn reset(&self) {
        self.states.lock().unwrap().clear();
        self.stale_detections.store(0, Ordering::Relaxed);
    }
}

// =============================================================================
// Stale Report
// =============================================================================

/// Report of stale state detection.
#[derive(Debug, Clone)]
pub struct StaleReport {
    /// Resource with stale state.
    pub resource_id: String,
    /// Node with stale state.
    pub node_id: String,
    /// How long the state has been stale.
    pub staleness: Duration,
    /// The stale node's vector clock.
    pub node_clock: VectorClock,
    /// The latest vector clock across all nodes.
    pub latest_clock: VectorClock,
    /// Whether the node is behind the latest.
    pub is_behind: bool,
}

impl fmt::Display for StaleReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "StaleReport[resource={}, node={}, staleness={:?}, behind={}]",
            self.resource_id, self.node_id, self.staleness, self.is_behind
        )
    }
}

// =============================================================================
// Quorum Policy
// =============================================================================

/// Quorum requirements for distributed operations.
pub struct QuorumPolicy {
    /// Total number of nodes.
    total_nodes: AtomicU64,
    /// Quorum size required.
    quorum_size: AtomicU64,
    /// Nodes that have acknowledged.
    acknowledged: Mutex<HashSet<String>>,
    /// Whether the system is in quorum mode.
    quorum_mode: AtomicBool,
}

impl QuorumPolicy {
    /// Creates a new quorum policy.
    pub fn new(total_nodes: u64) -> Self {
        let quorum = (total_nodes / 2) + 1;
        Self {
            total_nodes: AtomicU64::new(total_nodes),
            quorum_size: AtomicU64::new(quorum),
            acknowledged: Mutex::new(HashSet::new()),
            quorum_mode: AtomicBool::new(true),
        }
    }

    /// Creates with custom quorum size.
    pub fn with_quorum(total_nodes: u64, quorum_size: u64) -> Self {
        Self {
            total_nodes: AtomicU64::new(total_nodes),
            quorum_size: AtomicU64::new(quorum_size.min(total_nodes)),
            acknowledged: Mutex::new(HashSet::new()),
            quorum_mode: AtomicBool::new(true),
        }
    }

    /// Records that a node has acknowledged.
    pub fn acknowledge(&self, node_id: &str) {
        self.acknowledged
            .lock()
            .unwrap()
            .insert(node_id.to_string());
    }

    /// Removes a node's acknowledgment.
    pub fn remove_acknowledgment(&self, node_id: &str) {
        self.acknowledged.lock().unwrap().remove(node_id);
    }

    /// Returns true if quorum is maintained.
    pub fn has_quorum(&self) -> bool {
        if !self.quorum_mode.load(Ordering::Relaxed) {
            return true; // Quorum mode disabled
        }
        let acked = self.acknowledged.lock().unwrap().len() as u64;
        acked >= self.quorum_size.load(Ordering::Relaxed)
    }

    /// Returns the number of acknowledged nodes.
    pub fn acknowledged_count(&self) -> usize {
        self.acknowledged.lock().unwrap().len()
    }

    /// Returns the quorum size.
    pub fn quorum_size(&self) -> u64 {
        self.quorum_size.load(Ordering::Relaxed)
    }

    /// Returns total nodes.
    pub fn total_nodes(&self) -> u64 {
        self.total_nodes.load(Ordering::Relaxed)
    }

    /// Enables or disables quorum mode.
    pub fn set_quorum_mode(&self, enabled: bool) {
        self.quorum_mode.store(enabled, Ordering::Relaxed);
    }

    /// Resets acknowledgments.
    pub fn reset(&self) {
        self.acknowledged.lock().unwrap().clear();
    }
}

// =============================================================================
// Conflict Resolver
// =============================================================================

/// Resolves write conflicts between distributed nodes.
pub struct ConflictResolver {
    /// Default resolution strategy.
    default_strategy: ConflictResolutionStrategy,
    /// Total conflicts detected.
    conflicts_detected: AtomicU64,
    /// Total conflicts resolved.
    conflicts_resolved: AtomicU64,
    /// Resolution history.
    history: Mutex<Vec<ResolutionRecord>>,
}

impl ConflictResolver {
    /// Creates a new conflict resolver.
    pub fn new(strategy: ConflictResolutionStrategy) -> Self {
        Self {
            default_strategy: strategy,
            conflicts_detected: AtomicU64::new(0),
            conflicts_resolved: AtomicU64::new(0),
            history: Mutex::new(Vec::new()),
        }
    }

    /// Creates with last-writer-wins strategy.
    pub fn last_writer_wins() -> Self {
        Self::new(ConflictResolutionStrategy::LastWriterWins)
    }

    /// Creates with causal order strategy.
    pub fn causal_order() -> Self {
        Self::new(ConflictResolutionStrategy::CausalOrder)
    }

    /// Resolves a conflict between two versioned states.
    pub fn resolve<T: Clone>(&self, conflict: &Conflict<T>) -> ResolutionResult<T> {
        self.conflicts_detected.fetch_add(1, Ordering::Relaxed);

        let winner = match self.default_strategy {
            ConflictResolutionStrategy::LastWriterWins => {
                if conflict.version_a.timestamp >= conflict.version_b.timestamp {
                    conflict.version_a.clone()
                } else {
                    conflict.version_b.clone()
                }
            }
            ConflictResolutionStrategy::HighestNodeId => {
                if conflict.version_a.modified_by >= conflict.version_b.modified_by {
                    conflict.version_a.clone()
                } else {
                    conflict.version_b.clone()
                }
            }
            ConflictResolutionStrategy::CausalOrder => {
                if conflict
                    .version_a
                    .clock
                    .happened_before(&conflict.version_b.clock)
                {
                    conflict.version_b.clone()
                } else if conflict
                    .version_b
                    .clock
                    .happened_before(&conflict.version_a.clock)
                {
                    conflict.version_a.clone()
                } else {
                    // Concurrent: use last-writer-wins as tiebreaker
                    if conflict.version_a.timestamp >= conflict.version_b.timestamp {
                        conflict.version_a.clone()
                    } else {
                        conflict.version_b.clone()
                    }
                }
            }
            ConflictResolutionStrategy::Manual | ConflictResolutionStrategy::Merge => {
                // Return the first version as default; caller should handle
                conflict.version_a.clone()
            }
        };

        self.conflicts_resolved.fetch_add(1, Ordering::Relaxed);

        // Record resolution
        if let Ok(mut history) = self.history.lock() {
            history.push(ResolutionRecord {
                resource_id: "unknown".to_string(),
                strategy: self.default_strategy,
                winner_node: winner.modified_by.clone(),
                timestamp: Instant::now(),
            });
            // Bound history
            if history.len() > 1000 {
                let drain_to = history.len() - 500;
                history.drain(..drain_to);
            }
        }

        ResolutionResult {
            resolved_value: winner,
            strategy_used: self.default_strategy,
        }
    }

    /// Returns the default strategy.
    pub fn default_strategy(&self) -> ConflictResolutionStrategy {
        self.default_strategy
    }

    /// Returns total conflicts detected.
    pub fn total_conflicts_detected(&self) -> u64 {
        self.conflicts_detected.load(Ordering::Relaxed)
    }

    /// Returns total conflicts resolved.
    pub fn total_conflicts_resolved(&self) -> u64 {
        self.conflicts_resolved.load(Ordering::Relaxed)
    }

    /// Resets all state.
    pub fn reset(&self) {
        self.conflicts_detected.store(0, Ordering::Relaxed);
        self.conflicts_resolved.store(0, Ordering::Relaxed);
        self.history.lock().unwrap().clear();
    }
}

// =============================================================================
// Resolution Result
// =============================================================================

/// Result of conflict resolution.
#[derive(Debug, Clone)]
pub struct ResolutionResult<T: Clone> {
    /// The winning version.
    pub resolved_value: VersionedState<T>,
    /// Strategy used for resolution.
    pub strategy_used: ConflictResolutionStrategy,
}

// =============================================================================
// Resolution Record
// =============================================================================

/// Record of a conflict resolution.
#[derive(Debug, Clone)]
pub struct ResolutionRecord {
    /// Resource that had the conflict.
    pub resource_id: String,
    /// Strategy used.
    pub strategy: ConflictResolutionStrategy,
    /// Winning node.
    pub winner_node: String,
    /// When the resolution occurred.
    pub timestamp: Instant,
}

// =============================================================================
// Reconciliation Engine
// =============================================================================

/// Reconciles divergent state across distributed nodes.
pub struct ReconciliationEngine {
    /// Resources with divergent states.
    divergent_resources: Mutex<HashMap<String, Vec<DivergentState>>>,
    /// Total reconciliations performed.
    reconciliations_performed: AtomicU64,
    /// Total divergent states detected.
    divergent_states_detected: AtomicU64,
}

impl ReconciliationEngine {
    /// Creates a new reconciliation engine.
    pub fn new() -> Self {
        Self {
            divergent_resources: Mutex::new(HashMap::new()),
            reconciliations_performed: AtomicU64::new(0),
            divergent_states_detected: AtomicU64::new(0),
        }
    }

    /// Records a divergent state for a resource.
    pub fn record_divergence(&self, resource_id: &str, node_states: Vec<DivergentState>) {
        let count = node_states.len() as u64;
        self.divergent_states_detected
            .fetch_add(count, Ordering::Relaxed);

        let mut resources = self.divergent_resources.lock().unwrap();
        resources.insert(resource_id.to_string(), node_states);
    }

    /// Gets divergent states for a resource.
    pub fn get_divergence(&self, resource_id: &str) -> Vec<DivergentState> {
        self.divergent_resources
            .lock()
            .unwrap()
            .get(resource_id)
            .cloned()
            .unwrap_or_default()
    }

    /// Returns all resources with divergent states.
    pub fn divergent_resources(&self) -> Vec<String> {
        self.divergent_resources
            .lock()
            .unwrap()
            .keys()
            .cloned()
            .collect()
    }

    /// Performs reconciliation for a resource using a strategy.
    pub fn reconcile<T: Clone>(
        &self,
        resource_id: &str,
        states: &[VersionedState<T>],
        strategy: ConflictResolutionStrategy,
    ) -> Option<VersionedState<T>> {
        if states.is_empty() {
            return None;
        }

        let winner = match strategy {
            ConflictResolutionStrategy::LastWriterWins => states
                .iter()
                .max_by_key(|s| s.timestamp)
                .cloned()
                .unwrap_or_else(|| states[0].clone()),
            ConflictResolutionStrategy::HighestNodeId => states
                .iter()
                .max_by_key(|s| s.modified_by.clone())
                .cloned()
                .unwrap_or_else(|| states[0].clone()),
            ConflictResolutionStrategy::CausalOrder => {
                // Find the state that all others happened-before
                let mut found = None;
                for candidate in states {
                    let is_winning =
                        states
                            .iter()
                            .filter(|s| std::ptr::eq(*s, candidate))
                            .all(|s| {
                                std::ptr::eq(s, candidate)
                                    || candidate.clock.happened_before(&s.clock)
                                    || candidate.clock == s.clock
                            });
                    if is_winning {
                        found = Some(candidate.clone());
                        break;
                    }
                }
                found.unwrap_or_else(|| states[0].clone())
            }
            _ => states[0].clone(),
        };

        // Clean up
        self.divergent_resources.lock().unwrap().remove(resource_id);
        self.reconciliations_performed
            .fetch_add(1, Ordering::Relaxed);

        Some(winner)
    }

    /// Returns total reconciliations performed.
    pub fn total_reconciliations(&self) -> u64 {
        self.reconciliations_performed.load(Ordering::Relaxed)
    }

    /// Returns total divergent states detected.
    pub fn total_divergent_states(&self) -> u64 {
        self.divergent_states_detected.load(Ordering::Relaxed)
    }

    /// Resets all state.
    pub fn reset(&self) {
        self.divergent_resources.lock().unwrap().clear();
        self.reconciliations_performed.store(0, Ordering::Relaxed);
        self.divergent_states_detected.store(0, Ordering::Relaxed);
    }
}

impl Default for ReconciliationEngine {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Divergent State
// =============================================================================

/// A divergent state from a specific node.
#[derive(Debug, Clone)]
pub struct DivergentState {
    /// Node that has this state.
    pub node_id: String,
    /// Vector clock of this state.
    pub clock: VectorClock,
    /// When this state was last modified.
    pub last_modified: Instant,
}

// =============================================================================
// Fencing Manager
// =============================================================================

/// Manages fencing tokens to prevent split-brain issues.
pub struct FencingManager {
    /// Current fencing token per node.
    tokens: Mutex<HashMap<String, u64>>,
    /// Last issued token.
    last_token: AtomicU64,
    /// Fenced nodes (banned from leadership).
    fenced_nodes: Mutex<HashSet<String>>,
}

impl FencingManager {
    /// Creates a new fencing manager.
    pub fn new() -> Self {
        Self {
            tokens: Mutex::new(HashMap::new()),
            last_token: AtomicU64::new(1),
            fenced_nodes: Mutex::new(HashSet::new()),
        }
    }

    /// Issues a new fencing token for a node.
    pub fn issue_token(&self, node_id: &str) -> u64 {
        let token = self.last_token.fetch_add(1, Ordering::SeqCst);
        self.tokens
            .lock()
            .unwrap()
            .insert(node_id.to_string(), token);
        token
    }

    /// Validates a fencing token.
    pub fn validate_token(&self, node_id: &str, token: u64) -> bool {
        let tokens = self.tokens.lock().unwrap();
        tokens.get(node_id).copied().unwrap_or(0) <= token
    }

    /// Fences a node (prevents it from acting as leader).
    pub fn fence_node(&self, node_id: &str) {
        self.fenced_nodes
            .lock()
            .unwrap()
            .insert(node_id.to_string());
    }

    /// Unfences a node.
    pub fn unfence_node(&self, node_id: &str) {
        self.fenced_nodes.lock().unwrap().remove(node_id);
    }

    /// Returns true if a node is fenced.
    pub fn is_fenced(&self, node_id: &str) -> bool {
        self.fenced_nodes.lock().unwrap().contains(node_id)
    }

    /// Returns the current token for a node.
    pub fn get_token(&self, node_id: &str) -> Option<u64> {
        self.tokens.lock().unwrap().get(node_id).copied()
    }

    /// Resets all state.
    pub fn reset(&self) {
        self.tokens.lock().unwrap().clear();
        self.last_token.store(1, Ordering::SeqCst);
        self.fenced_nodes.lock().unwrap().clear();
    }
}

impl Default for FencingManager {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Distributed Engine Stats
// =============================================================================

/// Statistics for the distributed failure engine.
#[derive(Debug, Clone, Default)]
pub struct DistributedStats {
    /// Total partition events handled.
    pub partitions_handled: u64,
    /// Total split-brain resolutions.
    pub split_brain_resolutions: u64,
    /// Total stale states detected.
    pub stale_states_detected: u64,
    /// Total conflicts resolved.
    pub conflicts_resolved: u64,
    /// Total reconciliations performed.
    pub reconciliations_performed: u64,
    /// Current partition status.
    pub current_partition_status: String,
}

impl fmt::Display for DistributedStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DistributedStats[partitions={}, split_brain={}, stale={}, conflicts={}, reconciliations={}]",
            self.partitions_handled, self.split_brain_resolutions,
            self.stale_states_detected, self.conflicts_resolved,
            self.reconciliations_performed
        )
    }
}

// =============================================================================
// Distributed Failure Engine
// =============================================================================

/// Main engine for handling distributed system failures.
pub struct DistributedFailureEngine {
    /// Partition detector.
    partition_detector: PartitionDetector,
    /// Stale state detector.
    stale_detector: StaleStateDetector,
    /// Fencing manager.
    fencing_manager: FencingManager,
    /// Quorum policy.
    quorum_policy: QuorumPolicy,
    /// Conflict resolver.
    conflict_resolver: ConflictResolver,
    /// Reconciliation engine.
    reconciliation_engine: ReconciliationEngine,
    /// Statistics.
    stats: Mutex<DistributedStats>,
    /// Current partition status.
    current_status: Mutex<PartitionStatus>,
}

impl DistributedFailureEngine {
    /// Creates a new distributed failure engine.
    pub fn new(total_nodes: u64) -> Self {
        Self {
            partition_detector: PartitionDetector::default_settings(),
            stale_detector: StaleStateDetector::default_settings(),
            fencing_manager: FencingManager::new(),
            quorum_policy: QuorumPolicy::new(total_nodes),
            conflict_resolver: ConflictResolver::last_writer_wins(),
            reconciliation_engine: ReconciliationEngine::new(),
            stats: Mutex::new(DistributedStats::default()),
            current_status: Mutex::new(PartitionStatus::Normal),
        }
    }

    /// Creates with custom conflict resolution strategy.
    pub fn with_strategy(total_nodes: u64, strategy: ConflictResolutionStrategy) -> Self {
        Self {
            partition_detector: PartitionDetector::default_settings(),
            stale_detector: StaleStateDetector::default_settings(),
            fencing_manager: FencingManager::new(),
            quorum_policy: QuorumPolicy::new(total_nodes),
            conflict_resolver: ConflictResolver::new(strategy),
            reconciliation_engine: ReconciliationEngine::new(),
            stats: Mutex::new(DistributedStats::default()),
            current_status: Mutex::new(PartitionStatus::Normal),
        }
    }

    /// Handles a partition status change and returns the appropriate safety action.
    pub fn handle_partition(&self, partition: PartitionStatus) -> SafetyAction {
        // Update current status
        if let Ok(mut status) = self.current_status.lock() {
            *status = partition;
        }

        let action = match partition {
            PartitionStatus::Normal => SafetyAction::Normal,

            PartitionStatus::NetworkPartition => {
                if self.quorum_policy.has_quorum() {
                    SafetyAction::DegradedMode
                } else {
                    SafetyAction::ReadOnly
                }
            }

            PartitionStatus::PartialPartition => SafetyAction::IsolatePartition,

            PartitionStatus::SplitBrain => {
                // Resolve split-brain: fence all but one leader
                self.resolve_split_brain();
                SafetyAction::EmergencyReadOnly
            }
        };

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.partitions_handled += 1;
            stats.current_partition_status = format!("{}", partition);
            if partition == PartitionStatus::SplitBrain {
                stats.split_brain_resolutions += 1;
            }
        }

        action
    }

    /// Resolves split-brain by fencing duplicate leaders.
    fn resolve_split_brain(&self) {
        let nodes = self.partition_detector.node_health();
        let leaders: Vec<&NodeHealth> = nodes.iter().filter(|n| n.is_leader).collect();

        if leaders.len() > 1 {
            // Keep the leader with the highest fencing token, fence the rest
            let mut sorted = leaders;
            sorted.sort_by(|a, b| b.fencing_token.cmp(&a.fencing_token));

            for leader in sorted.iter().skip(1) {
                self.fencing_manager.fence_node(leader.node_id.as_str());
            }
        }
    }

    /// Detects and reports stale states.
    pub fn detect_stale_states(&self) -> Vec<StaleReport> {
        let reports = self.stale_detector.detect_stale();
        if !reports.is_empty() {
            if let Ok(mut stats) = self.stats.lock() {
                stats.stale_states_detected += reports.len() as u64;
            }
        }
        reports
    }

    /// Resolves a conflict between two versions.
    pub fn resolve_conflict<T: Clone>(&self, conflict: &Conflict<T>) -> ResolutionResult<T> {
        let result = self.conflict_resolver.resolve(conflict);
        if let Ok(mut stats) = self.stats.lock() {
            stats.conflicts_resolved += 1;
        }
        result
    }

    /// Reconciles divergent states for a resource.
    pub fn reconcile<T: Clone>(
        &self,
        resource_id: &str,
        states: &[VersionedState<T>],
    ) -> Option<VersionedState<T>> {
        let result = self.reconciliation_engine.reconcile(
            resource_id,
            states,
            self.conflict_resolver.default_strategy(),
        );
        if result.is_some() {
            if let Ok(mut stats) = self.stats.lock() {
                stats.reconciliations_performed += 1;
            }
        }
        result
    }

    /// Returns the partition detector.
    pub fn partition_detector(&self) -> &PartitionDetector {
        &self.partition_detector
    }

    /// Returns the stale state detector.
    pub fn stale_detector(&self) -> &StaleStateDetector {
        &self.stale_detector
    }

    /// Returns the fencing manager.
    pub fn fencing_manager(&self) -> &FencingManager {
        &self.fencing_manager
    }

    /// Returns the quorum policy.
    pub fn quorum_policy(&self) -> &QuorumPolicy {
        &self.quorum_policy
    }

    /// Returns the conflict resolver.
    pub fn conflict_resolver(&self) -> &ConflictResolver {
        &self.conflict_resolver
    }

    /// Returns the reconciliation engine.
    pub fn reconciliation_engine(&self) -> &ReconciliationEngine {
        &self.reconciliation_engine
    }

    /// Returns the current partition status.
    pub fn current_status(&self) -> PartitionStatus {
        self.current_status
            .lock()
            .map(|s| *s)
            .unwrap_or(PartitionStatus::Normal)
    }

    /// Returns statistics.
    pub fn stats(&self) -> DistributedStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Resets all state.
    pub fn reset(&self) {
        self.partition_detector.reset();
        self.stale_detector.reset();
        self.fencing_manager.reset();
        self.quorum_policy.reset();
        self.conflict_resolver.reset();
        self.reconciliation_engine.reset();
        if let Ok(mut stats) = self.stats.lock() {
            *stats = DistributedStats::default();
        }
        if let Ok(mut status) = self.current_status.lock() {
            *status = PartitionStatus::Normal;
        }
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

    // --- VectorClock Tests ---

    #[test]
    fn test_vector_clock_basic() {
        let mut clock = VectorClock::new();
        clock.increment("A");
        clock.increment("A");
        clock.increment("B");
        assert_eq!(clock.get("A"), 2);
        assert_eq!(clock.get("B"), 1);
        assert_eq!(clock.get("C"), 0);
    }

    #[test]
    fn test_vector_clock_merge() {
        let mut a = VectorClock::new();
        a.increment("A");
        a.increment("A");

        let mut b = VectorClock::new();
        b.increment("A");
        b.increment("B");

        a.merge(&b);
        assert_eq!(a.get("A"), 2);
        assert_eq!(a.get("B"), 1);
    }

    #[test]
    fn test_vector_clock_happened_before() {
        let mut a = VectorClock::new();
        a.increment("A");

        let mut b = VectorClock::new();
        b.increment("A");
        b.increment("B");

        assert!(a.happened_before(&b));
        assert!(!b.happened_before(&a));
    }

    #[test]
    fn test_vector_clock_concurrent() {
        let mut a = VectorClock::new();
        a.increment("A");

        let mut b = VectorClock::new();
        b.increment("B");

        assert!(a.is_concurrent(&b));
        assert!(b.is_concurrent(&a));
    }

    #[test]
    fn test_vector_clock_max_timestamp() {
        let mut clock = VectorClock::new();
        clock.increment("A");
        clock.increment("A");
        clock.increment("B");
        assert_eq!(clock.max_timestamp(), 2);
    }

    // --- PartitionDetector Tests ---

    #[test]
    fn test_partition_detector_normal() {
        let pd = PartitionDetector::new(Duration::from_millis(100), 3);
        pd.register_node("A");
        pd.register_node("B");
        pd.record_heartbeat("A");
        pd.record_heartbeat("B");

        assert_eq!(pd.detect_partition(), PartitionStatus::Normal);
    }

    #[test]
    fn test_partition_detector_unreachable() {
        let pd = PartitionDetector::new(Duration::from_millis(500), 1);
        pd.register_node("A");
        pd.register_node("B");
        pd.record_heartbeat("A");
        pd.record_heartbeat("B");

        // Now make B unreachable (1 missed + threshold of 1 = unreachable)
        pd.record_missed_heartbeat("B");

        // A is still alive (heartbeat within 500ms timeout)
        assert_eq!(pd.unreachable_count(), 1);
    }

    #[test]
    fn test_partition_detector_connectivity() {
        let pd = PartitionDetector::default_settings();
        pd.register_node("A");
        pd.register_node("B");
        pd.update_connectivity("A", "B", false);

        let status = pd.detect_partition();
        assert!(
            status == PartitionStatus::PartialPartition
                || status == PartitionStatus::NetworkPartition
        );
    }

    #[test]
    fn test_partition_detector_split_brain() {
        let pd = PartitionDetector::default_settings();
        pd.register_node("A");
        pd.register_node("B");
        pd.record_heartbeat("A");
        pd.record_heartbeat("B");
        pd.update_connectivity("A", "B", false);

        // Make both nodes leaders (need to lock, set, then drop before detect_partition)
        {
            let mut nodes = pd.nodes.lock().unwrap();
            if let Some(a) = nodes.get_mut("A") {
                a.is_leader = true;
            }
            if let Some(b) = nodes.get_mut("B") {
                b.is_leader = true;
            }
        } // drop nodes lock here

        assert_eq!(pd.detect_partition(), PartitionStatus::SplitBrain);
    }

    #[test]
    fn test_partition_detector_reset() {
        let pd = PartitionDetector::default_settings();
        pd.register_node("A");
        pd.record_heartbeat("A");
        pd.reset();
        assert_eq!(pd.node_health().len(), 0);
    }

    // --- StaleStateDetector Tests ---

    #[test]
    fn test_stale_detector_no_stale() {
        let sd = StaleStateDetector::new(Duration::from_secs(60));
        let mut clock = VectorClock::new();
        clock.increment("A");
        sd.record_state("res1", "A", clock);

        let reports = sd.detect_stale();
        assert!(reports.is_empty());
    }

    #[test]
    fn test_stale_detector_detects_stale() {
        let sd = StaleStateDetector::new(Duration::from_millis(10));
        let mut clock = VectorClock::new();
        clock.increment("A");
        sd.record_state("res1", "A", clock);

        thread::sleep(Duration::from_millis(20));
        let reports = sd.detect_stale();
        assert_eq!(reports.len(), 1);
    }

    #[test]
    fn test_stale_detector_behind_node() {
        let sd = StaleStateDetector::new(Duration::from_millis(10));

        let mut clock_a = VectorClock::new();
        clock_a.increment("A");

        let mut clock_b = VectorClock::new();
        clock_b.increment("A");
        clock_b.increment("B");
        clock_b.increment("B");

        sd.record_state("res1", "A", clock_a);
        sd.record_state("res1", "B", clock_b);

        thread::sleep(Duration::from_millis(20));
        let reports = sd.detect_stale();
        // A should be behind B
        let a_report = reports.iter().find(|r| r.node_id == "A");
        assert!(a_report.is_some());
        assert!(a_report.unwrap().is_behind);
    }

    #[test]
    fn test_stale_detector_reset() {
        let sd = StaleStateDetector::new(Duration::from_millis(10));
        let mut clock = VectorClock::new();
        clock.increment("A");
        sd.record_state("res1", "A", clock);
        sd.reset();
        assert_eq!(sd.total_stale_detections(), 0);
    }

    // --- QuorumPolicy Tests ---

    #[test]
    fn test_quorum_policy_basic() {
        let qp = QuorumPolicy::new(3);
        assert_eq!(qp.quorum_size(), 2);
        assert!(!qp.has_quorum());

        qp.acknowledge("A");
        assert!(!qp.has_quorum());

        qp.acknowledge("B");
        assert!(qp.has_quorum());
    }

    #[test]
    fn test_quorum_policy_custom() {
        let qp = QuorumPolicy::with_quorum(5, 3);
        assert_eq!(qp.quorum_size(), 3);
        qp.acknowledge("A");
        qp.acknowledge("B");
        assert!(!qp.has_quorum());
        qp.acknowledge("C");
        assert!(qp.has_quorum());
    }

    #[test]
    fn test_quorum_policy_remove_ack() {
        let qp = QuorumPolicy::new(3);
        qp.acknowledge("A");
        qp.acknowledge("B");
        assert!(qp.has_quorum());
        qp.remove_acknowledgment("B");
        assert!(!qp.has_quorum());
    }

    #[test]
    fn test_quorum_policy_disable() {
        let qp = QuorumPolicy::new(3);
        qp.set_quorum_mode(false);
        assert!(qp.has_quorum()); // always true when disabled
    }

    #[test]
    fn test_quorum_policy_reset() {
        let qp = QuorumPolicy::new(3);
        qp.acknowledge("A");
        qp.acknowledge("B");
        qp.reset();
        assert!(!qp.has_quorum());
    }

    // --- FencingManager Tests ---

    #[test]
    fn test_fencing_manager_issue_token() {
        let fm = FencingManager::new();
        let t1 = fm.issue_token("A");
        let t2 = fm.issue_token("A");
        assert!(t2 > t1);
    }

    #[test]
    fn test_fencing_manager_validate() {
        let fm = FencingManager::new();
        let t = fm.issue_token("A");
        assert!(fm.validate_token("A", t));
        assert!(fm.validate_token("A", t + 1));
        assert!(!fm.validate_token("A", t - 1));
    }

    #[test]
    fn test_fencing_manager_fence() {
        let fm = FencingManager::new();
        assert!(!fm.is_fenced("A"));
        fm.fence_node("A");
        assert!(fm.is_fenced("A"));
        fm.unfence_node("A");
        assert!(!fm.is_fenced("A"));
    }

    #[test]
    fn test_fencing_manager_reset() {
        let fm = FencingManager::new();
        fm.issue_token("A");
        fm.fence_node("A");
        fm.reset();
        assert!(fm.get_token("A").is_none());
        assert!(!fm.is_fenced("A"));
    }

    // --- ConflictResolver Tests ---

    #[test]
    fn test_conflict_resolver_lww() {
        let cr = ConflictResolver::last_writer_wins();

        let mut clock_a = VectorClock::new();
        clock_a.increment("A");
        let a = VersionedState {
            value: "value_a",
            clock: clock_a,
            modified_by: "A".to_string(),
            timestamp: Instant::now(),
        };

        let mut clock_b = VectorClock::new();
        clock_b.increment("B");
        let b = VersionedState {
            value: "value_b",
            clock: clock_b,
            modified_by: "B".to_string(),
            timestamp: Instant::now() - Duration::from_secs(1),
        };

        let conflict = Conflict::new(a, b);
        let result = cr.resolve(&conflict);
        assert_eq!(result.resolved_value.value, "value_a"); // A is newer
    }

    #[test]
    fn test_conflict_resolver_highest_node_id() {
        let cr = ConflictResolver::new(ConflictResolutionStrategy::HighestNodeId);

        let mut clock_a = VectorClock::new();
        clock_a.increment("A");
        let a = VersionedState {
            value: "value_a",
            clock: clock_a,
            modified_by: "alpha".to_string(),
            timestamp: Instant::now(),
        };

        let mut clock_b = VectorClock::new();
        clock_b.increment("B");
        let b = VersionedState {
            value: "value_b",
            clock: clock_b,
            modified_by: "beta".to_string(),
            timestamp: Instant::now(),
        };

        let conflict = Conflict::new(a, b);
        let result = cr.resolve(&conflict);
        assert_eq!(result.resolved_value.value, "value_b"); // beta > alpha
    }

    #[test]
    fn test_conflict_resolver_causal_order() {
        let cr = ConflictResolver::causal_order();

        let mut clock_a = VectorClock::new();
        clock_a.increment("A");
        let a = VersionedState {
            value: "value_a",
            clock: clock_a,
            modified_by: "A".to_string(),
            timestamp: Instant::now(),
        };

        let mut clock_b = VectorClock::new();
        clock_b.increment("A");
        clock_b.increment("B");
        let b = VersionedState {
            value: "value_b",
            clock: clock_b,
            modified_by: "B".to_string(),
            timestamp: Instant::now(),
        };

        let conflict = Conflict::new(a.clone(), b.clone());
        let result = cr.resolve(&conflict);
        assert_eq!(result.resolved_value.value, "value_b"); // B happened after A
    }

    #[test]
    fn test_conflict_resolver_stats() {
        let cr = ConflictResolver::last_writer_wins();
        let mut clock = VectorClock::new();
        clock.increment("A");
        let a = VersionedState {
            value: "a",
            clock: clock.clone(),
            modified_by: "A".to_string(),
            timestamp: Instant::now(),
        };
        let b = VersionedState {
            value: "b",
            clock,
            modified_by: "B".to_string(),
            timestamp: Instant::now(),
        };
        let conflict = Conflict::new(a, b);
        let _ = cr.resolve(&conflict);
        assert_eq!(cr.total_conflicts_detected(), 1);
        assert_eq!(cr.total_conflicts_resolved(), 1);
    }

    #[test]
    fn test_conflict_resolver_reset() {
        let cr = ConflictResolver::last_writer_wins();
        let mut clock = VectorClock::new();
        clock.increment("A");
        let a = VersionedState {
            value: "a",
            clock: clock.clone(),
            modified_by: "A".to_string(),
            timestamp: Instant::now(),
        };
        let b = VersionedState {
            value: "b",
            clock,
            modified_by: "B".to_string(),
            timestamp: Instant::now(),
        };
        let conflict = Conflict::new(a, b);
        let _ = cr.resolve(&conflict);
        cr.reset();
        assert_eq!(cr.total_conflicts_detected(), 0);
    }

    // --- ReconciliationEngine Tests ---

    #[test]
    fn test_reconciliation_engine_lww() {
        let re = ReconciliationEngine::new();

        let mut clock_a = VectorClock::new();
        clock_a.increment("A");
        let a = VersionedState {
            value: "a",
            clock: clock_a,
            modified_by: "A".to_string(),
            timestamp: Instant::now() - Duration::from_secs(1),
        };

        let mut clock_b = VectorClock::new();
        clock_b.increment("B");
        let b = VersionedState {
            value: "b",
            clock: clock_b,
            modified_by: "B".to_string(),
            timestamp: Instant::now(),
        };

        let result = re.reconcile("res1", &[a, b], ConflictResolutionStrategy::LastWriterWins);
        assert!(result.is_some());
        assert_eq!(result.unwrap().value, "b"); // B is newer
        assert_eq!(re.total_reconciliations(), 1);
    }

    #[test]
    fn test_reconciliation_engine_empty() {
        let re = ReconciliationEngine::new();
        let result =
            re.reconcile::<String>("res1", &[], ConflictResolutionStrategy::LastWriterWins);
        assert!(result.is_none());
    }

    #[test]
    fn test_reconciliation_engine_divergence_tracking() {
        let re = ReconciliationEngine::new();
        let states = vec![DivergentState {
            node_id: "A".to_string(),
            clock: VectorClock::new(),
            last_modified: Instant::now(),
        }];
        re.record_divergence("res1", states);
        assert_eq!(re.divergent_resources().len(), 1);
        assert_eq!(re.total_divergent_states(), 1);
    }

    #[test]
    fn test_reconciliation_engine_reset() {
        let re = ReconciliationEngine::new();
        let mut clock = VectorClock::new();
        clock.increment("A");
        let a = VersionedState {
            value: "a",
            clock,
            modified_by: "A".to_string(),
            timestamp: Instant::now(),
        };
        let _ = re.reconcile("res1", &[a], ConflictResolutionStrategy::LastWriterWins);
        re.reset();
        assert_eq!(re.total_reconciliations(), 0);
    }

    // --- DistributedFailureEngine Integration Tests ---

    #[test]
    fn test_engine_handle_partition_normal() {
        let engine = DistributedFailureEngine::new(3);
        let action = engine.handle_partition(PartitionStatus::Normal);
        assert_eq!(action, SafetyAction::Normal);
    }

    #[test]
    fn test_engine_handle_partition_network() {
        let engine = DistributedFailureEngine::new(3);
        engine.quorum_policy().acknowledge("A");
        engine.quorum_policy().acknowledge("B");
        let action = engine.handle_partition(PartitionStatus::NetworkPartition);
        assert_eq!(action, SafetyAction::DegradedMode);
    }

    #[test]
    fn test_engine_handle_partition_no_quorum() {
        let engine = DistributedFailureEngine::new(3);
        // No acknowledgments = no quorum
        let action = engine.handle_partition(PartitionStatus::NetworkPartition);
        assert_eq!(action, SafetyAction::ReadOnly);
    }

    #[test]
    fn test_engine_handle_partial_partition() {
        let engine = DistributedFailureEngine::new(3);
        let action = engine.handle_partition(PartitionStatus::PartialPartition);
        assert_eq!(action, SafetyAction::IsolatePartition);
    }

    #[test]
    fn test_engine_handle_split_brain() {
        let engine = DistributedFailureEngine::new(3);
        let action = engine.handle_partition(PartitionStatus::SplitBrain);
        assert_eq!(action, SafetyAction::EmergencyReadOnly);

        let stats = engine.stats();
        assert_eq!(stats.split_brain_resolutions, 1);
    }

    #[test]
    fn test_engine_resolve_conflict() {
        let engine = DistributedFailureEngine::new(3);

        let mut clock = VectorClock::new();
        clock.increment("A");
        let a = VersionedState {
            value: "a",
            clock: clock.clone(),
            modified_by: "A".to_string(),
            timestamp: Instant::now(),
        };
        let b = VersionedState {
            value: "b",
            clock,
            modified_by: "B".to_string(),
            timestamp: Instant::now() - Duration::from_secs(1),
        };

        let conflict = Conflict::new(a, b);
        let result = engine.resolve_conflict(&conflict);
        assert_eq!(result.resolved_value.value, "a");

        let stats = engine.stats();
        assert_eq!(stats.conflicts_resolved, 1);
    }

    #[test]
    fn test_engine_reconcile() {
        let engine = DistributedFailureEngine::new(3);

        let mut clock = VectorClock::new();
        clock.increment("A");
        let a = VersionedState {
            value: "a",
            clock,
            modified_by: "A".to_string(),
            timestamp: Instant::now(),
        };

        let result = engine.reconcile("res1", &[a]);
        assert!(result.is_some());

        let stats = engine.stats();
        assert_eq!(stats.reconciliations_performed, 1);
    }

    #[test]
    fn test_engine_detect_stale() {
        let engine = DistributedFailureEngine::new(3);
        // No states recorded, so no stale reports
        let reports = engine.detect_stale_states();
        assert!(reports.is_empty());
    }

    #[test]
    fn test_engine_stats() {
        let engine = DistributedFailureEngine::new(3);
        engine.handle_partition(PartitionStatus::Normal);
        engine.handle_partition(PartitionStatus::SplitBrain);

        let stats = engine.stats();
        assert_eq!(stats.partitions_handled, 2);
        assert_eq!(stats.split_brain_resolutions, 1);
    }

    #[test]
    fn test_engine_current_status() {
        let engine = DistributedFailureEngine::new(3);
        assert_eq!(engine.current_status(), PartitionStatus::Normal);

        engine.handle_partition(PartitionStatus::SplitBrain);
        assert_eq!(engine.current_status(), PartitionStatus::SplitBrain);
    }

    #[test]
    fn test_engine_reset() {
        let engine = DistributedFailureEngine::new(3);
        engine.handle_partition(PartitionStatus::SplitBrain);
        engine.reset();

        let stats = engine.stats();
        assert_eq!(stats.partitions_handled, 0);
        assert_eq!(engine.current_status(), PartitionStatus::Normal);
    }

    // --- Cross-thread tests ---

    #[test]
    fn test_concurrent_heartbeats() {
        let engine = Arc::new(DistributedFailureEngine::new(4));
        for i in 0..4 {
            engine
                .partition_detector()
                .register_node(&format!("N{}", i));
        }

        let mut handles = vec![];
        for i in 0..4 {
            let eng = engine.clone();
            handles.push(thread::spawn(move || {
                for _ in 0..10 {
                    eng.partition_detector()
                        .record_heartbeat(&format!("N{}", i));
                    thread::sleep(Duration::from_millis(1));
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        let status = engine.partition_detector().detect_partition();
        assert_eq!(status, PartitionStatus::Normal);
    }

    #[test]
    fn test_concurrent_fencing() {
        let fm = Arc::new(FencingManager::new());
        let mut handles = vec![];

        for i in 0..4 {
            let f = fm.clone();
            handles.push(thread::spawn(move || {
                for _ in 0..10 {
                    let _ = f.issue_token(&format!("node{}", i));
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        // Each node should have a valid token
        for i in 0..4 {
            assert!(fm.get_token(&format!("node{}", i)).is_some());
        }
    }

    // --- Display tests ---

    #[test]
    fn test_partition_status_display() {
        assert_eq!(format!("{}", PartitionStatus::Normal), "NORMAL");
        assert_eq!(format!("{}", PartitionStatus::SplitBrain), "SPLIT_BRAIN");
    }

    #[test]
    fn test_safety_action_display() {
        assert_eq!(format!("{}", SafetyAction::Normal), "NORMAL");
        assert_eq!(format!("{}", SafetyAction::ReadOnly), "READ_ONLY");
    }

    #[test]
    fn test_stale_report_display() {
        let report = StaleReport {
            resource_id: "res1".to_string(),
            node_id: "A".to_string(),
            staleness: Duration::from_secs(60),
            node_clock: VectorClock::new(),
            latest_clock: VectorClock::new(),
            is_behind: true,
        };
        let display = format!("{}", report);
        assert!(display.contains("res1"));
        assert!(display.contains("A"));
    }

    #[test]
    fn test_distributed_stats_display() {
        let stats = DistributedStats::default();
        let display = format!("{}", stats);
        assert!(display.contains("partitions=0"));
    }

    #[test]
    fn test_conflict_resolution_strategy_display() {
        assert_eq!(
            format!("{}", ConflictResolutionStrategy::LastWriterWins),
            "LAST_WRITER_WINS"
        );
        assert_eq!(
            format!("{}", ConflictResolutionStrategy::CausalOrder),
            "CAUSAL_ORDER"
        );
    }

    #[test]
    fn test_node_id_display() {
        let id = NodeId::new("test");
        assert_eq!(format!("{}", id), "test");
        assert_eq!(id.as_str(), "test");
    }

    #[test]
    fn test_versioned_state_update() {
        let mut state = VersionedState::new("initial", "A");
        assert_eq!(state.value, "initial");
        assert_eq!(state.clock.get("A"), 1);

        state.update("updated", "B");
        assert_eq!(state.value, "updated");
        assert_eq!(state.clock.get("A"), 1);
        assert_eq!(state.clock.get("B"), 1);
        assert_eq!(state.modified_by, "B");
    }
}
