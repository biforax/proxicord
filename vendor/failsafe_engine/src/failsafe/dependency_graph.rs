//! Live Dependency Graph
//!
//! Dynamic dependency graph for health tracking, blast radius calculation,
//! criticality scoring, and fallback path management.
//!
//! # Features
//!
//! - **Health Propagation**: Health flows through dependency edges
//! - **Blast Radius**: BFS-based affected component calculation
//! - **Criticality Scoring**: Weighted importance of each component
//! - **Fallback Paths**: Alternative routes when primary fails
//! - **Resource Budgets**: Per-component resource limits
//!
//! # Design Principles
//!
//! - **Dynamic**: Graph updates at runtime
//! - **Bounded**: Maximum nodes and edges configurable
//! - **Thread-safe**: Safe for concurrent access
//! - **No unsafe**: Enforced by `#[forbid(unsafe_code)]`

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::Mutex;

// =============================================================================
// Core Enums
// =============================================================================

/// Component type in the dependency graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComponentType {
    /// Application layer component.
    Application,
    /// Service component.
    Service,
    /// Data store.
    Store,
    /// External dependency.
    External,
    /// Infrastructure component.
    Infrastructure,
}

impl fmt::Display for ComponentType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Application => write!(f, "Application"),
            Self::Service => write!(f, "Service"),
            Self::Store => write!(f, "Store"),
            Self::External => write!(f, "External"),
            Self::Infrastructure => write!(f, "Infrastructure"),
        }
    }
}

/// Criticality level of a component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Criticality {
    /// Non-optional, system fails without this.
    Critical = 4,
    /// Important, degraded operation without this.
    High = 3,
    /// Useful but not essential.
    Medium = 2,
    /// Nice to have.
    Low = 1,
    /// Can be disabled without impact.
    Optional = 0,
}

impl fmt::Display for Criticality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Critical => write!(f, "Critical"),
            Self::High => write!(f, "High"),
            Self::Medium => write!(f, "Medium"),
            Self::Low => write!(f, "Low"),
            Self::Optional => write!(f, "Optional"),
        }
    }
}

impl Criticality {
    /// Returns numeric weight (0.0 - 1.0).
    pub fn weight(&self) -> f64 {
        match self {
            Self::Critical => 1.0,
            Self::High => 0.8,
            Self::Medium => 0.5,
            Self::Low => 0.3,
            Self::Optional => 0.1,
        }
    }
}

/// Trust level for a component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrustLevel {
    /// Fully trusted, no restrictions.
    Full,
    /// Mostly trusted, minor restrictions.
    High,
    /// Partially trusted, sandboxed.
    Partial,
    /// Low trust, heavily restricted.
    Low,
    /// Untrusted, isolated.
    Untrusted,
}

impl fmt::Display for TrustLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full => write!(f, "Full"),
            Self::High => write!(f, "High"),
            Self::Partial => write!(f, "Partial"),
            Self::Low => write!(f, "Low"),
            Self::Untrusted => write!(f, "Untrusted"),
        }
    }
}

/// Blast radius level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BlastRadius {
    /// Only affects the component itself.
    Local,
    /// Affects related components in the same subsystem.
    Subsystem,
    /// Affects multiple subsystems.
    System,
    /// Affects the entire system and external consumers.
    Global,
}

impl fmt::Display for BlastRadius {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local => write!(f, "Local"),
            Self::Subsystem => write!(f, "Subsystem"),
            Self::System => write!(f, "System"),
            Self::Global => write!(f, "Global"),
        }
    }
}

impl BlastRadius {
    /// Returns numeric factor (0.0 - 1.0).
    pub fn factor(&self) -> f64 {
        match self {
            Self::Local => 0.25,
            Self::Subsystem => 0.5,
            Self::System => 0.75,
            Self::Global => 1.0,
        }
    }
}

/// Failure mode for a component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FailureMode {
    /// Component stops responding.
    Unavailable,
    /// Component responds but with errors.
    Degraded,
    /// Component responds with incorrect data.
    Corrupted,
    /// Component uses excessive resources.
    ResourceHungry,
    /// Component leaks state.
    StateLeak,
    /// Component becomes inconsistent.
    Inconsistent,
}

impl fmt::Display for FailureMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable => write!(f, "Unavailable"),
            Self::Degraded => write!(f, "Degraded"),
            Self::Corrupted => write!(f, "Corrupted"),
            Self::ResourceHungry => write!(f, "ResourceHungry"),
            Self::StateLeak => write!(f, "StateLeak"),
            Self::Inconsistent => write!(f, "Inconsistent"),
        }
    }
}

// =============================================================================
// Health Status
// =============================================================================

/// Health status of a component.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HealthStatus {
    /// Health value (0.0 = dead, 1.0 = perfect).
    pub value: f64,
    /// Number of consecutive failures.
    pub consecutive_failures: u32,
    /// Whether the component is degraded.
    pub degraded: bool,
}

impl HealthStatus {
    /// Perfect health.
    pub fn healthy() -> Self {
        Self {
            value: 1.0,
            consecutive_failures: 0,
            degraded: false,
        }
    }

    /// Degraded health.
    pub fn degraded(value: f64) -> Self {
        Self {
            value: value.clamp(0.0, 1.0),
            consecutive_failures: 0,
            degraded: true,
        }
    }

    /// Failed health.
    pub fn failed() -> Self {
        Self {
            value: 0.0,
            consecutive_failures: 10,
            degraded: true,
        }
    }

    /// Unknown health.
    pub fn unknown() -> Self {
        Self {
            value: 0.5,
            consecutive_failures: 0,
            degraded: false,
        }
    }

    /// Creates with specific values.
    pub fn new(value: f64, consecutive_failures: u32, degraded: bool) -> Self {
        Self {
            value: value.clamp(0.0, 1.0),
            consecutive_failures,
            degraded,
        }
    }

    /// Combines this health with a dependency's health.
    /// A dependency's poor health reduces this component's health.
    pub fn combine(&self, dependency_health: &HealthStatus) -> Self {
        // Weight: closer dependency = more impact
        let impact = dependency_health.value;
        let combined_value = self.value * 0.7 + impact * 0.3;
        let combined_failures = self.consecutive_failures + dependency_health.consecutive_failures;
        let combined_degraded = self.degraded || dependency_health.degraded;

        Self {
            value: combined_value.clamp(0.0, 1.0),
            consecutive_failures: combined_failures,
            degraded: combined_degraded,
        }
    }

    /// Is this component healthy enough to serve?
    pub fn is_operational(&self) -> bool {
        self.value > 0.3 && !self.degraded
    }

    /// Is this component critically unhealthy?
    pub fn is_critical(&self) -> bool {
        self.value < 0.2 || self.consecutive_failures > 5
    }

    /// Returns a severity label.
    pub fn severity_label(&self) -> &'static str {
        if self.value > 0.8 {
            "Healthy"
        } else if self.value > 0.5 {
            "Degraded"
        } else if self.value > 0.2 {
            "Unhealthy"
        } else {
            "Critical"
        }
    }
}

impl fmt::Display for HealthStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Health({:.2}, failures={}, {})",
            self.value,
            self.consecutive_failures,
            self.severity_label()
        )
    }
}

// =============================================================================
// Resource Budget
// =============================================================================

/// Resource budget for a component.
#[derive(Debug, Clone)]
pub struct ResourceBudget {
    /// Maximum CPU (0.0 - 1.0).
    pub max_cpu: f64,
    /// Maximum RAM in MB.
    pub max_ram_mb: f64,
    /// Maximum concurrent requests.
    pub max_concurrent: u32,
    /// Maximum connections.
    pub max_connections: u32,
}

impl ResourceBudget {
    /// Unlimited resources.
    pub fn unlimited() -> Self {
        Self {
            max_cpu: 1.0,
            max_ram_mb: f64::MAX,
            max_concurrent: u32::MAX,
            max_connections: u32::MAX,
        }
    }

    /// Conservative budget.
    pub fn conservative() -> Self {
        Self {
            max_cpu: 0.25,
            max_ram_mb: 256.0,
            max_concurrent: 100,
            max_connections: 50,
        }
    }
}

// =============================================================================
// Dependency Node
// =============================================================================

/// A node in the dependency graph.
#[derive(Debug, Clone)]
pub struct DependencyNode {
    /// Unique identifier.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Component type.
    pub component_type: ComponentType,
    /// Criticality level.
    pub criticality: Criticality,
    /// Current health status.
    pub health: HealthStatus,
    /// Trust level.
    pub trust_level: TrustLevel,
    /// Fallback component ID (if any).
    pub fallback: Option<String>,
    /// Maximum blast radius.
    pub blast_radius: BlastRadius,
    /// Resource budget.
    pub resource_budget: ResourceBudget,
    /// Known failure modes.
    pub failure_modes: Vec<FailureMode>,
    /// Custom metadata.
    pub metadata: HashMap<String, String>,
}

impl DependencyNode {
    /// Creates a new dependency node.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        component_type: ComponentType,
        criticality: Criticality,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            component_type,
            criticality,
            health: HealthStatus::healthy(),
            trust_level: TrustLevel::Full,
            fallback: None,
            blast_radius: BlastRadius::Local,
            resource_budget: ResourceBudget::unlimited(),
            failure_modes: Vec::new(),
            metadata: HashMap::new(),
        }
    }

    /// Calculates the node's risk score.
    pub fn risk_score(&self) -> f64 {
        let health_risk = 1.0 - self.health.value;
        let criticality_weight = self.criticality.weight();
        let blast_factor = self.blast_radius.factor();
        let failure_factor = (self.failure_modes.len() as f64 * 0.1).min(0.5);

        (health_risk * criticality_weight + blast_factor * 0.2 + failure_factor).clamp(0.0, 1.0)
    }
}

impl fmt::Display for DependencyNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}, {}, {})",
            self.name, self.component_type, self.criticality, self.health
        )
    }
}

// =============================================================================
// Dependency Edge
// =============================================================================

/// Edge type in the dependency graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeType {
    /// Component depends on another.
    DependsOn,
    /// Component provides data to another.
    ProvidesTo,
    /// Component communicates with another.
    CommunicatesWith,
    /// Component replicates from another.
    ReplicatesFrom,
}

impl fmt::Display for EdgeType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DependsOn => write!(f, "DependsOn"),
            Self::ProvidesTo => write!(f, "ProvidesTo"),
            Self::CommunicatesWith => write!(f, "CommunicatesWith"),
            Self::ReplicatesFrom => write!(f, "ReplicatesFrom"),
        }
    }
}

/// An edge in the dependency graph.
#[derive(Debug, Clone)]
pub struct GraphEdge {
    /// Source component ID.
    pub from: String,
    /// Target component ID.
    pub to: String,
    /// Edge type.
    pub edge_type: EdgeType,
    /// Edge strength (0.0 - 1.0).
    pub strength: f64,
    /// Average latency in ms.
    pub latency_ms: f64,
    /// Whether this is a critical path.
    pub critical_path: bool,
}

impl GraphEdge {
    /// Creates a new edge.
    pub fn new(
        from: impl Into<String>,
        to: impl Into<String>,
        edge_type: EdgeType,
        strength: f64,
    ) -> Self {
        Self {
            from: from.into(),
            to: to.into(),
            edge_type,
            strength: strength.clamp(0.0, 1.0),
            latency_ms: 0.0,
            critical_path: false,
        }
    }
}

// =============================================================================
// Health Aggregator
// =============================================================================

/// Aggregates health across the entire graph.
pub struct HealthAggregator {
    /// Component health scores.
    scores: Mutex<HashMap<String, f64>>,
    /// Graph-wide health score.
    graph_health: Mutex<f64>,
}

impl HealthAggregator {
    /// Creates a new health aggregator.
    pub fn new() -> Self {
        Self {
            scores: Mutex::new(HashMap::new()),
            graph_health: Mutex::new(1.0),
        }
    }

    /// Updates a component's health score.
    pub fn update(&self, component: &str, health: f64) {
        let mut scores = self.scores.lock().unwrap();
        scores.insert(component.to_string(), health.clamp(0.0, 1.0));
    }

    /// Calculates the graph-wide health score.
    pub fn aggregate(&self, nodes: &HashMap<String, DependencyNode>) -> f64 {
        if nodes.is_empty() {
            return 1.0;
        }

        let mut total_weight = 0.0;
        let mut weighted_sum = 0.0;

        for node in nodes.values() {
            let weight = node.criticality.weight();
            total_weight += weight;
            weighted_sum += node.health.value * weight;
        }

        let health = if total_weight > 0.0 {
            weighted_sum / total_weight
        } else {
            1.0
        };

        *self.graph_health.lock().unwrap() = health;
        health
    }

    /// Returns the last calculated graph health.
    pub fn graph_health(&self) -> f64 {
        *self.graph_health.lock().unwrap()
    }

    /// Returns health for a specific component.
    pub fn component_health(&self, component: &str) -> f64 {
        self.scores
            .lock()
            .unwrap()
            .get(component)
            .copied()
            .unwrap_or(0.5)
    }

    /// Resets all scores.
    pub fn reset(&self) {
        self.scores.lock().unwrap().clear();
        *self.graph_health.lock().unwrap() = 1.0;
    }
}

impl Default for HealthAggregator {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Graph Statistics
// =============================================================================

/// Statistics for the dependency graph.
#[derive(Debug, Clone, Default)]
pub struct GraphStats {
    /// Total number of nodes.
    pub node_count: usize,
    /// Total number of edges.
    pub edge_count: usize,
    /// Number of healthy components.
    pub healthy_count: usize,
    /// Number of degraded components.
    pub degraded_count: usize,
    /// Number of failed components.
    pub failed_count: usize,
    /// Average health score.
    pub avg_health: f64,
    /// Maximum blast radius found.
    pub max_blast_radius: usize,
    /// Number of critical path edges.
    pub critical_path_count: usize,
}

// =============================================================================
// Dependency Graph
// =============================================================================

/// Dynamic dependency graph for health and risk tracking.
pub struct DependencyGraph {
    /// Component nodes.
    nodes: Mutex<HashMap<String, DependencyNode>>,
    /// Dependency edges.
    edges: Mutex<Vec<GraphEdge>>,
    /// Health aggregator.
    health_aggregator: HealthAggregator,
    /// Maximum nodes.
    max_nodes: usize,
    /// Maximum edges.
    max_edges: usize,
}

impl DependencyGraph {
    /// Creates a new dependency graph.
    pub fn new() -> Self {
        Self::with_limits(1000, 5000)
    }

    /// Creates with custom limits.
    pub fn with_limits(max_nodes: usize, max_edges: usize) -> Self {
        Self {
            nodes: Mutex::new(HashMap::new()),
            edges: Mutex::new(Vec::new()),
            health_aggregator: HealthAggregator::new(),
            max_nodes,
            max_edges,
        }
    }

    /// Adds a node to the graph.
    pub fn add_node(&self, node: DependencyNode) -> Result<(), GraphError> {
        let mut nodes = self.nodes.lock().unwrap();
        if nodes.len() >= self.max_nodes {
            return Err(GraphError::MaxNodesExceeded);
        }
        let id = node.id.clone();
        nodes.insert(id, node);
        Ok(())
    }

    /// Removes a node from the graph.
    pub fn remove_node(&self, id: &str) -> Option<DependencyNode> {
        let mut nodes = self.nodes.lock().unwrap();
        let removed = nodes.remove(id);

        if removed.is_some() {
            // Remove edges involving this node
            let mut edges = self.edges.lock().unwrap();
            edges.retain(|e| e.from != id && e.to != id);
        }

        removed
    }

    /// Adds an edge to the graph.
    pub fn add_edge(&self, edge: GraphEdge) -> Result<(), GraphError> {
        let mut edges = self.edges.lock().unwrap();
        if edges.len() >= self.max_edges {
            return Err(GraphError::MaxEdgesExceeded);
        }

        let nodes = self.nodes.lock().unwrap();
        if !nodes.contains_key(&edge.from) || !nodes.contains_key(&edge.to) {
            return Err(GraphError::NodeNotFound);
        }

        edges.push(edge);
        Ok(())
    }

    /// Removes edges between two components.
    pub fn remove_edges(&self, from: &str, to: &str) -> usize {
        let mut edges = self.edges.lock().unwrap();
        let before = edges.len();
        edges.retain(|e| !(e.from == from && e.to == to));
        before - edges.len()
    }

    /// Updates the health of a component.
    pub fn update_health(&self, component: &str, health: HealthStatus) {
        let mut nodes = self.nodes.lock().unwrap();
        if let Some(node) = nodes.get_mut(component) {
            node.health = health;
            self.health_aggregator.update(component, health.value);
        }
    }

    /// Calculates the effective health of a component, considering dependencies.
    pub fn calculate_health(&self, component: &str) -> HealthStatus {
        let nodes = self.nodes.lock().unwrap();
        let edges = self.edges.lock().unwrap();

        let node = match nodes.get(component) {
            Some(n) => n.clone(),
            None => return HealthStatus::unknown(),
        };

        let mut health = node.health;

        // Propagate health from dependencies (edges where to == component)
        for edge in edges.iter().filter(|e| e.to == component) {
            if let Some(dep_node) = nodes.get(&edge.from) {
                let dep_health = dep_node.health;
                health = health.combine(&dep_health);
            }
        }

        health
    }

    /// Calculates the blast radius for a component (all components affected by its failure).
    pub fn calculate_blast_radius(&self, component: &str) -> Vec<String> {
        let edges = self.edges.lock().unwrap();
        let mut affected = Vec::new();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();

        queue.push_back(component.to_string());
        visited.insert(component.to_string());

        while let Some(current) = queue.pop_front() {
            // Find all components that depend on `current` (edges where from == current means current provides to)
            // AND all components where `current` depends on (edges where to == current)
            for edge in edges.iter() {
                if edge.from == current && !visited.contains(&edge.to) {
                    affected.push(edge.to.clone());
                    visited.insert(edge.to.clone());
                    queue.push_back(edge.to.clone());
                }
            }
        }

        affected
    }

    /// Calculates reverse blast radius (components whose failure would affect this one).
    pub fn reverse_blast_radius(&self, component: &str) -> Vec<String> {
        let edges = self.edges.lock().unwrap();
        let mut dependencies = Vec::new();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();

        queue.push_back(component.to_string());
        visited.insert(component.to_string());

        while let Some(current) = queue.pop_front() {
            // Find all components that `current` depends on (edges where to == current)
            for edge in edges.iter().filter(|e| e.to == current) {
                if !visited.contains(&edge.from) {
                    dependencies.push(edge.from.clone());
                    visited.insert(edge.from.clone());
                    queue.push_back(edge.from.clone());
                }
            }
        }

        dependencies
    }

    /// Finds the shortest fallback path from source to target.
    pub fn find_fallback_path(&self, source: &str, target: &str) -> Option<Vec<String>> {
        let nodes = self.nodes.lock().unwrap();
        let edges = self.edges.lock().unwrap();

        // BFS to find path
        let mut visited = HashSet::new();
        let mut queue: VecDeque<(String, Vec<String>)> = VecDeque::new();

        queue.push_back((source.to_string(), vec![source.to_string()]));
        visited.insert(source.to_string());

        while let Some((current, path)) = queue.pop_front() {
            if current == target {
                return Some(path);
            }

            for edge in edges.iter().filter(|e| e.from == current) {
                if !visited.contains(&edge.to) {
                    // Prefer nodes with fallbacks
                    let has_fallback = nodes
                        .get(&edge.to)
                        .and_then(|n| n.fallback.as_ref())
                        .is_some();

                    let mut new_path = path.clone();
                    new_path.push(edge.to.clone());
                    visited.insert(edge.to.clone());

                    if has_fallback {
                        // Prioritize paths through nodes with fallbacks
                        queue.push_front((edge.to.clone(), new_path));
                    } else {
                        queue.push_back((edge.to.clone(), new_path));
                    }
                }
            }
        }

        None
    }

    /// Gets all fallback paths for a component.
    pub fn get_fallbacks(&self, component: &str) -> Vec<String> {
        let nodes = self.nodes.lock().unwrap();
        nodes
            .get(component)
            .and_then(|n| n.fallback.as_ref())
            .map(|f| vec![f.clone()])
            .unwrap_or_default()
    }

    /// Returns the criticality score of a component.
    pub fn criticality_score(&self, component: &str) -> f64 {
        let nodes = self.nodes.lock().unwrap();
        let edges = self.edges.lock().unwrap();

        let node = match nodes.get(component) {
            Some(n) => n,
            None => return 0.0,
        };

        // Base criticality
        let base = node.criticality.weight();

        // Amplify by number of dependents (components that depend on this one)
        let dependent_count = edges.iter().filter(|e| e.to == component).count();

        let dependent_amplification = 1.0 + (dependent_count as f64 * 0.1).min(1.0);

        // Amplify by critical path edges
        let critical_edges = edges
            .iter()
            .filter(|e| e.from == component && e.critical_path)
            .count();

        let path_amplification = 1.0 + (critical_edges as f64 * 0.15).min(0.5);

        (base * dependent_amplification * path_amplification).clamp(0.0, 1.0)
    }

    /// Returns all nodes.
    pub fn nodes(&self) -> Vec<DependencyNode> {
        self.nodes.lock().unwrap().values().cloned().collect()
    }

    /// Returns a specific node.
    pub fn get_node(&self, id: &str) -> Option<DependencyNode> {
        self.nodes.lock().unwrap().get(id).cloned()
    }

    /// Returns all edges.
    pub fn edges(&self) -> Vec<GraphEdge> {
        self.edges.lock().unwrap().clone()
    }

    /// Returns edges for a specific component.
    pub fn edges_for(&self, component: &str) -> Vec<GraphEdge> {
        self.edges
            .lock()
            .unwrap()
            .iter()
            .filter(|e| e.from == component || e.to == component)
            .cloned()
            .collect()
    }

    /// Calculates graph statistics.
    pub fn stats(&self) -> GraphStats {
        let nodes = self.nodes.lock().unwrap();
        let edges = self.edges.lock().unwrap();

        let healthy = nodes.values().filter(|n| n.health.value > 0.8).count();
        let degraded = nodes
            .values()
            .filter(|n| n.health.value > 0.3 && n.health.value <= 0.8)
            .count();
        let failed = nodes.values().filter(|n| n.health.value <= 0.3).count();

        let avg_health = if nodes.is_empty() {
            0.0
        } else {
            nodes.values().map(|n| n.health.value).sum::<f64>() / nodes.len() as f64
        };

        let critical_path_count = edges.iter().filter(|e| e.critical_path).count();

        GraphStats {
            node_count: nodes.len(),
            edge_count: edges.len(),
            healthy_count: healthy,
            degraded_count: degraded,
            failed_count: failed,
            avg_health,
            max_blast_radius: 0, // Calculated on demand
            critical_path_count,
        }
    }

    /// Resets the graph.
    pub fn reset(&self) {
        self.nodes.lock().unwrap().clear();
        self.edges.lock().unwrap().clear();
        self.health_aggregator.reset();
    }

    /// Returns the number of nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.lock().unwrap().len()
    }

    /// Returns the number of edges.
    pub fn edge_count(&self) -> usize {
        self.edges.lock().unwrap().len()
    }
}

impl Default for DependencyGraph {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Graph Errors
// =============================================================================

/// Errors from graph operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    /// Maximum nodes exceeded.
    MaxNodesExceeded,
    /// Maximum edges exceeded.
    MaxEdgesExceeded,
    /// Node not found.
    NodeNotFound,
    /// Cycle detected.
    CycleDetected,
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MaxNodesExceeded => write!(f, "Maximum nodes exceeded"),
            Self::MaxEdgesExceeded => write!(f, "Maximum edges exceeded"),
            Self::NodeNotFound => write!(f, "Node not found"),
            Self::CycleDetected => write!(f, "Cycle detected"),
        }
    }
}

impl std::error::Error for GraphError {}

// =============================================================================
// Graph Builder (convenience)
// =============================================================================

/// Builder for constructing a dependency graph.
pub struct DependencyGraphBuilder {
    graph: DependencyGraph,
}

impl DependencyGraphBuilder {
    /// Creates a new builder.
    pub fn new() -> Self {
        Self {
            graph: DependencyGraph::new(),
        }
    }

    /// Adds a node.
    pub fn node(self, node: DependencyNode) -> Self {
        let _ = self.graph.add_node(node);
        self
    }

    /// Adds an edge.
    pub fn edge(self, from: &str, to: &str, edge_type: EdgeType, strength: f64) -> Self {
        let _ = self
            .graph
            .add_edge(GraphEdge::new(from, to, edge_type, strength));
        self
    }

    /// Builds the graph.
    pub fn build(self) -> DependencyGraph {
        self.graph
    }
}

impl Default for DependencyGraphBuilder {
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

    fn make_node(id: &str, name: &str, criticality: Criticality) -> DependencyNode {
        DependencyNode::new(id, name, ComponentType::Service, criticality)
    }

    #[test]
    fn test_health_status() {
        let h = HealthStatus::healthy();
        assert_eq!(h.value, 1.0);
        assert!(h.is_operational());

        let d = HealthStatus::degraded(0.5);
        assert!(!d.is_operational());

        let f = HealthStatus::failed();
        assert!(f.is_critical());
    }

    #[test]
    fn test_health_combine() {
        let h1 = HealthStatus::healthy();
        let h2 = HealthStatus::degraded(0.3);
        let combined = h1.combine(&h2);
        assert!(combined.value < 1.0);
        assert!(combined.value > 0.3);
    }

    #[test]
    fn test_criticality_weight() {
        assert_eq!(Criticality::Critical.weight(), 1.0);
        assert_eq!(Criticality::Optional.weight(), 0.1);
        assert!(Criticality::Critical > Criticality::Low);
    }

    #[test]
    fn test_blast_radius_factor() {
        assert_eq!(BlastRadius::Local.factor(), 0.25);
        assert_eq!(BlastRadius::Global.factor(), 1.0);
    }

    #[test]
    fn test_dependency_node_risk_score() {
        let mut node = make_node("a", "A", Criticality::Critical);
        node.health = HealthStatus::healthy();
        assert!(node.risk_score() < 0.5);

        let mut failed_node = make_node("b", "B", Criticality::Critical);
        failed_node.health = HealthStatus::failed();
        assert!(failed_node.risk_score() > 0.5);
    }

    #[test]
    fn test_graph_add_remove_node() {
        let graph = DependencyGraph::new();
        let node = make_node("a", "A", Criticality::High);
        graph.add_node(node).unwrap();
        assert_eq!(graph.node_count(), 1);

        graph.remove_node("a");
        assert_eq!(graph.node_count(), 0);
    }

    #[test]
    fn test_graph_add_edge() {
        let graph = DependencyGraph::new();
        graph
            .add_node(make_node("a", "A", Criticality::High))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();

        let edge = GraphEdge::new("a", "b", EdgeType::DependsOn, 0.9);
        graph.add_edge(edge).unwrap();
        assert_eq!(graph.edge_count(), 1);
    }

    #[test]
    fn test_graph_edge_node_not_found() {
        let graph = DependencyGraph::new();
        let edge = GraphEdge::new("a", "b", EdgeType::DependsOn, 0.9);
        assert_eq!(graph.add_edge(edge), Err(GraphError::NodeNotFound));
    }

    #[test]
    fn test_health_propagation() {
        let graph = DependencyGraph::new();

        let mut node_a = make_node("a", "A", Criticality::Critical);
        node_a.health = HealthStatus::healthy();
        graph.add_node(node_a).unwrap();

        let mut node_b = make_node("b", "B", Criticality::High);
        node_b.health = HealthStatus::healthy();
        graph.add_node(node_b).unwrap();

        // B depends on A
        graph
            .add_edge(GraphEdge::new("a", "b", EdgeType::ProvidesTo, 0.9))
            .unwrap();

        // A fails
        graph.update_health("a", HealthStatus::failed());

        // B's health should be reduced
        let b_health = graph.calculate_health("b");
        assert!(
            b_health.value < 1.0,
            "B health should be reduced: {}",
            b_health.value
        );
    }

    #[test]
    fn test_blast_radius() {
        let graph = DependencyGraph::new();
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();
        graph
            .add_node(make_node("c", "C", Criticality::Medium))
            .unwrap();

        // A -> B -> C
        graph
            .add_edge(GraphEdge::new("a", "b", EdgeType::ProvidesTo, 0.9))
            .unwrap();
        graph
            .add_edge(GraphEdge::new("b", "c", EdgeType::ProvidesTo, 0.8))
            .unwrap();

        let blast = graph.calculate_blast_radius("a");
        assert!(blast.contains(&"b".to_string()));
        assert!(blast.contains(&"c".to_string()));
        assert_eq!(blast.len(), 2);
    }

    #[test]
    fn test_reverse_blast_radius() {
        let graph = DependencyGraph::new();
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();
        graph
            .add_node(make_node("c", "C", Criticality::Medium))
            .unwrap();

        graph
            .add_edge(GraphEdge::new("a", "b", EdgeType::ProvidesTo, 0.9))
            .unwrap();
        graph
            .add_edge(GraphEdge::new("b", "c", EdgeType::ProvidesTo, 0.8))
            .unwrap();

        // C depends on B depends on A
        let deps = graph.reverse_blast_radius("c");
        assert!(deps.contains(&"b".to_string()));
        assert!(deps.contains(&"a".to_string()));
    }

    #[test]
    fn test_fallback_path() {
        let graph = DependencyGraph::new();
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();
        graph
            .add_node(make_node("c", "C", Criticality::Medium))
            .unwrap();

        graph
            .add_edge(GraphEdge::new("a", "b", EdgeType::ProvidesTo, 0.9))
            .unwrap();
        graph
            .add_edge(GraphEdge::new("b", "c", EdgeType::ProvidesTo, 0.8))
            .unwrap();

        let path = graph.find_fallback_path("a", "c");
        assert!(path.is_some());
        let path = path.unwrap();
        assert_eq!(path, vec!["a", "b", "c"]);
    }

    #[test]
    fn test_fallback_path_no_route() {
        let graph = DependencyGraph::new();
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();

        let path = graph.find_fallback_path("a", "b");
        assert!(path.is_none());
    }

    #[test]
    fn test_criticality_score() {
        let graph = DependencyGraph::new();
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();

        // B depends on A (A has a dependent)
        graph
            .add_edge(GraphEdge::new("a", "b", EdgeType::ProvidesTo, 0.9))
            .unwrap();

        let score_a = graph.criticality_score("a");
        let score_b = graph.criticality_score("b");

        // A should be more critical because B depends on it
        assert!(score_a > score_b);
    }

    #[test]
    fn test_graph_stats() {
        let graph = DependencyGraph::new();
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();

        let stats = graph.stats();
        assert_eq!(stats.node_count, 2);
        assert_eq!(stats.healthy_count, 2);
    }

    #[test]
    fn test_health_aggregator() {
        let agg = HealthAggregator::new();
        agg.update("a", 0.9);
        agg.update("b", 0.7);

        assert_eq!(agg.component_health("a"), 0.9);
        assert_eq!(agg.component_health("b"), 0.7);
        assert_eq!(agg.component_health("c"), 0.5); // default
    }

    #[test]
    fn test_graph_builder() {
        let graph = DependencyGraphBuilder::new()
            .node(make_node("a", "A", Criticality::Critical))
            .node(make_node("b", "B", Criticality::High))
            .edge("a", "b", EdgeType::ProvidesTo, 0.9)
            .build();

        assert_eq!(graph.node_count(), 2);
        assert_eq!(graph.edge_count(), 1);
    }

    #[test]
    fn test_graph_max_nodes() {
        let graph = DependencyGraph::with_limits(2, 10);
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();
        assert_eq!(
            graph.add_node(make_node("c", "C", Criticality::Medium)),
            Err(GraphError::MaxNodesExceeded)
        );
    }

    #[test]
    fn test_graph_max_edges() {
        let graph = DependencyGraph::with_limits(10, 1);
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();
        graph
            .add_edge(GraphEdge::new("a", "b", EdgeType::ProvidesTo, 0.9))
            .unwrap();
        assert_eq!(
            graph.add_edge(GraphEdge::new("b", "a", EdgeType::ProvidesTo, 0.8)),
            Err(GraphError::MaxEdgesExceeded)
        );
    }

    #[test]
    fn test_remove_edges() {
        let graph = DependencyGraph::new();
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();
        graph
            .add_edge(GraphEdge::new("a", "b", EdgeType::ProvidesTo, 0.9))
            .unwrap();

        let removed = graph.remove_edges("a", "b");
        assert_eq!(removed, 1);
        assert_eq!(graph.edge_count(), 0);
    }

    #[test]
    fn test_node_display() {
        let node = make_node("a", "TestService", Criticality::High);
        let display = format!("{}", node);
        assert!(display.contains("TestService"));
    }

    #[test]
    fn test_health_display() {
        let h = HealthStatus::healthy();
        let display = format!("{}", h);
        assert!(display.contains("1.00"));
        assert!(display.contains("Healthy"));
    }

    #[test]
    fn test_graph_reset() {
        let graph = DependencyGraph::new();
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        assert_eq!(graph.node_count(), 1);

        graph.reset();
        assert_eq!(graph.node_count(), 0);
        assert_eq!(graph.edge_count(), 0);
    }

    #[test]
    fn test_edges_for_component() {
        let graph = DependencyGraph::new();
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();
        graph
            .add_node(make_node("c", "C", Criticality::Medium))
            .unwrap();

        graph
            .add_edge(GraphEdge::new("a", "b", EdgeType::ProvidesTo, 0.9))
            .unwrap();
        graph
            .add_edge(GraphEdge::new("b", "c", EdgeType::ProvidesTo, 0.8))
            .unwrap();

        let edges_a = graph.edges_for("a");
        assert_eq!(edges_a.len(), 1);

        let edges_b = graph.edges_for("b");
        assert_eq!(edges_b.len(), 2); // one from a, one to c
    }

    #[test]
    fn test_remove_node_cleans_edges() {
        let graph = DependencyGraph::new();
        graph
            .add_node(make_node("a", "A", Criticality::Critical))
            .unwrap();
        graph
            .add_node(make_node("b", "B", Criticality::High))
            .unwrap();
        graph
            .add_edge(GraphEdge::new("a", "b", EdgeType::ProvidesTo, 0.9))
            .unwrap();

        graph.remove_node("a");
        assert_eq!(graph.edge_count(), 0);
    }

    #[test]
    fn test_graph_thread_safety() {
        use std::sync::Arc;
        use std::thread;

        let graph = Arc::new(DependencyGraph::new());

        // Add nodes
        for i in 0..10 {
            graph
                .add_node(make_node(
                    &format!("n{}", i),
                    &format!("Node {}", i),
                    Criticality::High,
                ))
                .unwrap();
        }

        let mut handles = vec![];
        for i in 0..4 {
            let g = Arc::clone(&graph);
            handles.push(thread::spawn(move || {
                for j in 0..10 {
                    let id = format!("n{}", (i * 10 + j) % 10);
                    g.update_health(&id, HealthStatus::degraded(0.5));
                    g.calculate_health(&id);
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(graph.node_count(), 10);
    }

    #[test]
    fn test_graph_error_display() {
        assert_eq!(
            format!("{}", GraphError::MaxNodesExceeded),
            "Maximum nodes exceeded"
        );
        assert_eq!(format!("{}", GraphError::NodeNotFound), "Node not found");
    }

    #[test]
    fn test_resource_budget() {
        let budget = ResourceBudget::unlimited();
        assert_eq!(budget.max_cpu, 1.0);

        let conservative = ResourceBudget::conservative();
        assert!(conservative.max_cpu < 1.0);
    }

    #[test]
    fn test_failure_modes() {
        let mut node = make_node("a", "A", Criticality::Critical);
        node.failure_modes = vec![FailureMode::Unavailable, FailureMode::Degraded];
        assert_eq!(node.failure_modes.len(), 2);

        let display = format!("{}", FailureMode::Unavailable);
        assert_eq!(display, "Unavailable");
    }
}
