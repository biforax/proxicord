//! Blast-Radius Governor
//!
//! Calculates minimum containment boundary for any failure, determining which
//! components, data, namespaces, and operations are affected, and selecting
//! the appropriate containment strategy.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::Mutex;
use std::time::Instant;

use super::dependency_graph::{DependencyGraph, Criticality};
use super::taxonomy::{FailureClass, BlastRadius as TaxonomyBlastRadius, ContainmentStrategy};

// =============================================================================
// Data Scope
// =============================================================================

/// Scope of data affected by a failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataScope {
    /// No data affected.
    None,
    /// Only in-memory/cache data.
    InMemory,
    /// Persistent storage data.
    Persistent,
    /// Both in-memory and persistent data.
    Both,
    /// All data across the system.
    Global,
}

impl DataScope {
    /// Returns the containment urgency for this data scope.
    pub fn urgency_factor(&self) -> f64 {
        match self {
            DataScope::None => 0.0,
            DataScope::InMemory => 0.3,
            DataScope::Persistent => 0.7,
            DataScope::Both => 0.8,
            DataScope::Global => 1.0,
        }
    }
}

impl fmt::Display for DataScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataScope::None => write!(f, "NONE"),
            DataScope::InMemory => write!(f, "IN_MEMORY"),
            DataScope::Persistent => write!(f, "PERSISTENT"),
            DataScope::Both => write!(f, "BOTH"),
            DataScope::Global => write!(f, "GLOBAL"),
        }
    }
}

// =============================================================================
// Mutation Scope
// =============================================================================

/// Scope of mutations affected by a failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MutationScope {
    /// No mutations affected.
    None,
    /// Only local mutations within the component.
    Local,
    /// Mutations that affect related components.
    CrossComponent,
    /// Mutations that affect the entire system.
    SystemWide,
}

impl MutationScope {
    /// Returns the containment urgency for this mutation scope.
    pub fn urgency_factor(&self) -> f64 {
        match self {
            MutationScope::None => 0.0,
            MutationScope::Local => 0.2,
            MutationScope::CrossComponent => 0.6,
            MutationScope::SystemWide => 1.0,
        }
    }
}

impl fmt::Display for MutationScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MutationScope::None => write!(f, "NONE"),
            MutationScope::Local => write!(f, "LOCAL"),
            MutationScope::CrossComponent => write!(f, "CROSS_COMPONENT"),
            MutationScope::SystemWide => write!(f, "SYSTEM_WIDE"),
        }
    }
}

// =============================================================================
// Operation Type
// =============================================================================

/// Types of operations that can be affected.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AffectedOperation {
    /// Read operations.
    Read,
    /// Write operations.
    Write,
    /// Delete operations.
    Delete,
    /// Transaction operations.
    Transaction,
    /// Query operations.
    Query,
    /// Mutation operations.
    Mutation,
    /// Replication operations.
    Replication,
    /// All operation types.
    All,
}

impl fmt::Display for AffectedOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AffectedOperation::Read => write!(f, "READ"),
            AffectedOperation::Write => write!(f, "WRITE"),
            AffectedOperation::Delete => write!(f, "DELETE"),
            AffectedOperation::Transaction => write!(f, "TRANSACTION"),
            AffectedOperation::Query => write!(f, "QUERY"),
            AffectedOperation::Mutation => write!(f, "MUTATION"),
            AffectedOperation::Replication => write!(f, "REPLICATION"),
            AffectedOperation::All => write!(f, "ALL"),
        }
    }
}

// =============================================================================
// Blast Radius Info
// =============================================================================

/// Detailed blast radius information for a failure.
#[derive(Debug, Clone)]
pub struct BlastRadiusInfo {
    /// Components affected by the failure.
    pub affected_components: Vec<String>,
    /// Scope of affected data.
    pub data_scope: DataScope,
    /// Operations affected.
    pub affected_operations: HashSet<AffectedOperation>,
    /// Depth of dependency chain affected.
    pub dependency_depth: usize,
    /// Scope of mutations affected.
    pub mutation_scope: MutationScope,
    /// Overall blast radius classification.
    pub classification: TaxonomyBlastRadius,
    /// Number of affected components.
    pub component_count: usize,
    /// Whether any critical components are affected.
    pub critical_components_affected: bool,
    /// Whether any components with fallbacks are affected.
    pub has_fallback_paths: bool,
}

impl BlastRadiusInfo {
    /// Calculates the containment urgency score (0.0 - 1.0).
    pub fn containment_urgency(&self) -> f64 {
        let component_factor = (self.component_count as f64 / 10.0).min(1.0);
        let depth_factor = (self.dependency_depth as f64 / 5.0).min(1.0);
        let critical_factor = if self.critical_components_affected { 0.8 } else { 0.2 };
        let data_factor = self.data_scope.urgency_factor();
        let mutation_factor = self.mutation_scope.urgency_factor();

        (component_factor * 0.25
            + depth_factor * 0.15
            + critical_factor * 0.25
            + data_factor * 0.2
            + mutation_factor * 0.15)
            .min(1.0)
    }
}

impl fmt::Display for BlastRadiusInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BlastRadius[{} components, depth={}, critical={}, data={}, mutation={}, urgency={:.2}]",
            self.component_count,
            self.dependency_depth,
            self.critical_components_affected,
            self.data_scope,
            self.mutation_scope,
            self.containment_urgency()
        )
    }
}

// =============================================================================
// Failure Event
// =============================================================================

/// A failure event that needs containment.
#[derive(Debug, Clone)]
pub struct FailureEvent {
    /// Unique ID for this failure.
    pub id: String,
    /// The failure class.
    pub failure_class: FailureClass,
    /// Component where the failure originated.
    pub origin_component: String,
    /// Operations affected.
    pub affected_operations: Vec<AffectedOperation>,
    /// Whether data is affected.
    pub data_scope: DataScope,
    /// Whether mutations are affected.
    pub mutation_scope: MutationScope,
    /// Additional context.
    pub context: HashMap<String, String>,
    /// When the failure was detected.
    pub detected_at: Instant,
}

impl FailureEvent {
    /// Creates a new failure event.
    pub fn new(
        id: impl Into<String>,
        failure_class: FailureClass,
        origin_component: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            failure_class,
            origin_component: origin_component.into(),
            affected_operations: Vec::new(),
            data_scope: DataScope::None,
            mutation_scope: MutationScope::None,
            context: HashMap::new(),
            detected_at: Instant::now(),
        }
    }

    /// Sets the affected operations.
    pub fn with_operations(mut self, operations: Vec<AffectedOperation>) -> Self {
        self.affected_operations = operations;
        self
    }

    /// Sets the data scope.
    pub fn with_data_scope(mut self, scope: DataScope) -> Self {
        self.data_scope = scope;
        self
    }

    /// Sets the mutation scope.
    pub fn with_mutation_scope(mut self, scope: MutationScope) -> Self {
        self.mutation_scope = scope;
        self
    }

    /// Adds a context entry.
    pub fn with_context(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.context.insert(key.into(), value.into());
        self
    }
}

// =============================================================================
// Containment Plan
// =============================================================================

/// A complete containment plan for a failure.
#[derive(Debug, Clone)]
pub struct ContainmentPlan {
    /// The failure event this plan addresses.
    pub failure_id: String,
    /// The calculated blast radius.
    pub blast_radius: BlastRadiusInfo,
    /// The selected containment strategy.
    pub strategy: ContainmentStrategy,
    /// Components to quarantine.
    pub quarantine_actions: Vec<QuarantineAction>,
    /// Fallback path to activate.
    pub fallback_path: Option<String>,
    /// Whether emergency read-only is needed.
    pub emergency_read_only: bool,
    /// Priority of this containment plan (1 = highest).
    pub priority: u32,
    /// Estimated time to contain (milliseconds).
    pub estimated_containment_time_ms: u64,
}

impl ContainmentPlan {
    /// Returns a summary of the containment plan.
    pub fn summary(&self) -> String {
        format!(
            "ContainmentPlan[fail={}, strategy={}, components={}, urgency={:.2}, priority={}]",
            self.failure_id,
            self.strategy,
            self.blast_radius.component_count,
            self.blast_radius.containment_urgency(),
            self.priority
        )
    }
}

impl fmt::Display for ContainmentPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Plan for {}:\n  Strategy: {}\n  Blast: {}\n  Quarantine actions: {}\n  Fallback: {}\n  Emergency RO: {}\n  Priority: {}",
            self.failure_id,
            self.strategy,
            self.blast_radius,
            self.quarantine_actions.len(),
            self.fallback_path.as_deref().unwrap_or("none"),
            self.emergency_read_only,
            self.priority
        )
    }
}

// =============================================================================
// Quarantine Action
// =============================================================================

/// An action to quarantine a component.
#[derive(Debug, Clone)]
pub struct QuarantineAction {
    /// Component to quarantine.
    pub component: String,
    /// Whether to quarantine reads.
    pub quarantine_reads: bool,
    /// Whether to quarantine writes.
    pub quarantine_writes: bool,
    /// Reason for quarantine.
    pub reason: String,
}

impl fmt::Display for QuarantineAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Quarantine[{}: reads={}, writes={}, reason={}]",
            self.component, self.quarantine_reads, self.quarantine_writes, self.reason
        )
    }
}

// =============================================================================
// Governor Stats
// =============================================================================

/// Statistics for the blast radius governor.
#[derive(Debug, Clone, Default)]
pub struct GovernorStats {
    /// Total containment plans generated.
    pub plans_generated: u64,
    /// Plans requiring quarantine.
    pub quarantine_plans: u64,
    /// Plans requiring emergency read-only.
    pub emergency_read_only_plans: u64,
    /// Average containment urgency.
    pub avg_containment_urgency: f64,
    /// Strategy distribution.
    pub strategy_counts: HashMap<String, u64>,
}

// =============================================================================
// Blast Radius Governor
// =============================================================================

/// Calculates minimum containment boundary for any failure.
pub struct BlastRadiusGovernor {
    /// The dependency graph to query.
    dependency_graph: Mutex<DependencyGraph>,
    /// Statistics.
    stats: Mutex<GovernorStats>,
}

impl BlastRadiusGovernor {
    /// Creates a new blast radius governor.
    pub fn new(dependency_graph: DependencyGraph) -> Self {
        Self {
            dependency_graph: Mutex::new(dependency_graph),
            stats: Mutex::new(GovernorStats::default()),
        }
    }

    /// Calculates the containment plan for a failure.
    pub fn calculate_containment(&self, failure: &FailureEvent) -> ContainmentPlan {
        let blast_radius = self.calculate_blast_radius(failure);
        let strategy = self.select_strategy(failure, &blast_radius);
        let quarantine_actions = self.generate_quarantine_actions(failure, &blast_radius);
        let fallback_path = self.determine_fallback_path(&blast_radius);
        let emergency_read_only = self.requires_emergency_read_only(failure, &blast_radius);
        let priority = self.calculate_priority(failure, &blast_radius);
        let estimated_time = self.estimate_containment_time(&strategy, &blast_radius);

        let plan = ContainmentPlan {
            failure_id: failure.id.clone(),
            blast_radius,
            strategy,
            quarantine_actions,
            fallback_path,
            emergency_read_only,
            priority,
            estimated_containment_time_ms: estimated_time,
        };

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.plans_generated += 1;
            let urgency = plan.blast_radius.containment_urgency();
            let n = stats.plans_generated as f64;
            stats.avg_containment_urgency =
                (stats.avg_containment_urgency * (n - 1.0) + urgency) / n;
            if plan.emergency_read_only {
                stats.emergency_read_only_plans += 1;
            }
            if !plan.quarantine_actions.is_empty() {
                stats.quarantine_plans += 1;
            }
            let strat_name = format!("{:?}", plan.strategy);
            *stats.strategy_counts.entry(strat_name).or_insert(0) += 1;
        }

        plan
    }

    /// Calculates the blast radius for a failure event.
    pub fn calculate_blast_radius(&self, failure: &FailureEvent) -> BlastRadiusInfo {
        // Get component blast radius from dependency graph
        let affected_components = self.calculate_component_blast_radius(&failure.origin_component);

        // Determine data scope
        let data_scope = failure.data_scope.clone();

        // Determine affected operations
        let affected_operations: HashSet<AffectedOperation> = if failure.affected_operations.is_empty()
        {
            self.infer_affected_operations(failure.failure_class)
        } else {
            failure.affected_operations.iter().cloned().collect()
        };

        // Calculate dependency depth
        let dependency_depth =
            self.calculate_dependency_depth(&failure.origin_component, &affected_components);

        // Determine mutation scope
        let mutation_scope = failure.mutation_scope.clone();

        // Classify overall blast radius
        let component_count = affected_components.len();
        let classification = self.classify_blast_radius(component_count, dependency_depth);

        // Check for critical components
        let critical_components_affected = self.has_critical_components(&affected_components);

        // Check for fallback paths
        let has_fallback_paths = self.has_fallback_paths(&affected_components);

        BlastRadiusInfo {
            affected_components,
            data_scope,
            affected_operations,
            dependency_depth,
            mutation_scope,
            classification,
            component_count,
            critical_components_affected,
            has_fallback_paths,
        }
    }

    /// Updates the dependency graph.
    pub fn update_graph(&self, graph: DependencyGraph) {
        if let Ok(mut g) = self.dependency_graph.lock() {
            *g = graph;
        }
    }

    /// Returns the current statistics.
    pub fn stats(&self) -> GovernorStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    // -------------------------------------------------------------------------
    // Internal methods
    // -------------------------------------------------------------------------

    /// Calculates the blast radius from the dependency graph using BFS.
    fn calculate_component_blast_radius(&self, origin: &str) -> Vec<String> {
        let graph = match self.dependency_graph.lock() {
            Ok(g) => g,
            Err(_) => return vec![origin.to_string()],
        };

        let edges = graph.edges();
        let mut affected = Vec::new();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();

        // Start with origin
        if graph.get_node(origin).is_some() {
            affected.push(origin.to_string());
            visited.insert(origin.to_string());
        }

        // BFS following downstream edges (from -> to)
        queue.push_back(origin.to_string());

        while let Some(current) = queue.pop_front() {
            for edge in edges.iter().filter(|e| e.from == current) {
                if !visited.contains(&edge.to) {
                    visited.insert(edge.to.clone());
                    affected.push(edge.to.clone());
                    queue.push_back(edge.to.clone());
                }
            }
        }

        affected
    }

    /// Calculates the depth of the dependency chain.
    fn calculate_dependency_depth(&self, origin: &str, affected: &[String]) -> usize {
        if affected.len() <= 1 {
            return 0;
        }

        let graph = match self.dependency_graph.lock() {
            Ok(g) => g,
            Err(_) => return affected.len().min(5),
        };

        let edges = graph.edges();

        // BFS to find maximum depth from origin
        let mut max_depth = 0;
        let mut visited = HashSet::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();

        queue.push_back((origin.to_string(), 0));
        visited.insert(origin.to_string());

        while let Some((current, depth)) = queue.pop_front() {
            if depth > max_depth {
                max_depth = depth;
            }

            for edge in edges.iter().filter(|e| e.from == current) {
                if !visited.contains(&edge.to) && affected.contains(&edge.to) {
                    visited.insert(edge.to.clone());
                    queue.push_back((edge.to.clone(), depth + 1));
                }
            }
        }

        max_depth
    }

    /// Infers affected operations from the failure class.
    fn infer_affected_operations(&self, failure_class: FailureClass) -> HashSet<AffectedOperation> {
        let mut ops = HashSet::new();
        match failure_class {
            FailureClass::StorageReadFailure => {
                ops.insert(AffectedOperation::Read);
                ops.insert(AffectedOperation::Query);
            }
            FailureClass::StorageWriteFailure => {
                ops.insert(AffectedOperation::Write);
                ops.insert(AffectedOperation::Mutation);
            }
            FailureClass::StorageCorruption => {
                ops.insert(AffectedOperation::All);
            }
            FailureClass::Deadlock => {
                ops.insert(AffectedOperation::Transaction);
                ops.insert(AffectedOperation::Write);
            }
            FailureClass::RaceCondition | FailureClass::LostUpdate => {
                ops.insert(AffectedOperation::Write);
                ops.insert(AffectedOperation::Mutation);
            }
            FailureClass::DataCorruption => {
                ops.insert(AffectedOperation::All);
            }
            FailureClass::NetworkPartition => {
                ops.insert(AffectedOperation::All);
            }
            _ => {
                ops.insert(AffectedOperation::Read);
                ops.insert(AffectedOperation::Write);
            }
        }
        ops
    }

    /// Classifies the overall blast radius based on component count and depth.
    fn classify_blast_radius(&self, component_count: usize, depth: usize) -> TaxonomyBlastRadius {
        match (component_count, depth) {
            (1, 0) => TaxonomyBlastRadius::Local,
            (2..=5, 0..=1) => TaxonomyBlastRadius::Local,
            (2..=5, 2..) => TaxonomyBlastRadius::Subsystem,
            (6..=15, _) => TaxonomyBlastRadius::Subsystem,
            (16..=50, _) => TaxonomyBlastRadius::System,
            _ => TaxonomyBlastRadius::Global,
        }
    }

    /// Checks if any critical components are affected.
    fn has_critical_components(&self, components: &[String]) -> bool {
        let graph = match self.dependency_graph.lock() {
            Ok(g) => g,
            Err(_) => return false,
        };

        for component in components {
            if let Some(node) = graph.get_node(component) {
                if node.criticality == Criticality::Critical
                    || node.criticality == Criticality::High
                {
                    return true;
                }
            }
        }
        false
    }

    /// Checks if any affected components have fallback paths.
    fn has_fallback_paths(&self, components: &[String]) -> bool {
        let graph = match self.dependency_graph.lock() {
            Ok(g) => g,
            Err(_) => return false,
        };

        for component in components {
            if let Some(node) = graph.get_node(component) {
                if node.fallback.is_some() {
                    return true;
                }
            }
        }
        false
    }

    /// Selects the appropriate containment strategy.
    fn select_strategy(
        &self,
        failure: &FailureEvent,
        blast_radius: &BlastRadiusInfo,
    ) -> ContainmentStrategy {
        let urgency = blast_radius.containment_urgency();
        let has_critical = blast_radius.critical_components_affected;

        // High urgency + critical components = emergency
        if urgency > 0.8 && has_critical {
            return ContainmentStrategy::EmergencyReadOnly;
        }

        // Use default strategy from failure class, but upgrade if needed
        let default_strategy = failure.failure_class.default_containment();

        match (failure.failure_class, blast_radius.classification) {
            // Data corruption always needs rollback
            (FailureClass::DataCorruption, _) => ContainmentStrategy::Rollback,

            // Storage corruption is catastrophic
            (FailureClass::StorageCorruption, _) => ContainmentStrategy::Rollback,

            // Split brain needs quarantine
            (FailureClass::SplitBrain, _) => ContainmentStrategy::Quarantine,

            // Network partition with wide blast = isolate
            (FailureClass::NetworkPartition, TaxonomyBlastRadius::System | TaxonomyBlastRadius::Global) => {
                ContainmentStrategy::Isolate {
                    quarantine_reads: false,
                }
            }

            // Large blast radius = more aggressive containment
            (_, TaxonomyBlastRadius::System | TaxonomyBlastRadius::Global) => {
                if urgency > 0.6 {
                    ContainmentStrategy::EmergencyReadOnly
                } else {
                    ContainmentStrategy::Quarantine
                }
            }

            // Small blast radius = default strategy is fine
            _ => default_strategy,
        }
    }

    /// Generates quarantine actions for the failure.
    fn generate_quarantine_actions(
        &self,
        failure: &FailureEvent,
        blast_radius: &BlastRadiusInfo,
    ) -> Vec<QuarantineAction> {
        let mut actions = Vec::new();

        // Always quarantine the origin component for severe failures
        let should_quarantine_origin = matches!(
            failure.failure_class,
            FailureClass::DataCorruption
                | FailureClass::StorageCorruption
                | FailureClass::SplitBrain
                | FailureClass::InconsistentState
                | FailureClass::AuthorizationViolation
        );

        if should_quarantine_origin {
            actions.push(QuarantineAction {
                component: failure.origin_component.clone(),
                quarantine_reads: false,
                quarantine_writes: true,
                reason: format!("Failure class: {:?}", failure.failure_class),
            });
        }

        // For large blast radius, quarantine downstream components
        if blast_radius.classification == TaxonomyBlastRadius::System
            || blast_radius.classification == TaxonomyBlastRadius::Global
        {
            for component in &blast_radius.affected_components {
                if component != &failure.origin_component {
                    actions.push(QuarantineAction {
                        component: component.clone(),
                        quarantine_reads: blast_radius.containment_urgency() > 0.7,
                        quarantine_writes: true,
                        reason: "Downstream blast radius containment".to_string(),
                    });
                }
            }
        }

        actions
    }

    /// Determines the fallback path.
    fn determine_fallback_path(&self, blast_radius: &BlastRadiusInfo) -> Option<String> {
        if !blast_radius.has_fallback_paths {
            return None;
        }

        let graph = match self.dependency_graph.lock() {
            Ok(g) => g,
            Err(_) => return None,
        };

        // Find the first affected component with a fallback
        for component in &blast_radius.affected_components {
            if let Some(node) = graph.get_node(component) {
                if let Some(ref fallback) = node.fallback {
                    return Some(fallback.clone());
                }
            }
        }

        None
    }

    /// Determines if emergency read-only mode is needed.
    fn requires_emergency_read_only(
        &self,
        failure: &FailureEvent,
        blast_radius: &BlastRadiusInfo,
    ) -> bool {
        // Always for data corruption / storage corruption
        matches!(
            failure.failure_class,
            FailureClass::DataCorruption
                | FailureClass::StorageCorruption
                | FailureClass::SplitBrain
        ) ||
        // For high urgency with critical components
        (blast_radius.containment_urgency() > 0.8 && blast_radius.critical_components_affected) ||
        // For system-wide blast radius with write operations
        (matches!(blast_radius.classification, TaxonomyBlastRadius::System | TaxonomyBlastRadius::Global)
            && blast_radius.affected_operations.contains(&AffectedOperation::Write))
    }

    /// Calculates containment plan priority (1 = highest).
    fn calculate_priority(&self, failure: &FailureEvent, blast_radius: &BlastRadiusInfo) -> u32 {
        let urgency = blast_radius.containment_urgency();
        let severity_weight = match failure.failure_class.default_severity() {
            super::taxonomy::FailureSeverity::Catastrophic => 1,
            super::taxonomy::FailureSeverity::Critical => 2,
            super::taxonomy::FailureSeverity::Error => 3,
            super::taxonomy::FailureSeverity::Warning => 4,
            super::taxonomy::FailureSeverity::Info => 5,
        };

        // Scale urgency to priority (higher urgency = lower number = higher priority)
        let urgency_priority = if urgency > 0.8 {
            1
        } else if urgency > 0.6 {
            2
        } else if urgency > 0.4 {
            3
        } else {
            4
        };

        severity_weight.min(urgency_priority)
    }

    /// Estimates the time to contain in milliseconds.
    fn estimate_containment_time(
        &self,
        strategy: &ContainmentStrategy,
        blast_radius: &BlastRadiusInfo,
    ) -> u64 {
        let base_time = match strategy {
            ContainmentStrategy::Retry { .. } => 100,
            ContainmentStrategy::Reject => 10,
            ContainmentStrategy::Quarantine => 500,
            ContainmentStrategy::Rollback => 2_000,
            ContainmentStrategy::Degrade { .. } => 300,
            ContainmentStrategy::LoadShed { .. } => 100,
            ContainmentStrategy::Throttle { .. } => 200,
            ContainmentStrategy::Fallback { .. } => 500,
            ContainmentStrategy::Serialize => 1_000,
            ContainmentStrategy::ForceRelease => 500,
            ContainmentStrategy::Refresh => 1_000,
            ContainmentStrategy::Queue => 200,
            ContainmentStrategy::RestartComponent { .. } => 5_000,
            ContainmentStrategy::Isolate { .. } => 500,
            ContainmentStrategy::EmergencyReadOnly => 100,
            ContainmentStrategy::Halt => 10,
        };

        // Scale by number of affected components
        let component_scale = (blast_radius.component_count as f64).sqrt();
        (base_time as f64 * component_scale) as u64
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::dependency_graph::{
        DependencyNode, GraphEdge, ComponentType, EdgeType, Criticality, TrustLevel,
        HealthStatus, ResourceBudget, FailureMode,
    };

    fn make_test_graph() -> DependencyGraph {
        let graph = DependencyGraph::new();

        let components = vec![
            ("app", ComponentType::Application, Criticality::Critical),
            ("auth", ComponentType::Service, Criticality::Critical),
            ("memory_mgr", ComponentType::Service, Criticality::High),
            ("truth_engine", ComponentType::Service, Criticality::High),
            ("retrieval", ComponentType::Service, Criticality::Medium),
            ("storage_hot", ComponentType::Store, Criticality::High),
            ("storage_warm", ComponentType::Store, Criticality::Medium),
            ("storage_cold", ComponentType::Store, Criticality::Low),
            ("vector_db", ComponentType::Store, Criticality::Medium),
            ("graph_db", ComponentType::Store, Criticality::Medium),
        ];

        for (name, comp_type, criticality) in components {
            let mut node = DependencyNode::new(name, name, comp_type, criticality);
            node.health = HealthStatus::healthy();
            node.trust_level = TrustLevel::High;
            node.resource_budget = ResourceBudget::unlimited();
            node.failure_modes = vec![FailureMode::Unavailable];

            // Set fallback for storage_hot
            if name == "storage_hot" {
                node.fallback = Some("storage_warm".to_string());
            }

            graph.add_node(node).unwrap();
        }

        let edges = vec![
            ("app", "auth"),
            ("app", "memory_mgr"),
            ("memory_mgr", "truth_engine"),
            ("memory_mgr", "retrieval"),
            ("truth_engine", "storage_hot"),
            ("retrieval", "vector_db"),
            ("retrieval", "graph_db"),
            ("storage_hot", "storage_warm"),
            ("storage_warm", "storage_cold"),
        ];

        for (from, to) in edges {
            let mut edge = GraphEdge::new(from, to, EdgeType::DependsOn, 0.8);
            edge.latency_ms = 10.0;
            edge.critical_path = true;
            graph.add_edge(edge).unwrap();
        }

        graph
    }

    #[test]
    fn test_governor_creation() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);
        let stats = governor.stats();
        assert_eq!(stats.plans_generated, 0);
    }

    #[test]
    fn test_simple_failure_blast_radius() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let failure = FailureEvent::new("FAIL-001", FailureClass::Timeout, "retrieval");

        let plan = governor.calculate_containment(&failure);
        assert_eq!(plan.failure_id, "FAIL-001");
        assert!(plan.blast_radius.component_count >= 1);
        assert!(plan.blast_radius.affected_components.contains(&"retrieval".to_string()));
    }

    #[test]
    fn test_data_corruption_rollback() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let failure = FailureEvent::new(
            "FAIL-002",
            FailureClass::DataCorruption,
            "storage_hot",
        )
        .with_data_scope(DataScope::Persistent);

        let plan = governor.calculate_containment(&failure);
        assert_eq!(plan.strategy, ContainmentStrategy::Rollback);
        assert!(plan.emergency_read_only);
        assert!(!plan.quarantine_actions.is_empty());
    }

    #[test]
    fn test_transient_failure_simple() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let failure = FailureEvent::new("FAIL-003", FailureClass::Transient, "retrieval");

        let plan = governor.calculate_containment(&failure);
        // Transient on a leaf component should have small blast radius
        assert!(plan.blast_radius.component_count <= 3);
        assert!(!plan.emergency_read_only);
    }

    #[test]
    fn test_network_partition_wide_blast() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let failure = FailureEvent::new("FAIL-004", FailureClass::NetworkPartition, "app");

        let plan = governor.calculate_containment(&failure);
        // Network partition from app should affect many components
        assert!(plan.blast_radius.component_count > 3);
    }

    #[test]
    fn test_split_brain_quarantine() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let failure = FailureEvent::new("FAIL-005", FailureClass::SplitBrain, "storage_hot");

        let plan = governor.calculate_containment(&failure);
        assert_eq!(plan.strategy, ContainmentStrategy::Quarantine);
        assert!(plan.emergency_read_only);
    }

    #[test]
    fn test_critical_component_increases_urgency() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let failure = FailureEvent::new("FAIL-006", FailureClass::Timeout, "auth");

        let plan = governor.calculate_containment(&failure);
        // auth is critical, so urgency should be non-trivial
        assert!(plan.blast_radius.containment_urgency() > 0.0);
    }

    #[test]
    fn test_quarantine_actions_generated() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let failure = FailureEvent::new(
            "FAIL-007",
            FailureClass::InconsistentState,
            "truth_engine",
        );

        let plan = governor.calculate_containment(&failure);
        assert!(!plan.quarantine_actions.is_empty());
        // Origin component should be quarantined for writes
        let origin_action = plan
            .quarantine_actions
            .iter()
            .find(|a| a.component == "truth_engine");
        assert!(origin_action.is_some());
        assert!(origin_action.unwrap().quarantine_writes);
    }

    #[test]
    fn test_fallback_path_detected() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        // Failure at storage_hot which has fallback to storage_warm
        let failure =
            FailureEvent::new("FAIL-008", FailureClass::StorageWriteFailure, "storage_hot");

        let plan = governor.calculate_containment(&failure);
        assert!(plan.blast_radius.has_fallback_paths);
        assert_eq!(plan.fallback_path, Some("storage_warm".to_string()));
    }

    #[test]
    fn test_priority_calculation() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        // Catastrophic failure should have high priority
        let failure = FailureEvent::new("FAIL-009", FailureClass::DataCorruption, "storage_hot");
        let plan = governor.calculate_containment(&failure);
        assert!(plan.priority <= 2);

        // Info-level failure should have lower priority
        let failure = FailureEvent::new("FAIL-010", FailureClass::HighLatency, "retrieval");
        let plan = governor.calculate_containment(&failure);
        assert!(plan.priority >= 3);
    }

    #[test]
    fn test_containment_time_estimation() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let failure = FailureEvent::new("FAIL-011", FailureClass::Timeout, "retrieval");
        let plan = governor.calculate_containment(&failure);
        assert!(plan.estimated_containment_time_ms > 0);

        let failure = FailureEvent::new("FAIL-012", FailureClass::StorageCorruption, "app");
        let plan = governor.calculate_containment(&failure);
        // Storage corruption on app should take longer
        assert!(plan.estimated_containment_time_ms > 100);
    }

    #[test]
    fn test_stats_updated() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let f1 = FailureEvent::new("F1", FailureClass::Timeout, "retrieval");
        governor.calculate_containment(&f1);

        let f2 = FailureEvent::new("F2", FailureClass::DataCorruption, "storage_hot");
        governor.calculate_containment(&f2);

        let stats = governor.stats();
        assert_eq!(stats.plans_generated, 2);
        assert!(stats.avg_containment_urgency > 0.0);
    }

    #[test]
    fn test_blast_radius_urgency_score() {
        let info = BlastRadiusInfo {
            affected_components: vec!["a".into(), "b".into(), "c".into()],
            data_scope: DataScope::Persistent,
            affected_operations: HashSet::new(),
            dependency_depth: 2,
            mutation_scope: MutationScope::Local,
            classification: TaxonomyBlastRadius::Subsystem,
            component_count: 3,
            critical_components_affected: false,
            has_fallback_paths: false,
        };

        let urgency = info.containment_urgency();
        assert!(urgency > 0.0 && urgency <= 1.0);
    }

    #[test]
    fn test_data_scope_urgency() {
        assert_eq!(DataScope::None.urgency_factor(), 0.0);
        assert!(
            DataScope::InMemory.urgency_factor() < DataScope::Persistent.urgency_factor()
        );
        assert!(
            DataScope::Persistent.urgency_factor() < DataScope::Global.urgency_factor()
        );
    }

    #[test]
    fn test_mutation_scope_urgency() {
        assert_eq!(MutationScope::None.urgency_factor(), 0.0);
        assert!(
            MutationScope::Local.urgency_factor()
                < MutationScope::CrossComponent.urgency_factor()
        );
        assert!(
            MutationScope::CrossComponent.urgency_factor()
                < MutationScope::SystemWide.urgency_factor()
        );
    }

    #[test]
    fn test_failure_event_builder() {
        let failure = FailureEvent::new("F-1", FailureClass::Timeout, "comp")
            .with_operations(vec![AffectedOperation::Read])
            .with_data_scope(DataScope::InMemory)
            .with_mutation_scope(MutationScope::Local)
            .with_context("key", "value");

        assert_eq!(failure.data_scope, DataScope::InMemory);
        assert_eq!(failure.context.get("key").unwrap(), "value");
    }

    #[test]
    fn test_containment_plan_summary() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let failure = FailureEvent::new("F-SUM", FailureClass::Timeout, "retrieval");
        let plan = governor.calculate_containment(&failure);

        let summary = plan.summary();
        assert!(summary.contains("F-SUM"));
    }

    #[test]
    fn test_no_over_containment_for_transient() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let failure = FailureEvent::new("F-OC", FailureClass::Transient, "storage_cold");

        let plan = governor.calculate_containment(&failure);
        // Transient failure on a low-criticality component should NOT trigger emergency read-only
        assert!(!plan.emergency_read_only);
        assert!(plan.quarantine_actions.is_empty());
    }

    #[test]
    fn test_unknown_failure_quarantine() {
        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);

        let failure = FailureEvent::new("F-UN", FailureClass::Unknown, "memory_mgr");

        let plan = governor.calculate_containment(&failure);
        // Unknown failures should be quarantined
        assert_eq!(plan.strategy, ContainmentStrategy::Quarantine);
    }

    #[test]
    fn test_cross_thread_safety() {
        use std::sync::Arc;
        use std::thread;

        let graph = make_test_graph();
        let governor = BlastRadiusGovernor::new(graph);
        let governor = Arc::new(governor);

        let handles: Vec<_> = (0..4)
            .map(|i| {
                let gov = governor.clone();
                thread::spawn(move || {
                    let failure = FailureEvent::new(
                        format!("F-THREAD-{}", i),
                        FailureClass::Timeout,
                        "retrieval",
                    );
                    let plan = gov.calculate_containment(&failure);
                    assert!(!plan.failure_id.is_empty());
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }

        let stats = governor.stats();
        assert_eq!(stats.plans_generated, 4);
    }

    #[test]
    fn test_affected_operation_display() {
        assert_eq!(format!("{}", AffectedOperation::Read), "READ");
        assert_eq!(format!("{}", AffectedOperation::All), "ALL");
    }

    #[test]
    fn test_quarantine_action_display() {
        let action = QuarantineAction {
            component: "test".into(),
            quarantine_reads: true,
            quarantine_writes: false,
            reason: "test reason".into(),
        };
        let display = format!("{}", action);
        assert!(display.contains("test"));
        assert!(display.contains("reads=true"));
    }
}
