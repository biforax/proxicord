//! Fault Coverage Matrix
//!
//! Ensures comprehensive failure coverage across all failure types,
//! subsystems, operations, states, dependencies, and recovery paths.
//!
//! The coverage matrix tracks which failure combinations have been tested
//! and generates test cases for uncovered gaps.
//!
//! # Coverage Dimensions
//!
//! - **Failure types** (18 categories from taxonomy)
//! - **Subsystems** (core engines, storage, protocols)
//! - **Operations** (read, write, delete, query, mutate)
//! - **States** (all SafetyState variants)
//! - **Dependencies** (upstream, downstream, peer, external)
//! - **Recovery paths** (retry, rollback, quarantine, degrade)

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

// ============================================================================
// Core Types
// ============================================================================

/// Failure types that can affect the system
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FailureType {
    Transient,
    ResourceExhaustion,
    ResourceContention,
    ResourceLeak,
    Latency,
    Correctness,
    Integrity,
    Consistency,
    Concurrency,
    Security,
    Protocol,
    Schema,
    Data,
    Storage,
    Network,
    Clock,
    Configuration,
    Unknown,
}

impl FailureType {
    /// All failure types
    pub fn all() -> &'static [FailureType] {
        &[
            FailureType::Transient,
            FailureType::ResourceExhaustion,
            FailureType::ResourceContention,
            FailureType::ResourceLeak,
            FailureType::Latency,
            FailureType::Correctness,
            FailureType::Integrity,
            FailureType::Consistency,
            FailureType::Concurrency,
            FailureType::Security,
            FailureType::Protocol,
            FailureType::Schema,
            FailureType::Data,
            FailureType::Storage,
            FailureType::Network,
            FailureType::Clock,
            FailureType::Configuration,
            FailureType::Unknown,
        ]
    }

    /// Get the default severity for this failure type
    pub fn default_severity(&self) -> FailureSeverity {
        match self {
            FailureType::Transient => FailureSeverity::Low,
            FailureType::ResourceExhaustion => FailureSeverity::High,
            FailureType::ResourceContention => FailureSeverity::Medium,
            FailureType::ResourceLeak => FailureSeverity::High,
            FailureType::Latency => FailureSeverity::Medium,
            FailureType::Correctness => FailureSeverity::Critical,
            FailureType::Integrity => FailureSeverity::Critical,
            FailureType::Consistency => FailureSeverity::High,
            FailureType::Concurrency => FailureSeverity::High,
            FailureType::Security => FailureSeverity::Critical,
            FailureType::Protocol => FailureSeverity::Medium,
            FailureType::Schema => FailureSeverity::High,
            FailureType::Data => FailureSeverity::Critical,
            FailureType::Storage => FailureSeverity::High,
            FailureType::Network => FailureSeverity::Medium,
            FailureType::Clock => FailureSeverity::Medium,
            FailureType::Configuration => FailureSeverity::High,
            FailureType::Unknown => FailureSeverity::Critical,
        }
    }

    /// Get the subsystems affected by this failure type
    pub fn affected_subsystems(&self) -> &'static [Subsystem] {
        match self {
            FailureType::Transient => &[
                Subsystem::MemoryManager,
                Subsystem::Retrieval,
                Subsystem::Network,
            ],
            FailureType::ResourceExhaustion => &[
                Subsystem::MemoryManager,
                Subsystem::Storage,
                Subsystem::Retrieval,
            ],
            FailureType::ResourceContention => &[Subsystem::Concurrency, Subsystem::MemoryManager],
            FailureType::ResourceLeak => &[Subsystem::MemoryManager, Subsystem::Storage],
            FailureType::Latency => &[Subsystem::Retrieval, Subsystem::Network, Subsystem::Storage],
            FailureType::Correctness => &[
                Subsystem::TruthEngine,
                Subsystem::Retrieval,
                Subsystem::Consolidation,
            ],
            FailureType::Integrity => &[
                Subsystem::Storage,
                Subsystem::TruthEngine,
                Subsystem::Integrity,
            ],
            FailureType::Consistency => &[
                Subsystem::TruthEngine,
                Subsystem::Consolidation,
                Subsystem::Storage,
            ],
            FailureType::Concurrency => &[
                Subsystem::Concurrency,
                Subsystem::MemoryManager,
                Subsystem::Storage,
            ],
            FailureType::Security => &[
                Subsystem::Auth,
                Subsystem::Network,
                Subsystem::MemoryManager,
            ],
            FailureType::Protocol => &[Subsystem::Network, Subsystem::Protocol, Subsystem::Storage],
            FailureType::Schema => &[
                Subsystem::Storage,
                Subsystem::Protocol,
                Subsystem::TruthEngine,
            ],
            FailureType::Data => &[
                Subsystem::Storage,
                Subsystem::TruthEngine,
                Subsystem::MemoryManager,
            ],
            FailureType::Storage => &[Subsystem::Storage, Subsystem::Snapshot, Subsystem::Archive],
            FailureType::Network => &[
                Subsystem::Network,
                Subsystem::Protocol,
                Subsystem::Retrieval,
            ],
            FailureType::Clock => &[
                Subsystem::Temporal,
                Subsystem::Snapshot,
                Subsystem::Consolidation,
            ],
            FailureType::Configuration => &[
                Subsystem::Configuration,
                Subsystem::Deployment,
                Subsystem::Protocol,
            ],
            FailureType::Unknown => &[
                Subsystem::MemoryManager,
                Subsystem::Storage,
                Subsystem::Network,
                Subsystem::Retrieval,
                Subsystem::TruthEngine,
            ],
        }
    }
}

impl fmt::Display for FailureType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FailureType::Transient => write!(f, "Transient"),
            FailureType::ResourceExhaustion => write!(f, "ResourceExhaustion"),
            FailureType::ResourceContention => write!(f, "ResourceContention"),
            FailureType::ResourceLeak => write!(f, "ResourceLeak"),
            FailureType::Latency => write!(f, "Latency"),
            FailureType::Correctness => write!(f, "Correctness"),
            FailureType::Integrity => write!(f, "Integrity"),
            FailureType::Consistency => write!(f, "Consistency"),
            FailureType::Concurrency => write!(f, "Concurrency"),
            FailureType::Security => write!(f, "Security"),
            FailureType::Protocol => write!(f, "Protocol"),
            FailureType::Schema => write!(f, "Schema"),
            FailureType::Data => write!(f, "Data"),
            FailureType::Storage => write!(f, "Storage"),
            FailureType::Network => write!(f, "Network"),
            FailureType::Clock => write!(f, "Clock"),
            FailureType::Configuration => write!(f, "Configuration"),
            FailureType::Unknown => write!(f, "Unknown"),
        }
    }
}

/// Severity levels for failures
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FailureSeverity {
    Low,
    Medium,
    High,
    Critical,
}

impl fmt::Display for FailureSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FailureSeverity::Low => write!(f, "Low"),
            FailureSeverity::Medium => write!(f, "Medium"),
            FailureSeverity::High => write!(f, "High"),
            FailureSeverity::Critical => write!(f, "Critical"),
        }
    }
}

/// Subsystems in the architecture
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Subsystem {
    MemoryManager,
    TruthEngine,
    Retrieval,
    Consolidation,
    Temporal,
    Storage,
    Snapshot,
    Archive,
    Network,
    Protocol,
    Auth,
    Configuration,
    Deployment,
    Concurrency,
    Integrity,
}

impl Subsystem {
    /// All subsystems
    pub fn all() -> &'static [Subsystem] {
        &[
            Subsystem::MemoryManager,
            Subsystem::TruthEngine,
            Subsystem::Retrieval,
            Subsystem::Consolidation,
            Subsystem::Temporal,
            Subsystem::Storage,
            Subsystem::Snapshot,
            Subsystem::Archive,
            Subsystem::Network,
            Subsystem::Protocol,
            Subsystem::Auth,
            Subsystem::Configuration,
            Subsystem::Deployment,
            Subsystem::Concurrency,
            Subsystem::Integrity,
        ]
    }
}

impl fmt::Display for Subsystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Subsystem::MemoryManager => write!(f, "MemoryManager"),
            Subsystem::TruthEngine => write!(f, "TruthEngine"),
            Subsystem::Retrieval => write!(f, "Retrieval"),
            Subsystem::Consolidation => write!(f, "Consolidation"),
            Subsystem::Temporal => write!(f, "Temporal"),
            Subsystem::Storage => write!(f, "Storage"),
            Subsystem::Snapshot => write!(f, "Snapshot"),
            Subsystem::Archive => write!(f, "Archive"),
            Subsystem::Network => write!(f, "Network"),
            Subsystem::Protocol => write!(f, "Protocol"),
            Subsystem::Auth => write!(f, "Auth"),
            Subsystem::Configuration => write!(f, "Configuration"),
            Subsystem::Deployment => write!(f, "Deployment"),
            Subsystem::Concurrency => write!(f, "Concurrency"),
            Subsystem::Integrity => write!(f, "Integrity"),
        }
    }
}

/// Operations that can be performed
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Operation {
    Read,
    Write,
    Delete,
    Query,
    Mutate,
    Consolidate,
    Snapshot,
    Restore,
    Verify,
}

impl Operation {
    /// All operations
    pub fn all() -> &'static [Operation] {
        &[
            Operation::Read,
            Operation::Write,
            Operation::Delete,
            Operation::Query,
            Operation::Mutate,
            Operation::Consolidate,
            Operation::Snapshot,
            Operation::Restore,
            Operation::Verify,
        ]
    }
}

impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Operation::Read => write!(f, "Read"),
            Operation::Write => write!(f, "Write"),
            Operation::Delete => write!(f, "Delete"),
            Operation::Query => write!(f, "Query"),
            Operation::Mutate => write!(f, "Mutate"),
            Operation::Consolidate => write!(f, "Consolidate"),
            Operation::Snapshot => write!(f, "Snapshot"),
            Operation::Restore => write!(f, "Restore"),
            Operation::Verify => write!(f, "Verify"),
        }
    }
}

/// Safety states in the system
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SafetyState {
    Normal,
    Degraded,
    Suspected,
    Protective,
    Containing,
    Quarantined,
    EmergencyReadOnly,
    Recovering,
    Probation,
    Verified,
    Failed,
    Unknown,
}

impl SafetyState {
    /// All safety states
    pub fn all() -> &'static [SafetyState] {
        &[
            SafetyState::Normal,
            SafetyState::Degraded,
            SafetyState::Suspected,
            SafetyState::Protective,
            SafetyState::Containing,
            SafetyState::Quarantined,
            SafetyState::EmergencyReadOnly,
            SafetyState::Recovering,
            SafetyState::Probation,
            SafetyState::Verified,
            SafetyState::Failed,
            SafetyState::Unknown,
        ]
    }
}

impl fmt::Display for SafetyState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SafetyState::Normal => write!(f, "Normal"),
            SafetyState::Degraded => write!(f, "Degraded"),
            SafetyState::Suspected => write!(f, "Suspected"),
            SafetyState::Protective => write!(f, "Protective"),
            SafetyState::Containing => write!(f, "Containing"),
            SafetyState::Quarantined => write!(f, "Quarantined"),
            SafetyState::EmergencyReadOnly => write!(f, "EmergencyReadOnly"),
            SafetyState::Recovering => write!(f, "Recovering"),
            SafetyState::Probation => write!(f, "Probation"),
            SafetyState::Verified => write!(f, "Verified"),
            SafetyState::Failed => write!(f, "Failed"),
            SafetyState::Unknown => write!(f, "Unknown"),
        }
    }
}

/// Dependency types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DependencyType {
    Upstream,
    Downstream,
    Peer,
    External,
}

impl DependencyType {
    pub fn all() -> &'static [DependencyType] {
        &[
            DependencyType::Upstream,
            DependencyType::Downstream,
            DependencyType::Peer,
            DependencyType::External,
        ]
    }
}

impl fmt::Display for DependencyType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DependencyType::Upstream => write!(f, "Upstream"),
            DependencyType::Downstream => write!(f, "Downstream"),
            DependencyType::Peer => write!(f, "Peer"),
            DependencyType::External => write!(f, "External"),
        }
    }
}

/// Recovery paths
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RecoveryPath {
    Retry,
    Rollback,
    Quarantine,
    Degrade,
    Fallback,
    Reboot,
    Manual,
}

impl RecoveryPath {
    pub fn all() -> &'static [RecoveryPath] {
        &[
            RecoveryPath::Retry,
            RecoveryPath::Rollback,
            RecoveryPath::Quarantine,
            RecoveryPath::Degrade,
            RecoveryPath::Fallback,
            RecoveryPath::Reboot,
            RecoveryPath::Manual,
        ]
    }
}

impl fmt::Display for RecoveryPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecoveryPath::Retry => write!(f, "Retry"),
            RecoveryPath::Rollback => write!(f, "Rollback"),
            RecoveryPath::Quarantine => write!(f, "Quarantine"),
            RecoveryPath::Degrade => write!(f, "Degrade"),
            RecoveryPath::Fallback => write!(f, "Fallback"),
            RecoveryPath::Reboot => write!(f, "Reboot"),
            RecoveryPath::Manual => write!(f, "Manual"),
        }
    }
}

// ============================================================================
// Coverage Cell
// ============================================================================

/// A single cell in the coverage matrix
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageCell {
    pub failure_type: FailureType,
    pub subsystem: Subsystem,
    pub operation: Operation,
    pub state: SafetyState,
    pub dependency: DependencyType,
    pub recovery: RecoveryPath,
    pub status: CoverageStatus,
    pub test_count: u64,
    pub last_tested: Option<u64>, // timestamp in seconds
    pub notes: String,
}

/// Status of a coverage cell
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoverageStatus {
    /// Not yet tested
    Uncovered,
    /// Partially tested (some scenarios covered)
    Partial,
    /// Fully tested (all scenarios covered)
    Covered,
    /// Marked as not applicable
    NotApplicable,
    /// Has a known issue (tracked)
    KnownIssue,
}

impl fmt::Display for CoverageStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoverageStatus::Uncovered => write!(f, "Uncovered"),
            CoverageStatus::Partial => write!(f, "Partial"),
            CoverageStatus::Covered => write!(f, "Covered"),
            CoverageStatus::NotApplicable => write!(f, "N/A"),
            CoverageStatus::KnownIssue => write!(f, "KnownIssue"),
        }
    }
}

impl CoverageCell {
    /// Create a new uncovered cell
    pub fn new(
        failure_type: FailureType,
        subsystem: Subsystem,
        operation: Operation,
        state: SafetyState,
        dependency: DependencyType,
        recovery: RecoveryPath,
    ) -> Self {
        Self {
            failure_type,
            subsystem,
            operation,
            state,
            dependency,
            recovery,
            status: CoverageStatus::Uncovered,
            test_count: 0,
            last_tested: None,
            notes: String::new(),
        }
    }

    /// Mark as tested
    pub fn mark_tested(&mut self, timestamp: u64) {
        self.test_count += 1;
        self.last_tested = Some(timestamp);
        match self.status {
            CoverageStatus::Uncovered | CoverageStatus::KnownIssue => {
                self.status = CoverageStatus::Partial;
            }
            CoverageStatus::Partial => {
                // Promote to Covered after 3 successful tests
                if self.test_count >= 3 {
                    self.status = CoverageStatus::Covered;
                }
            }
            CoverageStatus::Covered => {}
            CoverageStatus::NotApplicable => {}
        }
    }

    /// Mark as not applicable
    pub fn mark_not_applicable(&mut self, reason: &str) {
        self.status = CoverageStatus::NotApplicable;
        self.notes = reason.to_string();
    }

    /// Mark as known issue
    pub fn mark_known_issue(&mut self, description: &str) {
        self.status = CoverageStatus::KnownIssue;
        self.notes = description.to_string();
    }

    /// Check if this cell is covered
    pub fn is_covered(&self) -> bool {
        self.status == CoverageStatus::Covered
    }

    /// Check if this cell needs testing
    pub fn needs_testing(&self) -> bool {
        matches!(
            self.status,
            CoverageStatus::Uncovered | CoverageStatus::Partial
        )
    }
}

impl fmt::Display for CoverageCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {} / {} / {} / {} / {} / {} (tests: {})",
            self.status,
            self.failure_type,
            self.subsystem,
            self.operation,
            self.state,
            self.dependency,
            self.recovery,
            self.test_count,
        )
    }
}

// ============================================================================
// Coverage Matrix
// ============================================================================

/// The complete coverage matrix
pub struct CoverageMatrix {
    cells: HashMap<CoverageKey, CoverageCell>,
    total_tested: AtomicU64,
    total_uncovered: AtomicU64,
}

/// Key for looking up cells in the matrix
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CoverageKey {
    pub failure_type: FailureType,
    pub subsystem: Subsystem,
    pub operation: Operation,
    pub state: SafetyState,
    pub dependency: DependencyType,
    pub recovery: RecoveryPath,
}

impl CoverageKey {
    pub fn new(
        failure_type: FailureType,
        subsystem: Subsystem,
        operation: Operation,
        state: SafetyState,
        dependency: DependencyType,
        recovery: RecoveryPath,
    ) -> Self {
        Self {
            failure_type,
            subsystem,
            operation,
            state,
            dependency,
            recovery,
        }
    }
}

impl CoverageMatrix {
    /// Create a new coverage matrix with all cells initialized
    pub fn new() -> Self {
        let mut cells = HashMap::new();

        for &ft in FailureType::all() {
            for &sub in ft.affected_subsystems() {
                for &op in Operation::all() {
                    for &state in SafetyState::all() {
                        for &dep in DependencyType::all() {
                            for &rec in RecoveryPath::all() {
                                let key = CoverageKey::new(ft, sub, op, state, dep, rec);
                                let cell = CoverageCell::new(ft, sub, op, state, dep, rec);
                                cells.insert(key, cell);
                            }
                        }
                    }
                }
            }
        }

        let total = cells.len() as u64;
        Self {
            cells,
            total_tested: AtomicU64::new(0),
            total_uncovered: AtomicU64::new(total),
        }
    }

    /// Get the number of cells in the matrix
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Get a cell by key
    pub fn get_cell(&self, key: &CoverageKey) -> Option<&CoverageCell> {
        self.cells.get(key)
    }

    /// Get a mutable cell by key
    pub fn get_cell_mut(&mut self, key: &CoverageKey) -> Option<&mut CoverageCell> {
        self.cells.get_mut(key)
    }

    /// Mark a cell as tested
    pub fn mark_tested(&mut self, key: &CoverageKey, timestamp: u64) {
        if let Some(cell) = self.cells.get_mut(key) {
            let was_uncovered = cell.status == CoverageStatus::Uncovered;
            cell.mark_tested(timestamp);
            self.total_tested.fetch_add(1, Ordering::SeqCst);
            if was_uncovered {
                self.total_uncovered.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }

    /// Mark a cell as not applicable
    pub fn mark_not_applicable(&mut self, key: &CoverageKey, reason: &str) {
        if let Some(cell) = self.cells.get_mut(key) {
            cell.mark_not_applicable(reason);
        }
    }

    /// Mark a cell as known issue
    pub fn mark_known_issue(&mut self, key: &CoverageKey, description: &str) {
        if let Some(cell) = self.cells.get_mut(key) {
            cell.mark_known_issue(description);
        }
    }

    /// Get overall coverage statistics
    pub fn stats(&self) -> CoverageStats {
        let mut covered = 0;
        let mut partial = 0;
        let mut uncovered = 0;
        let mut not_applicable = 0;
        let mut known_issue = 0;
        let mut total_tests = 0u64;

        let mut by_failure_type: HashMap<FailureType, usize> = HashMap::new();
        let mut by_failure_type_covered: HashMap<FailureType, usize> = HashMap::new();
        let mut by_subsystem: HashMap<Subsystem, usize> = HashMap::new();
        let mut by_subsystem_covered: HashMap<Subsystem, usize> = HashMap::new();

        for cell in self.cells.values() {
            match cell.status {
                CoverageStatus::Covered => covered += 1,
                CoverageStatus::Partial => partial += 1,
                CoverageStatus::Uncovered => uncovered += 1,
                CoverageStatus::NotApplicable => not_applicable += 1,
                CoverageStatus::KnownIssue => known_issue += 1,
            }
            total_tests += cell.test_count;

            *by_failure_type.entry(cell.failure_type).or_insert(0) += 1;
            if cell.status == CoverageStatus::Covered {
                *by_failure_type_covered
                    .entry(cell.failure_type)
                    .or_insert(0) += 1;
            }

            *by_subsystem.entry(cell.subsystem).or_insert(0) += 1;
            if cell.status == CoverageStatus::Covered {
                *by_subsystem_covered.entry(cell.subsystem).or_insert(0) += 1;
            }
        }

        let total_applicable = covered + partial + uncovered;

        CoverageStats {
            total_cells: self.cells.len(),
            covered,
            partial,
            uncovered,
            not_applicable,
            known_issue,
            total_tests,
            coverage_percentage: if total_applicable > 0 {
                ((covered + partial) as f64 / total_applicable as f64) * 100.0
            } else {
                100.0
            },
            by_failure_type,
            by_failure_type_covered,
            by_subsystem,
            by_subsystem_covered,
        }
    }

    /// Get all uncovered cells
    pub fn uncovered_cells(&self) -> Vec<&CoverageCell> {
        self.cells
            .values()
            .filter(|c| c.status == CoverageStatus::Uncovered)
            .collect()
    }

    /// Get all partially covered cells
    pub fn partial_cells(&self) -> Vec<&CoverageCell> {
        self.cells
            .values()
            .filter(|c| c.status == CoverageStatus::Partial)
            .collect()
    }

    /// Get all known issue cells
    pub fn known_issue_cells(&self) -> Vec<&CoverageCell> {
        self.cells
            .values()
            .filter(|c| c.status == CoverageStatus::KnownIssue)
            .collect()
    }

    /// Get cells for a specific failure type
    pub fn cells_for_failure_type(&self, ft: FailureType) -> Vec<&CoverageCell> {
        self.cells
            .values()
            .filter(|c| c.failure_type == ft)
            .collect()
    }

    /// Get cells for a specific subsystem
    pub fn cells_for_subsystem(&self, sub: Subsystem) -> Vec<&CoverageCell> {
        self.cells.values().filter(|c| c.subsystem == sub).collect()
    }

    /// Calculate minimum test effort for full coverage
    pub fn min_test_effort(&self) -> usize {
        self.uncovered_cells().len()
    }

    /// Get coverage percentage
    pub fn coverage_percentage(&self) -> f64 {
        let stats = self.stats();
        stats.coverage_percentage
    }
}

impl Default for CoverageMatrix {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Coverage Statistics
// ============================================================================

/// Coverage statistics summary
#[derive(Debug, Clone)]
pub struct CoverageStats {
    pub total_cells: usize,
    pub covered: usize,
    pub partial: usize,
    pub uncovered: usize,
    pub not_applicable: usize,
    pub known_issue: usize,
    pub total_tests: u64,
    pub coverage_percentage: f64,
    pub by_failure_type: HashMap<FailureType, usize>,
    pub by_failure_type_covered: HashMap<FailureType, usize>,
    pub by_subsystem: HashMap<Subsystem, usize>,
    pub by_subsystem_covered: HashMap<Subsystem, usize>,
}

impl CoverageStats {
    /// Check if coverage meets the minimum threshold
    pub fn meets_threshold(&self, threshold: f64) -> bool {
        self.coverage_percentage >= threshold
    }

    /// Get failure type coverage percentages
    pub fn failure_type_coverage(&self) -> HashMap<FailureType, f64> {
        let mut result = HashMap::new();
        for (ft, &total) in &self.by_failure_type {
            let covered = self.by_failure_type_covered.get(ft).copied().unwrap_or(0);
            result.insert(*ft, (covered as f64 / total as f64) * 100.0);
        }
        result
    }

    /// Get subsystem coverage percentages
    pub fn subsystem_coverage(&self) -> HashMap<Subsystem, f64> {
        let mut result = HashMap::new();
        for (sub, &total) in &self.by_subsystem {
            let covered = self.by_subsystem_covered.get(sub).copied().unwrap_or(0);
            result.insert(*sub, (covered as f64 / total as f64) * 100.0);
        }
        result
    }

    /// Get the lowest coverage failure type
    pub fn weakest_failure_type(&self) -> Option<FailureType> {
        self.failure_type_coverage()
            .iter()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(&ft, _)| ft)
    }

    /// Get the lowest coverage subsystem
    pub fn weakest_subsystem(&self) -> Option<Subsystem> {
        self.subsystem_coverage()
            .iter()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(&sub, _)| sub)
    }
}

impl fmt::Display for CoverageStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Coverage: {:.1}% ({}/{})",
            self.coverage_percentage,
            self.covered,
            self.total_cells - self.not_applicable
        )?;
        writeln!(
            f,
            "  Covered: {}, Partial: {}, Uncovered: {}, N/A: {}, KnownIssue: {}",
            self.covered, self.partial, self.uncovered, self.not_applicable, self.known_issue
        )?;
        writeln!(f, "  Total tests run: {}", self.total_tests)?;

        if let Some(ft) = self.weakest_failure_type() {
            writeln!(f, "  Weakest failure type: {}", ft)?;
        }
        if let Some(sub) = self.weakest_subsystem() {
            writeln!(f, "  Weakest subsystem: {}", sub)?;
        }

        Ok(())
    }
}

// ============================================================================
// Test Case Generator
// ============================================================================

/// Generates test cases for uncovered coverage cells
pub struct TestCaseGenerator;

impl TestCaseGenerator {
    pub fn new() -> Self {
        Self
    }

    /// Generate test cases for uncovered cells, prioritized by severity
    pub fn generate_test_cases(&self, matrix: &CoverageMatrix) -> Vec<TestCase> {
        let mut test_cases: Vec<TestCase> = Vec::new();

        for cell in matrix.uncovered_cells() {
            let priority = self.calculate_priority(cell);
            test_cases.push(TestCase {
                cell_key: CoverageKey::new(
                    cell.failure_type,
                    cell.subsystem,
                    cell.operation,
                    cell.state,
                    cell.dependency,
                    cell.recovery,
                ),
                failure_type: cell.failure_type,
                subsystem: cell.subsystem,
                operation: cell.operation,
                state: cell.state,
                dependency: cell.dependency,
                recovery: cell.recovery,
                priority,
                estimated_duration: self.estimate_duration(cell),
                description: self.generate_description(cell),
            });
        }

        // Sort by priority (highest first)
        test_cases.sort_by(|a, b| {
            b.priority
                .partial_cmp(&a.priority)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        test_cases
    }

    /// Generate test cases for partial cells (need more coverage)
    pub fn generate_escalation_cases(&self, matrix: &CoverageMatrix) -> Vec<TestCase> {
        let mut test_cases: Vec<TestCase> = Vec::new();

        for cell in matrix.partial_cells() {
            let priority = self.calculate_priority(cell) * 0.8; // Slightly lower priority
            test_cases.push(TestCase {
                cell_key: CoverageKey::new(
                    cell.failure_type,
                    cell.subsystem,
                    cell.operation,
                    cell.state,
                    cell.dependency,
                    cell.recovery,
                ),
                failure_type: cell.failure_type,
                subsystem: cell.subsystem,
                operation: cell.operation,
                state: cell.state,
                dependency: cell.dependency,
                recovery: cell.recovery,
                priority,
                estimated_duration: self.estimate_duration(cell),
                description: format!(
                    "Escalate coverage for {} / {} / {}",
                    cell.failure_type, cell.subsystem, cell.operation
                ),
            });
        }

        test_cases.sort_by(|a, b| {
            b.priority
                .partial_cmp(&a.priority)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        test_cases
    }

    /// Calculate priority for a test case (0.0 - 1.0)
    fn calculate_priority(&self, cell: &CoverageCell) -> f64 {
        let severity_score = cell.failure_type.default_severity() as u8 as f64 / 4.0;
        let state_score = match cell.state {
            SafetyState::Normal | SafetyState::Verified => 0.8,
            SafetyState::Degraded | SafetyState::Suspected => 0.6,
            SafetyState::Containing | SafetyState::Quarantined => 0.4,
            SafetyState::EmergencyReadOnly | SafetyState::Failed => 0.2,
            _ => 0.5,
        };

        (severity_score * 0.6 + state_score * 0.4).min(1.0)
    }

    /// Estimate test duration
    fn estimate_duration(&self, cell: &CoverageCell) -> Duration {
        let base = match cell.failure_type {
            FailureType::Transient => Duration::from_secs(1),
            FailureType::ResourceExhaustion => Duration::from_secs(5),
            FailureType::Concurrency => Duration::from_secs(10),
            FailureType::Unknown => Duration::from_secs(3),
            _ => Duration::from_secs(2),
        };

        match cell.state {
            SafetyState::Recovering | SafetyState::Probation => base * 2,
            SafetyState::EmergencyReadOnly | SafetyState::Failed => base * 3,
            _ => base,
        }
    }

    /// Generate test description
    fn generate_description(&self, cell: &CoverageCell) -> String {
        format!(
            "Test {} failure in {} during {} operation in {} state with {} dependency via {} recovery",
            cell.failure_type, cell.subsystem, cell.operation, cell.state, cell.dependency, cell.recovery,
        )
    }
}

impl Default for TestCaseGenerator {
    fn default() -> Self {
        Self::new()
    }
}

/// A generated test case
#[derive(Debug, Clone)]
pub struct TestCase {
    pub cell_key: CoverageKey,
    pub failure_type: FailureType,
    pub subsystem: Subsystem,
    pub operation: Operation,
    pub state: SafetyState,
    pub dependency: DependencyType,
    pub recovery: RecoveryPath,
    pub priority: f64,
    pub estimated_duration: Duration,
    pub description: String,
}

impl fmt::Display for TestCase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Test Case (priority: {:.2}):", self.priority)?;
        writeln!(f, "  Failure: {}", self.failure_type)?;
        writeln!(f, "  Subsystem: {}", self.subsystem)?;
        writeln!(f, "  Operation: {}", self.operation)?;
        writeln!(f, "  State: {}", self.state)?;
        writeln!(f, "  Dependency: {}", self.dependency)?;
        writeln!(f, "  Recovery: {}", self.recovery)?;
        writeln!(f, "  Duration: {:?}", self.estimated_duration)?;
        writeln!(f, "  Description: {}", self.description)
    }
}

// ============================================================================
// Coverage Tracker (CI Integration)
// ============================================================================

/// Tracks coverage over time for CI integration
pub struct CoverageTracker {
    matrix: Mutex<CoverageMatrix>,
    history: Mutex<Vec<CoverageSnapshot>>,
    atomic_tested: AtomicU64,
}

/// A point-in-time snapshot of coverage
#[derive(Debug, Clone)]
pub struct CoverageSnapshot {
    pub timestamp: u64,
    pub stats: CoverageStats,
    pub uncovered_count: usize,
    pub new_tests: u64,
}

impl CoverageTracker {
    pub fn new() -> Self {
        Self {
            matrix: Mutex::new(CoverageMatrix::new()),
            history: Mutex::new(Vec::new()),
            atomic_tested: AtomicU64::new(0),
        }
    }

    /// Record a test execution
    pub fn record_test(&self, key: &CoverageKey, timestamp: u64) {
        if let Ok(mut matrix) = self.matrix.lock() {
            matrix.mark_tested(key, timestamp);
            self.atomic_tested.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Take a snapshot of current coverage
    pub fn snapshot(&self, timestamp: u64) -> Option<CoverageSnapshot> {
        if let Ok(matrix) = self.matrix.lock() {
            let stats = matrix.stats();
            let snapshot = CoverageSnapshot {
                timestamp,
                stats: stats.clone(),
                uncovered_count: matrix.uncovered_cells().len(),
                new_tests: self.atomic_tested.load(Ordering::SeqCst),
            };

            if let Ok(mut history) = self.history.lock() {
                history.push(snapshot.clone());
            }

            Some(snapshot)
        } else {
            None
        }
    }

    /// Get current coverage percentage
    pub fn coverage_percentage(&self) -> f64 {
        if let Ok(matrix) = self.matrix.lock() {
            matrix.coverage_percentage()
        } else {
            0.0
        }
    }

    /// Check if coverage meets threshold
    pub fn meets_threshold(&self, threshold: f64) -> bool {
        self.coverage_percentage() >= threshold
    }

    /// Get uncovered count
    pub fn uncovered_count(&self) -> usize {
        if let Ok(matrix) = self.matrix.lock() {
            matrix.uncovered_cells().len()
        } else {
            0
        }
    }

    /// Get total cell count
    pub fn cell_count(&self) -> usize {
        if let Ok(matrix) = self.matrix.lock() {
            matrix.cell_count()
        } else {
            0
        }
    }

    /// Generate a CI report
    pub fn ci_report(&self) -> String {
        if let Ok(matrix) = self.matrix.lock() {
            let stats = matrix.stats();
            format!(
                "## Fault Coverage Report\n\n{}\n\n### Uncovered Cells: {}\n\n### Partial Cells: {}",
                stats,
                matrix.uncovered_cells().len(),
                matrix.partial_cells().len(),
            )
        } else {
            "Error: could not acquire matrix lock".to_string()
        }
    }

    /// Get the test case generator
    pub fn test_cases(&self) -> Vec<TestCase> {
        if let Ok(matrix) = self.matrix.lock() {
            let generator = TestCaseGenerator::new();
            generator.generate_test_cases(&matrix)
        } else {
            Vec::new()
        }
    }

    /// Access the matrix (for advanced operations)
    pub fn with_matrix<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&CoverageMatrix) -> R,
    {
        self.matrix.lock().ok().map(|m| f(&m))
    }

    /// Access the matrix mutably (for advanced operations)
    pub fn with_matrix_mut<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&mut CoverageMatrix) -> R,
    {
        self.matrix.lock().ok().map(|mut m| f(&mut m))
    }
}

impl Default for CoverageTracker {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Fault Coverage Engine (Main Orchestrator)
// ============================================================================

/// Configuration for the coverage engine
#[derive(Debug, Clone)]
pub struct CoverageConfig {
    pub coverage_threshold: f64, // 0.0 - 100.0
    pub enable_auto_generate: bool,
    pub snapshot_interval: u64, // seconds
    pub min_tests_per_cell: u64,
}

impl Default for CoverageConfig {
    fn default() -> Self {
        Self {
            coverage_threshold: 95.0,
            enable_auto_generate: true,
            snapshot_interval: 60,
            min_tests_per_cell: 3,
        }
    }
}

impl CoverageConfig {
    pub fn strict() -> Self {
        Self {
            coverage_threshold: 100.0,
            enable_auto_generate: true,
            snapshot_interval: 30,
            min_tests_per_cell: 5,
        }
    }

    pub fn relaxed() -> Self {
        Self {
            coverage_threshold: 80.0,
            enable_auto_generate: false,
            snapshot_interval: 300,
            min_tests_per_cell: 1,
        }
    }
}

/// Main fault coverage engine orchestrating all components
pub struct FaultCoverageEngine {
    tracker: CoverageTracker,
    config: CoverageConfig,
}

impl FaultCoverageEngine {
    pub fn new(config: CoverageConfig) -> Self {
        Self {
            tracker: CoverageTracker::new(),
            config,
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(CoverageConfig::default())
    }

    /// Record a test execution
    pub fn record_test(&self, key: &CoverageKey, timestamp: u64) {
        self.tracker.record_test(key, timestamp);
    }

    /// Get current coverage percentage
    pub fn coverage_percentage(&self) -> f64 {
        self.tracker.coverage_percentage()
    }

    /// Check if coverage meets the configured threshold
    pub fn meets_threshold(&self) -> bool {
        self.tracker.meets_threshold(self.config.coverage_threshold)
    }

    /// Generate test cases for uncovered cells
    pub fn generate_test_cases(&self) -> Vec<TestCase> {
        self.tracker.test_cases()
    }

    /// Get coverage statistics
    pub fn stats(&self) -> Option<CoverageStats> {
        self.tracker.with_matrix(|m| m.stats())
    }

    /// Take a snapshot
    pub fn snapshot(&self, timestamp: u64) -> Option<CoverageSnapshot> {
        self.tracker.snapshot(timestamp)
    }

    /// Generate CI report
    pub fn ci_report(&self) -> String {
        self.tracker.ci_report()
    }

    /// Get uncovered count
    pub fn uncovered_count(&self) -> usize {
        self.tracker.uncovered_count()
    }

    /// Get total cells
    pub fn cell_count(&self) -> usize {
        self.tracker.cell_count()
    }

    /// Mark a cell as not applicable
    pub fn mark_not_applicable(&self, key: &CoverageKey, reason: &str) {
        if let Ok(mut matrix) = self.tracker.matrix.lock() {
            matrix.mark_not_applicable(key, reason);
        }
    }

    /// Mark a cell as known issue
    pub fn mark_known_issue(&self, key: &CoverageKey, description: &str) {
        if let Ok(mut matrix) = self.tracker.matrix.lock() {
            matrix.mark_known_issue(key, description);
        }
    }
}

impl Default for FaultCoverageEngine {
    fn default() -> Self {
        Self::default_recommended()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---- FailureType ----

    #[test]
    fn test_failure_type_all() {
        assert_eq!(FailureType::all().len(), 18);
    }

    #[test]
    fn test_failure_type_display() {
        assert_eq!(format!("{}", FailureType::Transient), "Transient");
        assert_eq!(format!("{}", FailureType::Unknown), "Unknown");
    }

    #[test]
    fn test_failure_type_severity() {
        assert_eq!(
            FailureType::Transient.default_severity(),
            FailureSeverity::Low
        );
        assert_eq!(
            FailureType::Correctness.default_severity(),
            FailureSeverity::Critical
        );
        assert_eq!(
            FailureType::Security.default_severity(),
            FailureSeverity::Critical
        );
    }

    #[test]
    fn test_failure_type_affected_subsystems() {
        let subs = FailureType::Transient.affected_subsystems();
        assert!(!subs.is_empty());
        assert!(subs.contains(&Subsystem::MemoryManager));
    }

    // ---- FailureSeverity ----

    #[test]
    fn test_severity_display() {
        assert_eq!(format!("{}", FailureSeverity::Low), "Low");
        assert_eq!(format!("{}", FailureSeverity::Critical), "Critical");
    }

    // ---- Subsystem ----

    #[test]
    fn test_subsystem_all() {
        assert_eq!(Subsystem::all().len(), 15);
    }

    #[test]
    fn test_subsystem_display() {
        assert_eq!(format!("{}", Subsystem::MemoryManager), "MemoryManager");
        assert_eq!(format!("{}", Subsystem::Auth), "Auth");
    }

    // ---- Operation ----

    #[test]
    fn test_operation_all() {
        assert_eq!(Operation::all().len(), 9);
    }

    #[test]
    fn test_operation_display() {
        assert_eq!(format!("{}", Operation::Read), "Read");
        assert_eq!(format!("{}", Operation::Verify), "Verify");
    }

    // ---- SafetyState ----

    #[test]
    fn test_safety_state_all() {
        assert_eq!(SafetyState::all().len(), 12);
    }

    #[test]
    fn test_safety_state_display() {
        assert_eq!(format!("{}", SafetyState::Normal), "Normal");
        assert_eq!(format!("{}", SafetyState::Failed), "Failed");
    }

    // ---- DependencyType ----

    #[test]
    fn test_dependency_type_all() {
        assert_eq!(DependencyType::all().len(), 4);
    }

    #[test]
    fn test_dependency_type_display() {
        assert_eq!(format!("{}", DependencyType::Upstream), "Upstream");
        assert_eq!(format!("{}", DependencyType::External), "External");
    }

    // ---- RecoveryPath ----

    #[test]
    fn test_recovery_path_all() {
        assert_eq!(RecoveryPath::all().len(), 7);
    }

    #[test]
    fn test_recovery_path_display() {
        assert_eq!(format!("{}", RecoveryPath::Retry), "Retry");
        assert_eq!(format!("{}", RecoveryPath::Manual), "Manual");
    }

    // ---- CoverageCell ----

    #[test]
    fn test_cell_new() {
        let cell = CoverageCell::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        assert_eq!(cell.status, CoverageStatus::Uncovered);
        assert_eq!(cell.test_count, 0);
        assert!(cell.last_tested.is_none());
    }

    #[test]
    fn test_cell_mark_tested() {
        let mut cell = CoverageCell::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        cell.mark_tested(1000);
        assert_eq!(cell.status, CoverageStatus::Partial);
        assert_eq!(cell.test_count, 1);
        assert_eq!(cell.last_tested, Some(1000));
    }

    #[test]
    fn test_cell_mark_tested_to_covered() {
        let mut cell = CoverageCell::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        // Need 3 tests to go from Partial to Covered
        cell.mark_tested(1000);
        cell.mark_tested(2000);
        cell.mark_tested(3000);
        assert_eq!(cell.status, CoverageStatus::Covered);
        assert_eq!(cell.test_count, 3);
    }

    #[test]
    fn test_cell_mark_not_applicable() {
        let mut cell = CoverageCell::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        cell.mark_not_applicable("Not relevant for this subsystem");
        assert_eq!(cell.status, CoverageStatus::NotApplicable);
        assert_eq!(cell.notes, "Not relevant for this subsystem");
    }

    #[test]
    fn test_cell_mark_known_issue() {
        let mut cell = CoverageCell::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        cell.mark_known_issue("Timeout in edge case");
        assert_eq!(cell.status, CoverageStatus::KnownIssue);
        assert_eq!(cell.notes, "Timeout in edge case");
    }

    #[test]
    fn test_cell_is_covered() {
        let mut cell = CoverageCell::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        assert!(!cell.is_covered());
        cell.mark_tested(1000);
        cell.mark_tested(2000);
        cell.mark_tested(3000);
        assert!(cell.is_covered());
    }

    #[test]
    fn test_cell_needs_testing() {
        let mut cell = CoverageCell::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        assert!(cell.needs_testing());
        cell.mark_tested(1000);
        assert!(cell.needs_testing()); // Partial
        cell.mark_tested(2000);
        cell.mark_tested(3000);
        assert!(!cell.needs_testing()); // Covered
    }

    #[test]
    fn test_cell_display() {
        let cell = CoverageCell::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        let display = format!("{}", cell);
        assert!(display.contains("Uncovered"));
        assert!(display.contains("Transient"));
        assert!(display.contains("MemoryManager"));
    }

    // ---- CoverageMatrix ----

    #[test]
    fn test_matrix_new() {
        let matrix = CoverageMatrix::new();
        // Should have cells for each failure type × affected subsystems × operations × states × deps × recovery
        assert!(matrix.cell_count() > 0);
    }

    #[test]
    fn test_matrix_get_cell() {
        let matrix = CoverageMatrix::new();
        let key = CoverageKey::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        assert!(matrix.get_cell(&key).is_some());
    }

    #[test]
    fn test_matrix_mark_tested() {
        let mut matrix = CoverageMatrix::new();
        let key = CoverageKey::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        matrix.mark_tested(&key, 1000);
        let cell = matrix.get_cell(&key).unwrap();
        assert_eq!(cell.status, CoverageStatus::Partial);
    }

    #[test]
    fn test_matrix_stats() {
        let matrix = CoverageMatrix::new();
        let stats = matrix.stats();
        assert_eq!(stats.uncovered, matrix.cell_count());
        assert_eq!(stats.covered, 0);
        assert_eq!(stats.partial, 0);
    }

    #[test]
    fn test_matrix_uncovered_cells() {
        let matrix = CoverageMatrix::new();
        let uncovered = matrix.uncovered_cells();
        assert_eq!(uncovered.len(), matrix.cell_count());
    }

    #[test]
    fn test_matrix_cells_for_failure_type() {
        let matrix = CoverageMatrix::new();
        let cells = matrix.cells_for_failure_type(FailureType::Transient);
        assert!(!cells.is_empty());
        // All should be Transient
        for cell in &cells {
            assert_eq!(cell.failure_type, FailureType::Transient);
        }
    }

    #[test]
    fn test_matrix_cells_for_subsystem() {
        let matrix = CoverageMatrix::new();
        let cells = matrix.cells_for_subsystem(Subsystem::MemoryManager);
        assert!(!cells.is_empty());
        for cell in &cells {
            assert_eq!(cell.subsystem, Subsystem::MemoryManager);
        }
    }

    #[test]
    fn test_matrix_coverage_percentage_zero() {
        let matrix = CoverageMatrix::new();
        assert_eq!(matrix.coverage_percentage(), 0.0);
    }

    #[test]
    fn test_matrix_coverage_percentage_with_data() {
        let mut matrix = CoverageMatrix::new();
        let key = CoverageKey::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        // Test 3 times to make it Covered
        matrix.mark_tested(&key, 1000);
        matrix.mark_tested(&key, 2000);
        matrix.mark_tested(&key, 3000);
        // Coverage should be > 0%
        assert!(matrix.coverage_percentage() > 0.0);
    }

    // ---- CoverageStats ----

    #[test]
    fn test_stats_meets_threshold() {
        let stats = CoverageStats {
            total_cells: 100,
            covered: 95,
            partial: 0,
            uncovered: 5,
            not_applicable: 0,
            known_issue: 0,
            total_tests: 285,
            coverage_percentage: 95.0,
            by_failure_type: HashMap::new(),
            by_failure_type_covered: HashMap::new(),
            by_subsystem: HashMap::new(),
            by_subsystem_covered: HashMap::new(),
        };
        assert!(stats.meets_threshold(95.0));
        assert!(!stats.meets_threshold(100.0));
    }

    #[test]
    fn test_stats_weakest_failure_type() {
        let mut by_ft = HashMap::new();
        by_ft.insert(FailureType::Transient, 10);
        by_ft.insert(FailureType::Security, 10);

        let mut by_ft_covered = HashMap::new();
        by_ft_covered.insert(FailureType::Transient, 8);
        by_ft_covered.insert(FailureType::Security, 2);

        let stats = CoverageStats {
            total_cells: 20,
            covered: 10,
            partial: 0,
            uncovered: 10,
            not_applicable: 0,
            known_issue: 0,
            total_tests: 100,
            coverage_percentage: 50.0,
            by_failure_type: by_ft,
            by_failure_type_covered: by_ft_covered,
            by_subsystem: HashMap::new(),
            by_subsystem_covered: HashMap::new(),
        };

        assert_eq!(stats.weakest_failure_type(), Some(FailureType::Security));
    }

    #[test]
    fn test_stats_weakest_subsystem() {
        let mut by_sub = HashMap::new();
        by_sub.insert(Subsystem::MemoryManager, 10);
        by_sub.insert(Subsystem::Storage, 10);

        let mut by_sub_covered = HashMap::new();
        by_sub_covered.insert(Subsystem::MemoryManager, 9);
        by_sub_covered.insert(Subsystem::Storage, 1);

        let stats = CoverageStats {
            total_cells: 20,
            covered: 10,
            partial: 0,
            uncovered: 10,
            not_applicable: 0,
            known_issue: 0,
            total_tests: 100,
            coverage_percentage: 50.0,
            by_failure_type: HashMap::new(),
            by_failure_type_covered: HashMap::new(),
            by_subsystem: by_sub,
            by_subsystem_covered: by_sub_covered,
        };

        assert_eq!(stats.weakest_subsystem(), Some(Subsystem::Storage));
    }

    #[test]
    fn test_stats_display() {
        let stats = CoverageStats {
            total_cells: 100,
            covered: 95,
            partial: 3,
            uncovered: 2,
            not_applicable: 0,
            known_issue: 0,
            total_tests: 300,
            coverage_percentage: 95.0,
            by_failure_type: HashMap::new(),
            by_failure_type_covered: HashMap::new(),
            by_subsystem: HashMap::new(),
            by_subsystem_covered: HashMap::new(),
        };
        let display = format!("{}", stats);
        assert!(display.contains("95.0%"));
        assert!(display.contains("Covered: 95"));
    }

    #[test]
    fn test_stats_failure_type_coverage() {
        let mut by_ft = HashMap::new();
        by_ft.insert(FailureType::Transient, 100);
        by_ft.insert(FailureType::Security, 200);

        let mut by_ft_covered = HashMap::new();
        by_ft_covered.insert(FailureType::Transient, 50);
        by_ft_covered.insert(FailureType::Security, 200);

        let stats = CoverageStats {
            total_cells: 300,
            covered: 250,
            partial: 0,
            uncovered: 50,
            not_applicable: 0,
            known_issue: 0,
            total_tests: 1000,
            coverage_percentage: 83.3,
            by_failure_type: by_ft,
            by_failure_type_covered: by_ft_covered,
            by_subsystem: HashMap::new(),
            by_subsystem_covered: HashMap::new(),
        };

        let ft_cov = stats.failure_type_coverage();
        assert_eq!(ft_cov.get(&FailureType::Transient), Some(&50.0));
        assert_eq!(ft_cov.get(&FailureType::Security), Some(&100.0));
    }

    #[test]
    fn test_stats_subsystem_coverage() {
        let mut by_sub = HashMap::new();
        by_sub.insert(Subsystem::MemoryManager, 100);
        by_sub.insert(Subsystem::Storage, 200);

        let mut by_sub_covered = HashMap::new();
        by_sub_covered.insert(Subsystem::MemoryManager, 50);
        by_sub_covered.insert(Subsystem::Storage, 200);

        let stats = CoverageStats {
            total_cells: 300,
            covered: 250,
            partial: 0,
            uncovered: 50,
            not_applicable: 0,
            known_issue: 0,
            total_tests: 1000,
            coverage_percentage: 83.3,
            by_failure_type: HashMap::new(),
            by_failure_type_covered: HashMap::new(),
            by_subsystem: by_sub,
            by_subsystem_covered: by_sub_covered,
        };

        let sub_cov = stats.subsystem_coverage();
        assert_eq!(sub_cov.get(&Subsystem::MemoryManager), Some(&50.0));
        assert_eq!(sub_cov.get(&Subsystem::Storage), Some(&100.0));
    }

    // ---- TestCaseGenerator ----

    #[test]
    fn test_generator_new() {
        let gen = TestCaseGenerator::new();
        let matrix = CoverageMatrix::new();
        let cases = gen.generate_test_cases(&matrix);
        // Should have test cases for all uncovered cells
        assert_eq!(cases.len(), matrix.uncovered_cells().len());
    }

    #[test]
    fn test_generator_priority_ordering() {
        let gen = TestCaseGenerator::new();
        let matrix = CoverageMatrix::new();
        let cases = gen.generate_test_cases(&matrix);
        // Should be sorted by priority (descending)
        for i in 1..cases.len() {
            assert!(cases[i - 1].priority >= cases[i].priority);
        }
    }

    #[test]
    fn test_generator_escalation_cases() {
        let gen = TestCaseGenerator::new();
        let mut matrix = CoverageMatrix::new();
        let key = CoverageKey::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        matrix.mark_tested(&key, 1000); // Make it Partial
        let cases = gen.generate_escalation_cases(&matrix);
        assert_eq!(cases.len(), 1);
    }

    #[test]
    fn test_test_case_display() {
        let gen = TestCaseGenerator::new();
        let matrix = CoverageMatrix::new();
        let cases = gen.generate_test_cases(&matrix);
        assert!(!cases.is_empty());
        let display = format!("{}", cases[0]);
        assert!(display.contains("Test Case"));
        assert!(display.contains("priority:"));
    }

    // ---- CoverageTracker ----

    #[test]
    fn test_tracker_new() {
        let tracker = CoverageTracker::new();
        assert_eq!(tracker.cell_count(), CoverageMatrix::new().cell_count());
    }

    #[test]
    fn test_tracker_record_test() {
        let tracker = CoverageTracker::new();
        let key = CoverageKey::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        tracker.record_test(&key, 1000);
        assert!(tracker.coverage_percentage() > 0.0);
    }

    #[test]
    fn test_tracker_meets_threshold() {
        let tracker = CoverageTracker::new();
        assert!(!tracker.meets_threshold(100.0));
    }

    #[test]
    fn test_tracker_snapshot() {
        let tracker = CoverageTracker::new();
        let snapshot = tracker.snapshot(1000);
        assert!(snapshot.is_some());
        let snapshot = snapshot.unwrap();
        assert_eq!(snapshot.timestamp, 1000);
    }

    #[test]
    fn test_tracker_ci_report() {
        let tracker = CoverageTracker::new();
        let report = tracker.ci_report();
        assert!(report.contains("Fault Coverage Report"));
    }

    #[test]
    fn test_tracker_test_cases() {
        let tracker = CoverageTracker::new();
        let cases = tracker.test_cases();
        assert!(!cases.is_empty());
    }

    // ---- CoverageConfig ----

    #[test]
    fn test_config_default() {
        let config = CoverageConfig::default();
        assert_eq!(config.coverage_threshold, 95.0);
        assert!(config.enable_auto_generate);
    }

    #[test]
    fn test_config_strict() {
        let config = CoverageConfig::strict();
        assert_eq!(config.coverage_threshold, 100.0);
        assert_eq!(config.min_tests_per_cell, 5);
    }

    #[test]
    fn test_config_relaxed() {
        let config = CoverageConfig::relaxed();
        assert_eq!(config.coverage_threshold, 80.0);
        assert!(!config.enable_auto_generate);
    }

    // ---- FaultCoverageEngine ----

    #[test]
    fn test_engine_new() {
        let engine = FaultCoverageEngine::default_recommended();
        assert_eq!(engine.cell_count(), CoverageMatrix::new().cell_count());
    }

    #[test]
    fn test_engine_record_test() {
        let engine = FaultCoverageEngine::default_recommended();
        let key = CoverageKey::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        engine.record_test(&key, 1000);
        assert!(engine.coverage_percentage() > 0.0);
    }

    #[test]
    fn test_engine_meets_threshold() {
        let engine = FaultCoverageEngine::default_recommended();
        assert!(!engine.meets_threshold());
    }

    #[test]
    fn test_engine_generate_test_cases() {
        let engine = FaultCoverageEngine::default_recommended();
        let cases = engine.generate_test_cases();
        assert!(!cases.is_empty());
    }

    #[test]
    fn test_engine_stats() {
        let engine = FaultCoverageEngine::default_recommended();
        let stats = engine.stats();
        assert!(stats.is_some());
        let stats = stats.unwrap();
        assert_eq!(stats.uncovered, engine.cell_count());
    }

    #[test]
    fn test_engine_ci_report() {
        let engine = FaultCoverageEngine::default_recommended();
        let report = engine.ci_report();
        assert!(report.contains("Fault Coverage Report"));
    }

    #[test]
    fn test_engine_snapshot() {
        let engine = FaultCoverageEngine::default_recommended();
        let snapshot = engine.snapshot(1000);
        assert!(snapshot.is_some());
    }

    #[test]
    fn test_engine_mark_not_applicable() {
        let engine = FaultCoverageEngine::default_recommended();
        let key = CoverageKey::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        engine.mark_not_applicable(&key, "Test reason");
        // Should not affect coverage stats (N/A is excluded)
    }

    #[test]
    fn test_engine_mark_known_issue() {
        let engine = FaultCoverageEngine::default_recommended();
        let key = CoverageKey::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        engine.mark_known_issue(&key, "Known bug");
    }

    // ---- Integration tests ----

    #[test]
    fn test_full_coverage_flow() {
        let engine = FaultCoverageEngine::default_recommended();
        let generator = TestCaseGenerator::new();

        // Generate test cases
        let cases = generator.generate_test_cases(
            &engine
                .tracker
                .with_matrix(|m| CoverageMatrix::new())
                .unwrap(),
        );
        assert!(!cases.is_empty());

        // Simulate running some tests
        let key = CoverageKey::new(
            FailureType::Transient,
            Subsystem::MemoryManager,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        engine.record_test(&key, 1000);
        engine.record_test(&key, 2000);
        engine.record_test(&key, 3000);

        // Check coverage improved
        assert!(engine.coverage_percentage() > 0.0);

        // Take snapshot
        let snapshot = engine.snapshot(4000);
        assert!(snapshot.is_some());
    }

    #[test]
    fn test_failure_type_subsystem_mapping() {
        // Every failure type should have at least one affected subsystem
        for &ft in FailureType::all() {
            let subs = ft.affected_subsystems();
            assert!(
                !subs.is_empty(),
                "FailureType {:?} has no affected subsystems",
                ft
            );
        }
    }

    #[test]
    fn test_all_dimensions_have_values() {
        assert_eq!(FailureType::all().len(), 18);
        assert_eq!(Subsystem::all().len(), 15);
        assert_eq!(Operation::all().len(), 9);
        assert_eq!(SafetyState::all().len(), 12);
        assert_eq!(DependencyType::all().len(), 4);
        assert_eq!(RecoveryPath::all().len(), 7);
    }

    #[test]
    fn test_coverage_status_ordering() {
        // Uncovered, Partial, Covered are distinct statuses
        assert_ne!(CoverageStatus::Uncovered, CoverageStatus::Partial);
        assert_ne!(CoverageStatus::Partial, CoverageStatus::Covered);
        assert_ne!(CoverageStatus::Uncovered, CoverageStatus::Covered);
    }

    #[test]
    fn test_coverage_cell_key_lookup() {
        let mut matrix = CoverageMatrix::new();
        let key = CoverageKey::new(
            FailureType::Security,
            Subsystem::Auth,
            Operation::Read,
            SafetyState::Normal,
            DependencyType::Upstream,
            RecoveryPath::Retry,
        );
        // Mark it
        matrix.mark_tested(&key, 1000);
        let cell = matrix.get_cell(&key).unwrap();
        assert_eq!(cell.test_count, 1);
    }

    #[test]
    fn test_matrix_min_test_effort() {
        let matrix = CoverageMatrix::new();
        let effort = matrix.min_test_effort();
        assert_eq!(effort, matrix.uncovered_cells().len());
    }
}
