//! Quarantine Fabric
//!
//! Multi-level quarantine system that isolates components, prevents propagation,
//! blocks mutations, and maintains audit trails. Quarantined items are:
//! - Non-authoritative (cannot serve as source of truth)
//! - Non-propagating (cannot send data to other components)
//! - Non-writable (cannot accept mutations)
//! - Auditable (all operations logged)
//! - Recoverable (can be restored after verification)

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// =============================================================================
// Quarantine Status
// =============================================================================

/// Status of a quarantined item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuarantineStatus {
    /// Item is actively quarantined.
    Active,
    /// Item has been released from quarantine.
    Released,
    /// Item escaped quarantine (violation).
    Escaped,
    /// Item was recovered and restored.
    Recovered,
}

impl fmt::Display for QuarantineStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuarantineStatus::Active => write!(f, "ACTIVE"),
            QuarantineStatus::Released => write!(f, "RELEASED"),
            QuarantineStatus::Escaped => write!(f, "ESCAPED"),
            QuarantineStatus::Recovered => write!(f, "RECOVERED"),
        }
    }
}

// =============================================================================
// Quarantine Level
// =============================================================================

/// Severity level of quarantine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuarantineLevel {
    /// Soft quarantine: monitoring only.
    Soft,
    /// Normal quarantine: read-only.
    Normal,
    /// Strict quarantine: no access.
    Strict,
    /// Emergency quarantine: isolated with audit.
    Emergency,
}

impl fmt::Display for QuarantineLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuarantineLevel::Soft => write!(f, "SOFT"),
            QuarantineLevel::Normal => write!(f, "NORMAL"),
            QuarantineLevel::Strict => write!(f, "STRICT"),
            QuarantineLevel::Emergency => write!(f, "EMERGENCY"),
        }
    }
}

// =============================================================================
// Quarantine Event
// =============================================================================

/// An event in the quarantine audit trail.
#[derive(Debug, Clone)]
pub struct QuarantineEvent {
    /// When the event occurred.
    pub timestamp: Instant,
    /// Type of event.
    pub event_type: QuarantineEventType,
    /// Item ID.
    pub item_id: String,
    /// Reason for the event.
    pub reason: String,
    /// Who performed the action.
    pub performed_by: String,
}

/// Type of quarantine event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuarantineEventType {
    /// Item was quarantined.
    Quarantined,
    /// Item was released.
    Released,
    /// Item was recovered.
    Recovered,
    /// Item attempted to escape.
    EscapeAttempt,
    /// Propagation was blocked.
    PropagationBlocked,
    /// Mutation was blocked.
    MutationBlocked,
    /// Access was denied.
    AccessDenied,
}

impl fmt::Display for QuarantineEventType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuarantineEventType::Quarantined => write!(f, "QUARANTINED"),
            QuarantineEventType::Released => write!(f, "RELEASED"),
            QuarantineEventType::Recovered => write!(f, "RECOVERED"),
            QuarantineEventType::EscapeAttempt => write!(f, "ESCAPE_ATTEMPT"),
            QuarantineEventType::PropagationBlocked => write!(f, "PROPAGATION_BLOCKED"),
            QuarantineEventType::MutationBlocked => write!(f, "MUTATION_BLOCKED"),
            QuarantineEventType::AccessDenied => write!(f, "ACCESS_DENIED"),
        }
    }
}

// =============================================================================
// Quarantine Error
// =============================================================================

/// Errors from quarantine operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuarantineError {
    /// Item is already quarantined.
    AlreadyQuarantined { item_id: String },
    /// Item is not quarantined.
    NotQuarantined { item_id: String },
    /// Item cannot be released (still has dependencies).
    ReleaseBlocked { item_id: String, reason: String },
    /// Item escaped quarantine (violation detected).
    EscapeDetected { item_id: String, reason: String },
    /// Quarantine is full.
    QuarantineFull { capacity: usize },
    /// Access denied to quarantined item.
    AccessDenied { item_id: String, operation: String },
}

impl fmt::Display for QuarantineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuarantineError::AlreadyQuarantined { item_id } => {
                write!(f, "Item '{}' is already quarantined", item_id)
            }
            QuarantineError::NotQuarantined { item_id } => {
                write!(f, "Item '{}' is not quarantined", item_id)
            }
            QuarantineError::ReleaseBlocked { item_id, reason } => {
                write!(f, "Cannot release '{}': {}", item_id, reason)
            }
            QuarantineError::EscapeDetected { item_id, reason } => {
                write!(f, "Escape detected for '{}': {}", item_id, reason)
            }
            QuarantineError::QuarantineFull { capacity } => {
                write!(f, "Quarantine is full (capacity: {})", capacity)
            }
            QuarantineError::AccessDenied { item_id, operation } => {
                write!(
                    f,
                    "Access denied to '{}' for operation '{}'",
                    item_id, operation
                )
            }
        }
    }
}

impl std::error::Error for QuarantineError {}

// =============================================================================
// Quarantine Item Trait
// =============================================================================

/// Trait for items that can be quarantined.
pub trait QuarantineItem: Send + Sync {
    /// Returns the unique item ID.
    fn id(&self) -> &str;

    /// Returns whether the item is currently quarantined.
    fn is_quarantined(&self) -> bool;

    /// Sets the quarantined state.
    fn set_quarantined(&mut self, quarantined: bool);

    /// Returns whether the item prevents propagation when quarantined.
    fn prevents_propagation(&self) -> bool;

    /// Returns whether the item prevents mutation when quarantined.
    fn prevents_mutation(&self) -> bool;

    /// Returns the item's dependencies (items that depend on this one).
    fn dependencies(&self) -> Vec<String>;

    /// Returns the item's dependents (items this one depends on).
    fn dependents(&self) -> Vec<String>;
}

// =============================================================================
// Simple Quarantine Item
// =============================================================================

/// A simple quarantinable item for testing.
#[derive(Debug, Clone)]
pub struct SimpleQuarantineItem {
    /// Item ID.
    pub id: String,
    /// Whether currently quarantined.
    quarantined: bool,
    /// Whether prevents propagation.
    pub propagation_blocked: bool,
    /// Whether prevents mutation.
    pub mutation_blocked: bool,
    /// Item dependencies.
    pub deps: Vec<String>,
    /// Item dependents.
    pub dependents: Vec<String>,
}

impl SimpleQuarantineItem {
    /// Creates a new simple quarantine item.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            quarantined: false,
            propagation_blocked: true,
            mutation_blocked: true,
            deps: Vec::new(),
            dependents: Vec::new(),
        }
    }

    /// Sets propagation blocking.
    pub fn with_propagation_blocked(mut self, blocked: bool) -> Self {
        self.propagation_blocked = blocked;
        self
    }

    /// Sets mutation blocking.
    pub fn with_mutation_blocked(mut self, blocked: bool) -> Self {
        self.mutation_blocked = blocked;
        self
    }

    /// Sets dependencies.
    pub fn with_deps(mut self, deps: Vec<String>) -> Self {
        self.deps = deps;
        self
    }

    /// Sets dependents.
    pub fn with_dependents(mut self, dependents: Vec<String>) -> Self {
        self.dependents = dependents;
        self
    }
}

impl QuarantineItem for SimpleQuarantineItem {
    fn id(&self) -> &str {
        &self.id
    }

    fn is_quarantined(&self) -> bool {
        self.quarantined
    }

    fn set_quarantined(&mut self, quarantined: bool) {
        self.quarantined = quarantined;
    }

    fn prevents_propagation(&self) -> bool {
        self.propagation_blocked
    }

    fn prevents_mutation(&self) -> bool {
        self.mutation_blocked
    }

    fn dependencies(&self) -> Vec<String> {
        self.deps.clone()
    }

    fn dependents(&self) -> Vec<String> {
        self.dependents.clone()
    }
}

// =============================================================================
// Quarantine Entry
// =============================================================================

/// An entry in a quarantine container.
#[derive(Debug, Clone)]
pub struct QuarantineEntry<T: QuarantineItem> {
    /// The quarantined item.
    pub item: T,
    /// Quarantine level.
    pub level: QuarantineLevel,
    /// Reason for quarantine.
    pub reason: String,
    /// When quarantined.
    pub quarantined_at: Instant,
    /// Audit trail for this entry.
    pub events: Vec<QuarantineEvent>,
}

impl<T: QuarantineItem> QuarantineEntry<T> {
    /// Creates a new quarantine entry.
    pub fn new(item: T, level: QuarantineLevel, reason: impl Into<String>) -> Self {
        Self {
            item,
            level,
            reason: reason.into(),
            quarantined_at: Instant::now(),
            events: Vec::new(),
        }
    }

    /// Records an event.
    pub fn record_event(&mut self, event: QuarantineEvent) {
        self.events.push(event);
    }

    /// Returns how long the item has been quarantined.
    pub fn duration(&self) -> Duration {
        self.quarantined_at.elapsed()
    }
}

// =============================================================================
// Quarantine Stats
// =============================================================================

/// Statistics for a quarantine container.
#[derive(Debug, Clone, Default)]
pub struct QuarantineStats {
    /// Total items quarantined.
    pub total_quarantined: u64,
    /// Currently quarantined.
    pub currently_quarantined: usize,
    /// Total released.
    pub total_released: u64,
    /// Total recovered.
    pub total_recovered: u64,
    /// Total escape attempts.
    pub escape_attempts: u64,
    /// Total propagation blocks.
    pub propagation_blocks: u64,
    /// Total mutation blocks.
    pub mutation_blocks: u64,
    /// Total access denials.
    pub access_denials: u64,
}

impl fmt::Display for QuarantineStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "QuarantineStats[quarantined={}, active={}, released={}, recovered={}, escapes={}, prop_blocks={}, mut_blocks={}]",
            self.total_quarantined, self.currently_quarantined,
            self.total_released, self.total_recovered,
            self.escape_attempts, self.propagation_blocks, self.mutation_blocks
        )
    }
}

// =============================================================================
// Quarantine Container
// =============================================================================

/// A container for quarantined items of a specific type.
pub struct Quarantine<T: QuarantineItem> {
    /// Quarantine name.
    name: String,
    /// Quarantine level.
    level: QuarantineLevel,
    /// Quarantined entries.
    entries: Mutex<HashMap<String, QuarantineEntry<T>>>,
    /// Maximum capacity.
    capacity: usize,
    /// Statistics.
    stats: Mutex<QuarantineStats>,
    /// Global audit trail.
    audit_trail: Mutex<Vec<QuarantineEvent>>,
}

impl<T: QuarantineItem> Quarantine<T> {
    /// Creates a new quarantine container.
    pub fn new(name: impl Into<String>, level: QuarantineLevel, capacity: usize) -> Self {
        Self {
            name: name.into(),
            level,
            entries: Mutex::new(HashMap::new()),
            capacity,
            stats: Mutex::new(QuarantineStats::default()),
            audit_trail: Mutex::new(Vec::new()),
        }
    }

    /// Creates with default capacity (1000).
    pub fn with_level(name: impl Into<String>, level: QuarantineLevel) -> Self {
        Self::new(name, level, 1000)
    }

    /// Quarantines an item.
    pub fn quarantine(
        &self,
        mut item: T,
        reason: impl Into<String>,
    ) -> Result<(), QuarantineError> {
        let item_id = item.id().to_string();

        // Check if already quarantined
        {
            let entries = self.entries.lock().unwrap();
            if entries.contains_key(&item_id) {
                return Err(QuarantineError::AlreadyQuarantined {
                    item_id: item_id.clone(),
                });
            }
        }

        // Check capacity
        {
            let entries = self.entries.lock().unwrap();
            if entries.len() >= self.capacity {
                return Err(QuarantineError::QuarantineFull {
                    capacity: self.capacity,
                });
            }
        }

        // Set quarantined state
        item.set_quarantined(true);

        // Create entry
        let reason_str = reason.into();
        let mut entry = QuarantineEntry::new(item, self.level, &reason_str);

        // Record quarantine event
        let event = QuarantineEvent {
            timestamp: Instant::now(),
            event_type: QuarantineEventType::Quarantined,
            item_id: item_id.clone(),
            reason: reason_str.clone(),
            performed_by: "system".to_string(),
        };
        entry.record_event(event.clone());

        // Add to quarantine
        self.entries.lock().unwrap().insert(item_id.clone(), entry);

        // Record in global audit trail
        self.audit_trail.lock().unwrap().push(event);

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_quarantined += 1;
            stats.currently_quarantined = self.entries.lock().unwrap().len();
        }

        Ok(())
    }

    /// Releases an item from quarantine.
    pub fn release(&self, item_id: &str, performed_by: &str) -> Result<T, QuarantineError> {
        let mut entries = self.entries.lock().unwrap();
        let entry = entries
            .get_mut(item_id)
            .ok_or_else(|| QuarantineError::NotQuarantined {
                item_id: item_id.to_string(),
            })?;

        // Record release event
        let event = QuarantineEvent {
            timestamp: Instant::now(),
            event_type: QuarantineEventType::Released,
            item_id: item_id.to_string(),
            reason: "Released from quarantine".to_string(),
            performed_by: performed_by.to_string(),
        };
        entry.record_event(event.clone());

        // Remove from quarantine
        let mut entry = entries.remove(item_id).unwrap();
        entry.item.set_quarantined(false);

        // Record in global audit trail
        self.audit_trail.lock().unwrap().push(event);

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_released += 1;
            stats.currently_quarantined = entries.len();
        }

        Ok(entry.item)
    }

    /// Recovers an item (release with verification).
    pub fn recover(
        &self,
        item_id: &str,
        performed_by: &str,
        verification: &dyn Fn(&T) -> bool,
    ) -> Result<T, QuarantineError> {
        let entries = self.entries.lock().unwrap();
        let entry = entries
            .get(item_id)
            .ok_or_else(|| QuarantineError::NotQuarantined {
                item_id: item_id.to_string(),
            })?;

        // Verify the item is ready for recovery
        if !verification(&entry.item) {
            return Err(QuarantineError::ReleaseBlocked {
                item_id: item_id.to_string(),
                reason: "Verification failed".to_string(),
            });
        }

        drop(entries);

        // Release the item
        let mut item = self.release(item_id, performed_by)?;

        // Record recovery event
        let event = QuarantineEvent {
            timestamp: Instant::now(),
            event_type: QuarantineEventType::Recovered,
            item_id: item_id.to_string(),
            reason: "Recovered after verification".to_string(),
            performed_by: performed_by.to_string(),
        };
        self.audit_trail.lock().unwrap().push(event);

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_recovered += 1;
        }

        item.set_quarantined(false);
        Ok(item)
    }

    /// Checks if an item can propagate (not quarantined or quarantine allows it).
    pub fn can_propagate(&self, item_id: &str) -> bool {
        let entries = self.entries.lock().unwrap();
        if let Some(entry) = entries.get(item_id) {
            !entry.item.prevents_propagation()
        } else {
            true // Not quarantined, can propagate
        }
    }

    /// Checks if an item can be mutated (not quarantined or quarantine allows it).
    pub fn can_mutate(&self, item_id: &str) -> bool {
        let entries = self.entries.lock().unwrap();
        if let Some(entry) = entries.get(item_id) {
            !entry.item.prevents_mutation()
        } else {
            true // Not quarantined, can mutate
        }
    }

    /// Attempts to access a quarantined item (returns error if denied).
    pub fn check_access(&self, item_id: &str, operation: &str) -> Result<(), QuarantineError> {
        let entries = self.entries.lock().unwrap();
        if let Some(entry) = entries.get(item_id) {
            // Strict and Emergency quarantine deny all access
            if entry.level == QuarantineLevel::Strict || entry.level == QuarantineLevel::Emergency {
                // Record access denial
                let event = QuarantineEvent {
                    timestamp: Instant::now(),
                    event_type: QuarantineEventType::AccessDenied,
                    item_id: item_id.to_string(),
                    reason: format!("Access denied: quarantine level {}", entry.level),
                    performed_by: "system".to_string(),
                };

                if let Ok(mut stats) = self.stats.lock() {
                    stats.access_denials += 1;
                }

                drop(entries);
                self.audit_trail.lock().unwrap().push(event);

                return Err(QuarantineError::AccessDenied {
                    item_id: item_id.to_string(),
                    operation: operation.to_string(),
                });
            }

            // Soft and Normal quarantine: allow reads, block writes
            if operation == "write" || operation == "mutate" {
                let event = QuarantineEvent {
                    timestamp: Instant::now(),
                    event_type: QuarantineEventType::MutationBlocked,
                    item_id: item_id.to_string(),
                    reason: format!("Mutation blocked: quarantine level {}", entry.level),
                    performed_by: "system".to_string(),
                };

                if let Ok(mut stats) = self.stats.lock() {
                    stats.mutation_blocks += 1;
                }

                drop(entries);
                self.audit_trail.lock().unwrap().push(event);

                return Err(QuarantineError::AccessDenied {
                    item_id: item_id.to_string(),
                    operation: operation.to_string(),
                });
            }
        }

        Ok(())
    }

    /// Checks if an item is quarantined.
    pub fn is_quarantined(&self, item_id: &str) -> bool {
        self.entries.lock().unwrap().contains_key(item_id)
    }

    /// Gets an entry by ID.
    /// Returns the quarantine duration for an item.
    pub fn quarantine_duration(&self, item_id: &str) -> Option<Duration> {
        self.entries
            .lock()
            .unwrap()
            .get(item_id)
            .map(|e| e.duration())
    }

    /// Returns all quarantined item IDs.
    pub fn quarantined_ids(&self) -> Vec<String> {
        self.entries.lock().unwrap().keys().cloned().collect()
    }

    /// Returns the number of quarantined items.
    pub fn len(&self) -> usize {
        self.entries.lock().unwrap().len()
    }

    /// Returns true if quarantine is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.lock().unwrap().is_empty()
    }

    /// Returns quarantine name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns quarantine level.
    pub fn level(&self) -> QuarantineLevel {
        self.level
    }

    /// Returns statistics.
    pub fn stats(&self) -> QuarantineStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Returns the global audit trail.
    pub fn audit_trail(&self) -> Vec<QuarantineEvent> {
        self.audit_trail
            .lock()
            .map(|t| t.clone())
            .unwrap_or_default()
    }

    /// Clears the quarantine (removes all entries).
    pub fn clear(&self) {
        self.entries.lock().unwrap().clear();
        if let Ok(mut stats) = self.stats.lock() {
            stats.currently_quarantined = 0;
        }
    }
}

// =============================================================================
// Quarantine Type
// =============================================================================

/// Types of quarantinable entities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuarantineType {
    Request,
    MemoryNode,
    MemoryEdge,
    Transaction,
    Snapshot,
    Job,
    Subsystem,
    Dependency,
    Namespace,
    Tenant,
}

impl fmt::Display for QuarantineType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuarantineType::Request => write!(f, "REQUEST"),
            QuarantineType::MemoryNode => write!(f, "MEMORY_NODE"),
            QuarantineType::MemoryEdge => write!(f, "MEMORY_EDGE"),
            QuarantineType::Transaction => write!(f, "TRANSACTION"),
            QuarantineType::Snapshot => write!(f, "SNAPSHOT"),
            QuarantineType::Job => write!(f, "JOB"),
            QuarantineType::Subsystem => write!(f, "SUBSYSTEM"),
            QuarantineType::Dependency => write!(f, "DEPENDENCY"),
            QuarantineType::Namespace => write!(f, "NAMESPACE"),
            QuarantineType::Tenant => write!(f, "TENANT"),
        }
    }
}

// =============================================================================
// Quarantine Fabric Stats
// =============================================================================

/// Statistics for the entire quarantine fabric.
#[derive(Debug, Clone, Default)]
pub struct FabricStats {
    /// Total items across all quarantines.
    pub total_quarantined: u64,
    /// Total releases.
    pub total_releases: u64,
    /// Total recoveries.
    pub total_recoveries: u64,
    /// Total escape attempts.
    pub total_escape_attempts: u64,
    /// Per-type counts.
    pub type_counts: HashMap<String, usize>,
}

impl fmt::Display for FabricStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "FabricStats[quarantined={}, released={}, recovered={}, escapes={}, types={}]",
            self.total_quarantined,
            self.total_releases,
            self.total_recoveries,
            self.total_escape_attempts,
            self.type_counts.len()
        )
    }
}

// =============================================================================
// Quarantine Fabric
// =============================================================================

/// Main quarantine fabric managing multiple quarantine containers.
pub struct QuarantineFabric {
    /// Quarantine containers by type.
    quarantines: Mutex<HashMap<QuarantineType, Arc<dyn QuarantineContainer>>>,
    /// Global stats.
    stats: Mutex<FabricStats>,
    /// Global audit trail.
    audit_trail: Mutex<Vec<QuarantineEvent>>,
}

/// Trait for type-erased quarantine containers.
trait QuarantineContainer: Send + Sync {
    /// Returns the number of items.
    fn len(&self) -> usize;
    /// Clears the container.
    fn clear(&self);
}

impl<T: QuarantineItem + 'static> QuarantineContainer for Quarantine<T> {
    fn len(&self) -> usize {
        Quarantine::<T>::len(self)
    }

    fn clear(&self) {
        Quarantine::<T>::clear(self)
    }
}

impl QuarantineFabric {
    /// Creates a new quarantine fabric.
    pub fn new() -> Self {
        Self {
            quarantines: Mutex::new(HashMap::new()),
            stats: Mutex::new(FabricStats::default()),
            audit_trail: Mutex::new(Vec::new()),
        }
    }

    /// Registers a quarantine container for a type.
    pub fn register_quarantine<T: QuarantineItem + 'static>(
        &self,
        q_type: QuarantineType,
        quarantine: Arc<Quarantine<T>>,
    ) {
        self.quarantines.lock().unwrap().insert(q_type, quarantine);
    }

    /// Returns the total number of quarantined items across all types.
    pub fn total_quarantined(&self) -> usize {
        self.quarantines
            .lock()
            .unwrap()
            .values()
            .map(|q| q.len())
            .sum()
    }

    /// Returns statistics.
    pub fn stats(&self) -> FabricStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Returns the global audit trail.
    pub fn audit_trail(&self) -> Vec<QuarantineEvent> {
        self.audit_trail
            .lock()
            .map(|t| t.clone())
            .unwrap_or_default()
    }

    /// Clears all quarantines.
    pub fn clear_all(&self) {
        if let Ok(quarantines) = self.quarantines.lock() {
            for q in quarantines.values() {
                q.clear();
            }
        }
    }
}

impl Default for QuarantineFabric {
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

    // --- QuarantineStatus Tests ---

    #[test]
    fn test_quarantine_status_display() {
        assert_eq!(format!("{}", QuarantineStatus::Active), "ACTIVE");
        assert_eq!(format!("{}", QuarantineStatus::Released), "RELEASED");
        assert_eq!(format!("{}", QuarantineStatus::Escaped), "ESCAPED");
        assert_eq!(format!("{}", QuarantineStatus::Recovered), "RECOVERED");
    }

    // --- QuarantineLevel Tests ---

    #[test]
    fn test_quarantine_level_ordering() {
        assert!(QuarantineLevel::Soft < QuarantineLevel::Normal);
        assert!(QuarantineLevel::Normal < QuarantineLevel::Strict);
        assert!(QuarantineLevel::Strict < QuarantineLevel::Emergency);
    }

    #[test]
    fn test_quarantine_level_display() {
        assert_eq!(format!("{}", QuarantineLevel::Soft), "SOFT");
        assert_eq!(format!("{}", QuarantineLevel::Emergency), "EMERGENCY");
    }

    // --- SimpleQuarantineItem Tests ---

    #[test]
    fn test_simple_item_basic() {
        let item = SimpleQuarantineItem::new("item1");
        assert_eq!(item.id(), "item1");
        assert!(!item.is_quarantined());
        assert!(item.prevents_propagation());
        assert!(item.prevents_mutation());
    }

    #[test]
    fn test_simple_item_set_quarantined() {
        let mut item = SimpleQuarantineItem::new("item1");
        item.set_quarantined(true);
        assert!(item.is_quarantined());
    }

    #[test]
    fn test_simple_item_builder() {
        let item = SimpleQuarantineItem::new("item1")
            .with_propagation_blocked(false)
            .with_mutation_blocked(false)
            .with_deps(vec!["dep1".to_string()])
            .with_dependents(vec!["dep2".to_string()]);

        assert!(!item.prevents_propagation());
        assert!(!item.prevents_mutation());
        assert_eq!(item.dependencies(), vec!["dep1"]);
        assert_eq!(item.dependents(), vec!["dep2"]);
    }

    // --- Quarantine Tests ---

    #[test]
    fn test_quarantine_basic() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);
        let item = SimpleQuarantineItem::new("item1");

        assert!(q.quarantine(item, "test reason").is_ok());
        assert!(q.is_quarantined("item1"));
        assert_eq!(q.len(), 1);
    }

    #[test]
    fn test_quarantine_already_quarantined() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);
        let item1 = SimpleQuarantineItem::new("item1");
        let item2 = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item1, "first");
        let result = q.quarantine(item2, "second");
        assert!(result.is_err());
    }

    #[test]
    fn test_quarantine_release() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);
        let item = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item, "test").unwrap();
        let released = q.release("item1", "admin").unwrap();

        assert!(!released.is_quarantined());
        assert!(!q.is_quarantined("item1"));
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn test_quarantine_release_not_quarantined() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);
        let result = q.release("nonexistent", "admin");
        assert!(result.is_err());
    }

    #[test]
    fn test_quarantine_recover() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);
        let item = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item, "test").unwrap();

        let recovered = q.recover("item1", "admin", &|_| true);
        assert!(recovered.is_ok());
        assert!(!q.is_quarantined("item1"));
    }

    #[test]
    fn test_quarantine_recover_verification_fails() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);
        let item = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item, "test").unwrap();

        let result = q.recover("item1", "admin", &|_| false);
        assert!(result.is_err());
        assert!(q.is_quarantined("item1")); // Still quarantined
    }

    #[test]
    fn test_quarantine_propagation_blocked() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);
        let item = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item, "test").unwrap();
        assert!(!q.can_propagate("item1"));
    }

    #[test]
    fn test_quarantine_mutation_blocked() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);
        let item = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item, "test").unwrap();
        assert!(!q.can_mutate("item1"));
    }

    #[test]
    fn test_quarantine_access_denied_strict() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Strict, 100);
        let item = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item, "test").unwrap();
        let result = q.check_access("item1", "read");
        assert!(result.is_err());
    }

    #[test]
    fn test_quarantine_access_allowed_soft_read() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Soft, 100);
        let item = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item, "test").unwrap();
        let result = q.check_access("item1", "read");
        assert!(result.is_ok());
    }

    #[test]
    fn test_quarantine_access_denied_soft_write() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Soft, 100);
        let item = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item, "test").unwrap();
        let result = q.check_access("item1", "write");
        assert!(result.is_err());
    }

    #[test]
    fn test_quarantine_capacity() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 2);

        let _ = q
            .quarantine(SimpleQuarantineItem::new("i1"), "test")
            .unwrap();
        let _ = q
            .quarantine(SimpleQuarantineItem::new("i2"), "test")
            .unwrap();

        let result = q.quarantine(SimpleQuarantineItem::new("i3"), "test");
        assert!(result.is_err());
    }

    #[test]
    fn test_quarantine_audit_trail() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);
        let item = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item, "reason").unwrap();
        let _ = q.release("item1", "admin");

        let trail = q.audit_trail();
        assert_eq!(trail.len(), 2);
        assert_eq!(trail[0].event_type, QuarantineEventType::Quarantined);
        assert_eq!(trail[1].event_type, QuarantineEventType::Released);
    }

    #[test]
    fn test_quarantine_stats() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);

        let _ = q
            .quarantine(SimpleQuarantineItem::new("i1"), "test")
            .unwrap();
        let _ = q.release("i1", "admin");

        let stats = q.stats();
        assert_eq!(stats.total_quarantined, 1);
        assert_eq!(stats.total_released, 1);
    }

    #[test]
    fn test_quarantine_entry_duration() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);
        let item = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item, "test").unwrap();
        thread::sleep(Duration::from_millis(20));
        let duration = q.quarantine_duration("item1").unwrap();
        assert!(duration >= Duration::from_millis(10));
    }

    #[test]
    fn test_quarantine_quarantined_ids() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);

        let _ = q
            .quarantine(SimpleQuarantineItem::new("i1"), "test")
            .unwrap();
        let _ = q
            .quarantine(SimpleQuarantineItem::new("i2"), "test")
            .unwrap();

        let ids = q.quarantined_ids();
        assert_eq!(ids.len(), 2);
        assert!(ids.contains(&"i1".to_string()));
        assert!(ids.contains(&"i2".to_string()));
    }

    #[test]
    fn test_quarantine_clear() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);

        let _ = q
            .quarantine(SimpleQuarantineItem::new("i1"), "test")
            .unwrap();
        let _ = q
            .quarantine(SimpleQuarantineItem::new("i2"), "test")
            .unwrap();

        q.clear();
        assert!(q.is_empty());
    }

    #[test]
    fn test_quarantine_name_and_level() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("my_quarantine", QuarantineLevel::Emergency, 100);
        assert_eq!(q.name(), "my_quarantine");
        assert_eq!(q.level(), QuarantineLevel::Emergency);
    }

    #[test]
    fn test_quarantine_with_level() {
        let q = Quarantine::<SimpleQuarantineItem>::with_level("test", QuarantineLevel::Strict);
        assert_eq!(q.level(), QuarantineLevel::Strict);
        assert_eq!(q.len(), 0);
    }

    // --- QuarantineType Tests ---

    #[test]
    fn test_quarantine_type_display() {
        assert_eq!(format!("{}", QuarantineType::Request), "REQUEST");
        assert_eq!(format!("{}", QuarantineType::MemoryNode), "MEMORY_NODE");
        assert_eq!(format!("{}", QuarantineType::Tenant), "TENANT");
    }

    // --- QuarantineEvent Tests ---

    #[test]
    fn test_quarantine_event_display() {
        assert_eq!(
            format!("{}", QuarantineEventType::Quarantined),
            "QUARANTINED"
        );
        assert_eq!(
            format!("{}", QuarantineEventType::PropagationBlocked),
            "PROPAGATION_BLOCKED"
        );
    }

    // --- QuarantineError Tests ---

    #[test]
    fn test_quarantine_error_display() {
        let err = QuarantineError::AlreadyQuarantined {
            item_id: "item1".to_string(),
        };
        assert!(format!("{}", err).contains("item1"));

        let err = QuarantineError::QuarantineFull { capacity: 100 };
        assert!(format!("{}", err).contains("100"));
    }

    // --- QuarantineFabric Tests ---

    #[test]
    fn test_fabric_creation() {
        let fabric = QuarantineFabric::new();
        assert_eq!(fabric.total_quarantined(), 0);
    }

    #[test]
    fn test_fabric_register_and_total() {
        let fabric = QuarantineFabric::new();
        let q = Arc::new(Quarantine::<SimpleQuarantineItem>::new(
            "test",
            QuarantineLevel::Normal,
            100,
        ));

        fabric.register_quarantine(QuarantineType::Request, q.clone());

        let item = SimpleQuarantineItem::new("item1");
        let _ = q.quarantine(item, "test");

        assert_eq!(fabric.total_quarantined(), 1);
    }

    #[test]
    fn test_fabric_stats() {
        let fabric = QuarantineFabric::new();
        let stats = fabric.stats();
        assert_eq!(stats.total_quarantined, 0);
    }

    #[test]
    fn test_fabric_audit_trail() {
        let fabric = QuarantineFabric::new();
        let trail = fabric.audit_trail();
        assert!(trail.is_empty());
    }

    #[test]
    fn test_fabric_clear_all() {
        let fabric = QuarantineFabric::new();
        let q = Arc::new(Quarantine::<SimpleQuarantineItem>::new(
            "test",
            QuarantineLevel::Normal,
            100,
        ));

        fabric.register_quarantine(QuarantineType::Request, q.clone());

        let _ = q.quarantine(SimpleQuarantineItem::new("i1"), "test");
        let _ = q.quarantine(SimpleQuarantineItem::new("i2"), "test");

        fabric.clear_all();
        assert!(q.is_empty());
    }

    #[test]
    fn test_fabric_default() {
        let fabric = QuarantineFabric::default();
        assert_eq!(fabric.total_quarantined(), 0);
    }

    // --- Quarantine Stats Display ---

    #[test]
    fn test_quarantine_stats_display() {
        let stats = QuarantineStats::default();
        let display = format!("{}", stats);
        assert!(display.contains("quarantined=0"));
    }

    #[test]
    fn test_fabric_stats_display() {
        let stats = FabricStats::default();
        let display = format!("{}", stats);
        assert!(display.contains("quarantined=0"));
    }

    // --- Cross-thread tests ---

    #[test]
    fn test_concurrent_quarantine() {
        let q = Arc::new(Quarantine::<SimpleQuarantineItem>::new(
            "test",
            QuarantineLevel::Normal,
            1000,
        ));

        let mut handles = vec![];
        for i in 0..4 {
            let q = q.clone();
            handles.push(thread::spawn(move || {
                let item = SimpleQuarantineItem::new(format!("item{}", i));
                let _ = q.quarantine(item, "test");
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(q.len(), 4);
    }

    #[test]
    fn test_quarantine_prevents_escape() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Strict, 100);
        let item = SimpleQuarantineItem::new("item1");

        let _ = q.quarantine(item, "test").unwrap();

        // Try to access - should be denied
        let result = q.check_access("item1", "read");
        assert!(result.is_err());

        // Item should still be quarantined
        assert!(q.is_quarantined("item1"));
    }

    // --- QuarantineEntry Tests ---

    #[test]
    fn test_quarantine_entry_record_event() {
        let item = SimpleQuarantineItem::new("item1");
        let mut entry = QuarantineEntry::new(item, QuarantineLevel::Normal, "test");

        let event = QuarantineEvent {
            timestamp: Instant::now(),
            event_type: QuarantineEventType::Quarantined,
            item_id: "item1".to_string(),
            reason: "test".to_string(),
            performed_by: "system".to_string(),
        };

        entry.record_event(event);
        assert_eq!(entry.events.len(), 1);
    }

    #[test]
    fn test_quarantine_entry_clone() {
        let item = SimpleQuarantineItem::new("item1");
        let entry = QuarantineEntry::new(item, QuarantineLevel::Normal, "test");
        let cloned = entry.clone();
        assert_eq!(cloned.item.id(), "item1");
    }

    // --- Propagation prevention test ---

    #[test]
    fn test_propagation_prevention() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);

        // Item that allows propagation
        let mut item = SimpleQuarantineItem::new("item1");
        item.propagation_blocked = false;

        let _ = q.quarantine(item, "test").unwrap();

        // Should allow propagation since item doesn't block it
        assert!(q.can_propagate("item1"));
    }

    #[test]
    fn test_mutation_prevention() {
        let q: Quarantine<SimpleQuarantineItem> =
            Quarantine::new("test", QuarantineLevel::Normal, 100);

        // Item that allows mutation
        let mut item = SimpleQuarantineItem::new("item1");
        item.mutation_blocked = false;

        let _ = q.quarantine(item, "test").unwrap();

        // Should allow mutation since item doesn't block it
        assert!(q.can_mutate("item1"));
    }
}
