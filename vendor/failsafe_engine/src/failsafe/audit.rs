//! Audit Emitter — Immutable audit trail for Safety Kernel operations
//!
//! This module provides append-only audit logging for all safety-critical
//! operations. Once written, audit entries cannot be modified or deleted
//! by any subsystem (SAFETY-014).
//!
//! # Design Principles
//!
//! - **Immutable**: Audit entries are append-only
//! - **Bounded**: Maximum audit buffer size to prevent memory exhaustion
//! - **Deterministic**: Each entry has a monotonically increasing sequence number
//! - **Thread-safe**: Safe for concurrent access from multiple threads
//! - **No unsafe**: Enforced by `#[forbid(unsafe_code)]`

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

// =============================================================================
// Audit Entry
// =============================================================================

/// Unique identifier for an audit entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AuditEntryId(u64);

impl AuditEntryId {
    /// Returns the raw sequence number.
    pub fn sequence(&self) -> u64 {
        self.0
    }
}

impl fmt::Display for AuditEntryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AUDIT-{:08}", self.0)
    }
}

/// Severity of an audit event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AuditSeverity {
    /// Normal operation.
    Info,
    /// Warning condition.
    Warning,
    /// Error condition.
    Error,
    /// Critical safety event.
    Critical,
    /// Catastrophic safety event.
    Catastrophic,
}

impl fmt::Display for AuditSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuditSeverity::Info => write!(f, "INFO"),
            AuditSeverity::Warning => write!(f, "WARNING"),
            AuditSeverity::Error => write!(f, "ERROR"),
            AuditSeverity::Critical => write!(f, "CRITICAL"),
            AuditSeverity::Catastrophic => write!(f, "CATASTROPHIC"),
        }
    }
}

/// Types of audit events.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AuditEvent {
    /// Emergency write block was activated.
    EmergencyWriteBlock { reason: String },
    /// Emergency write block was deactivated.
    EmergencyWriteBlockReleased { reason: String },
    /// Component was quarantined.
    ComponentQuarantined { component: String, reason: String },
    /// Component was released from quarantine.
    ComponentReleased { component: String, reason: String },
    /// Invariant check was performed.
    InvariantChecked { invariant_id: String, passed: bool },
    /// Safety state transition occurred.
    StateTransition {
        from: String,
        to: String,
        reason: String,
    },
    /// Write operation was blocked.
    WriteBlocked { component: String, reason: String },
    /// Write operation was allowed.
    WriteAllowed { component: String },
    /// Authorization check failed.
    AuthorizationDenied {
        component: String,
        namespace: String,
        reason: String,
    },
    /// Kernel health check performed.
    HealthCheck { operational: bool },
    /// Kernel error occurred.
    KernelError { message: String },
}

impl fmt::Display for AuditEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuditEvent::EmergencyWriteBlock { reason } => {
                write!(f, "EMERGENCY_WRITE_BLOCK({})", reason)
            }
            AuditEvent::EmergencyWriteBlockReleased { reason } => {
                write!(f, "EMERGENCY_WRITE_BLOCK_RELEASED({})", reason)
            }
            AuditEvent::ComponentQuarantined { component, reason } => {
                write!(f, "COMPONENT_QUARANTINED({}: {})", component, reason)
            }
            AuditEvent::ComponentReleased { component, reason } => {
                write!(f, "COMPONENT_RELEASED({}: {})", component, reason)
            }
            AuditEvent::InvariantChecked {
                invariant_id,
                passed,
            } => {
                write!(
                    f,
                    "INVARIANT_CHECKED({}: {})",
                    invariant_id,
                    if *passed { "PASS" } else { "FAIL" }
                )
            }
            AuditEvent::StateTransition { from, to, reason } => {
                write!(f, "STATE_TRANSITION({} → {}: {})", from, to, reason)
            }
            AuditEvent::WriteBlocked { component, reason } => {
                write!(f, "WRITE_BLOCKED({}: {})", component, reason)
            }
            AuditEvent::WriteAllowed { component } => {
                write!(f, "WRITE_ALLOWED({})", component)
            }
            AuditEvent::AuthorizationDenied {
                component,
                namespace,
                reason,
            } => {
                write!(
                    f,
                    "AUTHORIZATION_DENIED({} → {}: {})",
                    component, namespace, reason
                )
            }
            AuditEvent::HealthCheck { operational } => {
                write!(
                    f,
                    "HEALTH_CHECK({})",
                    if *operational { "OK" } else { "FAILED" }
                )
            }
            AuditEvent::KernelError { message } => {
                write!(f, "KERNEL_ERROR({})", message)
            }
        }
    }
}

/// An immutable audit log entry.
#[derive(Debug, Clone)]
pub struct AuditEntry {
    /// Unique identifier for this entry.
    pub id: AuditEntryId,
    /// When this entry was created.
    pub timestamp: Instant,
    /// Severity of the event.
    pub severity: AuditSeverity,
    /// The event that occurred.
    pub event: AuditEvent,
    /// Optional additional context.
    pub context: Option<String>,
}

impl fmt::Display for AuditEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {:?} {} {}",
            self.id, self.timestamp, self.severity, self.event
        )
    }
}

// =============================================================================
// Audit Emitter
// =============================================================================

/// Configuration for the audit emitter.
#[derive(Debug, Clone)]
pub struct AuditConfig {
    /// Maximum number of entries to retain in memory.
    pub max_entries: usize,
    /// Minimum severity to record.
    pub min_severity: AuditSeverity,
}

impl Default for AuditConfig {
    fn default() -> Self {
        Self {
            max_entries: 10_000,
            min_severity: AuditSeverity::Info,
        }
    }
}

/// Statistics for the audit emitter.
#[derive(Debug, Clone, Default)]
pub struct AuditStats {
    /// Total entries emitted.
    pub total_entries: u64,
    /// Entries by severity.
    pub by_severity: [u64; 5], // Info, Warning, Error, Critical, Catastrophic
    /// Entries dropped due to buffer full.
    pub dropped_entries: u64,
    /// Entries dropped due to severity filter.
    pub filtered_entries: u64,
}

/// Thread-safe, append-only audit log.
///
/// The audit emitter provides immutable audit logging for all safety-critical
/// operations. Once written, entries cannot be modified or deleted.
pub struct AuditEmitter {
    /// Sequence counter for entry IDs.
    sequence: AtomicU64,
    /// Audit log buffer.
    log: Mutex<VecDeque<AuditEntry>>,
    /// Configuration.
    config: AuditConfig,
    /// Statistics.
    stats: Mutex<AuditStats>,
}

impl AuditEmitter {
    /// Creates a new audit emitter with default configuration.
    pub fn new() -> Self {
        Self::with_config(AuditConfig::default())
    }

    /// Creates a new audit emitter with the given configuration.
    pub fn with_config(config: AuditConfig) -> Self {
        Self {
            sequence: AtomicU64::new(1),
            log: Mutex::new(VecDeque::with_capacity(config.max_entries.min(1000))),
            config,
            stats: Mutex::new(AuditStats::default()),
        }
    }

    /// Emits an audit entry.
    ///
    /// This is the primary method for recording audit events. The entry
    /// is assigned a monotonically increasing sequence number and appended
    /// to the log.
    pub fn emit(&self, severity: AuditSeverity, event: AuditEvent) -> AuditEntryId {
        // Check severity filter
        if severity < self.config.min_severity {
            if let Ok(mut stats) = self.stats.lock() {
                stats.filtered_entries += 1;
            }
            return AuditEntryId(0); // Filtered out
        }

        let seq = self.sequence.fetch_add(1, Ordering::SeqCst);
        let entry = AuditEntry {
            id: AuditEntryId(seq),
            timestamp: Instant::now(),
            severity,
            event,
            context: None,
        };

        if let Ok(mut log) = self.log.lock() {
            // Drop oldest if at capacity
            if log.len() >= self.config.max_entries {
                log.pop_front();
                if let Ok(mut stats) = self.stats.lock() {
                    stats.dropped_entries += 1;
                }
            }
            log.push_back(entry);
        }

        if let Ok(mut stats) = self.stats.lock() {
            stats.total_entries += 1;
            let idx = match severity {
                AuditSeverity::Info => 0,
                AuditSeverity::Warning => 1,
                AuditSeverity::Error => 2,
                AuditSeverity::Critical => 3,
                AuditSeverity::Catastrophic => 4,
            };
            stats.by_severity[idx] += 1;
        }

        AuditEntryId(seq)
    }

    /// Emits an audit entry with context.
    pub fn emit_with_context(
        &self,
        severity: AuditSeverity,
        event: AuditEvent,
        context: String,
    ) -> AuditEntryId {
        let seq = self.sequence.fetch_add(1, Ordering::SeqCst);
        let entry = AuditEntry {
            id: AuditEntryId(seq),
            timestamp: Instant::now(),
            severity,
            event,
            context: Some(context),
        };

        if let Ok(mut log) = self.log.lock() {
            if log.len() >= self.config.max_entries {
                log.pop_front();
                if let Ok(mut stats) = self.stats.lock() {
                    stats.dropped_entries += 1;
                }
            }
            log.push_back(entry);
        }

        AuditEntryId(seq)
    }

    /// Returns a snapshot of the audit log.
    pub fn snapshot(&self) -> Vec<AuditEntry> {
        self.log
            .lock()
            .map(|log| log.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Returns the last N audit entries.
    pub fn last_entries(&self, n: usize) -> Vec<AuditEntry> {
        self.log
            .lock()
            .map(|log| log.iter().rev().take(n).cloned().collect())
            .unwrap_or_default()
    }

    /// Returns audit statistics.
    pub fn stats(&self) -> AuditStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Returns the current sequence number.
    pub fn current_sequence(&self) -> u64 {
        self.sequence.load(Ordering::SeqCst)
    }

    /// Clears the audit log (for testing only).
    #[cfg(test)]
    pub fn clear(&self) {
        if let Ok(mut log) = self.log.lock() {
            log.clear();
        }
    }
}

impl Default for AuditEmitter {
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
    fn test_audit_entry_id_display() {
        let id = AuditEntryId(42);
        assert_eq!(id.to_string(), "AUDIT-00000042");
        assert_eq!(id.sequence(), 42);
    }

    #[test]
    fn test_audit_emitter_sequential_ids() {
        let emitter = AuditEmitter::new();
        let id1 = emitter.emit(
            AuditSeverity::Info,
            AuditEvent::HealthCheck { operational: true },
        );
        let id2 = emitter.emit(
            AuditSeverity::Warning,
            AuditEvent::KernelError {
                message: "test".to_string(),
            },
        );
        assert_eq!(id1.sequence() + 1, id2.sequence());
    }

    #[test]
    fn test_audit_emitter_retains_entries() {
        let emitter = AuditEmitter::new();
        emitter.emit(
            AuditSeverity::Info,
            AuditEvent::HealthCheck { operational: true },
        );
        emitter.emit(
            AuditSeverity::Error,
            AuditEvent::KernelError {
                message: "test".to_string(),
            },
        );

        let snapshot = emitter.snapshot();
        assert_eq!(snapshot.len(), 2);
    }

    #[test]
    fn test_audit_emitter_drops_oldest_when_full() {
        let config = AuditConfig {
            max_entries: 3,
            min_severity: AuditSeverity::Info,
        };
        let emitter = AuditEmitter::with_config(config);

        for i in 0..5 {
            emitter.emit(
                AuditSeverity::Info,
                AuditEvent::KernelError {
                    message: format!("msg {}", i),
                },
            );
        }

        let snapshot = emitter.snapshot();
        assert_eq!(snapshot.len(), 3);
        // Should have the last 3 entries
        assert!(snapshot[0].event.to_string().contains("msg 2"));
    }

    #[test]
    fn test_audit_emitter_severity_filter() {
        let config = AuditConfig {
            max_entries: 100,
            min_severity: AuditSeverity::Warning,
        };
        let emitter = AuditEmitter::with_config(config);

        emitter.emit(
            AuditSeverity::Info,
            AuditEvent::HealthCheck { operational: true },
        );
        emitter.emit(
            AuditSeverity::Warning,
            AuditEvent::KernelError {
                message: "test".to_string(),
            },
        );

        let stats = emitter.stats();
        assert_eq!(stats.total_entries, 1);
        assert_eq!(stats.filtered_entries, 1);
    }

    #[test]
    fn test_audit_emitter_stats() {
        let emitter = AuditEmitter::new();
        emitter.emit(
            AuditSeverity::Info,
            AuditEvent::HealthCheck { operational: true },
        );
        emitter.emit(
            AuditSeverity::Critical,
            AuditEvent::EmergencyWriteBlock {
                reason: "test".to_string(),
            },
        );

        let stats = emitter.stats();
        assert_eq!(stats.total_entries, 2);
        assert_eq!(stats.by_severity[0], 1); // Info
        assert_eq!(stats.by_severity[3], 1); // Critical
    }

    #[test]
    fn test_audit_emitter_last_entries() {
        let emitter = AuditEmitter::new();
        for i in 0..10 {
            emitter.emit(
                AuditSeverity::Info,
                AuditEvent::KernelError {
                    message: format!("msg {}", i),
                },
            );
        }

        let last_3 = emitter.last_entries(3);
        assert_eq!(last_3.len(), 3);
    }

    #[test]
    fn test_audit_event_display() {
        let event = AuditEvent::ComponentQuarantined {
            component: "test".to_string(),
            reason: "violation".to_string(),
        };
        assert!(event.to_string().contains("COMPONENT_QUARANTINED"));
    }
}
