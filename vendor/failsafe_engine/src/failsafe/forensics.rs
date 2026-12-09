//! Forensic Incident System
//!
//! Complete incident tracing with fingerprinting, propagation path recording,
//! and outcome determination. Every failure leaves a forensic trace.
//!
//! # Forensic Capabilities
//!
//! - **Incident recording** with full context
//! - **Fingerprint generation** for incident matching
//! - **Propagation path** tracking across components
//! - **State transition** recording
//! - **Outcome determination** for learning

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

// ============================================================================
// Core Types
// ============================================================================

/// Incident severity
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum IncidentSeverity {
    Info,
    Warning,
    Error,
    Critical,
    Catastrophic,
}

impl fmt::Display for IncidentSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IncidentSeverity::Info => write!(f, "Info"),
            IncidentSeverity::Warning => write!(f, "Warning"),
            IncidentSeverity::Error => write!(f, "Error"),
            IncidentSeverity::Critical => write!(f, "Critical"),
            IncidentSeverity::Catastrophic => write!(f, "Catastrophic"),
        }
    }
}

/// Incident outcome
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IncidentOutcome {
    Contained,
    Recovered,
    Degraded,
    Escalated,
    Unknown,
}

impl fmt::Display for IncidentOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IncidentOutcome::Contained => write!(f, "Contained"),
            IncidentOutcome::Recovered => write!(f, "Recovered"),
            IncidentOutcome::Degraded => write!(f, "Degraded"),
            IncidentOutcome::Escalated => write!(f, "Escalated"),
            IncidentOutcome::Unknown => write!(f, "Unknown"),
        }
    }
}

/// A propagation event in the incident trace
#[derive(Debug, Clone)]
pub struct PropagationEvent {
    pub component: String,
    pub timestamp: u64,
    pub event_type: String,
    pub details: String,
}

/// A state transition in the incident trace
#[derive(Debug, Clone)]
pub struct ForensicStateTransition {
    pub from_state: String,
    pub to_state: String,
    pub trigger: String,
    pub timestamp: u64,
}

/// An action taken during the incident
#[derive(Debug, Clone)]
pub struct ForensicIncidentAction {
    pub action_type: String,
    pub target: String,
    pub timestamp: u64,
    pub result: String,
}

/// Complete incident trace
#[derive(Debug, Clone)]
pub struct IncidentTrace {
    pub id: u64,
    pub fingerprint: u64,
    pub severity: IncidentSeverity,
    pub source_component: String,
    pub description: String,
    pub propagation_path: Vec<PropagationEvent>,
    pub state_transitions: Vec<ForensicStateTransition>,
    pub actions: Vec<ForensicIncidentAction>,
    pub outcome: IncidentOutcome,
    pub data_integrity: bool,
    pub recovery_possible: bool,
}

impl IncidentTrace {
    pub fn propagation_depth(&self) -> usize {
        self.propagation_path.len()
    }

    pub fn actions_count(&self) -> usize {
        self.actions.len()
    }

    pub fn is_contained(&self) -> bool {
        matches!(
            self.outcome,
            IncidentOutcome::Contained | IncidentOutcome::Recovered
        )
    }
}

impl fmt::Display for IncidentTrace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Incident[{}] {} '{}' depth={} actions={} outcome={}",
            self.id,
            self.severity,
            self.source_component,
            self.propagation_depth(),
            self.actions_count(),
            self.outcome,
        )
    }
}

// ============================================================================
// Fingerprint Generator
// ============================================================================

/// Generates fingerprints for incident matching
pub struct FingerprintGenerator {
    salt: u64,
}

impl FingerprintGenerator {
    pub fn new() -> Self {
        Self {
            salt: 0x9e3779b97f4a7c15,
        }
    }

    /// Generate a fingerprint from incident data
    pub fn generate(&self, component: &str, severity: IncidentSeverity, event_type: &str) -> u64 {
        let mut hash = self.salt;
        for byte in component.as_bytes() {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash ^= severity as u64;
        hash = hash.wrapping_mul(0x100000001b3);
        for byte in event_type.as_bytes() {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash
    }

    /// Check if two fingerprints match
    pub fn matches(&self, f1: u64, f2: u64) -> bool {
        f1 == f2
    }
}

impl Default for FingerprintGenerator {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Incident Store
// ============================================================================

/// Stores incident traces for later analysis
pub struct IncidentStore {
    traces: Mutex<Vec<IncidentTrace>>,
    max_capacity: usize,
    fingerprints: Mutex<HashMap<u64, Vec<u64>>>,
}

impl IncidentStore {
    pub fn new(max_capacity: usize) -> Self {
        Self {
            traces: Mutex::new(Vec::new()),
            max_capacity,
            fingerprints: Mutex::new(HashMap::new()),
        }
    }

    pub fn store(&self, trace: IncidentTrace) {
        if let Ok(mut traces) = self.traces.lock() {
            if traces.len() >= self.max_capacity {
                traces.remove(0);
            }
            let fp = trace.fingerprint;
            traces.push(trace);
            if let Ok(mut fps) = self.fingerprints.lock() {
                let len = traces.len() as u64;
                fps.entry(fp).or_default().push(len - 1);
            }
        }
    }

    pub fn count(&self) -> usize {
        self.traces.lock().map(|t| t.len()).unwrap_or(0)
    }

    pub fn by_severity(&self, severity: IncidentSeverity) -> Vec<IncidentTrace> {
        self.traces
            .lock()
            .map(|t| {
                t.iter()
                    .filter(|tr| tr.severity == severity)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn by_fingerprint(&self, fingerprint: u64) -> Vec<IncidentTrace> {
        self.traces
            .lock()
            .map(|t| {
                t.iter()
                    .filter(|tr| tr.fingerprint == fingerprint)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn all(&self) -> Vec<IncidentTrace> {
        self.traces.lock().map(|v| v.clone()).unwrap_or_default()
    }

    pub fn clear(&self) {
        if let Ok(mut traces) = self.traces.lock() {
            traces.clear();
        }
        if let Ok(mut fps) = self.fingerprints.lock() {
            fps.clear();
        }
    }
}

// ============================================================================
// Forensic Stats
// ============================================================================

#[derive(Debug, Clone, Default)]
pub struct ForensicStats {
    pub total_incidents: usize,
    pub by_severity: HashMap<String, usize>,
    pub by_outcome: HashMap<String, usize>,
    pub avg_propagation_depth: f64,
    pub fingerprints_generated: u64,
}

impl ForensicStats {
    pub fn containment_rate(&self) -> f64 {
        let contained = self.by_outcome.get("Contained").copied().unwrap_or(0)
            + self.by_outcome.get("Recovered").copied().unwrap_or(0);
        if self.total_incidents == 0 {
            return 100.0;
        }
        contained as f64 / self.total_incidents as f64 * 100.0
    }
}

impl fmt::Display for ForensicStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ForensicStats(total={}, containment={:.1}%, avg_depth={:.1})",
            self.total_incidents,
            self.containment_rate(),
            self.avg_propagation_depth,
        )
    }
}

// ============================================================================
// Forensic Incident System (Main Engine)
// ============================================================================

pub struct ForensicIncidentSystem {
    store: IncidentStore,
    fingerprint_gen: FingerprintGenerator,
    stats: Mutex<ForensicStats>,
    counter: AtomicU64,
}

impl ForensicIncidentSystem {
    pub fn new(max_capacity: usize) -> Self {
        Self {
            store: IncidentStore::new(max_capacity),
            fingerprint_gen: FingerprintGenerator::new(),
            stats: Mutex::new(ForensicStats::default()),
            counter: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(10000)
    }

    /// Record an incident and return its trace
    pub fn record_incident(
        &self,
        component: &str,
        severity: IncidentSeverity,
        event_type: &str,
        description: &str,
    ) -> IncidentTrace {
        let id = self.counter.fetch_add(1, Ordering::SeqCst);
        let fingerprint = self
            .fingerprint_gen
            .generate(component, severity, event_type);

        let trace = IncidentTrace {
            id,
            fingerprint,
            severity,
            source_component: component.to_string(),
            description: description.to_string(),
            propagation_path: Vec::new(),
            state_transitions: Vec::new(),
            actions: Vec::new(),
            outcome: IncidentOutcome::Contained,
            data_integrity: true,
            recovery_possible: true,
        };

        self.store.store(trace.clone());
        self.update_stats(&trace);
        trace
    }

    /// Record an incident with propagation
    pub fn record_with_propagation(
        &self,
        component: &str,
        severity: IncidentSeverity,
        event_type: &str,
        description: &str,
        propagation: Vec<PropagationEvent>,
    ) -> IncidentTrace {
        let id = self.counter.fetch_add(1, Ordering::SeqCst);
        let fingerprint = self
            .fingerprint_gen
            .generate(component, severity, event_type);

        let trace = IncidentTrace {
            id,
            fingerprint,
            severity,
            source_component: component.to_string(),
            description: description.to_string(),
            propagation_path: propagation,
            state_transitions: Vec::new(),
            actions: Vec::new(),
            outcome: IncidentOutcome::Contained,
            data_integrity: true,
            recovery_possible: true,
        };

        self.store.store(trace.clone());
        self.update_stats(&trace);
        trace
    }

    /// Match an incident against known fingerprints
    pub fn match_fingerprint(
        &self,
        component: &str,
        severity: IncidentSeverity,
        event_type: &str,
    ) -> Vec<IncidentTrace> {
        let fp = self
            .fingerprint_gen
            .generate(component, severity, event_type);
        self.store.by_fingerprint(fp)
    }

    /// Get incidents by severity
    pub fn by_severity(&self, severity: IncidentSeverity) -> Vec<IncidentTrace> {
        self.store.by_severity(severity)
    }

    /// Get all incidents
    pub fn all_incidents(&self) -> Vec<IncidentTrace> {
        self.store.all()
    }

    /// Get incident count
    pub fn incident_count(&self) -> usize {
        self.store.count()
    }

    /// Get statistics
    pub fn stats(&self) -> ForensicStats {
        self.stats.lock().map(|v| v.clone()).unwrap_or_default()
    }

    /// Clear all incidents
    pub fn clear(&self) {
        self.store.clear();
    }

    fn update_stats(&self, trace: &IncidentTrace) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_incidents += 1;
            *stats
                .by_severity
                .entry(trace.severity.to_string())
                .or_insert(0) += 1;
            *stats
                .by_outcome
                .entry(trace.outcome.to_string())
                .or_insert(0) += 1;
            let depth = trace.propagation_depth() as f64;
            let n = stats.total_incidents as f64;
            stats.avg_propagation_depth = (stats.avg_propagation_depth * (n - 1.0) + depth) / n;
            stats.fingerprints_generated += 1;
        }
    }
}

impl Default for ForensicIncidentSystem {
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

    #[test]
    fn test_severity_ordering() {
        assert!(IncidentSeverity::Info < IncidentSeverity::Catastrophic);
    }

    #[test]
    fn test_severity_display() {
        assert_eq!(format!("{}", IncidentSeverity::Critical), "Critical");
    }

    #[test]
    fn test_outcome_display() {
        assert_eq!(format!("{}", IncidentOutcome::Contained), "Contained");
    }

    #[test]
    fn test_fingerprint_generator() {
        let gen = FingerprintGenerator::new();
        let fp1 = gen.generate("comp", IncidentSeverity::Error, "event");
        let fp2 = gen.generate("comp", IncidentSeverity::Error, "event");
        let fp3 = gen.generate("comp", IncidentSeverity::Warning, "event");
        assert!(gen.matches(fp1, fp2));
        assert!(!gen.matches(fp1, fp3));
    }

    #[test]
    fn test_incident_store() {
        let store = IncidentStore::new(100);
        assert_eq!(store.count(), 0);
    }

    #[test]
    fn test_incident_store_capacity() {
        let store = IncidentStore::new(2);
        let trace = IncidentTrace {
            id: 0,
            fingerprint: 1,
            severity: IncidentSeverity::Error,
            source_component: "a".into(),
            description: "d".into(),
            propagation_path: vec![],
            state_transitions: vec![],
            actions: vec![],
            outcome: IncidentOutcome::Contained,
            data_integrity: true,
            recovery_possible: true,
        };
        store.store(trace.clone());
        store.store(trace.clone());
        store.store(trace.clone());
        assert_eq!(store.count(), 2);
    }

    #[test]
    fn test_incident_store_by_severity() {
        let store = IncidentStore::new(100);
        let make = |sev: IncidentSeverity| IncidentTrace {
            id: 0,
            fingerprint: 1,
            severity: sev,
            source_component: "a".into(),
            description: "d".into(),
            propagation_path: vec![],
            state_transitions: vec![],
            actions: vec![],
            outcome: IncidentOutcome::Contained,
            data_integrity: true,
            recovery_possible: true,
        };
        store.store(make(IncidentSeverity::Error));
        store.store(make(IncidentSeverity::Critical));
        store.store(make(IncidentSeverity::Error));
        assert_eq!(store.by_severity(IncidentSeverity::Error).len(), 2);
    }

    #[test]
    fn test_incident_trace_display() {
        let trace = IncidentTrace {
            id: 1,
            fingerprint: 42,
            severity: IncidentSeverity::Error,
            source_component: "test".into(),
            description: "desc".into(),
            propagation_path: vec![],
            state_transitions: vec![],
            actions: vec![],
            outcome: IncidentOutcome::Contained,
            data_integrity: true,
            recovery_possible: true,
        };
        let display = format!("{}", trace);
        assert!(display.contains("1"));
        assert!(display.contains("test"));
    }

    #[test]
    fn test_forensic_system_record() {
        let fs = ForensicIncidentSystem::default_recommended();
        let trace = fs.record_incident("comp", IncidentSeverity::Error, "event", "desc");
        assert_eq!(fs.incident_count(), 1);
        assert_eq!(trace.source_component, "comp");
    }

    #[test]
    fn test_forensic_system_match() {
        let fs = ForensicIncidentSystem::default_recommended();
        fs.record_incident("comp", IncidentSeverity::Error, "event", "desc");
        let matches = fs.match_fingerprint("comp", IncidentSeverity::Error, "event");
        assert_eq!(matches.len(), 1);
    }

    #[test]
    fn test_forensic_system_by_severity() {
        let fs = ForensicIncidentSystem::default_recommended();
        fs.record_incident("a", IncidentSeverity::Error, "e", "d");
        fs.record_incident("b", IncidentSeverity::Critical, "e", "d");
        assert_eq!(fs.by_severity(IncidentSeverity::Error).len(), 1);
    }

    #[test]
    fn test_forensic_system_stats() {
        let fs = ForensicIncidentSystem::default_recommended();
        fs.record_incident("a", IncidentSeverity::Error, "e", "d");
        let stats = fs.stats();
        assert_eq!(stats.total_incidents, 1);
    }

    #[test]
    fn test_forensic_system_clear() {
        let fs = ForensicIncidentSystem::default_recommended();
        fs.record_incident("a", IncidentSeverity::Error, "e", "d");
        assert_eq!(fs.incident_count(), 1);
        fs.clear();
        assert_eq!(fs.incident_count(), 0);
    }

    #[test]
    fn test_forensic_stats_containment_rate() {
        let stats = ForensicStats {
            total_incidents: 10,
            by_outcome: {
                let mut m = HashMap::new();
                m.insert("Contained".into(), 8);
                m.insert("Escalated".into(), 2);
                m
            },
            ..Default::default()
        };
        assert_eq!(stats.containment_rate(), 80.0);
    }

    #[test]
    fn test_stats_display() {
        let stats = ForensicStats {
            total_incidents: 5,
            avg_propagation_depth: 2.5,
            ..Default::default()
        };
        let display = format!("{}", stats);
        assert!(display.contains("5"));
    }

    #[test]
    fn test_propagation_depth() {
        let trace = IncidentTrace {
            id: 0,
            fingerprint: 0,
            severity: IncidentSeverity::Error,
            source_component: "a".into(),
            description: "d".into(),
            propagation_path: vec![
                PropagationEvent {
                    component: "a".into(),
                    timestamp: 0,
                    event_type: "e".into(),
                    details: "d".into(),
                },
                PropagationEvent {
                    component: "b".into(),
                    timestamp: 1,
                    event_type: "e".into(),
                    details: "d".into(),
                },
            ],
            state_transitions: vec![],
            actions: vec![],
            outcome: IncidentOutcome::Contained,
            data_integrity: true,
            recovery_possible: true,
        };
        assert_eq!(trace.propagation_depth(), 2);
    }

    #[test]
    fn test_record_with_propagation() {
        let fs = ForensicIncidentSystem::default_recommended();
        let prop = vec![PropagationEvent {
            component: "a".into(),
            timestamp: 0,
            event_type: "e".into(),
            details: "d".into(),
        }];
        let trace = fs.record_with_propagation("a", IncidentSeverity::Error, "e", "d", prop);
        assert_eq!(trace.propagation_depth(), 1);
    }
}
