//! Failure Correlation Engine
//!
//! Identifies cascading failures and prevents misdiagnosis by correlating
//! incidents across time, dependencies, and causal chains.
//!
//! # Correlation Methods
//!
//! - **Temporal**: Incidents occurring close in time
//! - **Dependency**: Incidents in components with dependency relationships
//! - **Causal**: Incidents forming cause-effect chains
//! - **Fingerprinting**: Incidents with matching symptom patterns
//!
//! # Design Principles
//!
//! - **No False Cascade Attribution**: New incidents default to independent
//! - **Bounded History**: All stores are size-limited
//! - **Thread-safe**: Safe for concurrent access
//! - **No unsafe**: Enforced by `#[forbid(unsafe_code)]`

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::Mutex;

use super::charter::SafetySeverity;

// =============================================================================
// Core Types
// =============================================================================

/// Unique incident identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IncidentId(pub u64);

impl IncidentId {
    /// Creates a new incident ID.
    pub fn new(id: u64) -> Self {
        Self(id)
    }
}

impl fmt::Display for IncidentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "INC-{:06}", self.0)
    }
}

/// A symptom observed during an incident.
#[derive(Debug, Clone)]
pub struct Symptom {
    /// Symptom name (e.g., "timeout", "error_rate_spike").
    pub name: String,
    /// Affected component.
    pub component: String,
    /// Symptom value (for numeric comparison).
    pub value: f64,
}

impl PartialEq for Symptom {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.component == other.component
    }
}

impl Eq for Symptom {}

impl std::hash::Hash for Symptom {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.name.hash(state);
        self.component.hash(state);
    }
}

impl Symptom {
    /// Creates a new symptom.
    pub fn new(name: impl Into<String>, component: impl Into<String>, value: f64) -> Self {
        Self {
            name: name.into(),
            component: component.into(),
            value,
        }
    }

    /// Returns the component key for grouping.
    pub fn component_key(&self) -> String {
        format!("{}:{}", self.component, self.name)
    }
}

/// An incident record.
#[derive(Debug, Clone)]
pub struct Incident {
    /// Unique incident ID.
    pub id: IncidentId,
    /// Sequence number for ordering.
    pub sequence: u64,
    /// Observed symptoms.
    pub symptoms: Vec<Symptom>,
    /// Affected component names.
    pub affected_components: Vec<String>,
    /// Incident severity.
    pub severity: SafetySeverity,
    /// Correlated incident group ID (None if uncorrelated).
    pub correlation_id: Option<u64>,
}

impl Incident {
    /// Creates a new incident.
    pub fn new(
        id: IncidentId,
        sequence: u64,
        symptoms: Vec<Symptom>,
        affected_components: Vec<String>,
        severity: SafetySeverity,
    ) -> Self {
        Self {
            id,
            sequence,
            symptoms,
            affected_components,
            severity,
            correlation_id: None,
        }
    }

    /// Calculates a fingerprint hash from symptoms.
    pub fn fingerprint(&self) -> IncidentFingerprint {
        IncidentFingerprint::from_incident(self)
    }

    /// Returns the set of component keys.
    pub fn component_keys(&self) -> HashSet<String> {
        self.symptoms.iter().map(|s| s.component_key()).collect()
    }
}

/// Fingerprint for matching incidents with similar symptom patterns.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IncidentFingerprint {
    /// Sorted component:symptom pairs.
    pub keys: Vec<String>,
    /// Severity level.
    pub severity: SafetySeverity,
}

impl IncidentFingerprint {
    /// Creates a fingerprint from an incident.
    pub fn from_incident(incident: &Incident) -> Self {
        let mut keys: Vec<String> = incident
            .symptoms
            .iter()
            .map(|s| s.component_key())
            .collect();
        keys.sort();
        keys.dedup();
        Self {
            keys,
            severity: incident.severity.clone(),
        }
    }

    /// Returns true if this fingerprint matches another (same keys and severity).
    pub fn matches(&self, other: &IncidentFingerprint) -> bool {
        self.severity == other.severity && self.keys == other.keys
    }

    /// Returns the overlap ratio with another fingerprint (0.0 - 1.0).
    pub fn overlap(&self, other: &IncidentFingerprint) -> f64 {
        if self.keys.is_empty() || other.keys.is_empty() {
            return 0.0;
        }
        let self_set: HashSet<&String> = self.keys.iter().collect();
        let other_set: HashSet<&String> = other.keys.iter().collect();
        let intersection = self_set.intersection(&other_set).count();
        let union = self_set.union(&other_set).count();
        if union == 0 {
            0.0
        } else {
            intersection as f64 / union as f64
        }
    }
}

/// Severity level for correlation results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CorrelationStrength {
    /// No correlation.
    None,
    /// Weak correlation (similar symptoms).
    Weak,
    /// Moderate correlation (shared components + similar symptoms).
    Moderate,
    /// Strong correlation (near-identical fingerprint).
    Strong,
    /// Exact match (identical symptoms and components).
    Exact,
}

impl fmt::Display for CorrelationStrength {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, "None"),
            Self::Weak => write!(f, "Weak"),
            Self::Moderate => write!(f, "Moderate"),
            Self::Strong => write!(f, "Strong"),
            Self::Exact => write!(f, "Exact"),
        }
    }
}

/// Result of correlating an incident.
#[derive(Debug, Clone)]
pub enum CorrelationResult {
    /// New independent incident (no correlations found).
    NewIncident,
    /// Part of an existing cascade.
    Cascade(CascadeInfo),
}

impl fmt::Display for CorrelationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NewIncident => write!(f, "NewIncident"),
            Self::Cascade(info) => write!(f, "Cascade({})", info),
        }
    }
}

/// Information about a detected cascade.
#[derive(Debug, Clone)]
pub struct CascadeInfo {
    /// The primary correlated incident ID.
    pub primary_incident: IncidentId,
    /// Correlation strength.
    pub strength: CorrelationStrength,
    /// Correlation method(s) that matched.
    pub methods: Vec<CorrelationMethod>,
    /// Number of incidents in the cascade.
    pub cascade_size: usize,
    /// Risk score for this cascade (0.0 - 1.0).
    pub cascade_risk: f64,
}

impl fmt::Display for CascadeInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "primary={}, strength={}, methods={:?}, size={}, risk={:.3}",
            self.primary_incident,
            self.strength,
            self.methods,
            self.cascade_size,
            self.cascade_risk
        )
    }
}

/// Which correlation method detected the cascade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CorrelationMethod {
    Temporal,
    Dependency,
    Causal,
    Fingerprint,
}

// =============================================================================
// Temporal Correlator
// =============================================================================

/// Correlates incidents that occur close in time.
pub struct TemporalCorrelator {
    /// Recent incidents ordered by sequence.
    history: Mutex<VecDeque<Incident>>,
    /// Maximum history size.
    max_history: usize,
    /// Time window for correlation (in sequence units).
    window_size: u64,
}

impl TemporalCorrelator {
    /// Creates a new temporal correlator.
    pub fn new(max_history: usize, window_size: u64) -> Self {
        Self {
            history: Mutex::new(VecDeque::with_capacity(max_history)),
            max_history,
            window_size,
        }
    }

    /// Creates with recommended defaults.
    pub fn default_recommended() -> Self {
        Self::new(500, 10)
    }

    /// Records an incident and finds temporal correlations.
    pub fn record_and_correlate(&self, incident: &Incident) -> Vec<CorrelatedIncident> {
        let matches = self.find_correlations(incident);
        self.record(incident.clone());
        matches
    }

    /// Finds incidents within the time window.
    pub fn find_correlations(&self, incident: &Incident) -> Vec<CorrelatedIncident> {
        let history = self.history.lock().unwrap();
        let mut matches = Vec::new();

        for other in history.iter() {
            if other.id == incident.id {
                continue;
            }

            let seq_diff = (incident.sequence as i64 - other.sequence as i64).unsigned_abs();

            if seq_diff <= self.window_size {
                let strength = if seq_diff <= self.window_size / 4 {
                    CorrelationStrength::Strong
                } else if seq_diff <= self.window_size / 2 {
                    CorrelationStrength::Moderate
                } else {
                    CorrelationStrength::Weak
                };

                matches.push(CorrelatedIncident {
                    incident_id: other.id,
                    strength,
                    method: CorrelationMethod::Temporal,
                });
            }
        }

        matches
    }

    /// Records an incident in history.
    fn record(&self, incident: Incident) {
        let mut history = self.history.lock().unwrap();
        if history.len() >= self.max_history {
            history.pop_front();
        }
        history.push_back(incident);
    }

    /// Returns the history length.
    pub fn len(&self) -> usize {
        self.history.lock().unwrap().len()
    }

    /// Clears history.
    pub fn clear(&self) {
        self.history.lock().unwrap().clear();
    }
}

// =============================================================================
// Dependency Correlator
// =============================================================================

/// A component dependency edge.
#[derive(Debug, Clone)]
pub struct DependencyEdge {
    /// Source component (depends on target).
    pub from: String,
    /// Target component (provides to source).
    pub to: String,
    /// Dependency strength (0.0 - 1.0).
    pub strength: f64,
}

/// Correlates incidents through component dependencies.
pub struct DependencyCorrelator {
    /// Dependency graph: component -> set of dependencies.
    dependencies: Mutex<HashMap<String, HashSet<String>>>,
    /// Reverse dependencies: component -> set of dependents.
    dependents: Mutex<HashMap<String, HashSet<String>>>,
    /// Edge strengths.
    strengths: Mutex<HashMap<(String, String), f64>>,
    /// Maximum graph size.
    max_components: usize,
}

impl DependencyCorrelator {
    /// Creates a new dependency correlator.
    pub fn new(max_components: usize) -> Self {
        Self {
            dependencies: Mutex::new(HashMap::new()),
            dependents: Mutex::new(HashMap::new()),
            strengths: Mutex::new(HashMap::new()),
            max_components,
        }
    }

    /// Creates with recommended defaults.
    pub fn default_recommended() -> Self {
        Self::new(1000)
    }

    /// Registers a dependency edge.
    pub fn register_dependency(&self, from: &str, to: &str, strength: f64) {
        let mut deps = self.dependencies.lock().unwrap();
        let mut rdeps = self.dependents.lock().unwrap();
        let mut strengths = self.strengths.lock().unwrap();

        if deps.len() >= self.max_components {
            return;
        }

        deps.entry(from.to_string())
            .or_default()
            .insert(to.to_string());
        deps.entry(to.to_string()).or_default();
        rdeps
            .entry(to.to_string())
            .or_default()
            .insert(from.to_string());
        strengths.insert((from.to_string(), to.to_string()), strength.clamp(0.0, 1.0));
    }

    /// Finds incidents correlated through dependencies.
    pub fn find_correlations(
        &self,
        incident: &Incident,
        history: &[Incident],
    ) -> Vec<CorrelatedIncident> {
        let deps = self.dependencies.lock().unwrap();
        let rdeps = self.dependents.lock().unwrap();
        let strengths = self.strengths.lock().unwrap();

        let mut matches = Vec::new();

        // Collect all related components (dependencies + dependents)
        let mut related: HashSet<String> = HashSet::new();
        for component in &incident.affected_components {
            // Components this one depends on
            if let Some(deps_of) = deps.get(component) {
                related.extend(deps_of.iter().cloned());
            }
            // Components that depend on this one
            if let Some(rdeps_of) = rdeps.get(component) {
                related.extend(rdeps_of.iter().cloned());
            }
            // Direct dependencies
            for (from, to) in strengths.keys() {
                if from == component || to == component {
                    related.insert(from.clone());
                    related.insert(to.clone());
                }
            }
        }

        // Check history for incidents in related components
        for other in history {
            if other.id == incident.id {
                continue;
            }

            let overlap: Vec<&String> = other
                .affected_components
                .iter()
                .filter(|c| related.contains(*c))
                .collect();

            if !overlap.is_empty() {
                // Calculate strength from dependency graph
                let max_strength: f64 = overlap
                    .iter()
                    .map(|c| {
                        // Check both directions
                        incident
                            .affected_components
                            .iter()
                            .filter_map(|ic| {
                                strengths
                                    .get(&(ic.to_string(), c.to_string()))
                                    .or_else(|| strengths.get(&(c.to_string(), ic.to_string())))
                            })
                            .copied()
                            .fold(0.0_f64, f64::max)
                    })
                    .fold(0.0_f64, f64::max);

                let strength = if max_strength > 0.7 {
                    CorrelationStrength::Strong
                } else if max_strength > 0.3 {
                    CorrelationStrength::Moderate
                } else if max_strength > 0.0 {
                    CorrelationStrength::Weak
                } else {
                    // Shared components but no explicit edge strength
                    CorrelationStrength::Weak
                };

                matches.push(CorrelatedIncident {
                    incident_id: other.id,
                    strength,
                    method: CorrelationMethod::Dependency,
                });
            }
        }

        matches
    }

    /// Returns the number of registered components.
    pub fn component_count(&self) -> usize {
        self.dependencies.lock().unwrap().len()
    }

    /// Returns the number of dependency edges.
    pub fn edge_count(&self) -> usize {
        self.strengths.lock().unwrap().len()
    }

    /// Returns all dependencies of a component.
    pub fn dependencies_of(&self, component: &str) -> Vec<String> {
        self.dependencies
            .lock()
            .unwrap()
            .get(component)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .collect()
    }

    /// Returns all dependents of a component.
    pub fn dependents_of(&self, component: &str) -> Vec<String> {
        self.dependents
            .lock()
            .unwrap()
            .get(component)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .collect()
    }
}

// =============================================================================
// Causal Correlator
// =============================================================================

/// A causal link between two incidents.
#[derive(Debug, Clone)]
pub struct CausalLink {
    /// Cause incident ID.
    pub cause: IncidentId,
    /// Effect incident ID.
    pub effect: IncidentId,
    /// Confidence in the causal link (0.0 - 1.0).
    pub confidence: f64,
    /// Evidence for the link.
    pub evidence: Vec<String>,
}

/// Correlates incidents through cause-effect chains.
pub struct CausalCorrelator {
    /// Known causal links.
    links: Mutex<Vec<CausalLink>>,
    /// Incident store for lookup.
    incidents: Mutex<HashMap<IncidentId, Incident>>,
    /// Maximum links to store.
    max_links: usize,
}

impl CausalCorrelator {
    /// Creates a new causal correlator.
    pub fn new(max_links: usize) -> Self {
        Self {
            links: Mutex::new(Vec::new()),
            incidents: Mutex::new(HashMap::new()),
            max_links,
        }
    }

    /// Creates with recommended defaults.
    pub fn default_recommended() -> Self {
        Self::new(10000)
    }

    /// Records an incident for causal analysis.
    pub fn record(&self, incident: Incident) {
        let mut incidents = self.incidents.lock().unwrap();
        incidents.insert(incident.id, incident);
    }

    /// Records a causal link between two incidents.
    pub fn record_link(&self, link: CausalLink) {
        let mut links = self.links.lock().unwrap();
        if links.len() >= self.max_links {
            let half = links.len() / 2;
            links.drain(0..half);
        }
        links.push(link);
    }

    /// Finds causal correlations for a new incident.
    pub fn find_correlations(
        &self,
        incident: &Incident,
        history: &[Incident],
    ) -> Vec<CorrelatedIncident> {
        let links = self.links.lock().unwrap();
        let incidents = self.incidents.lock().unwrap();
        let mut matches = Vec::new();

        for other in history {
            if other.id == incident.id {
                continue;
            }

            // Check if there's an existing causal link
            let causal_confidence = links
                .iter()
                .filter(|l| {
                    (l.cause == other.id && l.effect == incident.id)
                        || (l.cause == incident.id && l.effect == other.id)
                })
                .map(|l| l.confidence)
                .fold(0.0_f64, f64::max);

            if causal_confidence > 0.0 {
                let strength = if causal_confidence > 0.8 {
                    CorrelationStrength::Strong
                } else if causal_confidence > 0.5 {
                    CorrelationStrength::Moderate
                } else {
                    CorrelationStrength::Weak
                };

                matches.push(CorrelatedIncident {
                    incident_id: other.id,
                    strength,
                    method: CorrelationMethod::Causal,
                });
                continue;
            }

            // Heuristic: if the other incident affected a component that provides
            // to one of this incident's affected components, it's a likely cause
            if let Some(other_incident) = incidents.get(&other.id) {
                let shared = other_incident
                    .affected_components
                    .iter()
                    .any(|oc| incident.affected_components.contains(oc));
                if shared && other.sequence < incident.sequence {
                    let time_gap = incident.sequence - other.sequence;
                    if time_gap <= 5 {
                        matches.push(CorrelatedIncident {
                            incident_id: other.id,
                            strength: CorrelationStrength::Weak,
                            method: CorrelationMethod::Causal,
                        });
                    }
                }
            }
        }

        matches
    }

    /// Returns the number of causal links.
    pub fn link_count(&self) -> usize {
        self.links.lock().unwrap().len()
    }

    /// Returns causal chain for an incident.
    pub fn causal_chain(&self, incident_id: IncidentId) -> Vec<IncidentId> {
        let links = self.links.lock().unwrap();
        let mut chain = Vec::new();
        let mut visited = HashSet::new();
        self.trace_cause(incident_id, &links, &mut chain, &mut visited);
        chain
    }

    fn trace_cause(
        &self,
        id: IncidentId,
        links: &[CausalLink],
        chain: &mut Vec<IncidentId>,
        visited: &mut HashSet<IncidentId>,
    ) {
        if visited.contains(&id) {
            return;
        }
        visited.insert(id);

        for link in links {
            if link.effect == id {
                chain.push(link.cause);
                self.trace_cause(link.cause, links, chain, visited);
            }
        }
    }
}

// =============================================================================
// Fingerprint Store
// =============================================================================

/// Store for matching incident fingerprints.
pub struct FingerprintStore {
    /// Stored fingerprints with their incident IDs.
    entries: Mutex<Vec<(IncidentFingerprint, IncidentId)>>,
    /// Maximum entries.
    max_entries: usize,
    /// Match threshold (overlap ratio).
    match_threshold: f64,
}

impl FingerprintStore {
    /// Creates a new fingerprint store.
    pub fn new(max_entries: usize, match_threshold: f64) -> Self {
        Self {
            entries: Mutex::new(Vec::with_capacity(max_entries)),
            max_entries,
            match_threshold: match_threshold.clamp(0.0, 1.0),
        }
    }

    /// Creates with recommended defaults.
    pub fn default_recommended() -> Self {
        Self::new(1000, 0.7)
    }

    /// Records an incident fingerprint.
    pub fn record(&self, fingerprint: IncidentFingerprint, incident_id: IncidentId) {
        let mut entries = self.entries.lock().unwrap();
        if entries.len() >= self.max_entries {
            let half = entries.len() / 2;
            entries.drain(0..half);
        }
        entries.push((fingerprint, incident_id));
    }

    /// Finds matching fingerprints.
    pub fn match_fingerprint(&self, fingerprint: &IncidentFingerprint) -> Vec<CorrelatedIncident> {
        let entries = self.entries.lock().unwrap();
        let mut matches = Vec::new();

        for (stored, id) in entries.iter() {
            if stored.matches(fingerprint) {
                matches.push(CorrelatedIncident {
                    incident_id: *id,
                    strength: CorrelationStrength::Exact,
                    method: CorrelationMethod::Fingerprint,
                });
            } else {
                let overlap = stored.overlap(fingerprint);
                if overlap >= self.match_threshold {
                    let strength = if overlap > 0.9 {
                        CorrelationStrength::Strong
                    } else if overlap > 0.8 {
                        CorrelationStrength::Moderate
                    } else {
                        CorrelationStrength::Weak
                    };

                    matches.push(CorrelatedIncident {
                        incident_id: *id,
                        strength,
                        method: CorrelationMethod::Fingerprint,
                    });
                }
            }
        }

        matches
    }

    /// Returns the number of stored fingerprints.
    pub fn len(&self) -> usize {
        self.entries.lock().unwrap().len()
    }

    /// Clears the store.
    pub fn clear(&self) {
        self.entries.lock().unwrap().clear();
    }
}

// =============================================================================
// Correlated Incident
// =============================================================================

/// An incident correlated with the current one.
#[derive(Debug, Clone)]
pub struct CorrelatedIncident {
    /// The correlated incident's ID.
    pub incident_id: IncidentId,
    /// Correlation strength.
    pub strength: CorrelationStrength,
    /// Which method found the correlation.
    pub method: CorrelationMethod,
}

// =============================================================================
// Engine Configuration
// =============================================================================

/// Configuration for the correlation engine.
#[derive(Debug, Clone)]
pub struct CorrelationConfig {
    /// Maximum incidents in temporal history.
    pub temporal_history_size: usize,
    /// Temporal window size (sequence units).
    pub temporal_window: u64,
    /// Maximum components in dependency graph.
    pub max_components: usize,
    /// Maximum causal links.
    pub max_causal_links: usize,
    /// Maximum fingerprints stored.
    pub max_fingerprints: usize,
    /// Fingerprint match threshold.
    pub fingerprint_threshold: f64,
}

impl Default for CorrelationConfig {
    fn default() -> Self {
        Self {
            temporal_history_size: 500,
            temporal_window: 10,
            max_components: 1000,
            max_causal_links: 10000,
            max_fingerprints: 1000,
            fingerprint_threshold: 0.7,
        }
    }
}

/// Engine statistics.
#[derive(Debug, Clone, Default)]
pub struct CorrelationStats {
    /// Total incidents correlated.
    pub total_correlated: u64,
    /// New incidents (independent).
    pub new_incidents: u64,
    /// Cascade detections.
    pub cascade_detections: u64,
    /// Correlations by method.
    pub by_method: HashMap<String, u64>,
    /// Average cascade size.
    pub avg_cascade_size: f64,
}

// =============================================================================
// Failure Correlation Engine
// =============================================================================

/// Main correlation engine combining all correlation methods.
pub struct FailureCorrelationEngine {
    /// Temporal correlator.
    temporal: TemporalCorrelator,
    /// Dependency correlator.
    dependency: DependencyCorrelator,
    /// Causal correlator.
    causal: CausalCorrelator,
    /// Fingerprint store.
    fingerprints: FingerprintStore,
    /// All incidents (for lookups).
    incidents: Mutex<HashMap<IncidentId, Incident>>,
    /// Incident groups (correlation_id -> set of incident IDs).
    groups: Mutex<HashMap<u64, Vec<IncidentId>>>,
    /// Next group ID.
    next_group: Mutex<u64>,
    /// Engine statistics.
    stats: Mutex<CorrelationStats>,
}

impl FailureCorrelationEngine {
    /// Creates a new correlation engine with default configuration.
    pub fn new() -> Self {
        Self::with_config(CorrelationConfig::default())
    }

    /// Creates with custom configuration.
    pub fn with_config(config: CorrelationConfig) -> Self {
        Self {
            temporal: TemporalCorrelator::new(config.temporal_history_size, config.temporal_window),
            dependency: DependencyCorrelator::new(config.max_components),
            causal: CausalCorrelator::new(config.max_causal_links),
            fingerprints: FingerprintStore::new(
                config.max_fingerprints,
                config.fingerprint_threshold,
            ),
            incidents: Mutex::new(HashMap::new()),
            groups: Mutex::new(HashMap::new()),
            next_group: Mutex::new(1),
            stats: Mutex::new(CorrelationStats::default()),
        }
    }

    /// Registers a dependency between components.
    pub fn register_dependency(&self, from: &str, to: &str, strength: f64) {
        self.dependency.register_dependency(from, to, strength);
    }

    /// Records a causal link between incidents.
    pub fn record_causal_link(&self, link: CausalLink) {
        self.causal.record_link(link);
    }

    /// Correlates a new incident with existing ones.
    pub fn correlate(&self, incident: &Incident) -> CorrelationResult {
        // Store the incident
        {
            let mut incidents = self.incidents.lock().unwrap();
            incidents.insert(incident.id, incident.clone());
        }

        // Get history for correlators
        let history: Vec<Incident> = {
            let incidents = self.incidents.lock().unwrap();
            incidents.values().cloned().collect()
        };

        // 1. Temporal correlation
        let temporal_matches = self.temporal.find_correlations(incident);

        // 2. Dependency correlation
        let dependency_matches = self.dependency.find_correlations(incident, &history);

        // 3. Causal correlation
        let causal_matches = self.causal.find_correlations(incident, &history);

        // 4. Fingerprint matching
        let fingerprint = incident.fingerprint();
        let fingerprint_matches = self.fingerprints.match_fingerprint(&fingerprint);

        // Combine results
        let all_empty = temporal_matches.is_empty()
            && dependency_matches.is_empty()
            && causal_matches.is_empty()
            && fingerprint_matches.is_empty();

        // Record in temporal history
        self.temporal.record(incident.clone());

        // Record in causal store
        self.causal.record(incident.clone());

        // Record fingerprint
        self.fingerprints.record(fingerprint, incident.id);

        // Update stats
        {
            let mut stats = self.stats.lock().unwrap();
            stats.total_correlated += 1;

            if all_empty {
                stats.new_incidents += 1;
                return CorrelationResult::NewIncident;
            }

            stats.cascade_detections += 1;

            // Count by method
            for m in &temporal_matches {
                let key = format!("{:?}", m.method);
                *stats.by_method.entry(key).or_insert(0) += 1;
            }
            for m in &dependency_matches {
                let key = format!("{:?}", m.method);
                *stats.by_method.entry(key).or_insert(0) += 1;
            }
            for m in &causal_matches {
                let key = format!("{:?}", m.method);
                *stats.by_method.entry(key).or_insert(0) += 1;
            }
            for m in &fingerprint_matches {
                let key = format!("{:?}", m.method);
                *stats.by_method.entry(key).or_insert(0) += 1;
            }
        }

        // Select primary correlation
        let primary = self.select_primary(
            &temporal_matches,
            &dependency_matches,
            &causal_matches,
            &fingerprint_matches,
        );

        // Create or update cascade group
        let group_id = {
            let mut next_group = self.next_group.lock().unwrap();
            let gid = *next_group;
            *next_group += 1;
            gid
        };

        {
            let mut groups = self.groups.lock().unwrap();
            groups.entry(group_id).or_default().push(incident.id);

            // Add all correlated incidents to the group
            let all_correlated: Vec<IncidentId> = temporal_matches
                .iter()
                .chain(dependency_matches.iter())
                .chain(causal_matches.iter())
                .chain(fingerprint_matches.iter())
                .map(|m| m.incident_id)
                .collect();

            for cid in all_correlated {
                groups.entry(group_id).or_default().push(cid);
            }
        }

        let cascade_size = {
            let groups = self.groups.lock().unwrap();
            groups.get(&group_id).map(|g| g.len()).unwrap_or(1)
        };

        let primary_id = primary.incident_id;
        let primary_strength = primary.strength;
        let primary_method = primary.method;

        CorrelationResult::Cascade(CascadeInfo {
            primary_incident: primary_id,
            strength: primary_strength,
            methods: vec![primary_method],
            cascade_size,
            cascade_risk: self.calculate_cascade_risk(cascade_size, primary_strength),
        })
    }

    /// Selects the strongest correlation as primary.
    fn select_primary(
        &self,
        temporal: &[CorrelatedIncident],
        dependency: &[CorrelatedIncident],
        causal: &[CorrelatedIncident],
        fingerprint: &[CorrelatedIncident],
    ) -> CorrelatedIncident {
        let all: Vec<&CorrelatedIncident> = temporal
            .iter()
            .chain(dependency.iter())
            .chain(causal.iter())
            .chain(fingerprint.iter())
            .collect();

        all.into_iter()
            .max_by_key(|c| c.strength)
            .cloned()
            .unwrap_or(CorrelatedIncident {
                incident_id: IncidentId::new(0),
                strength: CorrelationStrength::Weak,
                method: CorrelationMethod::Temporal,
            })
    }

    /// Calculates cascade risk based on size and strength.
    fn calculate_cascade_risk(&self, size: usize, strength: CorrelationStrength) -> f64 {
        let size_factor = (size as f64).sqrt() / 10.0;
        let strength_factor = match strength {
            CorrelationStrength::None => 0.0,
            CorrelationStrength::Weak => 0.2,
            CorrelationStrength::Moderate => 0.5,
            CorrelationStrength::Strong => 0.8,
            CorrelationStrength::Exact => 1.0,
        };

        (size_factor + strength_factor).clamp(0.0, 1.0)
    }

    /// Returns engine statistics.
    pub fn stats(&self) -> CorrelationStats {
        self.stats.lock().unwrap().clone()
    }

    /// Returns the total number of tracked incidents.
    pub fn incident_count(&self) -> usize {
        self.incidents.lock().unwrap().len()
    }

    /// Returns the number of cascade groups.
    pub fn group_count(&self) -> usize {
        self.groups.lock().unwrap().len()
    }

    /// Returns incidents in a cascade group.
    pub fn group_members(&self, group_id: u64) -> Vec<IncidentId> {
        self.groups
            .lock()
            .unwrap()
            .get(&group_id)
            .cloned()
            .unwrap_or_default()
    }

    /// Resets the engine.
    pub fn reset(&self) {
        self.temporal.clear();
        self.incidents.lock().unwrap().clear();
        self.groups.lock().unwrap().clear();
        self.fingerprints.clear();
        *self.stats.lock().unwrap() = CorrelationStats::default();
    }
}

impl Default for FailureCorrelationEngine {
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

    fn make_incident(
        id: u64,
        seq: u64,
        components: Vec<&str>,
        severity: SafetySeverity,
    ) -> Incident {
        let symptoms: Vec<Symptom> = components
            .iter()
            .map(|c| Symptom::new("error", *c, 1.0))
            .collect();
        Incident::new(
            IncidentId::new(id),
            seq,
            symptoms,
            components.into_iter().map(String::from).collect(),
            severity,
        )
    }

    #[test]
    fn test_incident_creation() {
        let inc = make_incident(1, 10, vec!["comp_a"], SafetySeverity::Error);
        assert_eq!(inc.id, IncidentId::new(1));
        assert_eq!(inc.symptoms.len(), 1);
        assert_eq!(inc.affected_components, vec!["comp_a"]);
    }

    #[test]
    fn test_incident_fingerprint() {
        let inc1 = make_incident(1, 10, vec!["a", "b"], SafetySeverity::Error);
        let inc2 = make_incident(2, 11, vec!["b", "a"], SafetySeverity::Error);
        let fp1 = inc1.fingerprint();
        let fp2 = inc2.fingerprint();
        assert!(fp1.matches(&fp2));
    }

    #[test]
    fn test_fingerprint_no_match_different_severity() {
        let inc1 = make_incident(1, 10, vec!["a"], SafetySeverity::Error);
        let inc2 = make_incident(2, 11, vec!["a"], SafetySeverity::Critical);
        let fp1 = inc1.fingerprint();
        let fp2 = inc2.fingerprint();
        assert!(!fp1.matches(&fp2));
    }

    #[test]
    fn test_fingerprint_overlap() {
        let fp1 = IncidentFingerprint {
            keys: vec!["a:x".into(), "b:y".into(), "c:z".into()],
            severity: SafetySeverity::Error,
        };
        let fp2 = IncidentFingerprint {
            keys: vec!["a:x".into(), "b:y".into(), "d:w".into()],
            severity: SafetySeverity::Error,
        };
        let overlap = fp1.overlap(&fp2);
        assert!((overlap - 0.5).abs() < 0.01); // 2/4 = 0.5
    }

    #[test]
    fn test_temporal_correlator() {
        let tc = TemporalCorrelator::new(100, 10);

        // Record some incidents
        tc.record(make_incident(1, 1, vec!["a"], SafetySeverity::Error));
        tc.record(make_incident(2, 2, vec!["b"], SafetySeverity::Error));
        tc.record(make_incident(3, 5, vec!["c"], SafetySeverity::Error));

        // Find correlations for a new incident close in time
        let new_inc = make_incident(4, 6, vec!["d"], SafetySeverity::Error);
        let matches = tc.find_correlations(&new_inc);
        assert!(!matches.is_empty());

        // Should match incident 3 (seq diff = 1)
        assert!(matches.iter().any(|m| m.incident_id == IncidentId::new(3)));
    }

    #[test]
    fn test_temporal_correlator_outside_window() {
        let tc = TemporalCorrelator::new(100, 5);

        tc.record(make_incident(1, 1, vec!["a"], SafetySeverity::Error));

        // New incident far in the future
        let new_inc = make_incident(2, 100, vec!["a"], SafetySeverity::Error);
        let matches = tc.find_correlations(&new_inc);
        assert!(matches.is_empty());
    }

    #[test]
    fn test_dependency_correlator() {
        let dc = DependencyCorrelator::new(100);
        dc.register_dependency("frontend", "api", 0.9);
        dc.register_dependency("api", "database", 0.8);

        let history = vec![make_incident(1, 1, vec!["api"], SafetySeverity::Error)];

        let new_inc = make_incident(2, 2, vec!["frontend"], SafetySeverity::Error);
        let matches = dc.find_correlations(&new_inc, &history);
        assert!(!matches.is_empty());
        assert!(matches.iter().any(|m| m.incident_id == IncidentId::new(1)));
    }

    #[test]
    fn test_dependency_correlator_no_match() {
        let dc = DependencyCorrelator::new(100);
        dc.register_dependency("frontend", "api", 0.9);

        let history = vec![make_incident(
            1,
            1,
            vec!["unrelated"],
            SafetySeverity::Error,
        )];

        let new_inc = make_incident(2, 2, vec!["frontend"], SafetySeverity::Error);
        let matches = dc.find_correlations(&new_inc, &history);
        assert!(matches.is_empty());
    }

    #[test]
    fn test_dependency_graph() {
        let dc = DependencyCorrelator::new(100);
        dc.register_dependency("a", "b", 0.8);
        dc.register_dependency("b", "c", 0.7);
        dc.register_dependency("a", "c", 0.5);

        assert_eq!(dc.component_count(), 3);
        assert_eq!(dc.edge_count(), 3);

        let deps_a = dc.dependencies_of("a");
        assert!(deps_a.contains(&"b".to_string()));
        assert!(deps_a.contains(&"c".to_string()));

        let rdeps_c = dc.dependents_of("c");
        assert!(rdeps_c.contains(&"a".to_string()));
        assert!(rdeps_c.contains(&"b".to_string()));
    }

    #[test]
    fn test_causal_correlator() {
        let cc = CausalCorrelator::new(1000);

        let inc1 = make_incident(1, 1, vec!["db"], SafetySeverity::Error);
        let inc2 = make_incident(2, 2, vec!["api"], SafetySeverity::Error);
        cc.record(inc1);
        cc.record(inc2);

        // Record causal link: db failure causes api failure
        cc.record_link(CausalLink {
            cause: IncidentId::new(1),
            effect: IncidentId::new(2),
            confidence: 0.9,
            evidence: vec!["db timeout causes api timeout".into()],
        });

        let history = vec![make_incident(1, 1, vec!["db"], SafetySeverity::Error)];
        let new_inc = make_incident(2, 2, vec!["api"], SafetySeverity::Error);
        let matches = cc.find_correlations(&new_inc, &history);
        assert!(!matches.is_empty());
    }

    #[test]
    fn test_causal_chain() {
        let cc = CausalCorrelator::new(1000);
        cc.record_link(CausalLink {
            cause: IncidentId::new(1),
            effect: IncidentId::new(2),
            confidence: 0.9,
            evidence: vec![],
        });
        cc.record_link(CausalLink {
            cause: IncidentId::new(2),
            effect: IncidentId::new(3),
            confidence: 0.8,
            evidence: vec![],
        });

        let chain = cc.causal_chain(IncidentId::new(3));
        assert!(chain.contains(&IncidentId::new(1)));
        assert!(chain.contains(&IncidentId::new(2)));
    }

    #[test]
    fn test_fingerprint_store() {
        let store = FingerprintStore::new(100, 0.7);

        let fp1 = IncidentFingerprint {
            keys: vec!["a:x".into(), "b:y".into()],
            severity: SafetySeverity::Error,
        };
        store.record(fp1.clone(), IncidentId::new(1));

        // Exact match
        let matches = store.match_fingerprint(&fp1);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].strength, CorrelationStrength::Exact);

        // Different fingerprint
        let fp2 = IncidentFingerprint {
            keys: vec!["c:z".into()],
            severity: SafetySeverity::Error,
        };
        let matches = store.match_fingerprint(&fp2);
        assert!(matches.is_empty());
    }

    #[test]
    fn test_fingerprint_partial_match() {
        let store = FingerprintStore::new(100, 0.5);

        let fp1 = IncidentFingerprint {
            keys: vec!["a:x".into(), "b:y".into(), "c:z".into()],
            severity: SafetySeverity::Error,
        };
        store.record(fp1, IncidentId::new(1));

        // 2/3 overlap
        let fp2 = IncidentFingerprint {
            keys: vec!["a:x".into(), "b:y".into(), "d:w".into()],
            severity: SafetySeverity::Error,
        };
        let matches = store.match_fingerprint(&fp2);
        assert!(!matches.is_empty());
    }

    #[test]
    fn test_correlation_engine_new_incident() {
        let engine = FailureCorrelationEngine::new();
        let inc = make_incident(1, 10, vec!["comp_a"], SafetySeverity::Error);
        let result = engine.correlate(&inc);
        assert!(matches!(result, CorrelationResult::NewIncident));
    }

    #[test]
    fn test_correlation_engine_cascade() {
        let engine = FailureCorrelationEngine::new();

        // Register dependency
        engine.register_dependency("frontend", "api", 0.9);

        // Record first incident
        let inc1 = make_incident(1, 10, vec!["api"], SafetySeverity::Error);
        engine.correlate(&inc1);

        // Record second incident in dependent component
        let inc2 = make_incident(2, 11, vec!["frontend"], SafetySeverity::Error);
        let result = engine.correlate(&inc2);

        assert!(matches!(result, CorrelationResult::Cascade(_)));
    }

    #[test]
    fn test_correlation_engine_stats() {
        let engine = FailureCorrelationEngine::new();

        // First incident is new
        let inc1 = make_incident(1, 1, vec!["a"], SafetySeverity::Error);
        let r1 = engine.correlate(&inc1);
        assert!(matches!(r1, CorrelationResult::NewIncident));

        // Record dependency for cascade
        engine.register_dependency("a", "b", 0.9);

        // Second incident should cascade
        let inc2 = make_incident(2, 2, vec!["b"], SafetySeverity::Error);
        let r2 = engine.correlate(&inc2);
        assert!(matches!(r2, CorrelationResult::Cascade(_)));

        let stats = engine.stats();
        assert_eq!(stats.total_correlated, 2);
        assert_eq!(stats.new_incidents, 1);
        assert_eq!(stats.cascade_detections, 1);
    }

    #[test]
    fn test_correlation_engine_groups() {
        let engine = FailureCorrelationEngine::new();
        engine.register_dependency("a", "b", 0.9);

        let inc1 = make_incident(1, 1, vec!["a"], SafetySeverity::Error);
        engine.correlate(&inc1);

        let inc2 = make_incident(2, 2, vec!["b"], SafetySeverity::Error);
        engine.correlate(&inc2);

        assert!(engine.group_count() > 0);
    }

    #[test]
    fn test_cascade_risk_calculation() {
        let engine = FailureCorrelationEngine::new();

        // Small cascade, weak strength
        let risk1 = engine.calculate_cascade_risk(2, CorrelationStrength::Weak);
        assert!(risk1 < 0.5);

        // Large cascade, strong strength
        let risk2 = engine.calculate_cascade_risk(20, CorrelationStrength::Strong);
        assert!(risk2 > 0.5);
    }

    #[test]
    fn test_correlation_engine_reset() {
        let engine = FailureCorrelationEngine::new();
        let inc = make_incident(1, 1, vec!["a"], SafetySeverity::Error);
        engine.correlate(&inc);
        assert_eq!(engine.incident_count(), 1);

        engine.reset();
        assert_eq!(engine.incident_count(), 0);
        assert_eq!(engine.stats().total_correlated, 0);
    }

    #[test]
    fn test_incident_id_display() {
        let id = IncidentId::new(42);
        assert_eq!(format!("{}", id), "INC-000042");
    }

    #[test]
    fn test_correlation_strength_ordering() {
        assert!(CorrelationStrength::None < CorrelationStrength::Weak);
        assert!(CorrelationStrength::Weak < CorrelationStrength::Moderate);
        assert!(CorrelationStrength::Moderate < CorrelationStrength::Strong);
        assert!(CorrelationStrength::Strong < CorrelationStrength::Exact);
    }

    #[test]
    fn test_correlation_result_display() {
        let r1 = CorrelationResult::NewIncident;
        assert_eq!(format!("{}", r1), "NewIncident");
    }

    #[test]
    fn test_temporal_correlator_strength_levels() {
        let tc = TemporalCorrelator::new(100, 10);

        tc.record(make_incident(1, 1, vec!["a"], SafetySeverity::Error));

        // Very close
        let close = make_incident(2, 2, vec!["b"], SafetySeverity::Error);
        let matches = tc.find_correlations(&close);
        assert!(matches
            .iter()
            .any(|m| m.strength == CorrelationStrength::Strong));

        // Far but within window
        let far = make_incident(3, 10, vec!["b"], SafetySeverity::Error);
        let matches = tc.find_correlations(&far);
        assert!(matches
            .iter()
            .any(|m| m.strength == CorrelationStrength::Weak));
    }

    #[test]
    fn test_fingerprint_empty() {
        let fp = IncidentFingerprint {
            keys: vec![],
            severity: SafetySeverity::Error,
        };
        assert_eq!(fp.overlap(&fp), 0.0);
    }

    #[test]
    fn test_engine_thread_safety() {
        use std::sync::Arc;
        use std::thread;

        let engine = Arc::new(FailureCorrelationEngine::new());
        let mut handles = vec![];

        for i in 0..4 {
            let e = Arc::clone(&engine);
            handles.push(thread::spawn(move || {
                for j in 0..25 {
                    let inc =
                        make_incident(i * 25 + j, i * 25 + j, vec!["comp"], SafetySeverity::Error);
                    e.correlate(&inc);
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(engine.incident_count(), 100);
    }

    #[test]
    fn test_multi_method_correlation() {
        let engine = FailureCorrelationEngine::new();
        engine.register_dependency("a", "b", 0.9);

        // Record first incident
        let inc1 = make_incident(1, 1, vec!["a"], SafetySeverity::Error);
        engine.correlate(&inc1);

        // Second incident: same component (temporal + fingerprint) + dependent (dependency)
        let inc2 = make_incident(2, 2, vec!["a"], SafetySeverity::Error);
        let result = engine.correlate(&inc2);

        // Should be a cascade due to multiple correlations
        assert!(matches!(result, CorrelationResult::Cascade(_)));
    }
}
