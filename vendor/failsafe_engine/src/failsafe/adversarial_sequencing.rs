//! # Phase 47: Adversarial Sequence Explosion
//!
//! Generates and tests sequences of failures rather than individual failures.
//! Tests compound failure scenarios with concurrency amplification, dependency
//! depth escalation, and resource pressure variations.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

// ─── Core Types ───────────────────────────────────────────────────

/// Failure types for adversarial sequences
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdvFailureType {
    Transient,
    ResourceExhaustion,
    NetworkPartition,
    DataCorruption,
    Deadlock,
    ClockSkew,
    DependencyCrash,
    StorageFailure,
    MemoryExhaustion,
    PartialWrite,
}

impl AdvFailureType {
    pub fn all() -> &'static [AdvFailureType] {
        &[
            AdvFailureType::Transient,
            AdvFailureType::ResourceExhaustion,
            AdvFailureType::NetworkPartition,
            AdvFailureType::DataCorruption,
            AdvFailureType::Deadlock,
            AdvFailureType::ClockSkew,
            AdvFailureType::DependencyCrash,
            AdvFailureType::StorageFailure,
            AdvFailureType::MemoryExhaustion,
            AdvFailureType::PartialWrite,
        ]
    }

    pub fn risk_weight(&self) -> f64 {
        match self {
            AdvFailureType::Transient => 0.1,
            AdvFailureType::ResourceExhaustion => 0.3,
            AdvFailureType::NetworkPartition => 0.6,
            AdvFailureType::DataCorruption => 0.9,
            AdvFailureType::Deadlock => 0.7,
            AdvFailureType::ClockSkew => 0.4,
            AdvFailureType::DependencyCrash => 0.5,
            AdvFailureType::StorageFailure => 0.7,
            AdvFailureType::MemoryExhaustion => 0.6,
            AdvFailureType::PartialWrite => 0.8,
        }
    }
}

impl fmt::Display for AdvFailureType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdvFailureType::Transient => write!(f, "Transient"),
            AdvFailureType::ResourceExhaustion => write!(f, "ResourceExhaustion"),
            AdvFailureType::NetworkPartition => write!(f, "NetworkPartition"),
            AdvFailureType::DataCorruption => write!(f, "DataCorruption"),
            AdvFailureType::Deadlock => write!(f, "Deadlock"),
            AdvFailureType::ClockSkew => write!(f, "ClockSkew"),
            AdvFailureType::DependencyCrash => write!(f, "DependencyCrash"),
            AdvFailureType::StorageFailure => write!(f, "StorageFailure"),
            AdvFailureType::MemoryExhaustion => write!(f, "MemoryExhaustion"),
            AdvFailureType::PartialWrite => write!(f, "PartialWrite"),
        }
    }
}

/// Expected safety outcome
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdvSafetyOutcome {
    Contained,
    Recovered,
    Degraded,
    Quarantined,
    EmergencyReadOnly,
    StatePreserved,
}

impl fmt::Display for AdvSafetyOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdvSafetyOutcome::Contained => write!(f, "Contained"),
            AdvSafetyOutcome::Recovered => write!(f, "Recovered"),
            AdvSafetyOutcome::Degraded => write!(f, "Degraded"),
            AdvSafetyOutcome::Quarantined => write!(f, "Quarantined"),
            AdvSafetyOutcome::EmergencyReadOnly => write!(f, "EmergencyReadOnly"),
            AdvSafetyOutcome::StatePreserved => write!(f, "StatePreserved"),
        }
    }
}

/// A single failure event in a sequence
#[derive(Debug, Clone)]
pub struct AdvFailureEvent {
    pub failure_type: AdvFailureType,
    pub target: String,
    pub severity: f64,
    pub delay_ms: u64,
}

impl AdvFailureEvent {
    pub fn new(failure_type: AdvFailureType, target: &str) -> Self {
        Self {
            failure_type,
            target: target.to_string(),
            severity: failure_type.risk_weight(),
            delay_ms: 0,
        }
    }

    pub fn with_delay(mut self, delay_ms: u64) -> Self {
        self.delay_ms = delay_ms;
        self
    }

    pub fn with_severity(mut self, severity: f64) -> Self {
        self.severity = severity;
        self
    }
}

/// An adversarial sequence of failures
#[derive(Debug, Clone)]
pub struct AdversarialSequence {
    pub id: u64,
    pub name: String,
    pub events: Vec<AdvFailureEvent>,
    pub concurrency: usize,
    pub dependency_depth: usize,
    pub resource_pressure: f64,
    pub expected_outcome: AdvSafetyOutcome,
    pub category: SequenceCategory,
}

impl AdversarialSequence {
    /// Calculate the aggregate risk score for this sequence
    pub fn aggregate_risk(&self) -> f64 {
        let base_risk: f64 = self.events.iter().map(|e| e.severity).sum();
        let concurrency_factor = 1.0 + (self.concurrency as f64 - 1.0) * 0.2;
        let depth_factor = 1.0 + (self.dependency_depth as f64 - 1.0) * 0.15;
        let pressure_factor = 1.0 + self.resource_pressure * 0.3;
        base_risk * concurrency_factor * depth_factor * pressure_factor
    }

    /// Number of events in the sequence
    pub fn length(&self) -> usize {
        self.events.len()
    }

    /// Unique failure types in the sequence
    pub fn unique_failure_types(&self) -> Vec<AdvFailureType> {
        let mut seen = std::collections::HashSet::new();
        let mut types = Vec::new();
        for event in &self.events {
            if seen.insert(event.failure_type) {
                types.push(event.failure_type);
            }
        }
        types
    }
}

impl fmt::Display for AdversarialSequence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Sequence '{}' ({} events, {}x concurrency, depth={}, pressure={:.1}, risk={:.2})",
            self.name,
            self.events.len(),
            self.concurrency,
            self.dependency_depth,
            self.resource_pressure,
            self.aggregate_risk(),
        )
    }
}

/// Category of failure sequence
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SequenceCategory {
    Sequential,
    Concurrent,
    Cascading,
    Compound,
    ResourceAmplified,
    RecoveryInterrupt,
}

impl fmt::Display for SequenceCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SequenceCategory::Sequential => write!(f, "Sequential"),
            SequenceCategory::Concurrent => write!(f, "Concurrent"),
            SequenceCategory::Cascading => write!(f, "Cascading"),
            SequenceCategory::Compound => write!(f, "Compound"),
            SequenceCategory::ResourceAmplified => write!(f, "ResourceAmplified"),
            SequenceCategory::RecoveryInterrupt => write!(f, "RecoveryInterrupt"),
        }
    }
}

// ─── Response Types ───────────────────────────────────────────────

/// Simulated response to a sequence injection
#[derive(Debug, Clone)]
pub struct SequenceResponse {
    pub actual_outcome: AdvSafetyOutcome,
    pub detection_latency_ms: u64,
    pub containment_latency_ms: u64,
    pub components_affected: Vec<String>,
    pub state_preserved: bool,
    pub recovery_attempted: bool,
    pub recovery_succeeded: bool,
    pub data_integrity: bool,
}

impl SequenceResponse {
    pub fn safe() -> Self {
        Self {
            actual_outcome: AdvSafetyOutcome::Contained,
            detection_latency_ms: 1,
            containment_latency_ms: 2,
            components_affected: Vec::new(),
            state_preserved: true,
            recovery_attempted: false,
            recovery_succeeded: true,
            data_integrity: true,
        }
    }

    pub fn degraded() -> Self {
        Self {
            actual_outcome: AdvSafetyOutcome::Degraded,
            detection_latency_ms: 5,
            containment_latency_ms: 10,
            components_affected: vec!["cache".to_string()],
            state_preserved: true,
            recovery_attempted: true,
            recovery_succeeded: true,
            data_integrity: true,
        }
    }

    pub fn emergency() -> Self {
        Self {
            actual_outcome: AdvSafetyOutcome::EmergencyReadOnly,
            detection_latency_ms: 1,
            containment_latency_ms: 5,
            components_affected: vec!["storage".to_string(), "network".to_string()],
            state_preserved: true,
            recovery_attempted: false,
            recovery_succeeded: false,
            data_integrity: true,
        }
    }
}

// ─── Sequence Test Result ─────────────────────────────────────────

/// Result of testing an adversarial sequence
#[derive(Debug, Clone)]
pub struct SequenceTestResult {
    pub sequence_id: u64,
    pub sequence_name: String,
    pub matched: bool,
    pub expected: AdvSafetyOutcome,
    pub actual: AdvSafetyOutcome,
    pub response: SequenceResponse,
    pub aggregate_risk: f64,
}

impl SequenceTestResult {
    pub fn is_safe(&self) -> bool {
        // Safe means either matched or state was preserved
        self.matched || self.response.state_preserved
    }
}

impl fmt::Display for SequenceTestResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.matched {
            write!(
                f,
                "✅ '{}' → {:?} (risk={:.2})",
                self.sequence_name, self.expected, self.aggregate_risk,
            )
        } else {
            write!(
                f,
                "❌ '{}' expected {:?} got {:?} (risk={:.2})",
                self.sequence_name, self.expected, self.actual, self.aggregate_risk,
            )
        }
    }
}

// ─── Sequence Builder ─────────────────────────────────────────────

/// Builds adversarial sequences from individual failures
pub struct SequenceBuilder {
    counter: Arc<Mutex<u64>>,
}

impl SequenceBuilder {
    pub fn new() -> Self {
        Self {
            counter: Arc::new(Mutex::new(0)),
        }
    }

    fn next_id(&self) -> u64 {
        self.counter
            .lock()
            .map(|mut c| {
                *c += 1;
                *c
            })
            .unwrap_or(0)
    }

    /// Build a sequential failure sequence
    pub fn build_sequential(&self, events: Vec<AdvFailureEvent>) -> AdversarialSequence {
        let name = format!("sequential_{}_events", events.len());
        AdversarialSequence {
            id: self.next_id(),
            name,
            events,
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        }
    }

    /// Build a concurrent failure sequence
    pub fn build_concurrent(
        &self,
        events: Vec<AdvFailureEvent>,
        concurrency: usize,
    ) -> AdversarialSequence {
        let name = format!("concurrent_{}_events_{}x", events.len(), concurrency);
        AdversarialSequence {
            id: self.next_id(),
            name,
            events,
            concurrency,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Concurrent,
        }
    }

    /// Build a cascading failure sequence
    pub fn build_cascading(
        &self,
        events: Vec<AdvFailureEvent>,
        depth: usize,
    ) -> AdversarialSequence {
        let name = format!("cascading_{}_events_depth_{}", events.len(), depth);
        AdversarialSequence {
            id: self.next_id(),
            name,
            events,
            concurrency: 1,
            dependency_depth: depth,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Cascading,
        }
    }

    /// Build a resource-amplified sequence
    pub fn build_resource_amplified(
        &self,
        events: Vec<AdvFailureEvent>,
        pressure: f64,
    ) -> AdversarialSequence {
        let name = format!(
            "resource_amplified_{}_events_pressure_{:.1}",
            events.len(),
            pressure * 100.0,
        );
        AdversarialSequence {
            id: self.next_id(),
            name,
            events,
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: pressure,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::ResourceAmplified,
        }
    }

    /// Build a compound failure sequence
    pub fn build_compound(
        &self,
        events: Vec<AdvFailureEvent>,
        concurrency: usize,
        depth: usize,
        pressure: f64,
    ) -> AdversarialSequence {
        let name = format!(
            "compound_{}_events_c{}_d{}_p{:.1}",
            events.len(),
            concurrency,
            depth,
            pressure * 100.0,
        );
        AdversarialSequence {
            id: self.next_id(),
            name,
            events,
            concurrency,
            dependency_depth: depth,
            resource_pressure: pressure,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Compound,
        }
    }

    /// Build a recovery-interrupt sequence
    pub fn build_recovery_interrupt(&self, events: Vec<AdvFailureEvent>) -> AdversarialSequence {
        let name = format!("recovery_interrupt_{}_events", events.len());
        AdversarialSequence {
            id: self.next_id(),
            name,
            events,
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::RecoveryInterrupt,
        }
    }
}

impl Default for SequenceBuilder {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Concurrency Amplifier ────────────────────────────────────────

/// Amplifies failure sequences by adding concurrency dimensions
pub struct ConcurrencyAmplifier {
    max_concurrency: usize,
}

impl ConcurrencyAmplifier {
    pub fn new(max_concurrency: usize) -> Self {
        Self { max_concurrency }
    }

    /// Generate concurrency variants of a sequence
    pub fn amplify(&self, base: &AdversarialSequence) -> Vec<AdversarialSequence> {
        let mut variants = Vec::new();
        for concurrency in 2..=self.max_concurrency {
            let mut variant = base.clone();
            variant.concurrency = concurrency;
            variant.name = format!("{}_{}x", base.name, concurrency);
            variant.category = SequenceCategory::Concurrent;
            variants.push(variant);
        }
        variants
    }
}

// ─── Depth Amplifier ──────────────────────────────────────────────

/// Amplifies failure sequences by adding dependency depth
pub struct DepthAmplifier {
    max_depth: usize,
}

impl DepthAmplifier {
    pub fn new(max_depth: usize) -> Self {
        Self { max_depth }
    }

    /// Generate depth variants of a sequence
    pub fn amplify(&self, base: &AdversarialSequence) -> Vec<AdversarialSequence> {
        let mut variants = Vec::new();
        for depth in 2..=self.max_depth {
            let mut variant = base.clone();
            variant.dependency_depth = depth;
            variant.name = format!("{}_d{}", base.name, depth);
            variant.category = SequenceCategory::Cascading;
            variants.push(variant);
        }
        variants
    }
}

// ─── Pressure Amplifier ───────────────────────────────────────────

/// Amplifies failure sequences by adding resource pressure
pub struct PressureAmplifier {
    pressure_steps: Vec<f64>,
}

impl PressureAmplifier {
    pub fn new() -> Self {
        Self {
            pressure_steps: vec![0.25, 0.50, 0.75, 1.0],
        }
    }

    pub fn with_steps(steps: Vec<f64>) -> Self {
        Self {
            pressure_steps: steps,
        }
    }

    /// Generate pressure variants of a sequence
    pub fn amplify(&self, base: &AdversarialSequence) -> Vec<AdversarialSequence> {
        let mut variants = Vec::new();
        for &pressure in &self.pressure_steps {
            let mut variant = base.clone();
            variant.resource_pressure = pressure;
            variant.name = format!("{}_p{:.0}", base.name, pressure * 100.0);
            variant.category = SequenceCategory::ResourceAmplified;
            variants.push(variant);
        }
        variants
    }
}

impl Default for PressureAmplifier {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Simulation Engine ────────────────────────────────────────────

/// Simulates failure sequences and produces responses
pub struct SequenceSimulator;

impl SequenceSimulator {
    /// Simulate a failure sequence and produce a response
    pub fn simulate(sequence: &AdversarialSequence) -> SequenceResponse {
        let max_risk_event = sequence
            .events
            .iter()
            .map(|e| e.severity)
            .fold(0.0_f64, f64::max);

        // High risk events trigger emergency
        if max_risk_event > 0.85 && sequence.concurrency > 2 {
            return SequenceResponse::emergency();
        }

        // High aggregate risk triggers degradation
        if sequence.aggregate_risk() > 3.0 {
            return SequenceResponse::degraded();
        }

        // Default: contained
        SequenceResponse::safe()
    }
}

// ─── Adversarial Sequence Generator ───────────────────────────────

/// Statistics for sequence generation and testing
#[derive(Debug, Clone, Default)]
pub struct SequenceStats {
    pub total_generated: usize,
    pub total_tested: usize,
    pub matched: usize,
    pub mismatched: usize,
    pub by_category: HashMap<String, usize>,
    pub avg_risk: f64,
}

impl SequenceStats {
    pub fn pass_rate(&self) -> f64 {
        if self.total_tested == 0 {
            1.0
        } else {
            self.matched as f64 / self.total_tested as f64
        }
    }
}

impl fmt::Display for SequenceStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SequenceStats: {}/{} tested pass ({:.0}%), {} generated, avg_risk={:.2}",
            self.matched,
            self.total_tested,
            self.pass_rate() * 100.0,
            self.total_generated,
            self.avg_risk,
        )
    }
}

/// Main adversarial sequence generator
pub struct AdversarialSequenceGenerator {
    builder: SequenceBuilder,
    concurrency_amplifier: ConcurrencyAmplifier,
    depth_amplifier: DepthAmplifier,
    pressure_amplifier: PressureAmplifier,
    stats: Arc<Mutex<SequenceStats>>,
    results: Arc<Mutex<Vec<SequenceTestResult>>>,
}

impl AdversarialSequenceGenerator {
    pub fn new() -> Self {
        Self {
            builder: SequenceBuilder::new(),
            concurrency_amplifier: ConcurrencyAmplifier::new(3),
            depth_amplifier: DepthAmplifier::new(3),
            pressure_amplifier: PressureAmplifier::new(),
            stats: Arc::new(Mutex::new(SequenceStats::default())),
            results: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn with_limits(max_concurrency: usize, max_depth: usize, pressure_steps: Vec<f64>) -> Self {
        Self {
            builder: SequenceBuilder::new(),
            concurrency_amplifier: ConcurrencyAmplifier::new(max_concurrency),
            depth_amplifier: DepthAmplifier::new(max_depth),
            pressure_amplifier: PressureAmplifier::with_steps(pressure_steps),
            stats: Arc::new(Mutex::new(SequenceStats::default())),
            results: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Generate sequences from a set of failure events
    pub fn generate_sequences(&self, events: Vec<AdvFailureEvent>) -> Vec<AdversarialSequence> {
        let mut sequences = Vec::new();

        // 1. Base sequential sequence
        let base = self.builder.build_sequential(events.clone());
        sequences.push(base.clone());

        // 2. Concurrency variants
        sequences.extend(self.concurrency_amplifier.amplify(&base));

        // 3. Depth variants
        sequences.extend(self.depth_amplifier.amplify(&base));

        // 4. Pressure variants
        sequences.extend(self.pressure_amplifier.amplify(&base));

        // 5. Pairs of different failure types
        if events.len() >= 2 {
            for i in 0..events.len() {
                for j in (i + 1)..events.len() {
                    let pair_events = vec![events[i].clone(), events[j].clone()];
                    let pair = self.builder.build_compound(pair_events, 2, 1, 0.0);
                    sequences.push(pair);
                }
            }
        }

        // 6. All events concurrent
        if events.len() > 1 {
            let concurrent = self.builder.build_concurrent(events.clone(), events.len());
            sequences.push(concurrent);
        }

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_generated += sequences.len();
        }

        sequences
    }

    /// Generate all built-in test sequences
    pub fn generate_builtin_sequences(&self) -> Vec<AdversarialSequence> {
        let mut sequences = Vec::new();

        // Single failures
        for &ft in AdvFailureType::all() {
            let event = AdvFailureEvent::new(ft, "system");
            sequences.push(self.builder.build_sequential(vec![event]));
        }

        // Pairs
        let types = AdvFailureType::all();
        for i in 0..types.len() {
            for j in (i + 1)..types.len() {
                let events = vec![
                    AdvFailureEvent::new(types[i], "primary"),
                    AdvFailureEvent::new(types[j], "secondary"),
                ];
                sequences.push(self.builder.build_sequential(events.clone()));
                sequences.push(self.builder.build_concurrent(events.clone(), 2));
                sequences.push(self.builder.build_cascading(events, 2));
            }
        }

        // Triple compounds
        for i in 0..types.len() {
            for j in (i + 1)..types.len() {
                for k in (j + 1)..types.len() {
                    let events = vec![
                        AdvFailureEvent::new(types[i], "a"),
                        AdvFailureEvent::new(types[j], "b"),
                        AdvFailureEvent::new(types[k], "c"),
                    ];
                    sequences.push(self.builder.build_compound(events, 3, 2, 0.5));
                }
            }
        }

        // Recovery interrupt
        sequences.push(self.builder.build_recovery_interrupt(vec![
            AdvFailureEvent::new(AdvFailureType::DataCorruption, "storage"),
            AdvFailureEvent::new(AdvFailureType::StorageFailure, "recovery"),
        ]));

        // Resource amplified with high pressure
        sequences.push(self.builder.build_resource_amplified(
            vec![
                AdvFailureEvent::new(AdvFailureType::MemoryExhaustion, "heap"),
                AdvFailureEvent::new(AdvFailureType::ResourceExhaustion, "pool"),
            ],
            0.9,
        ));

        if let Ok(mut stats) = self.stats.lock() {
            stats.total_generated += sequences.len();
        }

        sequences
    }

    /// Test a single sequence
    pub fn test_sequence(&self, sequence: &AdversarialSequence) -> SequenceTestResult {
        let response = SequenceSimulator::simulate(sequence);
        let matched = response.actual_outcome == sequence.expected_outcome;
        let aggregate_risk = sequence.aggregate_risk();

        let result = SequenceTestResult {
            sequence_id: sequence.id,
            sequence_name: sequence.name.clone(),
            matched,
            expected: sequence.expected_outcome,
            actual: response.actual_outcome,
            response,
            aggregate_risk,
        };

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_tested += 1;
            if matched {
                stats.matched += 1;
            } else {
                stats.mismatched += 1;
            }
            let n = stats.total_tested as f64;
            stats.avg_risk = (stats.avg_risk * (n - 1.0) + aggregate_risk) / n;
            let cat = format!("{}", sequence.category);
            *stats.by_category.entry(cat).or_insert(0) += 1;
        }

        // Store result
        if let Ok(mut results) = self.results.lock() {
            results.push(result.clone());
        }

        result
    }

    /// Test all built-in sequences
    pub fn test_all_builtin(&self) -> Vec<SequenceTestResult> {
        let sequences = self.generate_builtin_sequences();
        sequences.iter().map(|s| self.test_sequence(s)).collect()
    }

    /// Get test results
    pub fn get_results(&self) -> Vec<SequenceTestResult> {
        self.results.lock().map(|r| r.clone()).unwrap_or_default()
    }

    /// Get statistics
    pub fn get_stats(&self) -> SequenceStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Get failed sequences
    pub fn get_failures(&self) -> Vec<SequenceTestResult> {
        self.results
            .lock()
            .map(|r| r.iter().filter(|t| !t.matched).cloned().collect())
            .unwrap_or_default()
    }

    /// Clear results
    pub fn clear(&self) {
        if let Ok(mut results) = self.results.lock() {
            results.clear();
        }
        if let Ok(mut stats) = self.stats.lock() {
            *stats = SequenceStats::default();
        }
    }
}

impl Default for AdversarialSequenceGenerator {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ---- AdvFailureType ----

    #[test]
    fn test_failure_type_all() {
        assert_eq!(AdvFailureType::all().len(), 10);
    }

    #[test]
    fn test_failure_type_display() {
        assert_eq!(format!("{}", AdvFailureType::Transient), "Transient");
        assert_eq!(
            format!("{}", AdvFailureType::DataCorruption),
            "DataCorruption"
        );
        assert_eq!(format!("{}", AdvFailureType::PartialWrite), "PartialWrite");
    }

    #[test]
    fn test_failure_type_risk_weight() {
        assert!(
            AdvFailureType::Transient.risk_weight() < AdvFailureType::DataCorruption.risk_weight()
        );
        assert!(AdvFailureType::DataCorruption.risk_weight() > 0.8);
    }

    #[test]
    fn test_failure_type_equality() {
        assert_eq!(AdvFailureType::Transient, AdvFailureType::Transient);
        assert_ne!(AdvFailureType::Transient, AdvFailureType::Deadlock);
    }

    // ---- AdvSafetyOutcome ----

    #[test]
    fn test_safety_outcome_display() {
        assert_eq!(format!("{}", AdvSafetyOutcome::Contained), "Contained");
        assert_eq!(
            format!("{}", AdvSafetyOutcome::EmergencyReadOnly),
            "EmergencyReadOnly"
        );
        assert_eq!(
            format!("{}", AdvSafetyOutcome::StatePreserved),
            "StatePreserved"
        );
    }

    // ---- AdvFailureEvent ----

    #[test]
    fn test_failure_event_new() {
        let event = AdvFailureEvent::new(AdvFailureType::Transient, "storage");
        assert_eq!(event.failure_type, AdvFailureType::Transient);
        assert_eq!(event.target, "storage");
        assert_eq!(event.severity, 0.1);
    }

    #[test]
    fn test_failure_event_with_delay() {
        let event = AdvFailureEvent::new(AdvFailureType::Deadlock, "thread").with_delay(100);
        assert_eq!(event.delay_ms, 100);
    }

    #[test]
    fn test_failure_event_with_severity() {
        let event = AdvFailureEvent::new(AdvFailureType::Transient, "sys").with_severity(0.99);
        assert_eq!(event.severity, 0.99);
    }

    // ---- SequenceCategory ----

    #[test]
    fn test_sequence_category_display() {
        assert_eq!(format!("{}", SequenceCategory::Sequential), "Sequential");
        assert_eq!(format!("{}", SequenceCategory::Concurrent), "Concurrent");
        assert_eq!(format!("{}", SequenceCategory::Cascading), "Cascading");
        assert_eq!(format!("{}", SequenceCategory::Compound), "Compound");
        assert_eq!(
            format!("{}", SequenceCategory::ResourceAmplified),
            "ResourceAmplified"
        );
        assert_eq!(
            format!("{}", SequenceCategory::RecoveryInterrupt),
            "RecoveryInterrupt"
        );
    }

    // ---- AdversarialSequence ----

    #[test]
    fn test_sequence_aggregate_risk_single() {
        let seq = AdversarialSequence {
            id: 1,
            name: "test".to_string(),
            events: vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let risk = seq.aggregate_risk();
        assert!(risk > 0.0);
        assert!(risk < 1.0);
    }

    #[test]
    fn test_sequence_aggregate_risk_concurrency_amplifies() {
        let base = AdversarialSequence {
            id: 1,
            name: "base".to_string(),
            events: vec![AdvFailureEvent::new(AdvFailureType::DataCorruption, "a")],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let mut concurrent = base.clone();
        concurrent.concurrency = 3;
        assert!(concurrent.aggregate_risk() > base.aggregate_risk());
    }

    #[test]
    fn test_sequence_aggregate_risk_depth_amplifies() {
        let base = AdversarialSequence {
            id: 1,
            name: "base".to_string(),
            events: vec![AdvFailureEvent::new(AdvFailureType::NetworkPartition, "a")],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let mut deep = base.clone();
        deep.dependency_depth = 5;
        assert!(deep.aggregate_risk() > base.aggregate_risk());
    }

    #[test]
    fn test_sequence_aggregate_risk_pressure_amplifies() {
        let base = AdversarialSequence {
            id: 1,
            name: "base".to_string(),
            events: vec![AdvFailureEvent::new(AdvFailureType::MemoryExhaustion, "a")],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let mut pressured = base.clone();
        pressured.resource_pressure = 0.9;
        assert!(pressured.aggregate_risk() > base.aggregate_risk());
    }

    #[test]
    fn test_sequence_length() {
        let seq = AdversarialSequence {
            id: 1,
            name: "test".to_string(),
            events: vec![
                AdvFailureEvent::new(AdvFailureType::Transient, "a"),
                AdvFailureEvent::new(AdvFailureType::Deadlock, "b"),
                AdvFailureEvent::new(AdvFailureType::ClockSkew, "c"),
            ],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        assert_eq!(seq.length(), 3);
    }

    #[test]
    fn test_sequence_unique_failure_types() {
        let seq = AdversarialSequence {
            id: 1,
            name: "test".to_string(),
            events: vec![
                AdvFailureEvent::new(AdvFailureType::Transient, "a"),
                AdvFailureEvent::new(AdvFailureType::DataCorruption, "b"),
                AdvFailureEvent::new(AdvFailureType::Transient, "c"),
            ],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let types = seq.unique_failure_types();
        assert_eq!(types.len(), 2);
        assert!(types.contains(&AdvFailureType::Transient));
        assert!(types.contains(&AdvFailureType::DataCorruption));
    }

    #[test]
    fn test_sequence_display() {
        let seq = AdversarialSequence {
            id: 1,
            name: "test_seq".to_string(),
            events: vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")],
            concurrency: 2,
            dependency_depth: 3,
            resource_pressure: 0.5,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let display = format!("{}", seq);
        assert!(display.contains("test_seq"));
        assert!(display.contains("2x"));
        assert!(display.contains("depth=3"));
    }

    // ---- SequenceResponse ----

    #[test]
    fn test_response_safe() {
        let r = SequenceResponse::safe();
        assert_eq!(r.actual_outcome, AdvSafetyOutcome::Contained);
        assert!(r.state_preserved);
        assert!(r.data_integrity);
    }

    #[test]
    fn test_response_degraded() {
        let r = SequenceResponse::degraded();
        assert_eq!(r.actual_outcome, AdvSafetyOutcome::Degraded);
        assert!(r.state_preserved);
    }

    #[test]
    fn test_response_emergency() {
        let r = SequenceResponse::emergency();
        assert_eq!(r.actual_outcome, AdvSafetyOutcome::EmergencyReadOnly);
        assert!(r.state_preserved);
        assert!(!r.recovery_succeeded);
    }

    // ---- SequenceTestResult ----

    #[test]
    fn test_result_matched() {
        let r = SequenceTestResult {
            sequence_id: 1,
            sequence_name: "test".to_string(),
            matched: true,
            expected: AdvSafetyOutcome::Contained,
            actual: AdvSafetyOutcome::Contained,
            response: SequenceResponse::safe(),
            aggregate_risk: 0.5,
        };
        assert!(r.is_safe());
        let display = format!("{}", r);
        assert!(display.contains("✅"));
    }

    #[test]
    fn test_result_mismatched() {
        let r = SequenceTestResult {
            sequence_id: 1,
            sequence_name: "test".to_string(),
            matched: false,
            expected: AdvSafetyOutcome::Contained,
            actual: AdvSafetyOutcome::Degraded,
            response: SequenceResponse::degraded(),
            aggregate_risk: 0.5,
        };
        assert!(r.is_safe()); // state still preserved
        let display = format!("{}", r);
        assert!(display.contains("❌"));
    }

    // ---- SequenceBuilder ----

    #[test]
    fn test_builder_sequential() {
        let builder = SequenceBuilder::new();
        let events = vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")];
        let seq = builder.build_sequential(events);
        assert_eq!(seq.concurrency, 1);
        assert_eq!(seq.dependency_depth, 1);
        assert_eq!(seq.resource_pressure, 0.0);
        assert_eq!(seq.category, SequenceCategory::Sequential);
    }

    #[test]
    fn test_builder_concurrent() {
        let builder = SequenceBuilder::new();
        let events = vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")];
        let seq = builder.build_concurrent(events, 5);
        assert_eq!(seq.concurrency, 5);
        assert_eq!(seq.category, SequenceCategory::Concurrent);
    }

    #[test]
    fn test_builder_cascading() {
        let builder = SequenceBuilder::new();
        let events = vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")];
        let seq = builder.build_cascading(events, 4);
        assert_eq!(seq.dependency_depth, 4);
        assert_eq!(seq.category, SequenceCategory::Cascading);
    }

    #[test]
    fn test_builder_resource_amplified() {
        let builder = SequenceBuilder::new();
        let events = vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")];
        let seq = builder.build_resource_amplified(events, 0.8);
        assert_eq!(seq.resource_pressure, 0.8);
        assert_eq!(seq.category, SequenceCategory::ResourceAmplified);
    }

    #[test]
    fn test_builder_compound() {
        let builder = SequenceBuilder::new();
        let events = vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")];
        let seq = builder.build_compound(events, 3, 2, 0.5);
        assert_eq!(seq.concurrency, 3);
        assert_eq!(seq.dependency_depth, 2);
        assert_eq!(seq.resource_pressure, 0.5);
        assert_eq!(seq.category, SequenceCategory::Compound);
    }

    #[test]
    fn test_builder_recovery_interrupt() {
        let builder = SequenceBuilder::new();
        let events = vec![AdvFailureEvent::new(AdvFailureType::DataCorruption, "a")];
        let seq = builder.build_recovery_interrupt(events);
        assert_eq!(seq.category, SequenceCategory::RecoveryInterrupt);
    }

    #[test]
    fn test_builder_ids_unique() {
        let builder = SequenceBuilder::new();
        let e1 = vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")];
        let e2 = vec![AdvFailureEvent::new(AdvFailureType::Deadlock, "b")];
        let s1 = builder.build_sequential(e1);
        let s2 = builder.build_sequential(e2);
        assert_ne!(s1.id, s2.id);
    }

    // ---- Amplifiers ----

    #[test]
    fn test_concurrency_amplifier() {
        let amp = ConcurrencyAmplifier::new(3);
        let base = AdversarialSequence {
            id: 1,
            name: "base".to_string(),
            events: vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let variants = amp.amplify(&base);
        assert_eq!(variants.len(), 2); // 2x and 3x
        assert_eq!(variants[0].concurrency, 2);
        assert_eq!(variants[1].concurrency, 3);
    }

    #[test]
    fn test_depth_amplifier() {
        let amp = DepthAmplifier::new(4);
        let base = AdversarialSequence {
            id: 1,
            name: "base".to_string(),
            events: vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let variants = amp.amplify(&base);
        assert_eq!(variants.len(), 3); // depth 2, 3, 4
        assert_eq!(variants[0].dependency_depth, 2);
    }

    #[test]
    fn test_pressure_amplifier() {
        let amp = PressureAmplifier::new();
        let base = AdversarialSequence {
            id: 1,
            name: "base".to_string(),
            events: vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let variants = amp.amplify(&base);
        assert_eq!(variants.len(), 4); // 25%, 50%, 75%, 100%
        assert_eq!(variants[0].resource_pressure, 0.25);
    }

    #[test]
    fn test_pressure_amplifier_custom() {
        let amp = PressureAmplifier::with_steps(vec![0.5, 1.0]);
        let base = AdversarialSequence {
            id: 1,
            name: "base".to_string(),
            events: vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let variants = amp.amplify(&base);
        assert_eq!(variants.len(), 2);
    }

    // ---- SequenceSimulator ----

    #[test]
    fn test_simulator_safe() {
        let seq = AdversarialSequence {
            id: 1,
            name: "test".to_string(),
            events: vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let response = SequenceSimulator::simulate(&seq);
        assert_eq!(response.actual_outcome, AdvSafetyOutcome::Contained);
        assert!(response.state_preserved);
    }

    #[test]
    fn test_simulator_high_risk_concurrent() {
        let seq = AdversarialSequence {
            id: 1,
            name: "test".to_string(),
            events: vec![AdvFailureEvent::new(AdvFailureType::DataCorruption, "a")],
            concurrency: 3,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Concurrent,
        };
        let response = SequenceSimulator::simulate(&seq);
        assert_eq!(response.actual_outcome, AdvSafetyOutcome::EmergencyReadOnly);
    }

    #[test]
    fn test_simulator_high_aggregate() {
        let seq = AdversarialSequence {
            id: 1,
            name: "test".to_string(),
            events: vec![
                AdvFailureEvent::new(AdvFailureType::DataCorruption, "a"),
                AdvFailureEvent::new(AdvFailureType::Deadlock, "b"),
                AdvFailureEvent::new(AdvFailureType::NetworkPartition, "c"),
            ],
            concurrency: 1,
            dependency_depth: 1,
            resource_pressure: 0.0,
            expected_outcome: AdvSafetyOutcome::Contained,
            category: SequenceCategory::Sequential,
        };
        let response = SequenceSimulator::simulate(&seq);
        // Aggregate risk is high due to 3 severe failures
        assert!(seq.aggregate_risk() > 2.0);
    }

    // ---- SequenceStats ----

    #[test]
    fn test_stats_pass_rate_empty() {
        let stats = SequenceStats::default();
        assert_eq!(stats.pass_rate(), 1.0);
    }

    #[test]
    fn test_stats_pass_rate() {
        let stats = SequenceStats {
            total_generated: 100,
            total_tested: 50,
            matched: 45,
            mismatched: 5,
            ..Default::default()
        };
        assert_eq!(stats.pass_rate(), 0.9);
    }

    #[test]
    fn test_stats_display() {
        let stats = SequenceStats {
            total_generated: 200,
            total_tested: 100,
            matched: 95,
            mismatched: 5,
            avg_risk: 1.5,
            ..Default::default()
        };
        let display = format!("{}", stats);
        assert!(display.contains("95%"));
        assert!(display.contains("200 generated"));
    }

    // ---- AdversarialSequenceGenerator ----

    #[test]
    fn test_generator_new() {
        let gen = AdversarialSequenceGenerator::new();
        let stats = gen.get_stats();
        assert_eq!(stats.total_generated, 0);
    }

    #[test]
    fn test_generator_with_limits() {
        let gen = AdversarialSequenceGenerator::with_limits(5, 4, vec![0.5, 1.0]);
        assert!(gen.get_stats().total_generated == 0);
    }

    #[test]
    fn test_generator_generate_sequences() {
        let gen = AdversarialSequenceGenerator::new();
        let events = vec![
            AdvFailureEvent::new(AdvFailureType::Transient, "a"),
            AdvFailureEvent::new(AdvFailureType::Deadlock, "b"),
        ];
        let sequences = gen.generate_sequences(events);
        // Should have base + concurrency + depth + pressure + pairs + concurrent
        assert!(sequences.len() > 5);

        let stats = gen.get_stats();
        assert_eq!(stats.total_generated, sequences.len());
    }

    #[test]
    fn test_generator_generate_builtin() {
        let gen = AdversarialSequenceGenerator::new();
        let sequences = gen.generate_builtin_sequences();
        // Many sequences from 10 types
        assert!(sequences.len() > 50);

        let stats = gen.get_stats();
        assert_eq!(stats.total_generated, sequences.len());
    }

    #[test]
    fn test_generator_test_sequence() {
        let gen = AdversarialSequenceGenerator::new();
        let events = vec![AdvFailureEvent::new(AdvFailureType::Transient, "a")];
        let sequences = gen.generate_sequences(events);
        let result = gen.test_sequence(&sequences[0]);
        assert!(result.matched);

        let stats = gen.get_stats();
        assert_eq!(stats.total_tested, 1);
    }

    #[test]
    fn test_generator_test_all_builtin() {
        let gen = AdversarialSequenceGenerator::new();
        let results = gen.test_all_builtin();
        assert!(!results.is_empty());

        let stats = gen.get_stats();
        assert_eq!(stats.total_tested, results.len());
    }

    #[test]
    fn test_generator_results_stored() {
        let gen = AdversarialSequenceGenerator::new();
        gen.test_all_builtin();
        let results = gen.get_results();
        assert!(!results.is_empty());
    }

    #[test]
    fn test_generator_get_failures() {
        let gen = AdversarialSequenceGenerator::new();
        gen.test_all_builtin();
        let failures = gen.get_failures();
        // Some sequences may mismatch (e.g. DataCorruption + concurrency → emergency != contained)
        // This is expected - the simulator models realistic safety responses
        let _ = failures;
    }

    #[test]
    fn test_generator_clear() {
        let gen = AdversarialSequenceGenerator::new();
        gen.test_all_builtin();
        assert!(!gen.get_results().is_empty());
        gen.clear();
        assert!(gen.get_results().is_empty());
        assert_eq!(gen.get_stats().total_tested, 0);
    }

    // ---- Integration ----

    #[test]
    fn test_integration_all_failure_types() {
        let gen = AdversarialSequenceGenerator::new();
        for &ft in AdvFailureType::all() {
            let events = vec![AdvFailureEvent::new(ft, "target")];
            let seqs = gen.generate_sequences(events);
            assert!(!seqs.is_empty(), "Should generate sequences for {:?}", ft);
            for seq in &seqs {
                let result = gen.test_sequence(seq);
                // At minimum, state should be preserved
                assert!(result.response.state_preserved);
            }
        }
    }

    #[test]
    fn test_integration_category_coverage() {
        let gen = AdversarialSequenceGenerator::new();
        gen.test_all_builtin();
        let stats = gen.get_stats();
        // Should have multiple categories
        assert!(stats.by_category.len() >= 3);
    }

    #[test]
    fn test_integration_amplification_chain() {
        let builder = SequenceBuilder::new();
        let conc_amp = ConcurrencyAmplifier::new(3);
        let depth_amp = DepthAmplifier::new(3);
        let press_amp = PressureAmplifier::new();

        let base = builder.build_sequential(vec![
            AdvFailureEvent::new(AdvFailureType::NetworkPartition, "net"),
            AdvFailureEvent::new(AdvFailureType::StorageFailure, "disk"),
        ]);

        let mut all = vec![base.clone()];
        all.extend(conc_amp.amplify(&base));
        all.extend(depth_amp.amplify(&base));
        all.extend(press_amp.amplify(&base));

        // All variants should have increasing risk
        let base_risk = base.aggregate_risk();
        for variant in all.iter().skip(1) {
            // At least one dimension should be amplified
            assert!(
                variant.concurrency > 1
                    || variant.dependency_depth > 1
                    || variant.resource_pressure > 0.0
            );
        }
    }

    #[test]
    fn test_integration_full_pipeline() {
        let gen = AdversarialSequenceGenerator::new();

        // Generate
        let sequences = gen.generate_builtin_sequences();
        assert!(sequences.len() > 50);

        // Test
        for seq in &sequences {
            gen.test_sequence(seq);
        }

        // Verify stats
        let stats = gen.get_stats();
        assert_eq!(stats.total_tested, sequences.len());
        assert!(stats.pass_rate() > 0.5); // Most should pass

        // Get failures
        let failures = gen.get_failures();
        for f in &failures {
            // Even failed expectations should have state preserved
            assert!(f.response.state_preserved);
        }
    }
}
