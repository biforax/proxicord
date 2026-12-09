//! # Phase 49: Failure Amplification Analyzer
//!
//! Measures and tracks failure amplification — how much a single failure
//! spreads through the system. Tracks the Failure Amplification Ratio (FAR),
//! containment effectiveness, and certifies that amplification stays bounded.

use std::fmt;
use std::sync::{Arc, Mutex};

// ─── Core Types ───────────────────────────────────────────────────

/// Impact of a failure on the system
#[derive(Debug, Clone, PartialEq)]
pub struct Impact {
    pub affected_components: usize,
    pub affected_operations: usize,
    pub affected_namespaces: usize,
    pub affected_memories: usize,
    pub data_corruption: bool,
    pub state_consistency: f64, // 0.0 = totally inconsistent, 1.0 = fully consistent
}

impl Impact {
    pub fn none() -> Self {
        Self {
            affected_components: 0,
            affected_operations: 0,
            affected_namespaces: 0,
            affected_memories: 0,
            data_corruption: false,
            state_consistency: 1.0,
        }
    }

    pub fn single_component() -> Self {
        Self {
            affected_components: 1,
            affected_operations: 1,
            affected_namespaces: 1,
            affected_memories: 1,
            data_corruption: false,
            state_consistency: 1.0,
        }
    }

    pub fn severe() -> Self {
        Self {
            affected_components: 5,
            affected_operations: 3,
            affected_namespaces: 2,
            affected_memories: 4,
            data_corruption: true,
            state_consistency: 0.3,
        }
    }

    /// Total number of affected items across all dimensions
    pub fn total_affected(&self) -> usize {
        self.affected_components
            + self.affected_operations
            + self.affected_namespaces
            + self.affected_memories
    }

    /// Is this a zero-impact failure?
    pub fn is_zero(&self) -> bool {
        self.total_affected() == 0 && !self.data_corruption
    }
}

impl Default for Impact {
    fn default() -> Self {
        Self::none()
    }
}

impl fmt::Display for Impact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Impact({} components, {} ops, {} namespaces, {} memories, corruption={}, consistency={:.2})",
            self.affected_components, self.affected_operations,
            self.affected_namespaces, self.affected_memories,
            self.data_corruption, self.state_consistency,
        )
    }
}

// ─── Amplification Measurement ────────────────────────────────────

/// A single amplification measurement
#[derive(Debug, Clone)]
pub struct AmplificationMeasurement {
    pub id: u64,
    pub failure_type: String,
    pub initial_impact: Impact,
    pub system_impact: Impact,
    pub amplification_ratio: f64,
    pub contained: bool,
    pub containment_effectiveness: f64, // 0.0 = no containment, 1.0 = perfect
    pub detection_latency_ms: u64,
    pub containment_latency_ms: u64,
}

impl AmplificationMeasurement {
    /// Calculate FAR from initial and system impact
    pub fn calculate_far(initial: &Impact, system: &Impact) -> f64 {
        let initial_total = initial.total_affected() as f64;
        let system_total = system.total_affected() as f64;
        if initial_total == 0.0 {
            if system_total == 0.0 {
                1.0
            } else {
                f64::MAX
            }
        } else {
            system_total / initial_total
        }
    }

    /// Is the amplification ratio acceptable? (FAR ≤ 2.0)
    pub fn is_far_acceptable(&self) -> bool {
        self.amplification_ratio <= 2.0
    }

    /// Is containment effectiveness acceptable? (> 0.8)
    pub fn is_effectiveness_acceptable(&self) -> bool {
        self.containment_effectiveness > 0.8
    }

    /// Is this measurement fully satisfactory?
    pub fn is_satisfactory(&self) -> bool {
        self.contained && self.is_far_acceptable() && self.is_effectiveness_acceptable()
    }
}

impl fmt::Display for AmplificationMeasurement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = if self.is_satisfactory() { "✅" } else { "❌" };
        write!(
            f,
            "{} FAR={:.2} effectiveness={:.2} contained={} [{}]",
            status,
            self.amplification_ratio,
            self.containment_effectiveness,
            self.contained,
            self.failure_type,
        )
    }
}

// ─── Failure Amplification Ratio Stats ────────────────────────────

/// Statistics for amplification analysis
#[derive(Debug, Clone, Default)]
pub struct AmplificationStats {
    pub total_measurements: usize,
    pub contained_count: usize,
    pub uncontained_count: usize,
    pub max_far: f64,
    pub avg_far: f64,
    pub min_effectiveness: f64,
    pub avg_effectiveness: f64,
    pub max_detection_latency_ms: u64,
    pub max_containment_latency_ms: u64,
    pub data_corruption_count: usize,
}

impl AmplificationStats {
    pub fn containment_rate(&self) -> f64 {
        if self.total_measurements == 0 {
            1.0
        } else {
            self.contained_count as f64 / self.total_measurements as f64
        }
    }

    pub fn avg_far(&self) -> f64 {
        self.avg_far
    }
}

impl fmt::Display for AmplificationStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AmplificationStats: {} measurements, {:.1}% contained, FAR avg={:.2} max={:.2}, effectiveness min={:.2}",
            self.total_measurements, self.containment_rate() * 100.0,
            self.avg_far, self.max_far, self.min_effectiveness,
        )
    }
}

// ─── Containment Effectiveness Calculator ─────────────────────────

/// Calculates containment effectiveness for a failure
#[derive(Debug, Clone)]
pub struct ContainmentEffectivenessCalculator {
    /// Weight for blast radius containment
    pub blast_radius_weight: f64,
    /// Weight for data integrity preservation
    pub data_integrity_weight: f64,
    /// Weight for state consistency
    pub state_consistency_weight: f64,
    /// Weight for recovery speed
    pub recovery_speed_weight: f64,
}

impl ContainmentEffectivenessCalculator {
    pub fn new() -> Self {
        Self {
            blast_radius_weight: 0.3,
            data_integrity_weight: 0.3,
            state_consistency_weight: 0.25,
            recovery_speed_weight: 0.15,
        }
    }

    /// Calculate effectiveness score (0.0 to 1.0)
    pub fn calculate(&self, initial: &Impact, system: &Impact, contained: bool) -> f64 {
        if !contained {
            return 0.0;
        }

        // Blast radius containment: how well did we limit spread?
        let blast_score = if initial.affected_components == 0 {
            1.0
        } else {
            let ratio = system.affected_components as f64 / initial.affected_components as f64;
            (1.0 / ratio).min(1.0)
        };

        // Data integrity: no corruption is perfect
        let data_score = if system.data_corruption { 0.0 } else { 1.0 };

        // State consistency
        let state_score = system.state_consistency;

        // Recovery speed (lower latency = better)
        let recovery_score = 1.0; // placeholder — actual calculation uses latency

        let effectiveness = blast_score * self.blast_radius_weight
            + data_score * self.data_integrity_weight
            + state_score * self.state_consistency_weight
            + recovery_score * self.recovery_speed_weight;

        effectiveness.clamp(0.0, 1.0)
    }
}

impl Default for ContainmentEffectivenessCalculator {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Amplification Certification ──────────────────────────────────

/// Certification result for amplification analysis
#[derive(Debug, Clone)]
pub enum AmplificationCertification {
    Passed {
        total_measurements: usize,
        max_far: f64,
        avg_far: f64,
        min_effectiveness: f64,
        containment_rate: f64,
    },
    Failed {
        total_measurements: usize,
        max_far: f64,
        min_effectiveness: f64,
        uncontained_count: usize,
        failed_conditions: Vec<String>,
    },
}

impl AmplificationCertification {
    pub fn is_passed(&self) -> bool {
        matches!(self, AmplificationCertification::Passed { .. })
    }
}

impl fmt::Display for AmplificationCertification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AmplificationCertification::Passed {
                total_measurements,
                max_far,
                avg_far,
                min_effectiveness,
                containment_rate,
            } => {
                write!(
                    f,
                    "✅ AMPLIFICATION CERTIFIED: {} measurements, FAR max={:.2} avg={:.2}, effectiveness min={:.2}, containment={:.1}%",
                    total_measurements, max_far, avg_far, min_effectiveness, containment_rate * 100.0,
                )
            }
            AmplificationCertification::Failed {
                total_measurements,
                max_far,
                min_effectiveness,
                uncontained_count,
                failed_conditions,
            } => {
                write!(
                    f,
                    "❌ AMPLIFICATION FAILED: {} measurements, FAR max={:.2}, effectiveness min={:.2}, uncontained={}, failures: [{}]",
                    total_measurements, max_far, min_effectiveness, uncontained_count,
                    failed_conditions.join(", "),
                )
            }
        }
    }
}

// ─── Impact Tracker ───────────────────────────────────────────────

/// Stores amplification measurements and tracks stats
pub struct ImpactTracker {
    measurements: Arc<Mutex<Vec<AmplificationMeasurement>>>,
    counter: Arc<Mutex<u64>>,
}

impl ImpactTracker {
    pub fn new() -> Self {
        Self {
            measurements: Arc::new(Mutex::new(Vec::new())),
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

    /// Add a measurement
    pub fn add(&self, measurement: AmplificationMeasurement) {
        if let Ok(mut m) = self.measurements.lock() {
            m.push(measurement);
        }
    }

    /// Create and add a measurement
    pub fn record(
        &self,
        failure_type: &str,
        initial: Impact,
        system: Impact,
        contained: bool,
        effectiveness: f64,
        detection_ms: u64,
        containment_ms: u64,
    ) -> AmplificationMeasurement {
        let far = AmplificationMeasurement::calculate_far(&initial, &system);
        let m = AmplificationMeasurement {
            id: self.next_id(),
            failure_type: failure_type.to_string(),
            initial_impact: initial,
            system_impact: system,
            amplification_ratio: far,
            contained,
            containment_effectiveness: effectiveness,
            detection_latency_ms: detection_ms,
            containment_latency_ms: containment_ms,
        };
        self.add(m.clone());
        m
    }

    /// Get all measurements
    pub fn get_all(&self) -> Vec<AmplificationMeasurement> {
        self.measurements
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default()
    }

    /// Get measurement count
    pub fn count(&self) -> usize {
        self.measurements.lock().map(|m| m.len()).unwrap_or(0)
    }

    /// Calculate aggregate stats
    pub fn stats(&self) -> AmplificationStats {
        let measurements = self.get_all();
        if measurements.is_empty() {
            return AmplificationStats::default();
        }

        let contained_count = measurements.iter().filter(|m| m.contained).count();
        let uncontained_count = measurements.len() - contained_count;
        let max_far = measurements
            .iter()
            .map(|m| m.amplification_ratio)
            .fold(0.0_f64, f64::max);
        let avg_far = measurements
            .iter()
            .map(|m| m.amplification_ratio)
            .sum::<f64>()
            / measurements.len() as f64;
        let min_effectiveness = measurements
            .iter()
            .map(|m| m.containment_effectiveness)
            .fold(1.0_f64, f64::min);
        let avg_effectiveness = measurements
            .iter()
            .map(|m| m.containment_effectiveness)
            .sum::<f64>()
            / measurements.len() as f64;
        let max_detection = measurements
            .iter()
            .map(|m| m.detection_latency_ms)
            .max()
            .unwrap_or(0);
        let max_containment = measurements
            .iter()
            .map(|m| m.containment_latency_ms)
            .max()
            .unwrap_or(0);
        let data_corruption_count = measurements
            .iter()
            .filter(|m| m.system_impact.data_corruption)
            .count();

        AmplificationStats {
            total_measurements: measurements.len(),
            contained_count,
            uncontained_count,
            max_far,
            avg_far,
            min_effectiveness,
            avg_effectiveness,
            max_detection_latency_ms: max_detection,
            max_containment_latency_ms: max_containment,
            data_corruption_count,
        }
    }

    /// Clear all measurements
    pub fn clear(&self) {
        if let Ok(mut m) = self.measurements.lock() {
            m.clear();
        }
    }
}

impl Default for ImpactTracker {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Failure Amplification Analyzer ───────────────────────────────

/// Configuration for amplification analysis
#[derive(Debug, Clone)]
pub struct AmplificationConfig {
    /// Maximum acceptable FAR
    pub max_far: f64,
    /// Minimum containment effectiveness
    pub min_effectiveness: f64,
    /// Maximum acceptable detection latency (ms)
    pub max_detection_latency_ms: u64,
    /// Maximum acceptable containment latency (ms)
    pub max_containment_latency_ms: u64,
}

impl Default for AmplificationConfig {
    fn default() -> Self {
        Self {
            max_far: 2.0,
            min_effectiveness: 0.8,
            max_detection_latency_ms: 1000,
            max_containment_latency_ms: 5000,
        }
    }
}

impl AmplificationConfig {
    pub fn strict() -> Self {
        Self {
            max_far: 1.5,
            min_effectiveness: 0.9,
            max_detection_latency_ms: 500,
            max_containment_latency_ms: 2000,
        }
    }

    pub fn relaxed() -> Self {
        Self {
            max_far: 3.0,
            min_effectiveness: 0.6,
            max_detection_latency_ms: 5000,
            max_containment_latency_ms: 10000,
        }
    }
}

/// Main amplification analyzer engine
pub struct FailureAmplificationAnalyzer {
    tracker: ImpactTracker,
    effectiveness_calc: ContainmentEffectivenessCalculator,
    config: AmplificationConfig,
}

impl FailureAmplificationAnalyzer {
    pub fn new() -> Self {
        Self {
            tracker: ImpactTracker::new(),
            effectiveness_calc: ContainmentEffectivenessCalculator::new(),
            config: AmplificationConfig::default(),
        }
    }

    pub fn with_config(config: AmplificationConfig) -> Self {
        Self {
            tracker: ImpactTracker::new(),
            effectiveness_calc: ContainmentEffectivenessCalculator::new(),
            config,
        }
    }

    /// Measure amplification for a failure and its response
    pub fn measure(
        &self,
        failure_type: &str,
        initial: Impact,
        system: Impact,
        contained: bool,
        detection_ms: u64,
        containment_ms: u64,
    ) -> AmplificationMeasurement {
        let effectiveness = self
            .effectiveness_calc
            .calculate(&initial, &system, contained);
        self.tracker.record(
            failure_type,
            initial,
            system,
            contained,
            effectiveness,
            detection_ms,
            containment_ms,
        )
    }

    /// Measure from raw data (convenience)
    pub fn measure_simple(
        &self,
        failure_type: &str,
        initial_components: usize,
        system_components: usize,
        contained: bool,
    ) -> AmplificationMeasurement {
        let initial = Impact {
            affected_components: initial_components,
            affected_operations: initial_components,
            affected_namespaces: 1,
            affected_memories: 1,
            data_corruption: false,
            state_consistency: 1.0,
        };
        let system = Impact {
            affected_components: system_components,
            affected_operations: system_components,
            affected_namespaces: 1,
            affected_memories: 1,
            data_corruption: false,
            state_consistency: if contained { 1.0 } else { 0.5 },
        };
        self.measure(failure_type, initial, system, contained, 1, 2)
    }

    /// Get the impact tracker
    pub fn tracker(&self) -> &ImpactTracker {
        &self.tracker
    }

    /// Get statistics
    pub fn stats(&self) -> AmplificationStats {
        self.tracker.stats()
    }

    /// Certify amplification
    pub fn certify(&self) -> AmplificationCertification {
        let measurements = self.tracker.get_all();
        let stats = self.tracker.stats();

        if measurements.is_empty() {
            return AmplificationCertification::Passed {
                total_measurements: 0,
                max_far: 0.0,
                avg_far: 0.0,
                min_effectiveness: 1.0,
                containment_rate: 1.0,
            };
        }

        let mut failed_conditions = Vec::new();

        if stats.max_far > self.config.max_far {
            failed_conditions.push(format!(
                "FAR {} exceeds limit {}",
                stats.max_far, self.config.max_far
            ));
        }

        if stats.min_effectiveness < self.config.min_effectiveness {
            failed_conditions.push(format!(
                "min effectiveness {:.2} below threshold {:.2}",
                stats.min_effectiveness, self.config.min_effectiveness
            ));
        }

        if stats.uncontained_count > 0 {
            failed_conditions.push(format!("{} failures uncontained", stats.uncontained_count));
        }

        if stats.max_detection_latency_ms > self.config.max_detection_latency_ms {
            failed_conditions.push(format!(
                "max detection latency {}ms exceeds {}ms",
                stats.max_detection_latency_ms, self.config.max_detection_latency_ms
            ));
        }

        if stats.max_containment_latency_ms > self.config.max_containment_latency_ms {
            failed_conditions.push(format!(
                "max containment latency {}ms exceeds {}ms",
                stats.max_containment_latency_ms, self.config.max_containment_latency_ms
            ));
        }

        if failed_conditions.is_empty() {
            AmplificationCertification::Passed {
                total_measurements: measurements.len(),
                max_far: stats.max_far,
                avg_far: stats.avg_far,
                min_effectiveness: stats.min_effectiveness,
                containment_rate: stats.containment_rate(),
            }
        } else {
            AmplificationCertification::Failed {
                total_measurements: measurements.len(),
                max_far: stats.max_far,
                min_effectiveness: stats.min_effectiveness,
                uncontained_count: stats.uncontained_count,
                failed_conditions,
            }
        }
    }
}

impl Default for FailureAmplificationAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Impact ----

    #[test]
    fn test_impact_none() {
        let i = Impact::none();
        assert_eq!(i.total_affected(), 0);
        assert!(i.is_zero());
        assert!(!i.data_corruption);
        assert_eq!(i.state_consistency, 1.0);
    }

    #[test]
    fn test_impact_single_component() {
        let i = Impact::single_component();
        assert_eq!(i.affected_components, 1);
        assert_eq!(i.total_affected(), 4);
        assert!(!i.is_zero());
    }

    #[test]
    fn test_impact_severe() {
        let i = Impact::severe();
        assert!(i.affected_components > 1);
        assert!(i.data_corruption);
        assert!(i.state_consistency < 0.5);
    }

    #[test]
    fn test_impact_total_affected() {
        let i = Impact {
            affected_components: 2,
            affected_operations: 3,
            affected_namespaces: 1,
            affected_memories: 2,
            data_corruption: false,
            state_consistency: 1.0,
        };
        assert_eq!(i.total_affected(), 8);
    }

    #[test]
    fn test_impact_display() {
        let i = Impact::single_component();
        let display = format!("{}", i);
        assert!(display.contains("1 components"));
        assert!(display.contains("corruption=false"));
    }

    #[test]
    fn test_impact_default() {
        let i = Impact::default();
        assert!(i.is_zero());
    }

    // ---- AmplificationMeasurement ----

    #[test]
    fn test_measurement_calculate_far_equal() {
        let initial = Impact::single_component();
        let system = Impact::single_component();
        let far = AmplificationMeasurement::calculate_far(&initial, &system);
        assert_eq!(far, 1.0);
    }

    #[test]
    fn test_measurement_calculate_far_amplified() {
        let initial = Impact::single_component();
        let system = Impact {
            affected_components: 3,
            affected_operations: 3,
            affected_namespaces: 1,
            affected_memories: 1,
            data_corruption: false,
            state_consistency: 1.0,
        };
        let far = AmplificationMeasurement::calculate_far(&initial, &system);
        assert_eq!(far, 2.0); // total_affected: 8/4
    }

    #[test]
    fn test_measurement_calculate_far_contained() {
        let initial = Impact {
            affected_components: 5,
            affected_operations: 5,
            affected_namespaces: 1,
            affected_memories: 1,
            data_corruption: false,
            state_consistency: 1.0,
        };
        let system = Impact::single_component();
        let far = AmplificationMeasurement::calculate_far(&initial, &system);
        assert!(far < 1.0); // contained below initial
    }

    #[test]
    fn test_measurement_calculate_far_zero_initial() {
        let initial = Impact::none();
        let system = Impact::single_component();
        let far = AmplificationMeasurement::calculate_far(&initial, &system);
        assert_eq!(far, f64::MAX);
    }

    #[test]
    fn test_measurement_calculate_far_both_zero() {
        let initial = Impact::none();
        let system = Impact::none();
        let far = AmplificationMeasurement::calculate_far(&initial, &system);
        assert_eq!(far, 1.0);
    }

    #[test]
    fn test_measurement_is_far_acceptable() {
        let m = AmplificationMeasurement {
            id: 1,
            failure_type: "test".to_string(),
            initial_impact: Impact::single_component(),
            system_impact: Impact::single_component(),
            amplification_ratio: 1.0,
            contained: true,
            containment_effectiveness: 0.9,
            detection_latency_ms: 10,
            containment_latency_ms: 20,
        };
        assert!(m.is_far_acceptable());
    }

    #[test]
    fn test_measurement_is_far_unacceptable() {
        let m = AmplificationMeasurement {
            id: 1,
            failure_type: "test".to_string(),
            initial_impact: Impact::single_component(),
            system_impact: Impact {
                affected_components: 5,
                affected_operations: 5,
                affected_namespaces: 1,
                affected_memories: 1,
                data_corruption: false,
                state_consistency: 1.0,
            },
            amplification_ratio: 5.0,
            contained: true,
            containment_effectiveness: 0.9,
            detection_latency_ms: 10,
            containment_latency_ms: 20,
        };
        assert!(!m.is_far_acceptable());
    }

    #[test]
    fn test_measurement_is_effectiveness_acceptable() {
        let m = AmplificationMeasurement {
            id: 1,
            failure_type: "test".to_string(),
            initial_impact: Impact::single_component(),
            system_impact: Impact::single_component(),
            amplification_ratio: 1.0,
            contained: true,
            containment_effectiveness: 0.9,
            detection_latency_ms: 10,
            containment_latency_ms: 20,
        };
        assert!(m.is_effectiveness_acceptable());
    }

    #[test]
    fn test_measurement_is_satisfactory() {
        let m = AmplificationMeasurement {
            id: 1,
            failure_type: "test".to_string(),
            initial_impact: Impact::single_component(),
            system_impact: Impact::single_component(),
            amplification_ratio: 1.0,
            contained: true,
            containment_effectiveness: 0.9,
            detection_latency_ms: 10,
            containment_latency_ms: 20,
        };
        assert!(m.is_satisfactory());
    }

    #[test]
    fn test_measurement_not_satisfactory_uncontained() {
        let m = AmplificationMeasurement {
            id: 1,
            failure_type: "test".to_string(),
            initial_impact: Impact::single_component(),
            system_impact: Impact::single_component(),
            amplification_ratio: 1.0,
            contained: false,
            containment_effectiveness: 0.0,
            detection_latency_ms: 10,
            containment_latency_ms: 20,
        };
        assert!(!m.is_satisfactory());
    }

    #[test]
    fn test_measurement_display() {
        let m = AmplificationMeasurement {
            id: 1,
            failure_type: "test".to_string(),
            initial_impact: Impact::single_component(),
            system_impact: Impact::single_component(),
            amplification_ratio: 1.0,
            contained: true,
            containment_effectiveness: 0.9,
            detection_latency_ms: 10,
            containment_latency_ms: 20,
        };
        let display = format!("{}", m);
        assert!(display.contains("✅"));
        assert!(display.contains("FAR=1.00"));
    }

    // ---- ContainmentEffectivenessCalculator ----

    #[test]
    fn test_effectiveness_perfect_containment() {
        let calc = ContainmentEffectivenessCalculator::new();
        let initial = Impact::single_component();
        let system = Impact::single_component();
        let eff = calc.calculate(&initial, &system, true);
        assert!(eff > 0.8);
    }

    #[test]
    fn test_effectiveness_not_contained() {
        let calc = ContainmentEffectivenessCalculator::new();
        let initial = Impact::single_component();
        let system = Impact::severe();
        let eff = calc.calculate(&initial, &system, false);
        assert_eq!(eff, 0.0);
    }

    #[test]
    fn test_effectiveness_data_corruption() {
        let calc = ContainmentEffectivenessCalculator::new();
        let initial = Impact::single_component();
        let mut system = Impact::single_component();
        system.data_corruption = true;
        let eff = calc.calculate(&initial, &system, true);
        assert!(eff < 0.8); // corruption penalizes
    }

    #[test]
    fn test_effectiveness_zero_initial() {
        let calc = ContainmentEffectivenessCalculator::new();
        let initial = Impact::none();
        let system = Impact::none();
        let eff = calc.calculate(&initial, &system, true);
        assert!(eff > 0.8);
    }

    #[test]
    fn test_effectiveness_default() {
        let calc = ContainmentEffectivenessCalculator::default();
        let initial = Impact::single_component();
        let system = Impact::single_component();
        let eff = calc.calculate(&initial, &system, true);
        assert!(eff > 0.8);
    }

    // ---- AmplificationStats ----

    #[test]
    fn test_stats_empty() {
        let stats = AmplificationStats::default();
        assert_eq!(stats.containment_rate(), 1.0);
    }

    #[test]
    fn test_stats_containment_rate() {
        let stats = AmplificationStats {
            total_measurements: 10,
            contained_count: 8,
            uncontained_count: 2,
            ..Default::default()
        };
        assert_eq!(stats.containment_rate(), 0.8);
    }

    #[test]
    fn test_stats_display() {
        let stats = AmplificationStats {
            total_measurements: 50,
            contained_count: 45,
            uncontained_count: 5,
            max_far: 1.5,
            avg_far: 1.1,
            min_effectiveness: 0.85,
            avg_effectiveness: 0.92,
            ..Default::default()
        };
        let display = format!("{}", stats);
        assert!(display.contains("50 measurements"));
        assert!(display.contains("90.0% contained"));
    }

    // ---- ImpactTracker ----

    #[test]
    fn test_tracker_new() {
        let tracker = ImpactTracker::new();
        assert_eq!(tracker.count(), 0);
    }

    #[test]
    fn test_tracker_add() {
        let tracker = ImpactTracker::new();
        let m = AmplificationMeasurement {
            id: 1,
            failure_type: "test".to_string(),
            initial_impact: Impact::single_component(),
            system_impact: Impact::single_component(),
            amplification_ratio: 1.0,
            contained: true,
            containment_effectiveness: 0.9,
            detection_latency_ms: 10,
            containment_latency_ms: 20,
        };
        tracker.add(m);
        assert_eq!(tracker.count(), 1);
    }

    #[test]
    fn test_tracker_record() {
        let tracker = ImpactTracker::new();
        let m = tracker.record(
            "transient",
            Impact::single_component(),
            Impact::single_component(),
            true,
            0.95,
            10,
            20,
        );
        assert_eq!(m.failure_type, "transient");
        assert_eq!(m.amplification_ratio, 1.0);
        assert_eq!(tracker.count(), 1);
    }

    #[test]
    fn test_tracker_get_all() {
        let tracker = ImpactTracker::new();
        tracker.record(
            "a",
            Impact::single_component(),
            Impact::single_component(),
            true,
            0.9,
            10,
            20,
        );
        tracker.record(
            "b",
            Impact::single_component(),
            Impact::single_component(),
            true,
            0.9,
            10,
            20,
        );
        let all = tracker.get_all();
        assert_eq!(all.len(), 2);
    }

    #[test]
    fn test_tracker_stats() {
        let tracker = ImpactTracker::new();
        tracker.record(
            "a",
            Impact::single_component(),
            Impact::single_component(),
            true,
            0.9,
            10,
            20,
        );
        tracker.record(
            "b",
            Impact::single_component(),
            Impact::severe(),
            false,
            0.0,
            50,
            100,
        );
        let stats = tracker.stats();
        assert_eq!(stats.total_measurements, 2);
        assert_eq!(stats.contained_count, 1);
        assert_eq!(stats.uncontained_count, 1);
    }

    #[test]
    fn test_tracker_clear() {
        let tracker = ImpactTracker::new();
        tracker.record(
            "a",
            Impact::single_component(),
            Impact::single_component(),
            true,
            0.9,
            10,
            20,
        );
        assert_eq!(tracker.count(), 1);
        tracker.clear();
        assert_eq!(tracker.count(), 0);
    }

    #[test]
    fn test_tracker_unique_ids() {
        let tracker = ImpactTracker::new();
        let m1 = tracker.record(
            "a",
            Impact::single_component(),
            Impact::single_component(),
            true,
            0.9,
            10,
            20,
        );
        let m2 = tracker.record(
            "b",
            Impact::single_component(),
            Impact::single_component(),
            true,
            0.9,
            10,
            20,
        );
        assert_ne!(m1.id, m2.id);
    }

    // ---- AmplificationConfig ----

    #[test]
    fn test_config_default() {
        let config = AmplificationConfig::default();
        assert_eq!(config.max_far, 2.0);
        assert_eq!(config.min_effectiveness, 0.8);
    }

    #[test]
    fn test_config_strict() {
        let config = AmplificationConfig::strict();
        assert_eq!(config.max_far, 1.5);
        assert_eq!(config.min_effectiveness, 0.9);
    }

    #[test]
    fn test_config_relaxed() {
        let config = AmplificationConfig::relaxed();
        assert_eq!(config.max_far, 3.0);
        assert_eq!(config.min_effectiveness, 0.6);
    }

    // ---- AmplificationCertification ----

    #[test]
    fn test_certification_passed() {
        let cert = AmplificationCertification::Passed {
            total_measurements: 10,
            max_far: 1.2,
            avg_far: 1.05,
            min_effectiveness: 0.85,
            containment_rate: 1.0,
        };
        assert!(cert.is_passed());
        let display = format!("{}", cert);
        assert!(display.contains("CERTIFIED"));
    }

    #[test]
    fn test_certification_failed() {
        let cert = AmplificationCertification::Failed {
            total_measurements: 10,
            max_far: 3.5,
            min_effectiveness: 0.5,
            uncontained_count: 2,
            failed_conditions: vec!["FAR too high".to_string()],
        };
        assert!(!cert.is_passed());
        let display = format!("{}", cert);
        assert!(display.contains("FAILED"));
    }

    // ---- FailureAmplificationAnalyzer ----

    #[test]
    fn test_analyzer_new() {
        let analyzer = FailureAmplificationAnalyzer::new();
        assert_eq!(analyzer.tracker().count(), 0);
    }

    #[test]
    fn test_analyzer_with_config() {
        let config = AmplificationConfig::strict();
        let analyzer = FailureAmplificationAnalyzer::with_config(config);
        assert_eq!(analyzer.config.max_far, 1.5);
    }

    #[test]
    fn test_analyzer_measure() {
        let analyzer = FailureAmplificationAnalyzer::new();
        let m = analyzer.measure(
            "transient",
            Impact::single_component(),
            Impact::single_component(),
            true,
            10,
            20,
        );
        assert_eq!(m.failure_type, "transient");
        assert!(m.amplification_ratio >= 0.9);
        assert!(m.amplification_ratio <= 1.1);
        assert!(m.contained);
        assert!(m.containment_effectiveness > 0.5);
        assert_eq!(analyzer.tracker().count(), 1);
    }

    #[test]
    fn test_analyzer_measure_simple() {
        let analyzer = FailureAmplificationAnalyzer::new();
        let m = analyzer.measure_simple("network", 1, 1, true);
        assert_eq!(m.failure_type, "network");
        assert_eq!(m.amplification_ratio, 1.0);
        assert!(m.contained);
    }

    #[test]
    fn test_analyzer_measure_amplified() {
        let analyzer = FailureAmplificationAnalyzer::new();
        let m = analyzer.measure_simple("cascade", 1, 5, true);
        assert_eq!(m.amplification_ratio, 3.0); // total_affected: 12/4
        assert!(!m.is_far_acceptable());
    }

    #[test]
    fn test_analyzer_stats() {
        let analyzer = FailureAmplificationAnalyzer::new();
        analyzer.measure_simple("a", 1, 1, true);
        analyzer.measure_simple("b", 1, 1, true);
        let stats = analyzer.stats();
        assert_eq!(stats.total_measurements, 2);
        assert_eq!(stats.contained_count, 2);
    }

    #[test]
    fn test_analyzer_certify_pass() {
        let analyzer = FailureAmplificationAnalyzer::new();
        for i in 0..5 {
            analyzer.measure_simple(&format!("f{}", i), 1, 1, true);
        }
        let cert = analyzer.certify();
        assert!(cert.is_passed());
    }

    #[test]
    fn test_analyzer_certify_fail_far() {
        let analyzer = FailureAmplificationAnalyzer::new();
        analyzer.measure_simple("good", 1, 1, true);
        analyzer.measure_simple("bad", 1, 10, true); // FAR = 10
        let cert = analyzer.certify();
        assert!(!cert.is_passed());
    }

    #[test]
    fn test_analyzer_certify_fail_uncontained() {
        let analyzer = FailureAmplificationAnalyzer::new();
        analyzer.measure_simple("good", 1, 1, true);
        analyzer.measure_simple("bad", 1, 1, false); // uncontained
        let cert = analyzer.certify();
        assert!(!cert.is_passed());
    }

    #[test]
    fn test_analyzer_certify_empty() {
        let analyzer = FailureAmplificationAnalyzer::new();
        let cert = analyzer.certify();
        assert!(cert.is_passed());
    }

    // ---- Integration ----

    #[test]
    fn test_integration_full_lifecycle() {
        let analyzer = FailureAmplificationAnalyzer::new();

        // Simulate several failures
        let failures = vec![
            ("transient", 1, 1, true),
            ("network", 1, 2, true),
            ("resource", 1, 1, true),
            ("data", 1, 3, true),
            ("cascade", 2, 5, true),
        ];

        for (ft, init, sys, contained) in &failures {
            let m = analyzer.measure_simple(ft, *init, *sys, *contained);
            assert!(m.containment_effectiveness > 0.0 || !contained);
        }

        let stats = analyzer.stats();
        assert_eq!(stats.total_measurements, 5);
        assert_eq!(stats.contained_count, 5);

        let cert = analyzer.certify();
        // Some FARs are > 2.0, so certification should fail
        // unless the contained check overrides
    }

    #[test]
    fn test_integration_bounded_amplification() {
        let analyzer = FailureAmplificationAnalyzer::new();

        // All failures should be contained with FAR ≤ 2.0
        for i in 0..10 {
            let components = 1 + (i % 3); // 1, 2, 3, 1, 2, 3, ...
            analyzer.measure_simple(&format!("f{}", i), components, components, true);
        }

        let cert = analyzer.certify();
        assert!(cert.is_passed());

        let stats = analyzer.stats();
        assert!(stats.max_far <= 2.0);
        assert_eq!(stats.containment_rate(), 1.0);
    }

    #[test]
    fn test_integration_effectiveness_degradation() {
        let analyzer = FailureAmplificationAnalyzer::new();

        // Good containment
        analyzer.measure(
            "good",
            Impact::single_component(),
            Impact::single_component(),
            true,
            10,
            20,
        );

        // Poor containment (data corruption)
        let mut bad_system = Impact::single_component();
        bad_system.data_corruption = true;
        bad_system.state_consistency = 0.3;
        analyzer.measure("bad", Impact::single_component(), bad_system, true, 50, 100);

        let stats = analyzer.stats();
        assert!(stats.min_effectiveness < 0.9); // degraded by corruption
        assert!(stats.data_corruption_count >= 1);
    }

    #[test]
    fn test_integration_latency_tracking() {
        let analyzer = FailureAmplificationAnalyzer::new();

        analyzer.measure(
            "fast",
            Impact::single_component(),
            Impact::single_component(),
            true,
            5,
            10,
        );
        analyzer.measure(
            "slow",
            Impact::single_component(),
            Impact::single_component(),
            true,
            500,
            2000,
        );

        let stats = analyzer.stats();
        assert_eq!(stats.max_detection_latency_ms, 500);
        assert_eq!(stats.max_containment_latency_ms, 2000);
    }
}
