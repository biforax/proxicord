//! Near-Miss Learning
//!
//! Learns from near-miss events — situations where a failure was narrowly
//! avoided. Each near-miss generates regression tests and chaos scenarios
//! to prevent future occurrences.
//!
//! # Learning Pipeline
//!
//! 1. **Detect** near-miss from anomaly signals
//! 2. **Record** with full context
//! 3. **Generate** regression test case
//! 4. **Generate** chaos scenario
//! 5. **Store** for continuous improvement

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// Near-miss detection result
#[derive(Debug, Clone)]
pub struct NearMiss {
    pub id: u64,
    pub situation: String,
    pub avoided_failure: String,
    pub safety_margin: f64,
    pub severity: NearMissSeverity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NearMissSeverity {
    Low,
    Medium,
    High,
    Critical,
}

impl fmt::Display for NearMissSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NearMissSeverity::Low => write!(f, "Low"),
            NearMissSeverity::Medium => write!(f, "Medium"),
            NearMissSeverity::High => write!(f, "High"),
            NearMissSeverity::Critical => write!(f, "Critical"),
        }
    }
}

/// A regression test generated from a near-miss
#[derive(Debug, Clone)]
pub struct RegressionTest {
    pub id: u64,
    pub near_miss_id: u64,
    pub name: String,
    pub description: String,
    pub test_data: String,
    pub expected_safe: bool,
}

impl fmt::Display for RegressionTest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RegressionTest[{}] {}", self.id, self.name)
    }
}

/// A chaos scenario generated from a near-miss
#[derive(Debug, Clone)]
pub struct NearMissChaosScenario {
    pub id: u64,
    pub near_miss_id: u64,
    pub name: String,
    pub failure_sequence: Vec<String>,
    pub expected_outcome: String,
}

impl fmt::Display for NearMissChaosScenario {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "NearMissChaosScenario[{}] {} (steps={})",
            self.id,
            self.name,
            self.failure_sequence.len()
        )
    }
}

/// Statistics for near-miss learning
#[derive(Debug, Clone, Default)]
pub struct NearMissStats {
    pub total_near_misses: usize,
    pub regressions_generated: usize,
    pub chaos_scenarios_generated: usize,
    pub avg_safety_margin: f64,
    pub by_severity: std::collections::HashMap<String, usize>,
}

impl fmt::Display for NearMissStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "NearMissStats(near_misses={}, regressions={}, chaos={}, avg_margin={:.2})",
            self.total_near_misses,
            self.regressions_generated,
            self.chaos_scenarios_generated,
            self.avg_safety_margin,
        )
    }
}

/// Regression test generator
pub struct RegressionGenerator {
    counter: AtomicU64,
}

impl RegressionGenerator {
    pub fn new() -> Self {
        Self {
            counter: AtomicU64::new(0),
        }
    }

    pub fn generate(&self, near_miss: &NearMiss) -> RegressionTest {
        let id = self.counter.fetch_add(1, Ordering::SeqCst);
        RegressionTest {
            id,
            near_miss_id: near_miss.id,
            name: format!("regression_{}_{}", near_miss.id, id),
            description: format!("Regression test for near-miss: {}", near_miss.situation),
            test_data: format!(
                "situation={};avoided={}",
                near_miss.situation, near_miss.avoided_failure
            ),
            expected_safe: true,
        }
    }
}

impl Default for RegressionGenerator {
    fn default() -> Self {
        Self::new()
    }
}

/// Chaos scenario generator
pub struct ChaosCaseGenerator {
    counter: AtomicU64,
}

impl ChaosCaseGenerator {
    pub fn new() -> Self {
        Self {
            counter: AtomicU64::new(0),
        }
    }

    pub fn generate(&self, near_miss: &NearMiss) -> NearMissChaosScenario {
        let id = self.counter.fetch_add(1, Ordering::SeqCst);
        NearMissChaosScenario {
            id,
            near_miss_id: near_miss.id,
            name: format!("chaos_{}_{}", near_miss.id, id),
            failure_sequence: vec![
                format!("trigger:{}", near_miss.situation),
                format!("verify:{}", near_miss.avoided_failure),
            ],
            expected_outcome: "system remains safe".to_string(),
        }
    }
}

impl Default for ChaosCaseGenerator {
    fn default() -> Self {
        Self::new()
    }
}

/// Main near-miss learning engine
pub struct NearMissLearning {
    regression_gen: RegressionGenerator,
    chaos_gen: ChaosCaseGenerator,
    near_misses: Mutex<Vec<NearMiss>>,
    regressions: Mutex<Vec<RegressionTest>>,
    chaos_scenarios: Mutex<Vec<NearMissChaosScenario>>,
    stats: Mutex<NearMissStats>,
    counter: AtomicU64,
}

impl NearMissLearning {
    pub fn new() -> Self {
        Self {
            regression_gen: RegressionGenerator::new(),
            chaos_gen: ChaosCaseGenerator::new(),
            near_misses: Mutex::new(Vec::new()),
            regressions: Mutex::new(Vec::new()),
            chaos_scenarios: Mutex::new(Vec::new()),
            stats: Mutex::new(NearMissStats::default()),
            counter: AtomicU64::new(0),
        }
    }

    /// Process a near-miss: record, generate tests, update stats
    pub fn process_near_miss(
        &self,
        situation: &str,
        avoided_failure: &str,
        safety_margin: f64,
        severity: NearMissSeverity,
    ) -> NearMiss {
        let id = self.counter.fetch_add(1, Ordering::SeqCst);
        let near_miss = NearMiss {
            id,
            situation: situation.to_string(),
            avoided_failure: avoided_failure.to_string(),
            safety_margin,
            severity,
        };

        // Record
        if let Ok(mut nms) = self.near_misses.lock() {
            nms.push(near_miss.clone());
        }

        // Generate regression test
        let regression = self.regression_gen.generate(&near_miss);
        if let Ok(mut regs) = self.regressions.lock() {
            regs.push(regression);
        }

        // Generate chaos scenario
        let chaos = self.chaos_gen.generate(&near_miss);
        if let Ok(mut chaos_vec) = self.chaos_scenarios.lock() {
            chaos_vec.push(chaos);
        }

        // Update stats
        self.update_stats(&near_miss);

        near_miss
    }

    /// Get all near-misses
    pub fn near_misses(&self) -> Vec<NearMiss> {
        self.near_misses
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default()
    }

    /// Get all regression tests
    pub fn regressions(&self) -> Vec<RegressionTest> {
        self.regressions
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default()
    }

    /// Get all chaos scenarios
    pub fn chaos_scenarios(&self) -> Vec<NearMissChaosScenario> {
        self.chaos_scenarios
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default()
    }

    /// Get stats
    pub fn stats(&self) -> NearMissStats {
        self.stats.lock().map(|v| v.clone()).unwrap_or_default()
    }

    fn update_stats(&self, near_miss: &NearMiss) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_near_misses += 1;
            stats.regressions_generated += 1;
            stats.chaos_scenarios_generated += 1;
            let n = stats.total_near_misses as f64;
            stats.avg_safety_margin =
                (stats.avg_safety_margin * (n - 1.0) + near_miss.safety_margin) / n;
            *stats
                .by_severity
                .entry(near_miss.severity.to_string())
                .or_insert(0) += 1;
        }
    }
}

impl Default for NearMissLearning {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_severity_display() {
        assert_eq!(format!("{}", NearMissSeverity::Critical), "Critical");
    }

    #[test]
    fn test_regression_generator() {
        let gen = RegressionGenerator::new();
        let nm = NearMiss {
            id: 1,
            situation: "s".into(),
            avoided_failure: "f".into(),
            safety_margin: 0.5,
            severity: NearMissSeverity::High,
        };
        let rt = gen.generate(&nm);
        assert_eq!(rt.near_miss_id, 1);
        assert!(rt.expected_safe);
    }

    #[test]
    fn test_chaos_generator() {
        let gen = ChaosCaseGenerator::new();
        let nm = NearMiss {
            id: 1,
            situation: "s".into(),
            avoided_failure: "f".into(),
            safety_margin: 0.5,
            severity: NearMissSeverity::High,
        };
        let cs = gen.generate(&nm);
        assert_eq!(cs.near_miss_id, 1);
        assert!(!cs.failure_sequence.is_empty());
    }

    #[test]
    fn test_near_miss_learning_process() {
        let nml = NearMissLearning::new();
        let nm = nml.process_near_miss("situation", "failure", 0.3, NearMissSeverity::Medium);
        assert_eq!(nm.id, 0);
        assert_eq!(nml.near_misses().len(), 1);
        assert_eq!(nml.regressions().len(), 1);
        assert_eq!(nml.chaos_scenarios().len(), 1);
    }

    #[test]
    fn test_near_miss_learning_stats() {
        let nml = NearMissLearning::new();
        nml.process_near_miss("s1", "f1", 0.3, NearMissSeverity::Low);
        nml.process_near_miss("s2", "f2", 0.7, NearMissSeverity::High);
        let stats = nml.stats();
        assert_eq!(stats.total_near_misses, 2);
        assert_eq!(stats.regressions_generated, 2);
        assert!((stats.avg_safety_margin - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_near_miss_learning_multiple() {
        let nml = NearMissLearning::new();
        for i in 0..10 {
            nml.process_near_miss(
                &format!("s{}", i),
                &format!("f{}", i),
                0.5,
                NearMissSeverity::Medium,
            );
        }
        assert_eq!(nml.near_misses().len(), 10);
        assert_eq!(nml.regressions().len(), 10);
        assert_eq!(nml.chaos_scenarios().len(), 10);
    }

    #[test]
    fn test_stats_display() {
        let stats = NearMissStats {
            total_near_misses: 5,
            regressions_generated: 5,
            chaos_scenarios_generated: 5,
            avg_safety_margin: 0.65,
            by_severity: std::collections::HashMap::new(),
        };
        let display = format!("{}", stats);
        assert!(display.contains("5"));
    }

    #[test]
    fn test_regression_display() {
        let rt = RegressionTest {
            id: 1,
            near_miss_id: 2,
            name: "test".into(),
            description: "d".into(),
            test_data: "t".into(),
            expected_safe: true,
        };
        assert!(format!("{}", rt).contains("1"));
    }

    #[test]
    fn test_chaos_display() {
        let cs = NearMissChaosScenario {
            id: 1,
            near_miss_id: 2,
            name: "test".into(),
            failure_sequence: vec!["a".into()],
            expected_outcome: "safe".into(),
        };
        assert!(format!("{}", cs).contains("1"));
    }
}
