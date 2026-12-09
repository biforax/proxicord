//! Capability Degradation Engine
//!
//! Dynamic capability levels with graceful degradation. Manages the system's
//! operational capability from full (Level 5) down to emergency-only (Level 0),
//! ensuring no sudden capability cliffs and that restoration only occurs after verification.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::taxonomy::FailureClass;

// =============================================================================
// Feature
// =============================================================================

/// Individual features that can be enabled or disabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Feature {
    /// Semantic similarity-based retrieval.
    Semantic,
    /// Structural/graph-based retrieval.
    Structural,
    /// Temporal awareness in retrieval.
    Temporal,
    /// Goal alignment scoring.
    GoalAlignment,
    /// Dynamic Semantic Signal ranking.
    DSSRanking,
    /// Predictive prefetching.
    PredictivePrefetch,
    /// Namespace-filtered deterministic retrieval.
    NamespaceFiltered,
    /// Emergency read access.
    EmergencyRead,
    /// Write operations.
    Writes,
    /// Mutation operations.
    Mutations,
    /// Transaction support.
    Transactions,
    /// Replication.
    Replication,
}

impl fmt::Display for Feature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Feature::Semantic => write!(f, "Semantic"),
            Feature::Structural => write!(f, "Structural"),
            Feature::Temporal => write!(f, "Temporal"),
            Feature::GoalAlignment => write!(f, "GoalAlignment"),
            Feature::DSSRanking => write!(f, "DSSRanking"),
            Feature::PredictivePrefetch => write!(f, "PredictivePrefetch"),
            Feature::NamespaceFiltered => write!(f, "NamespaceFiltered"),
            Feature::EmergencyRead => write!(f, "EmergencyRead"),
            Feature::Writes => write!(f, "Writes"),
            Feature::Mutations => write!(f, "Mutations"),
            Feature::Transactions => write!(f, "Transactions"),
            Feature::Replication => write!(f, "Replication"),
        }
    }
}

// =============================================================================
// Capability Level
// =============================================================================

/// Capability levels from full operation down to emergency-only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CapabilityLevel {
    /// Validated emergency reads only.
    Level0,
    /// Namespace-filtered deterministic retrieval.
    Level1,
    /// Semantic only.
    Level2,
    /// Semantic + temporal.
    Level3,
    /// Semantic + structural + temporal.
    Level4,
    /// Full: semantic + structural + temporal + goal + DSS + predictive.
    Level5,
}

impl PartialOrd for CapabilityLevel {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.numeric().partial_cmp(&other.numeric())
    }
}

impl Ord for CapabilityLevel {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.numeric().cmp(&other.numeric())
    }
}

impl CapabilityLevel {
    /// Returns a human-readable description.
    pub fn description(&self) -> &'static str {
        match self {
            CapabilityLevel::Level5 => "Full retrieval with all signals",
            CapabilityLevel::Level4 => "Semantic + Structural + Temporal",
            CapabilityLevel::Level3 => "Semantic + Temporal",
            CapabilityLevel::Level2 => "Semantic only",
            CapabilityLevel::Level1 => "Namespace-filtered deterministic",
            CapabilityLevel::Level0 => "Emergency reads only",
        }
    }

    /// Returns the features enabled at this level.
    pub fn features_enabled(&self) -> Vec<Feature> {
        match self {
            CapabilityLevel::Level5 => vec![
                Feature::Semantic,
                Feature::Structural,
                Feature::Temporal,
                Feature::GoalAlignment,
                Feature::DSSRanking,
                Feature::PredictivePrefetch,
                Feature::Writes,
                Feature::Mutations,
                Feature::Transactions,
                Feature::Replication,
            ],
            CapabilityLevel::Level4 => vec![
                Feature::Semantic,
                Feature::Structural,
                Feature::Temporal,
                Feature::Writes,
                Feature::Mutations,
                Feature::Transactions,
                Feature::Replication,
            ],
            CapabilityLevel::Level3 => vec![
                Feature::Semantic,
                Feature::Temporal,
                Feature::Writes,
                Feature::Mutations,
                Feature::Transactions,
            ],
            CapabilityLevel::Level2 => vec![Feature::Semantic, Feature::Writes, Feature::Mutations],
            CapabilityLevel::Level1 => vec![Feature::NamespaceFiltered],
            CapabilityLevel::Level0 => vec![Feature::EmergencyRead],
        }
    }

    /// Returns the numeric level (0-5).
    pub fn numeric(&self) -> u8 {
        match self {
            CapabilityLevel::Level5 => 5,
            CapabilityLevel::Level4 => 4,
            CapabilityLevel::Level3 => 3,
            CapabilityLevel::Level2 => 2,
            CapabilityLevel::Level1 => 1,
            CapabilityLevel::Level0 => 0,
        }
    }

    /// Creates from a numeric level.
    pub fn from_numeric(n: u8) -> Option<Self> {
        match n {
            5 => Some(CapabilityLevel::Level5),
            4 => Some(CapabilityLevel::Level4),
            3 => Some(CapabilityLevel::Level3),
            2 => Some(CapabilityLevel::Level2),
            1 => Some(CapabilityLevel::Level1),
            0 => Some(CapabilityLevel::Level0),
            _ => None,
        }
    }

    /// Returns the next lower level (degradation target).
    pub fn degrade_level(&self) -> Option<Self> {
        let n = self.numeric();
        if n == 0 {
            None
        } else {
            Self::from_numeric(n - 1)
        }
    }

    /// Returns the next higher level (restoration target).
    pub fn restore_level(&self) -> Option<Self> {
        let n = self.numeric();
        if n >= 5 {
            None
        } else {
            Self::from_numeric(n + 1)
        }
    }
}

impl fmt::Display for CapabilityLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Level{} ({})", self.numeric(), self.description())
    }
}

// =============================================================================
// Degradation Rule
// =============================================================================

/// A rule that triggers degradation when conditions are met.
#[derive(Debug, Clone)]
pub struct DegradationRule {
    /// Unique identifier for this rule.
    pub id: String,
    /// Human-readable description.
    pub description: String,
    /// The failure class that triggers this rule.
    pub trigger_class: FailureClass,
    /// The metric name to check.
    pub metric_name: String,
    /// The threshold value.
    pub threshold: f64,
    /// Whether exceeding the threshold triggers degradation (true) or falling below (false).
    pub exceed_triggers: bool,
    /// The level to degrade to when triggered.
    pub target_level: CapabilityLevel,
    /// Minimum time between degradation actions (prevents rapid cycling).
    pub cooldown: Duration,
}

impl DegradationRule {
    /// Creates a new degradation rule.
    pub fn new(
        id: impl Into<String>,
        description: impl Into<String>,
        trigger_class: FailureClass,
        metric_name: impl Into<String>,
        threshold: f64,
        exceed_triggers: bool,
        target_level: CapabilityLevel,
        cooldown: Duration,
    ) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            trigger_class,
            metric_name: metric_name.into(),
            threshold,
            exceed_triggers,
            target_level,
            cooldown,
        }
    }

    /// Checks if the metric violates this rule.
    pub fn is_triggered(&self, metric_value: f64) -> bool {
        if self.exceed_triggers {
            metric_value > self.threshold
        } else {
            metric_value < self.threshold
        }
    }
}

// =============================================================================
// Degradation Event
// =============================================================================

/// Record of a degradation or restoration event.
#[derive(Debug, Clone)]
pub struct DegradationEvent {
    /// When the event occurred.
    pub timestamp: Instant,
    /// The level before the change.
    pub from_level: CapabilityLevel,
    /// The level after the change.
    pub to_level: CapabilityLevel,
    /// Whether this was a degradation (true) or restoration (false).
    pub is_degradation: bool,
    /// Reason for the change.
    pub reason: String,
    /// The rule that triggered the change (if any).
    pub rule_id: Option<String>,
}

impl fmt::Display for DegradationEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let direction = if self.is_degradation {
            "DEGRADED"
        } else {
            "RESTORED"
        };
        write!(
            f,
            "[{}] {} {} → {}: {}",
            direction,
            self.from_level.numeric(),
            self.from_level.numeric(),
            self.to_level.numeric(),
            self.reason
        )
    }
}

// =============================================================================
// Degradation Error
// =============================================================================

/// Errors from degradation operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DegradationError {
    /// Already at the minimum level.
    AlreadyMinimum,
    /// Already at the maximum level.
    AlreadyMaximum,
    /// Restoration validation failed.
    RestorationNotValid,
    /// Cooldown period not elapsed.
    CooldownActive { remaining: Duration },
    /// Rule not found.
    RuleNotFound(String),
    /// Invalid target level for current level.
    InvalidTarget { from: u8, to: u8 },
}

impl fmt::Display for DegradationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DegradationError::AlreadyMinimum => write!(f, "Already at minimum capability level"),
            DegradationError::AlreadyMaximum => write!(f, "Already at maximum capability level"),
            DegradationError::RestorationNotValid => {
                write!(f, "Restoration validation failed")
            }
            DegradationError::CooldownActive { remaining } => {
                write!(f, "Cooldown active: {}s remaining", remaining.as_secs())
            }
            DegradationError::RuleNotFound(id) => write!(f, "Rule not found: {}", id),
            DegradationError::InvalidTarget { from, to } => {
                write!(f, "Invalid target level {} for current level {}", to, from)
            }
        }
    }
}

impl std::error::Error for DegradationError {}

// =============================================================================
// Capability State
// =============================================================================

/// Current state of capabilities.
#[derive(Debug, Clone)]
pub struct CapabilityState {
    /// Current capability level.
    pub level: CapabilityLevel,
    /// Which features are currently enabled.
    pub enabled_features: Vec<Feature>,
    /// History of degradation/restoration events.
    pub history: Vec<DegradationEvent>,
    /// Time of last degradation.
    pub last_degradation: Option<Instant>,
    /// Time of last restoration attempt.
    pub last_restoration_attempt: Option<Instant>,
    /// Number of consecutive degradations.
    pub consecutive_degradations: u32,
    /// Number of successful restorations.
    pub successful_restorations: u32,
    /// Metrics snapshot for validation.
    pub metrics: HashMap<String, f64>,
}

impl CapabilityState {
    /// Creates a new state at full capability.
    pub fn new() -> Self {
        let level = CapabilityLevel::Level5;
        Self {
            enabled_features: level.features_enabled(),
            level,
            history: Vec::new(),
            last_degradation: None,
            last_restoration_attempt: None,
            consecutive_degradations: 0,
            successful_restorations: 0,
            metrics: HashMap::new(),
        }
    }

    /// Checks if a specific feature is enabled.
    pub fn has_feature(&self, feature: &Feature) -> bool {
        self.enabled_features.contains(feature)
    }

    /// Records an event in history.
    pub fn record_event(&mut self, event: DegradationEvent) {
        if event.is_degradation {
            self.last_degradation = Some(event.timestamp);
            self.consecutive_degradations += 1;
        } else {
            self.last_restoration_attempt = Some(event.timestamp);
            self.successful_restorations += 1;
            self.consecutive_degradations = 0;
        }
        self.history.push(event);

        // Bound history to prevent memory growth
        if self.history.len() > 1000 {
            let drain_to = self.history.len() - 500;
            self.history.drain(..drain_to);
        }
    }

    /// Updates a metric value.
    pub fn set_metric(&mut self, name: impl Into<String>, value: f64) {
        self.metrics.insert(name.into(), value);
    }

    /// Gets a metric value.
    pub fn get_metric(&self, name: &str) -> Option<f64> {
        self.metrics.get(name).copied()
    }
}

impl Default for CapabilityState {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Engine Stats
// =============================================================================

/// Statistics for the degradation engine.
#[derive(Debug, Clone, Default)]
pub struct CapabilityEngineStats {
    /// Total degradation events.
    pub degradation_count: u64,
    /// Total restoration events.
    pub restoration_count: u64,
    /// Current level.
    pub current_level: u8,
    /// Minimum level reached.
    pub min_level_reached: u8,
    /// Maximum level restored.
    pub max_level_restored: u8,
    /// Average time at degraded level.
    pub avg_degraded_duration_secs: f64,
    /// Number of rules evaluated.
    pub rules_evaluated: u64,
    /// Number of rules triggered.
    pub rules_triggered: u64,
}

// =============================================================================
// Capability Degradation Engine
// =============================================================================

/// Manages dynamic capability levels with graceful degradation.
pub struct CapabilityDegradationEngine {
    /// Current state.
    state: Mutex<CapabilityState>,
    /// Degradation rules.
    rules: Mutex<Vec<DegradationRule>>,
    /// Statistics.
    stats: Mutex<CapabilityEngineStats>,
    /// Default cooldown between level changes.
    default_cooldown: Duration,
}

impl CapabilityDegradationEngine {
    /// Creates a new engine at full capability.
    pub fn new() -> Self {
        Self {
            state: Mutex::new(CapabilityState::new()),
            rules: Mutex::new(Vec::new()),
            stats: Mutex::new(CapabilityEngineStats::default()),
            default_cooldown: Duration::from_secs(30),
        }
    }

    /// Creates with custom cooldown.
    pub fn with_cooldown(cooldown: Duration) -> Self {
        Self {
            state: Mutex::new(CapabilityState::new()),
            rules: Mutex::new(Vec::new()),
            stats: Mutex::new(CapabilityEngineStats::default()),
            default_cooldown: cooldown,
        }
    }

    /// Returns the current capability level.
    pub fn current_level(&self) -> CapabilityLevel {
        self.state
            .lock()
            .map(|s| s.level)
            .unwrap_or(CapabilityLevel::Level5)
    }

    /// Checks if a specific feature is currently enabled.
    pub fn has_feature(&self, feature: &Feature) -> bool {
        self.state
            .lock()
            .map(|s| s.has_feature(feature))
            .unwrap_or(true)
    }

    /// Degrades to the next lower level.
    pub fn degrade(&self, reason: &str) -> Result<CapabilityLevel, DegradationError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| DegradationError::RestorationNotValid)?;

        // Check cooldown
        if let Some(last) = state.last_degradation {
            let elapsed = last.elapsed();
            if elapsed < self.default_cooldown {
                return Err(DegradationError::CooldownActive {
                    remaining: self.default_cooldown - elapsed,
                });
            }
        }

        let current = state.level;
        let next = current
            .degrade_level()
            .ok_or(DegradationError::AlreadyMinimum)?;

        // Apply the level change
        state.level = next;
        state.enabled_features = next.features_enabled();

        let event = DegradationEvent {
            timestamp: Instant::now(),
            from_level: current,
            to_level: next,
            is_degradation: true,
            reason: reason.to_string(),
            rule_id: None,
        };
        state.record_event(event);

        // Update stats
        drop(state);
        if let Ok(mut stats) = self.stats.lock() {
            stats.degradation_count += 1;
            stats.current_level = next.numeric();
            if stats.min_level_reached > next.numeric() || stats.degradation_count == 1 {
                stats.min_level_reached = next.numeric();
            }
        }

        Ok(next)
    }

    /// Degrades with a specific rule.
    pub fn degrade_with_rule(
        &self,
        rule_id: &str,
        reason: &str,
    ) -> Result<CapabilityLevel, DegradationError> {
        let target_level = {
            let rules = self
                .rules
                .lock()
                .map_err(|_| DegradationError::RestorationNotValid)?;
            rules
                .iter()
                .find(|r| r.id == rule_id)
                .map(|r| r.target_level)
                .ok_or_else(|| DegradationError::RuleNotFound(rule_id.to_string()))?
        };

        let mut state = self
            .state
            .lock()
            .map_err(|_| DegradationError::RestorationNotValid)?;

        // Check cooldown
        if let Some(last) = state.last_degradation {
            let elapsed = last.elapsed();
            if elapsed < self.default_cooldown {
                return Err(DegradationError::CooldownActive {
                    remaining: self.default_cooldown - elapsed,
                });
            }
        }

        let current = state.level;

        // Only degrade if target is lower than current
        if target_level >= current {
            return Err(DegradationError::InvalidTarget {
                from: current.numeric(),
                to: target_level.numeric(),
            });
        }

        // Apply the level change
        state.level = target_level;
        state.enabled_features = target_level.features_enabled();

        let event = DegradationEvent {
            timestamp: Instant::now(),
            from_level: current,
            to_level: target_level,
            is_degradation: true,
            reason: reason.to_string(),
            rule_id: Some(rule_id.to_string()),
        };
        state.record_event(event);

        // Update stats
        drop(state);
        if let Ok(mut stats) = self.stats.lock() {
            stats.degradation_count += 1;
            stats.current_level = target_level.numeric();
            stats.rules_triggered += 1;
            if stats.min_level_reached > target_level.numeric() || stats.degradation_count == 1 {
                stats.min_level_reached = target_level.numeric();
            }
        }

        Ok(target_level)
    }

    /// Restores to the next higher level after verification.
    pub fn restore(
        &self,
        verification: &dyn Fn(CapabilityLevel) -> bool,
    ) -> Result<CapabilityLevel, DegradationError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| DegradationError::RestorationNotValid)?;

        let current = state.level;
        let next = current
            .restore_level()
            .ok_or(DegradationError::AlreadyMaximum)?;

        // Validate restoration
        if !verification(next) {
            return Err(DegradationError::RestorationNotValid);
        }

        // Apply the level change
        state.level = next;
        state.enabled_features = next.features_enabled();

        let event = DegradationEvent {
            timestamp: Instant::now(),
            from_level: current,
            to_level: next,
            is_degradation: false,
            reason: "Verification passed".to_string(),
            rule_id: None,
        };
        state.record_event(event);

        // Update stats
        drop(state);
        if let Ok(mut stats) = self.stats.lock() {
            stats.restoration_count += 1;
            stats.current_level = next.numeric();
            if stats.max_level_restored < next.numeric() {
                stats.max_level_restored = next.numeric();
            }
        }

        Ok(next)
    }

    /// Restores to full capability after all issues are resolved.
    pub fn restore_to_full(
        &self,
        verification: &dyn Fn(CapabilityLevel) -> bool,
    ) -> Result<CapabilityLevel, DegradationError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| DegradationError::RestorationNotValid)?;
        let current = state.level;

        // Find the target level through validation
        let mut target = current;
        while let Some(next) = target.restore_level() {
            if !verification(next) {
                break;
            }
            target = next;
        }

        if target == current {
            return Err(DegradationError::RestorationNotValid);
        }

        // Apply the level change
        state.level = target;
        state.enabled_features = target.features_enabled();

        let event = DegradationEvent {
            timestamp: Instant::now(),
            from_level: current,
            to_level: target,
            is_degradation: false,
            reason: format!(
                "Restored from Level{} to Level{}",
                current.numeric(),
                target.numeric()
            ),
            rule_id: None,
        };
        state.record_event(event);

        // Update stats
        drop(state);
        if let Ok(mut stats) = self.stats.lock() {
            stats.restoration_count += 1;
            stats.current_level = target.numeric();
            if stats.max_level_restored < target.numeric() {
                stats.max_level_restored = target.numeric();
            }
        }

        Ok(target)
    }

    /// Adds a degradation rule.
    pub fn add_rule(&self, rule: DegradationRule) {
        if let Ok(mut rules) = self.rules.lock() {
            rules.push(rule);
        }
    }

    /// Evaluates all rules against current metrics and triggers degradation if needed.
    pub fn evaluate_rules(&self) -> Vec<String> {
        let (metrics, current_level) = match self.state.lock() {
            Ok(state) => (state.metrics.clone(), state.level),
            Err(_) => return Vec::new(),
        };

        let rules = match self.rules.lock() {
            Ok(r) => r,
            Err(_) => return Vec::new(),
        };

        let mut triggered_rules = Vec::new();

        for rule in rules.iter() {
            // Skip if rule's target is not lower than current level
            if rule.target_level >= current_level {
                continue;
            }

            if let Some(&metric_value) = metrics.get(&rule.metric_name) {
                if rule.is_triggered(metric_value) {
                    triggered_rules.push(rule.id.clone());
                }
            }
        }

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.rules_evaluated += rules.len() as u64;
        }

        triggered_rules
    }

    /// Updates a metric and evaluates rules.
    pub fn update_metric(&self, name: impl Into<String>, value: f64) -> Vec<String> {
        if let Ok(mut state) = self.state.lock() {
            state.set_metric(name, value);
        }
        self.evaluate_rules()
    }

    /// Returns the full state snapshot.
    pub fn state(&self) -> Option<CapabilityState> {
        self.state.lock().ok().map(|s| s.clone())
    }

    /// Returns the degradation history.
    pub fn history(&self) -> Vec<DegradationEvent> {
        self.state
            .lock()
            .map(|s| s.history.clone())
            .unwrap_or_default()
    }

    /// Returns engine statistics.
    pub fn stats(&self) -> CapabilityEngineStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Resets to full capability.
    pub fn reset(&self) {
        if let Ok(mut state) = self.state.lock() {
            *state = CapabilityState::new();
        }
        if let Ok(mut stats) = self.stats.lock() {
            *stats = CapabilityEngineStats::default();
            stats.current_level = 5;
            stats.max_level_restored = 5;
        }
    }
}

impl Default for CapabilityDegradationEngine {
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

    #[test]
    fn test_capability_level_ordering() {
        assert!(CapabilityLevel::Level5 > CapabilityLevel::Level4);
        assert!(CapabilityLevel::Level0 < CapabilityLevel::Level1);
        assert!(CapabilityLevel::Level3 == CapabilityLevel::Level3);
    }

    #[test]
    fn test_capability_level_numeric() {
        assert_eq!(CapabilityLevel::Level5.numeric(), 5);
        assert_eq!(CapabilityLevel::Level0.numeric(), 0);
    }

    #[test]
    fn test_capability_level_from_numeric() {
        assert_eq!(
            CapabilityLevel::from_numeric(5),
            Some(CapabilityLevel::Level5)
        );
        assert_eq!(
            CapabilityLevel::from_numeric(0),
            Some(CapabilityLevel::Level0)
        );
        assert_eq!(CapabilityLevel::from_numeric(6), None);
    }

    #[test]
    fn test_capability_level_degrade() {
        assert_eq!(
            CapabilityLevel::Level5.degrade_level(),
            Some(CapabilityLevel::Level4)
        );
        assert_eq!(CapabilityLevel::Level0.degrade_level(), None);
    }

    #[test]
    fn test_capability_level_restore() {
        assert_eq!(
            CapabilityLevel::Level0.restore_level(),
            Some(CapabilityLevel::Level1)
        );
        assert_eq!(CapabilityLevel::Level5.restore_level(), None);
    }

    #[test]
    fn test_level5_features() {
        let features = CapabilityLevel::Level5.features_enabled();
        assert!(features.contains(&Feature::Semantic));
        assert!(features.contains(&Feature::Structural));
        assert!(features.contains(&Feature::Temporal));
        assert!(features.contains(&Feature::GoalAlignment));
        assert!(features.contains(&Feature::DSSRanking));
        assert!(features.contains(&Feature::PredictivePrefetch));
    }

    #[test]
    fn test_level0_features() {
        let features = CapabilityLevel::Level0.features_enabled();
        assert_eq!(features.len(), 1);
        assert!(features.contains(&Feature::EmergencyRead));
    }

    #[test]
    fn test_level1_features() {
        let features = CapabilityLevel::Level1.features_enabled();
        assert_eq!(features.len(), 1);
        assert!(features.contains(&Feature::NamespaceFiltered));
    }

    #[test]
    fn test_engine_creation() {
        let engine = CapabilityDegradationEngine::new();
        assert_eq!(engine.current_level(), CapabilityLevel::Level5);
    }

    #[test]
    fn test_degrade() {
        let engine = CapabilityDegradationEngine::new();
        let result = engine.degrade("Test degradation");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), CapabilityLevel::Level4);
        assert_eq!(engine.current_level(), CapabilityLevel::Level4);
    }

    #[test]
    fn test_degrade_to_minimum() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));

        for _ in 0..5 {
            let _ = engine.degrade("Step down");
        }

        assert_eq!(engine.current_level(), CapabilityLevel::Level0);

        // Can't degrade further
        let result = engine.degrade("Should fail");
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), DegradationError::AlreadyMinimum);
    }

    #[test]
    fn test_restore() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        let _ = engine.degrade("Test");

        let result = engine.restore(&|_| true);
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), CapabilityLevel::Level5);
    }

    #[test]
    fn test_restore_validation_fails() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        let _ = engine.degrade("Test");

        let result = engine.restore(&|_| false);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), DegradationError::RestorationNotValid);
    }

    #[test]
    fn test_restore_to_full() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        let _ = engine.degrade("Test 1");
        let _ = engine.degrade("Test 2");

        assert_eq!(engine.current_level(), CapabilityLevel::Level3);

        let result = engine.restore_to_full(&|_| true);
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), CapabilityLevel::Level5);
    }

    #[test]
    fn test_restore_to_full_partial() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        let _ = engine.degrade("Test 1");
        let _ = engine.degrade("Test 2");

        // Only allow restoring to Level4
        let result = engine.restore_to_full(&|level| level <= CapabilityLevel::Level4);
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), CapabilityLevel::Level4);
    }

    #[test]
    fn test_cooldown_prevents_rapid_degradation() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_secs(30));
        let _ = engine.degrade("First");

        // Immediate second degradation should fail
        let result = engine.degrade("Second");
        assert!(result.is_err());
        match result.unwrap_err() {
            DegradationError::CooldownActive { remaining } => {
                assert!(remaining > Duration::from_secs(25));
            }
            _ => panic!("Expected CooldownActive error"),
        }
    }

    #[test]
    fn test_has_feature() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        assert!(engine.has_feature(&Feature::Semantic));
        assert!(engine.has_feature(&Feature::Structural));
        assert!(engine.has_feature(&Feature::Temporal));

        // Level5 -> Level4 (still has Structural + Temporal)
        let _ = engine.degrade("Test");
        assert!(engine.has_feature(&Feature::Semantic));
        assert!(engine.has_feature(&Feature::Structural));
        assert!(engine.has_feature(&Feature::Temporal));
        assert!(!engine.has_feature(&Feature::GoalAlignment));

        // Level4 -> Level3 (drops Structural)
        let _ = engine.degrade("Test");
        assert!(engine.has_feature(&Feature::Semantic));
        assert!(!engine.has_feature(&Feature::Structural));
        assert!(engine.has_feature(&Feature::Temporal));

        // Level3 -> Level2 (drops Temporal)
        let _ = engine.degrade("Test");
        assert!(engine.has_feature(&Feature::Semantic));
        assert!(!engine.has_feature(&Feature::Temporal));
    }

    #[test]
    fn test_degradation_rule() {
        let rule = DegradationRule::new(
            "RULE-001",
            "Retrieval error rate > 10%",
            FailureClass::IncorrectResult,
            "retrieval_error_rate",
            0.10,
            true,
            CapabilityLevel::Level4,
            Duration::from_secs(30),
        );

        assert!(rule.is_triggered(0.15));
        assert!(!rule.is_triggered(0.05));
    }

    #[test]
    fn test_evaluate_rules() {
        let engine = CapabilityDegradationEngine::new();

        engine.add_rule(DegradationRule::new(
            "RULE-001",
            "Error rate high",
            FailureClass::IncorrectResult,
            "error_rate",
            0.10,
            true,
            CapabilityLevel::Level4,
            Duration::from_secs(30),
        ));

        // Set metric below threshold
        let triggered = engine.update_metric("error_rate", 0.05);
        assert!(triggered.is_empty());

        // Set metric above threshold
        let triggered = engine.update_metric("error_rate", 0.15);
        assert_eq!(triggered.len(), 1);
        assert!(triggered.contains(&"RULE-001".to_string()));
    }

    #[test]
    fn test_degrade_with_rule() {
        let engine = CapabilityDegradationEngine::new();

        engine.add_rule(DegradationRule::new(
            "RULE-001",
            "Error rate high",
            FailureClass::IncorrectResult,
            "error_rate",
            0.10,
            true,
            CapabilityLevel::Level3,
            Duration::from_secs(30),
        ));

        let result = engine.degrade_with_rule("RULE-001", "Error rate exceeded");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), CapabilityLevel::Level3);
    }

    #[test]
    fn test_degrade_with_rule_not_found() {
        let engine = CapabilityDegradationEngine::new();
        let result = engine.degrade_with_rule("NONEXISTENT", "Test");
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            DegradationError::RuleNotFound(_)
        ));
    }

    #[test]
    fn test_degrade_with_rule_invalid_target() {
        let engine = CapabilityDegradationEngine::new();

        // Rule targets Level5, but we're already at Level5
        engine.add_rule(DegradationRule::new(
            "RULE-001",
            "Test rule",
            FailureClass::Timeout,
            "timeout_rate",
            0.05,
            true,
            CapabilityLevel::Level5, // same as current
            Duration::from_secs(30),
        ));

        let result = engine.degrade_with_rule("RULE-001", "Test");
        assert!(result.is_err());
    }

    #[test]
    fn test_history_tracking() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        let _ = engine.degrade("Step 1");
        let _ = engine.degrade("Step 2");
        let _ = engine.restore(&|_| true);

        let history = engine.history();
        assert_eq!(history.len(), 3);
        assert!(history[0].is_degradation);
        assert!(history[1].is_degradation);
        assert!(!history[2].is_degradation);
    }

    #[test]
    fn test_stats() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        let _ = engine.degrade("Test");
        let _ = engine.restore(&|_| true);
        let _ = engine.degrade("Test 2");

        let stats = engine.stats();
        assert_eq!(stats.degradation_count, 2);
        assert_eq!(stats.restoration_count, 1);
        assert_eq!(stats.current_level, 4);
        assert_eq!(stats.min_level_reached, 4);
        assert_eq!(stats.max_level_restored, 5);
    }

    #[test]
    fn test_reset() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        let _ = engine.degrade("Test");
        let _ = engine.degrade("Test");

        assert_eq!(engine.current_level(), CapabilityLevel::Level3);

        engine.reset();
        assert_eq!(engine.current_level(), CapabilityLevel::Level5);

        let stats = engine.stats();
        assert_eq!(stats.degradation_count, 0);
    }

    #[test]
    fn test_consecutive_degradations() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        let _ = engine.degrade("Step 1");
        let _ = engine.degrade("Step 2");

        let state = engine.state().unwrap();
        assert_eq!(state.consecutive_degradations, 2);
    }

    #[test]
    fn test_consecutive_degradations_reset_on_restore() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        let _ = engine.degrade("Step 1");
        let _ = engine.degrade("Step 2");
        let _ = engine.restore(&|_| true);

        let state = engine.state().unwrap();
        assert_eq!(state.consecutive_degradations, 0);
        assert_eq!(state.successful_restorations, 1);
    }

    #[test]
    fn test_feature_display() {
        assert_eq!(format!("{}", Feature::Semantic), "Semantic");
        assert_eq!(format!("{}", Feature::Writes), "Writes");
    }

    #[test]
    fn test_level_display() {
        let display = format!("{}", CapabilityLevel::Level5);
        assert!(display.contains("Level5"));
        assert!(display.contains("Full"));
    }

    #[test]
    fn test_degradation_event_display() {
        let event = DegradationEvent {
            timestamp: Instant::now(),
            from_level: CapabilityLevel::Level5,
            to_level: CapabilityLevel::Level4,
            is_degradation: true,
            reason: "Test".to_string(),
            rule_id: None,
        };
        let display = format!("{}", event);
        assert!(display.contains("DEGRADED"));
    }

    #[test]
    fn test_degradation_error_display() {
        assert_eq!(
            format!("{}", DegradationError::AlreadyMinimum),
            "Already at minimum capability level"
        );
        assert_eq!(
            format!("{}", DegradationError::RestorationNotValid),
            "Restoration validation failed"
        );
    }

    #[test]
    fn test_capability_state_metrics() {
        let mut state = CapabilityState::new();
        state.set_metric("error_rate", 0.15);
        assert_eq!(state.get_metric("error_rate"), Some(0.15));
        assert_eq!(state.get_metric("nonexistent"), None);
    }

    #[test]
    fn test_history_bounded() {
        let mut state = CapabilityState::new();
        for i in 0..2000 {
            state.record_event(DegradationEvent {
                timestamp: Instant::now(),
                from_level: CapabilityLevel::Level5,
                to_level: CapabilityLevel::Level4,
                is_degradation: true,
                reason: format!("Event {}", i),
                rule_id: None,
            });
        }
        // History is bounded: after 1000 events, drain to 500, then add up to 1000 more
        // So max is 1500, but with repeated draining it stays under 1000
        assert!(
            state.history.len() < 1000,
            "History too large: {}",
            state.history.len()
        );
    }

    #[test]
    fn test_cross_thread_safety() {
        let engine = Arc::new(CapabilityDegradationEngine::with_cooldown(
            Duration::from_millis(0),
        ));

        let handles: Vec<_> = (0..4)
            .map(|i| {
                let eng = engine.clone();
                thread::spawn(move || {
                    for _ in 0..3 {
                        let _ = eng.degrade(&format!("Thread {}", i));
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }

        let level = engine.current_level();
        // With 12 degrades from Level5, should end at Level0 or close
        assert!(level.numeric() <= 3);
    }

    #[test]
    fn test_gradual_degradation_no_cliffs() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        let mut levels_seen = vec![engine.current_level()];

        for _ in 0..5 {
            if let Ok(level) = engine.degrade("Step") {
                levels_seen.push(level);
            }
        }

        // Should see each level in sequence
        assert_eq!(
            levels_seen,
            vec![
                CapabilityLevel::Level5,
                CapabilityLevel::Level4,
                CapabilityLevel::Level3,
                CapabilityLevel::Level2,
                CapabilityLevel::Level1,
                CapabilityLevel::Level0,
            ]
        );
    }

    #[test]
    fn test_restoration_only_after_verification() {
        let engine = CapabilityDegradationEngine::with_cooldown(Duration::from_millis(0));
        let _ = engine.degrade("Test");

        // Fail verification 3 times, succeed on 4th
        for i in 0..3 {
            let result = engine.restore(&|_| i == 3);
            if i < 3 {
                assert!(result.is_err());
                assert_eq!(engine.current_level(), CapabilityLevel::Level4);
            }
        }

        let result = engine.restore(&|_| true);
        assert!(result.is_ok());
        assert_eq!(engine.current_level(), CapabilityLevel::Level5);
    }

    #[test]
    fn test_level_description() {
        assert_eq!(
            CapabilityLevel::Level5.description(),
            "Full retrieval with all signals"
        );
        assert_eq!(
            CapabilityLevel::Level0.description(),
            "Emergency reads only"
        );
    }

    #[test]
    fn test_engine_default() {
        let engine = CapabilityDegradationEngine::default();
        assert_eq!(engine.current_level(), CapabilityLevel::Level5);
    }
}
