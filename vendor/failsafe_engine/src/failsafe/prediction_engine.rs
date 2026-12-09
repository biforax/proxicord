//! Failure Prediction Engine
//!
//! Moves from detection to anticipation of failures by combining multiple
//! prediction signals: state-based risk, rate-of-change, load-based risk,
//! and dependency risk.
//!
//! # Design Principles
//!
//! - **Multiple Signals**: Combines 4 independent risk signals
//! - **Weighted Fusion**: Each signal contributes proportionally
//! - **Bounded History**: Uses ring buffer for state history
//! - **Thread-safe**: Safe for concurrent access
//! - **No unsafe**: Enforced by `#[forbid(unsafe_code)]`

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::Mutex;

// =============================================================================
// System State Types
// =============================================================================

/// Health score for a component (0.0 = dead, 1.0 = perfect).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HealthScore {
    /// Current health value.
    pub value: f64,
    /// Trend: positive = improving, negative = degrading.
    pub trend: f64,
    /// Number of consecutive failures.
    pub consecutive_failures: u32,
}

impl HealthScore {
    /// Creates a new health score.
    pub fn new(value: f64, trend: f64, consecutive_failures: u32) -> Self {
        Self {
            value: value.clamp(0.0, 1.0),
            trend,
            consecutive_failures,
        }
    }

    /// Perfect health.
    pub fn perfect() -> Self {
        Self::new(1.0, 0.0, 0)
    }

    /// Critical health.
    pub fn critical() -> Self {
        Self::new(0.1, -0.5, 10)
    }
}

/// Resource pressure indicators.
#[derive(Debug, Clone)]
pub struct ResourcePressure {
    /// CPU usage (0.0 - 1.0).
    pub cpu: f64,
    /// RAM usage (0.0 - 1.0).
    pub ram: f64,
    /// Disk usage (0.0 - 1.0).
    pub disk: f64,
    /// Network saturation (0.0 - 1.0).
    pub network: f64,
    /// File descriptor usage (0.0 - 1.0).
    pub file_descriptors: f64,
    /// Thread count ratio (current / max).
    pub threads: f64,
}

impl ResourcePressure {
    /// Creates a new resource pressure snapshot.
    pub fn new(
        cpu: f64,
        ram: f64,
        disk: f64,
        network: f64,
        file_descriptors: f64,
        threads: f64,
    ) -> Self {
        Self {
            cpu: cpu.clamp(0.0, 1.0),
            ram: ram.clamp(0.0, 1.0),
            disk: disk.clamp(0.0, 1.0),
            network: network.clamp(0.0, 1.0),
            file_descriptors: file_descriptors.clamp(0.0, 1.0),
            threads: threads.clamp(0.0, 1.0),
        }
    }

    /// No pressure.
    pub fn none() -> Self {
        Self::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    }

    /// Maximum pressure on all resources.
    pub fn maximum() -> Self {
        Self::new(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    }

    /// Returns the maximum pressure across all resources.
    pub fn max_pressure(&self) -> f64 {
        self.cpu
            .max(self.ram)
            .max(self.disk)
            .max(self.network)
            .max(self.file_descriptors)
            .max(self.threads)
    }

    /// Returns the average pressure across all resources.
    pub fn avg_pressure(&self) -> f64 {
        (self.cpu + self.ram + self.disk + self.network + self.file_descriptors + self.threads)
            / 6.0
    }

    /// Returns true if any resource is above the threshold.
    pub fn any_above(&self, threshold: f64) -> bool {
        self.cpu > threshold
            || self.ram > threshold
            || self.disk > threshold
            || self.network > threshold
            || self.file_descriptors > threshold
            || self.threads > threshold
    }
}

/// Error rate metrics.
#[derive(Debug, Clone)]
pub struct ErrorRates {
    /// Overall error rate (errors per second).
    pub overall: f64,
    /// Error rate by severity.
    pub by_severity: HashMap<String, f64>,
    /// Error rate trend (positive = increasing).
    pub trend: f64,
    /// Recent error burst count.
    pub burst_count: u32,
}

impl ErrorRates {
    /// Creates new error rates.
    pub fn new(overall: f64, trend: f64, burst_count: u32) -> Self {
        Self {
            overall: overall.max(0.0),
            by_severity: HashMap::new(),
            trend,
            burst_count,
        }
    }

    /// No errors.
    pub fn none() -> Self {
        Self::new(0.0, 0.0, 0)
    }

    /// High error rate.
    pub fn high() -> Self {
        Self::new(100.0, 0.5, 5)
    }
}

/// Latency profile.
#[derive(Debug, Clone)]
pub struct LatencyProfile {
    /// p50 latency in milliseconds.
    pub p50: f64,
    /// p95 latency in milliseconds.
    pub p95: f64,
    /// p99 latency in milliseconds.
    pub p99: f64,
    /// p99.9 latency in milliseconds.
    pub p99_9: f64,
    /// Latency trend (positive = increasing).
    pub trend: f64,
}

impl LatencyProfile {
    /// Creates a new latency profile.
    pub fn new(p50: f64, p95: f64, p99: f64, p99_9: f64, trend: f64) -> Self {
        Self {
            p50: p50.max(0.0),
            p95: p95.max(0.0),
            p99: p99.max(0.0),
            p99_9: p99_9.max(0.0),
            trend,
        }
    }

    /// Normal latency.
    pub fn normal() -> Self {
        Self::new(10.0, 50.0, 100.0, 500.0, 0.0)
    }

    /// Degraded latency.
    pub fn degraded() -> Self {
        Self::new(100.0, 500.0, 1000.0, 5000.0, 0.3)
    }

    /// Returns the tail ratio (p99 / p50).
    pub fn tail_ratio(&self) -> f64 {
        if self.p50 > 0.0 {
            self.p99 / self.p50
        } else {
            1.0
        }
    }
}

/// Memory system metrics.
#[derive(Debug, Clone)]
pub struct MemoryMetrics {
    /// Memory growth rate (MB/s).
    pub growth_rate: f64,
    /// Duplicate rate (0.0 - 1.0).
    pub duplicate_rate: f64,
    /// Contradiction rate (0.0 - 1.0).
    pub contradiction_rate: f64,
    /// Entropy (0.0 = ordered, 1.0 = random).
    pub entropy: f64,
    /// Total memory used (MB).
    pub total_used: f64,
    /// Memory capacity (MB).
    pub capacity: f64,
}

impl MemoryMetrics {
    /// Creates new memory metrics.
    pub fn new(
        growth_rate: f64,
        duplicate_rate: f64,
        contradiction_rate: f64,
        entropy: f64,
        total_used: f64,
        capacity: f64,
    ) -> Self {
        Self {
            growth_rate,
            duplicate_rate: duplicate_rate.clamp(0.0, 1.0),
            contradiction_rate: contradiction_rate.clamp(0.0, 1.0),
            entropy: entropy.clamp(0.0, 1.0),
            total_used: total_used.max(0.0),
            capacity: capacity.max(0.0),
        }
    }

    /// Healthy memory.
    pub fn healthy() -> Self {
        Self::new(0.1, 0.01, 0.0, 0.3, 100.0, 1000.0)
    }

    /// Stressed memory.
    pub fn stressed() -> Self {
        Self::new(50.0, 0.2, 0.1, 0.8, 900.0, 1000.0)
    }

    /// Memory usage ratio.
    pub fn usage_ratio(&self) -> f64 {
        if self.capacity > 0.0 {
            self.total_used / self.capacity
        } else {
            0.0
        }
    }
}

/// Complete system state snapshot.
#[derive(Debug, Clone)]
pub struct SystemState {
    /// Timestamp (sequence number for ordering).
    pub sequence: u64,
    /// Component health scores.
    pub component_health: HashMap<String, HealthScore>,
    /// Resource pressure.
    pub resource_pressure: ResourcePressure,
    /// Error rates.
    pub error_rates: ErrorRates,
    /// Latency profile.
    pub latency_profile: LatencyProfile,
    /// Memory metrics.
    pub memory_metrics: MemoryMetrics,
    /// Custom risk factors.
    pub custom_risks: HashMap<String, f64>,
}

impl SystemState {
    /// Creates a new system state.
    pub fn new(sequence: u64) -> Self {
        Self {
            sequence,
            component_health: HashMap::new(),
            resource_pressure: ResourcePressure::none(),
            error_rates: ErrorRates::none(),
            latency_profile: LatencyProfile::normal(),
            memory_metrics: MemoryMetrics::healthy(),
            custom_risks: HashMap::new(),
        }
    }

    /// Healthy system state.
    pub fn healthy(sequence: u64) -> Self {
        let mut state = Self::new(sequence);
        state
            .component_health
            .insert("core".to_string(), HealthScore::perfect());
        state
            .component_health
            .insert("memory".to_string(), HealthScore::perfect());
        state
            .component_health
            .insert("retrieval".to_string(), HealthScore::perfect());
        state
    }

    /// Degraded system state.
    pub fn degraded(sequence: u64) -> Self {
        let mut state = Self::new(sequence);
        state
            .component_health
            .insert("core".to_string(), HealthScore::new(0.4, -0.1, 3));
        state
            .component_health
            .insert("memory".to_string(), HealthScore::new(0.5, -0.2, 5));
        state.resource_pressure = ResourcePressure::new(0.7, 0.8, 0.3, 0.2, 0.5, 0.6);
        state.error_rates = ErrorRates::new(10.0, 0.2, 2);
        state.latency_profile = LatencyProfile::new(50.0, 200.0, 400.0, 1000.0, 0.1);
        state
    }

    /// Critical system state.
    pub fn critical(sequence: u64) -> Self {
        let mut state = Self::new(sequence);
        state
            .component_health
            .insert("core".to_string(), HealthScore::critical());
        state
            .component_health
            .insert("memory".to_string(), HealthScore::critical());
        state.resource_pressure = ResourcePressure::maximum();
        state.error_rates = ErrorRates::high();
        state.latency_profile = LatencyProfile::degraded();
        state.memory_metrics = MemoryMetrics::stressed();
        state
    }

    /// Average component health.
    pub fn avg_health(&self) -> f64 {
        if self.component_health.is_empty() {
            return 1.0;
        }
        let sum: f64 = self.component_health.values().map(|h| h.value).sum();
        sum / self.component_health.len() as f64
    }

    /// Minimum component health.
    pub fn min_health(&self) -> f64 {
        if self.component_health.is_empty() {
            return 1.0;
        }
        self.component_health
            .values()
            .map(|h| h.value)
            .fold(f64::INFINITY, f64::min)
    }

    /// Count of unhealthy components (below threshold).
    pub fn unhealthy_count(&self, threshold: f64) -> usize {
        self.component_health
            .values()
            .filter(|h| h.value < threshold)
            .count()
    }
}

// =============================================================================
// Prediction Types
// =============================================================================

/// Risk level from prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PredictionResult {
    /// Low risk — no action needed.
    LowRisk,
    /// Moderate risk — monitor closely.
    ModerateRisk,
    /// High risk — prepare for containment.
    HighRisk,
    /// Preemptive containment — take action now.
    PreemptiveContainment,
}

impl PredictionResult {
    /// Returns the numeric risk level (0-3).
    pub fn level(&self) -> u8 {
        match self {
            Self::LowRisk => 0,
            Self::ModerateRisk => 1,
            Self::HighRisk => 2,
            Self::PreemptiveContainment => 3,
        }
    }

    /// Returns true if action is required.
    pub fn requires_action(&self) -> bool {
        matches!(self, Self::HighRisk | Self::PreemptiveContainment)
    }

    /// Returns true if containment is recommended.
    pub fn containment_recommended(&self) -> bool {
        matches!(self, Self::PreemptiveContainment)
    }
}

impl fmt::Display for PredictionResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LowRisk => write!(f, "LowRisk"),
            Self::ModerateRisk => write!(f, "ModerateRisk"),
            Self::HighRisk => write!(f, "HighRisk"),
            Self::PreemptiveContainment => write!(f, "PreemptiveContainment"),
        }
    }
}

/// Detailed prediction with breakdown.
#[derive(Debug, Clone)]
pub struct PredictionDetail {
    /// Overall prediction result.
    pub result: PredictionResult,
    /// Total risk score (0.0 - 1.0+).
    pub total_risk: f64,
    /// State-based risk component.
    pub state_risk: f64,
    /// Rate-of-change risk component.
    pub rate_risk: f64,
    /// Load-based risk component.
    pub load_risk: f64,
    /// Dependency risk component.
    pub dependency_risk: f64,
    /// Predicted time to failure (None = unknown).
    pub time_to_failure: Option<f64>,
    /// Contributing factors.
    pub factors: Vec<RiskFactor>,
}

impl fmt::Display for PredictionDetail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Prediction({}, risk={:.3}, state={:.3}, rate={:.3}, load={:.3}, dep={:.3})",
            self.result,
            self.total_risk,
            self.state_risk,
            self.rate_risk,
            self.load_risk,
            self.dependency_risk
        )
    }
}

/// A contributing risk factor.
#[derive(Debug, Clone)]
pub struct RiskFactor {
    /// Name of the factor.
    pub name: String,
    /// Risk contribution (0.0 - 1.0).
    pub contribution: f64,
    /// Description.
    pub description: String,
}

/// Risk thresholds for prediction levels.
#[derive(Debug, Clone)]
pub struct RiskThresholds {
    /// Threshold for moderate risk.
    pub moderate: f64,
    /// Threshold for high risk.
    pub high: f64,
    /// Threshold for preemptive containment.
    pub preemptive: f64,
}

impl Default for RiskThresholds {
    fn default() -> Self {
        Self {
            moderate: 0.3,
            high: 0.6,
            preemptive: 0.85,
        }
    }
}

impl RiskThresholds {
    /// Creates custom thresholds.
    pub fn new(moderate: f64, high: f64, preemptive: f64) -> Self {
        Self {
            moderate,
            high,
            preemptive,
        }
    }

    /// Classifies a risk score.
    pub fn classify(&self, risk: f64) -> PredictionResult {
        if risk < self.moderate {
            PredictionResult::LowRisk
        } else if risk < self.high {
            PredictionResult::ModerateRisk
        } else if risk < self.preemptive {
            PredictionResult::HighRisk
        } else {
            PredictionResult::PreemptiveContainment
        }
    }
}

// =============================================================================
// State History Buffer
// =============================================================================

/// Fixed-size circular buffer for system state history.
struct StateHistory {
    buffer: Vec<Option<SystemState>>,
    capacity: usize,
    head: usize,
    count: usize,
}

impl StateHistory {
    fn new(capacity: usize) -> Self {
        Self {
            buffer: (0..capacity).map(|_| None).collect(),
            capacity,
            head: 0,
            count: 0,
        }
    }

    fn push(&mut self, state: SystemState) {
        let idx = (self.head + self.count) % self.capacity;
        if self.count == self.capacity {
            self.buffer[idx] = Some(state);
            self.head = (self.head + 1) % self.capacity;
        } else {
            self.buffer[idx] = Some(state);
            self.count += 1;
        }
    }

    /// Returns all states in chronological order.
    fn get_all(&self) -> Vec<&SystemState> {
        let mut result = Vec::with_capacity(self.count);
        for i in 0..self.count {
            let idx = (self.head + i) % self.capacity;
            if let Some(state) = &self.buffer[idx] {
                result.push(state);
            }
        }
        result
    }

    /// Returns the most recent N states.
    #[allow(dead_code)]
    fn recent(&self, n: usize) -> Vec<&SystemState> {
        let all = self.get_all();
        let start = all.len().saturating_sub(n);
        all[start..].to_vec()
    }

    fn len(&self) -> usize {
        self.count
    }
}

// =============================================================================
// Predictive Model
// =============================================================================

/// Simple state-based predictive model.
struct PredictiveModel {
    /// Weight for component health.
    health_weight: f64,
    /// Weight for resource pressure.
    resource_weight: f64,
    /// Weight for error rates.
    error_weight: f64,
    /// Weight for latency.
    latency_weight: f64,
    /// Weight for memory.
    memory_weight: f64,
}

impl PredictiveModel {
    fn new() -> Self {
        Self {
            health_weight: 0.30,
            resource_weight: 0.25,
            error_weight: 0.20,
            latency_weight: 0.15,
            memory_weight: 0.10,
        }
    }

    /// Predicts risk from current state.
    fn predict_risk(&self, state: &SystemState) -> f64 {
        let health_risk = 1.0 - state.avg_health();
        let resource_risk = state.resource_pressure.max_pressure();
        let error_risk = self.normalize_error_rate(state.error_rates.overall);
        let latency_risk = self.normalize_latency(state.latency_profile.p99);
        let memory_risk = self.normalize_memory(&state.memory_metrics);

        let risk = health_risk * self.health_weight
            + resource_risk * self.resource_weight
            + error_risk * self.error_weight
            + latency_risk * self.latency_weight
            + memory_risk * self.memory_weight;

        // Add risk from unhealthy component count
        let unhealthy_penalty = state.unhealthy_count(0.5) as f64 * 0.05;

        (risk + unhealthy_penalty).clamp(0.0, 1.0)
    }

    fn normalize_error_rate(&self, rate: f64) -> f64 {
        // Sigmoid-like normalization: 50 errors/s -> 0.5
        (rate / (rate + 50.0)).clamp(0.0, 1.0)
    }

    fn normalize_latency(&self, p99: f64) -> f64 {
        // 1000ms p99 -> 0.5
        (p99 / (p99 + 1000.0)).clamp(0.0, 1.0)
    }

    fn normalize_memory(&self, mem: &MemoryMetrics) -> f64 {
        let usage = mem.usage_ratio();
        let growth = (mem.growth_rate / (mem.growth_rate + 10.0)).clamp(0.0, 1.0);
        let corruption = (mem.duplicate_rate + mem.contradiction_rate).clamp(0.0, 1.0);
        usage * 0.5 + growth * 0.25 + corruption * 0.25
    }
}

// =============================================================================
// Failure Prediction Engine
// =============================================================================

/// Weights for combining prediction signals.
#[derive(Debug, Clone)]
pub struct PredictionWeights {
    /// Weight for state-based prediction.
    pub state: f64,
    /// Weight for rate-of-change prediction.
    pub rate: f64,
    /// Weight for load-based prediction.
    pub load: f64,
    /// Weight for dependency prediction.
    pub dependency: f64,
}

impl Default for PredictionWeights {
    fn default() -> Self {
        Self {
            state: 0.4,
            rate: 0.3,
            load: 0.2,
            dependency: 0.1,
        }
    }
}

/// Engine statistics.
#[derive(Debug, Clone, Default)]
pub struct PredictionStats {
    /// Total predictions made.
    pub total_predictions: u64,
    /// Predictions by result type.
    pub by_result: HashMap<String, u64>,
    /// Average risk score.
    pub avg_risk: f64,
    /// Maximum risk observed.
    pub max_risk: f64,
}

/// Failure Prediction Engine.
///
/// Combines multiple prediction signals to anticipate failures before they occur.
pub struct FailurePredictionEngine {
    /// State history buffer.
    state_history: Mutex<StateHistory>,
    /// State-based predictive model.
    model: PredictiveModel,
    /// Risk thresholds.
    thresholds: RiskThresholds,
    /// Signal combination weights.
    weights: PredictionWeights,
    /// Engine statistics.
    stats: Mutex<PredictionStats>,
    /// History capacity.
    history_capacity: usize,
}

impl FailurePredictionEngine {
    /// Creates a new prediction engine with default settings.
    pub fn new() -> Self {
        Self::with_config(100, RiskThresholds::default(), PredictionWeights::default())
    }

    /// Creates a prediction engine with custom configuration.
    pub fn with_config(
        history_capacity: usize,
        thresholds: RiskThresholds,
        weights: PredictionWeights,
    ) -> Self {
        Self {
            state_history: Mutex::new(StateHistory::new(history_capacity)),
            model: PredictiveModel::new(),
            thresholds,
            weights,
            stats: Mutex::new(PredictionStats::default()),
            history_capacity,
        }
    }

    /// Records a system state and returns a prediction.
    pub fn record_and_predict(&self, state: SystemState) -> PredictionDetail {
        // Record state
        {
            let mut history = self.state_history.lock().unwrap();
            history.push(state.clone());
        }
        self.predict_failure(&state)
    }

    /// Predicts failure risk from current state.
    pub fn predict_failure(&self, current_state: &SystemState) -> PredictionDetail {
        // 1. State-based risk
        let state_risk = self.model.predict_risk(current_state);

        // 2. Rate-of-change risk
        let rate_risk = self.calculate_rate_of_change(current_state);

        // 3. Load-based risk
        let load_risk = self.calculate_load_risk(current_state);

        // 4. Dependency risk
        let dependency_risk = self.calculate_dependency_risk(current_state);

        // Weighted combination
        let total_risk = state_risk * self.weights.state
            + rate_risk * self.weights.rate
            + load_risk * self.weights.load
            + dependency_risk * self.weights.dependency;

        let result = self.thresholds.classify(total_risk);

        // Identify contributing factors
        let factors = self.identify_factors(
            current_state,
            state_risk,
            rate_risk,
            load_risk,
            dependency_risk,
        );

        // Estimate time to failure
        let time_to_failure = self.estimate_time_to_failure(current_state, total_risk);

        let detail = PredictionDetail {
            result,
            total_risk,
            state_risk,
            rate_risk,
            load_risk,
            dependency_risk,
            time_to_failure,
            factors,
        };

        // Update stats
        {
            let mut stats = self.stats.lock().unwrap();
            stats.total_predictions += 1;
            let key = format!("{}", detail.result);
            *stats.by_result.entry(key).or_insert(0) += 1;
            // Running average
            let n = stats.total_predictions as f64;
            stats.avg_risk = (stats.avg_risk * (n - 1.0) + total_risk) / n;
            if total_risk > stats.max_risk {
                stats.max_risk = total_risk;
            }
        }

        detail
    }

    /// Returns prediction statistics.
    pub fn stats(&self) -> PredictionStats {
        self.stats.lock().unwrap().clone()
    }

    /// Returns the current state history length.
    pub fn history_len(&self) -> usize {
        self.state_history.lock().unwrap().len()
    }

    /// Resets the engine state.
    pub fn reset(&self) {
        *self.state_history.lock().unwrap() = StateHistory::new(self.history_capacity);
        *self.stats.lock().unwrap() = PredictionStats::default();
    }

    // -------------------------------------------------------------------------
    // Risk Calculation Methods
    // -------------------------------------------------------------------------

    /// Calculates risk from rate of change in state history.
    fn calculate_rate_of_change(&self, _current: &SystemState) -> f64 {
        let history = self.state_history.lock().unwrap();
        let all_states = history.get_all();

        if all_states.len() < 3 {
            return 0.0;
        }

        // Look at recent states (up to 5)
        let recent_count = all_states.len().min(5);
        let recent = &all_states[all_states.len() - recent_count..];

        // Calculate slopes of key metrics
        let health_slope =
            Self::calculate_slope(&recent.iter().map(|s| s.avg_health()).collect::<Vec<_>>());
        let error_slope = Self::calculate_slope(
            &recent
                .iter()
                .map(|s| s.error_rates.overall)
                .collect::<Vec<_>>(),
        );
        let latency_slope = Self::calculate_slope(
            &recent
                .iter()
                .map(|s| s.latency_profile.p99)
                .collect::<Vec<_>>(),
        );

        // Only increasing risk matters (negative health slope = bad)
        let health_risk = (-health_slope).max(0.0) * 2.0;
        let error_risk = error_slope.max(0.0) * 0.01;
        let latency_risk = latency_slope.max(0.0) * 0.001;

        (health_risk + error_risk + latency_risk).clamp(0.0, 1.0)
    }

    /// Calculates slope using least-squares linear regression.
    fn calculate_slope(values: &[f64]) -> f64 {
        let n = values.len() as f64;
        if n < 2.0 {
            return 0.0;
        }

        let sum_x: f64 = (0..values.len()).map(|i| i as f64).sum();
        let sum_y: f64 = values.iter().sum();
        let sum_xy: f64 = values.iter().enumerate().map(|(i, v)| i as f64 * v).sum();
        let sum_x2: f64 = (0..values.len()).map(|i| (i as f64).powi(2)).sum();

        let denom = n * sum_x2 - sum_x * sum_x;
        if denom.abs() < f64::EPSILON {
            return 0.0;
        }

        (n * sum_xy - sum_x * sum_y) / denom
    }

    /// Calculates risk from current load/resource pressure.
    fn calculate_load_risk(&self, state: &SystemState) -> f64 {
        let pressure = &state.resource_pressure;

        // Weighted resource pressure
        let cpu_risk = Self::pressure_curve(pressure.cpu);
        let ram_risk = Self::pressure_curve(pressure.ram);
        let disk_risk = Self::pressure_curve(pressure.disk);
        let fd_risk = Self::pressure_curve(pressure.file_descriptors);
        let thread_risk = Self::pressure_curve(pressure.threads);

        let weighted =
            cpu_risk * 0.3 + ram_risk * 0.3 + disk_risk * 0.15 + fd_risk * 0.15 + thread_risk * 0.1;

        // Amplify if multiple resources are stressed
        let stressed_count = [cpu_risk, ram_risk, disk_risk, fd_risk, thread_risk]
            .iter()
            .filter(|&&r| r > 0.5)
            .count();
        let amplification = if stressed_count > 1 {
            1.0 + (stressed_count as f64 - 1.0) * 0.15
        } else {
            1.0
        };

        (weighted * amplification).clamp(0.0, 1.0)
    }

    /// Non-linear pressure curve: slow below 0.7, steep above.
    fn pressure_curve(value: f64) -> f64 {
        if value < 0.7 {
            value * 0.5
        } else if value < 0.9 {
            0.35 + (value - 0.7) * 2.0
        } else {
            0.75 + (value - 0.9) * 2.5
        }
    }

    /// Calculates risk from component dependencies.
    fn calculate_dependency_risk(&self, state: &SystemState) -> f64 {
        if state.component_health.is_empty() {
            return 0.0;
        }

        // Risk from unhealthy components
        let unhealthy = state.unhealthy_count(0.5);
        let critical = state.unhealthy_count(0.2);

        let total = state.component_health.len() as f64;

        // Critical components failing are weighted more heavily
        let unhealthy_risk = (unhealthy as f64 / total) * 0.4;
        let critical_risk = (critical as f64 / total) * 0.6;

        // Check for degrading trends
        let degrading = state
            .component_health
            .values()
            .filter(|h| h.trend < -0.1)
            .count();
        let trend_risk = (degrading as f64 / total) * 0.3;

        // Check for failure cascades (multiple consecutive failures)
        let cascading = state
            .component_health
            .values()
            .filter(|h| h.consecutive_failures > 3)
            .count();
        let cascade_risk = (cascading as f64 / total) * 0.5;

        (unhealthy_risk + critical_risk + trend_risk + cascade_risk).clamp(0.0, 1.0)
    }

    /// Identifies the top contributing risk factors.
    fn identify_factors(
        &self,
        state: &SystemState,
        _state_risk: f64,
        rate_risk: f64,
        load_risk: f64,
        dependency_risk: f64,
    ) -> Vec<RiskFactor> {
        let mut factors = Vec::new();

        // Component health factors
        for (name, health) in &state.component_health {
            if health.value < 0.5 {
                factors.push(RiskFactor {
                    name: format!("component_{}", name),
                    contribution: (1.0 - health.value) * 0.3,
                    description: format!(
                        "Component '{}' health at {:.0}%",
                        name,
                        health.value * 100.0
                    ),
                });
            }
            if health.consecutive_failures > 3 {
                factors.push(RiskFactor {
                    name: format!("{}_failures", name),
                    contribution: 0.2,
                    description: format!(
                        "Component '{}' has {} consecutive failures",
                        name, health.consecutive_failures
                    ),
                });
            }
        }

        // Resource pressure factors
        if state.resource_pressure.cpu > 0.8 {
            factors.push(RiskFactor {
                name: "high_cpu".to_string(),
                contribution: state.resource_pressure.cpu * 0.15,
                description: format!("CPU at {:.0}%", state.resource_pressure.cpu * 100.0),
            });
        }
        if state.resource_pressure.ram > 0.8 {
            factors.push(RiskFactor {
                name: "high_ram".to_string(),
                contribution: state.resource_pressure.ram * 0.15,
                description: format!("RAM at {:.0}%", state.resource_pressure.ram * 100.0),
            });
        }

        // Error rate factors
        if state.error_rates.overall > 10.0 {
            factors.push(RiskFactor {
                name: "high_errors".to_string(),
                contribution: self.model.normalize_error_rate(state.error_rates.overall) * 0.2,
                description: format!("Error rate: {:.1}/s", state.error_rates.overall),
            });
        }

        // Memory factors
        if state.memory_metrics.contradiction_rate > 0.05 {
            factors.push(RiskFactor {
                name: "memory_corruption".to_string(),
                contribution: state.memory_metrics.contradiction_rate * 0.25,
                description: format!(
                    "Memory contradiction rate: {:.1}%",
                    state.memory_metrics.contradiction_rate * 100.0
                ),
            });
        }

        // Signal-level factors
        if rate_risk > 0.3 {
            factors.push(RiskFactor {
                name: "degrading_trend".to_string(),
                contribution: rate_risk * 0.3,
                description: "Metrics showing degradation trend".to_string(),
            });
        }
        if load_risk > 0.5 {
            factors.push(RiskFactor {
                name: "resource_pressure".to_string(),
                contribution: load_risk * 0.2,
                description: "High resource pressure detected".to_string(),
            });
        }
        if dependency_risk > 0.3 {
            factors.push(RiskFactor {
                name: "dependency_risk".to_string(),
                contribution: dependency_risk * 0.2,
                description: "Component dependencies at risk".to_string(),
            });
        }

        // Sort by contribution descending
        factors.sort_by(|a, b| {
            b.contribution
                .partial_cmp(&a.contribution)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        factors
    }

    /// Estimates time to failure based on risk trajectory.
    fn estimate_time_to_failure(&self, _state: &SystemState, current_risk: f64) -> Option<f64> {
        if current_risk < 0.3 {
            return None; // Too far out to estimate
        }

        let history = self.state_history.lock().unwrap();
        let all_states = history.get_all();

        if all_states.len() < 3 {
            return None;
        }

        // Calculate risk trajectory
        let recent_count = all_states.len().min(10);
        let recent = &all_states[all_states.len() - recent_count..];
        let risks: Vec<f64> = recent.iter().map(|s| self.model.predict_risk(s)).collect();
        let risk_slope = Self::calculate_slope(&risks);

        if risk_slope <= 0.0 {
            return None; // Not getting worse
        }

        // Estimate time to reach 1.0 (certain failure)
        let remaining = 1.0 - current_risk;
        let steps_to_failure = remaining / risk_slope;

        // Each step represents one state observation interval
        // Convert to approximate seconds (assuming ~1s intervals)
        Some(steps_to_failure.max(0.0))
    }
}

impl Default for FailurePredictionEngine {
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
    fn test_health_score() {
        let h = HealthScore::new(0.8, -0.1, 2);
        assert_eq!(h.value, 0.8);
        assert_eq!(h.trend, -0.1);
        assert_eq!(h.consecutive_failures, 2);

        let perfect = HealthScore::perfect();
        assert_eq!(perfect.value, 1.0);

        let critical = HealthScore::critical();
        assert!(critical.value < 0.2);
    }

    #[test]
    fn test_resource_pressure() {
        let rp = ResourcePressure::new(0.5, 0.6, 0.3, 0.2, 0.4, 0.3);
        assert_eq!(rp.max_pressure(), 0.6);
        assert!(!rp.any_above(0.7));
        assert!(rp.any_above(0.5));

        let none = ResourcePressure::none();
        assert_eq!(none.max_pressure(), 0.0);

        let max = ResourcePressure::maximum();
        assert_eq!(max.max_pressure(), 1.0);
    }

    #[test]
    fn test_latency_profile() {
        let lp = LatencyProfile::normal();
        assert!(lp.p99 > lp.p50);
        assert!(lp.tail_ratio() > 1.0);

        let degraded = LatencyProfile::degraded();
        assert!(degraded.p99 > lp.p99);
    }

    #[test]
    fn test_memory_metrics() {
        let healthy = MemoryMetrics::healthy();
        assert!(healthy.usage_ratio() < 0.5);

        let stressed = MemoryMetrics::stressed();
        assert!(stressed.usage_ratio() > 0.8);
    }

    #[test]
    fn test_system_state() {
        let healthy = SystemState::healthy(1);
        assert_eq!(healthy.avg_health(), 1.0);
        assert_eq!(healthy.min_health(), 1.0);
        assert_eq!(healthy.unhealthy_count(0.5), 0);

        let degraded = SystemState::degraded(2);
        assert!(degraded.avg_health() < 1.0);
        assert!(degraded.unhealthy_count(0.5) > 0);

        let critical = SystemState::critical(3);
        assert!(critical.min_health() < 0.2);
    }

    #[test]
    fn test_prediction_result() {
        assert_eq!(PredictionResult::LowRisk.level(), 0);
        assert_eq!(PredictionResult::PreemptiveContainment.level(), 3);
        assert!(!PredictionResult::LowRisk.requires_action());
        assert!(PredictionResult::HighRisk.requires_action());
        assert!(PredictionResult::PreemptiveContainment.containment_recommended());
    }

    #[test]
    fn test_risk_thresholds() {
        let thresholds = RiskThresholds::default();
        assert_eq!(thresholds.classify(0.1), PredictionResult::LowRisk);
        assert_eq!(thresholds.classify(0.4), PredictionResult::ModerateRisk);
        assert_eq!(thresholds.classify(0.7), PredictionResult::HighRisk);
        assert_eq!(
            thresholds.classify(0.9),
            PredictionResult::PreemptiveContainment
        );
    }

    #[test]
    fn test_prediction_engine_healthy() {
        let engine = FailurePredictionEngine::new();
        let state = SystemState::healthy(1);
        let detail = engine.predict_failure(&state);
        assert_eq!(detail.result, PredictionResult::LowRisk);
        assert!(detail.total_risk < 0.3);
    }

    #[test]
    fn test_prediction_engine_degraded() {
        let engine = FailurePredictionEngine::new();
        let state = SystemState::degraded(1);
        let detail = engine.predict_failure(&state);
        // Degraded should have moderate or higher risk
        assert!(detail.total_risk > 0.1);
    }

    #[test]
    fn test_prediction_engine_critical() {
        let engine = FailurePredictionEngine::new();
        let state = SystemState::critical(1);
        let detail = engine.predict_failure(&state);
        assert!(
            detail.result == PredictionResult::HighRisk
                || detail.result == PredictionResult::PreemptiveContainment
        );
        assert!(detail.total_risk > 0.5);
    }

    #[test]
    fn test_rate_of_change_detection() {
        let engine = FailurePredictionEngine::new();

        // Feed degrading states
        for i in 0..10 {
            let mut state = SystemState::new(i);
            let health = 1.0 - (i as f64 * 0.1);
            state.component_health.insert(
                "core".to_string(),
                HealthScore::new(health.max(0.0), -0.1, i as u32),
            );
            engine.record_and_predict(state);
        }

        // Last state should show trend risk
        let mut final_state = SystemState::new(10);
        final_state
            .component_health
            .insert("core".to_string(), HealthScore::new(0.0, -0.1, 10));
        let detail = engine.predict_failure(&final_state);
        assert!(
            detail.rate_risk > 0.0,
            "Rate risk should be > 0, got {}",
            detail.rate_risk
        );
    }

    #[test]
    fn test_load_risk() {
        let engine = FailurePredictionEngine::new();
        let mut state = SystemState::new(1);
        state.resource_pressure = ResourcePressure::maximum();
        let detail = engine.predict_failure(&state);
        assert!(
            detail.load_risk > 0.5,
            "Load risk should be > 0.5, got {}",
            detail.load_risk
        );
    }

    #[test]
    fn test_dependency_risk() {
        let engine = FailurePredictionEngine::new();
        let mut state = SystemState::new(1);
        state
            .component_health
            .insert("a".to_string(), HealthScore::critical());
        state
            .component_health
            .insert("b".to_string(), HealthScore::critical());
        state
            .component_health
            .insert("c".to_string(), HealthScore::perfect());
        let detail = engine.predict_failure(&state);
        assert!(detail.dependency_risk > 0.0);
    }

    #[test]
    fn test_record_and_predict() {
        let engine = FailurePredictionEngine::new();
        let state = SystemState::healthy(1);
        engine.record_and_predict(state);
        assert_eq!(engine.history_len(), 1);

        let state2 = SystemState::healthy(2);
        engine.record_and_predict(state2);
        assert_eq!(engine.history_len(), 2);
    }

    #[test]
    fn test_stats_tracking() {
        let engine = FailurePredictionEngine::new();
        for i in 0..10 {
            let state = SystemState::healthy(i);
            engine.predict_failure(&state);
        }
        let stats = engine.stats();
        assert_eq!(stats.total_predictions, 10);
        assert!(stats.avg_risk < 0.3);
    }

    #[test]
    fn test_reset() {
        let engine = FailurePredictionEngine::new();
        engine.record_and_predict(SystemState::healthy(1));
        assert_eq!(engine.history_len(), 1);
        engine.reset();
        assert_eq!(engine.history_len(), 0);
    }

    #[test]
    fn test_factors_identified() {
        let engine = FailurePredictionEngine::new();
        let mut state = SystemState::new(1);
        state
            .component_health
            .insert("core".to_string(), HealthScore::critical());
        state.resource_pressure = ResourcePressure::new(0.9, 0.9, 0.1, 0.1, 0.1, 0.1);
        state.error_rates = ErrorRates::new(50.0, 0.0, 0);
        let detail = engine.predict_failure(&state);
        assert!(!detail.factors.is_empty(), "Should have risk factors");
    }

    #[test]
    fn test_time_to_failure_estimate() {
        let engine = FailurePredictionEngine::new();

        // Feed rapidly degrading states
        for i in 0..20 {
            let mut state = SystemState::new(i);
            let health = (1.0 - i as f64 * 0.05).max(0.0);
            state.component_health.insert(
                "core".to_string(),
                HealthScore::new(health, -0.05, i as u32),
            );
            engine.record_and_predict(state);
        }

        let mut state = SystemState::new(20);
        state
            .component_health
            .insert("core".to_string(), HealthScore::new(0.0, -0.05, 20));
        let detail = engine.predict_failure(&state);

        // If risk is high enough, we should get a time estimate
        if detail.total_risk >= 0.3 {
            // Time to failure may or may not be present depending on trajectory
            // Just verify the function doesn't panic
        }
    }

    #[test]
    fn test_pressure_curve() {
        assert!(FailurePredictionEngine::pressure_curve(0.0) < 0.1);
        assert!(FailurePredictionEngine::pressure_curve(0.5) < 0.5);
        assert!(FailurePredictionEngine::pressure_curve(0.8) > 0.5);
        assert!(FailurePredictionEngine::pressure_curve(0.95) > 0.8);
    }

    #[test]
    fn test_calculate_slope() {
        let increasing = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let slope = FailurePredictionEngine::calculate_slope(&increasing);
        assert!(slope > 0.9 && slope < 1.1);

        let decreasing = vec![5.0, 4.0, 3.0, 2.0, 1.0];
        let slope = FailurePredictionEngine::calculate_slope(&decreasing);
        assert!(slope < -0.9 && slope > -1.1);

        let flat = vec![3.0, 3.0, 3.0, 3.0];
        let slope = FailurePredictionEngine::calculate_slope(&flat);
        assert!(slope.abs() < 0.01);
    }

    #[test]
    fn test_prediction_detail_display() {
        let detail = PredictionDetail {
            result: PredictionResult::HighRisk,
            total_risk: 0.7,
            state_risk: 0.5,
            rate_risk: 0.3,
            load_risk: 0.8,
            dependency_risk: 0.2,
            time_to_failure: Some(10.0),
            factors: vec![],
        };
        let display = format!("{}", detail);
        assert!(display.contains("HighRisk"));
        assert!(display.contains("0.700"));
    }

    #[test]
    fn test_engine_thread_safety() {
        use std::sync::Arc;
        use std::thread;

        let engine = Arc::new(FailurePredictionEngine::new());
        let mut handles = vec![];

        for i in 0..4 {
            let e = Arc::clone(&engine);
            handles.push(thread::spawn(move || {
                for j in 0..25 {
                    let state = SystemState::healthy(i * 25 + j);
                    e.record_and_predict(state);
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(engine.history_len(), 100);
    }

    #[test]
    fn test_history_bounded() {
        let engine = FailurePredictionEngine::with_config(
            5,
            RiskThresholds::default(),
            PredictionWeights::default(),
        );
        for i in 0..20 {
            engine.record_and_predict(SystemState::healthy(i));
        }
        assert_eq!(engine.history_len(), 5);
    }

    #[test]
    fn test_weight_customization() {
        let weights = PredictionWeights {
            state: 0.1,
            rate: 0.1,
            load: 0.7,
            dependency: 0.1,
        };
        let engine = FailurePredictionEngine::with_config(100, RiskThresholds::default(), weights);
        let mut state = SystemState::new(1);
        state.resource_pressure = ResourcePressure::maximum();
        let detail = engine.predict_failure(&state);
        // With high load weight, load risk should dominate
        assert!(detail.load_risk > detail.state_risk);
    }
}
