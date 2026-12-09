//! Statistical Anomaly Detection
//!
//! Implements multiple detectors with ensemble voting to prevent false alarms.
//! Each detector specializes in different types of anomalies, and the ensemble
//! combines their votes for robust detection.
//!
//! # Detectors
//!
//! - **EWMA**: Exponentially Weighted Moving Average for gradual degradation
//! - **CUSUM**: Cumulative Sum for small persistent shifts
//! - **MAD**: Median Absolute Deviation for robust outlier detection
//! - **ChangePoint**: For sudden behavioral changes
//! - **TailAnalysis**: For tail latency spikes
//! - **RateOfChange**: For rapid metric changes
//!
//! # Design Principles
//!
//! - **Multiple Detectors**: Different detectors catch different anomaly types
//! - **Ensemble Voting**: Requires multiple detectors to agree
//! - **Bounded Memory**: All detectors use fixed-size windows
//! - **Thread-safe**: Safe for concurrent access from multiple threads
//! - **No unsafe**: Enforced by `#[forbid(unsafe_code)]`

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::fmt;
use std::sync::Mutex;

// =============================================================================
// Anomaly Score
// =============================================================================

/// Score produced by a detector.
#[derive(Debug, Clone)]
pub struct AnomalyScore {
    /// Anomaly score (0.0 = normal, >1.0 = anomaly).
    pub score: f64,
    /// Confidence in the score (0.0 - 1.0).
    pub confidence: f64,
    /// Type of detector that produced this score.
    pub detector_type: String,
}

impl AnomalyScore {
    /// Creates a new anomaly score.
    pub fn new(score: f64, confidence: f64, detector_type: impl Into<String>) -> Self {
        Self {
            score: score.clamp(0.0, f64::MAX),
            confidence: confidence.clamp(0.0, 1.0),
            detector_type: detector_type.into(),
        }
    }

    /// Returns true if this score indicates an anomaly.
    pub fn is_anomaly(&self, threshold: f64) -> bool {
        self.score > threshold
    }
}

impl fmt::Display for AnomalyScore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] score={:.3} confidence={:.3}",
            self.detector_type, self.score, self.confidence
        )
    }
}

// =============================================================================
// Detector Trait
// =============================================================================

/// Trait for all anomaly detectors.
pub trait Detector: Send + Sync {
    /// Detects anomalies in a telemetry point.
    fn detect(&self, value: f64) -> AnomalyScore;

    /// Returns the confidence level of this detector.
    fn confidence(&self) -> f64;

    /// Returns the name of this detector.
    fn name(&self) -> &str;

    /// Resets the detector state.
    fn reset(&self);
}

// =============================================================================
// EWMA Detector
// =============================================================================

/// Exponentially Weighted Moving Average detector.
///
/// Detects gradual degradation by tracking moving average.
/// Good for detecting slow drifts in metrics.
pub struct EwmaDetector {
    /// Smoothing factor (0.0 - 1.0).
    alpha: f64,
    /// Current EWMA value.
    ewma: Mutex<f64>,
    /// Threshold for anomaly detection.
    threshold: f64,
    /// Whether EWMA has been initialized.
    initialized: Mutex<bool>,
}

impl EwmaDetector {
    /// Creates a new EWMA detector.
    pub fn new(alpha: f64, threshold: f64) -> Self {
        Self {
            alpha: alpha.clamp(0.01, 0.99),
            ewma: Mutex::new(0.0),
            threshold,
            initialized: Mutex::new(false),
        }
    }

    /// Creates an EWMA detector with recommended defaults.
    pub fn default_recommended() -> Self {
        Self::new(0.3, 2.0)
    }
}

impl Detector for EwmaDetector {
    fn detect(&self, value: f64) -> AnomalyScore {
        let mut ewma = self.ewma.lock().unwrap();
        let mut initialized = self.initialized.lock().unwrap();

        let new_ewma = if !*initialized {
            value
        } else {
            self.alpha * value + (1.0 - self.alpha) * *ewma
        };

        let deviation = if *initialized {
            (value - new_ewma).abs()
        } else {
            0.0
        };

        let score = if self.threshold > 0.0 {
            deviation / self.threshold
        } else {
            0.0
        };

        *ewma = new_ewma;
        *initialized = true;

        AnomalyScore::new(score, self.confidence(), "EWMA")
    }

    fn confidence(&self) -> f64 {
        0.8
    }

    fn name(&self) -> &str {
        "EWMA"
    }

    fn reset(&self) {
        *self.ewma.lock().unwrap() = 0.0;
        *self.initialized.lock().unwrap() = false;
    }
}

// =============================================================================
// CUSUM Detector
// =============================================================================

/// Cumulative Sum detector.
///
/// Detects small persistent shifts in the mean.
/// Good for detecting gradual changes that EWMA might miss.
pub struct CusumDetector {
    /// Allowance (slack) parameter.
    k: f64,
    /// Decision threshold.
    h: f64,
    /// Current CUSUM statistic.
    cusum_pos: Mutex<f64>,
    /// Target mean.
    target_mean: f64,
}

impl CusumDetector {
    /// Creates a new CUSUM detector.
    pub fn new(k: f64, h: f64, target_mean: f64) -> Self {
        Self {
            k,
            h,
            cusum_pos: Mutex::new(0.0),
            target_mean,
        }
    }

    /// Creates a CUSUM detector with recommended defaults.
    pub fn default_recommended() -> Self {
        Self::new(0.5, 5.0, 0.0)
    }
}

impl Detector for CusumDetector {
    fn detect(&self, value: f64) -> AnomalyScore {
        let mut cusum_pos = self.cusum_pos.lock().unwrap();
        let deviation = value - self.target_mean;
        let new_cusum = (*cusum_pos + deviation - self.k).max(0.0);
        *cusum_pos = new_cusum;

        let score = new_cusum / self.h;

        AnomalyScore::new(score, self.confidence(), "CUSUM")
    }

    fn confidence(&self) -> f64 {
        0.85
    }

    fn name(&self) -> &str {
        "CUSUM"
    }

    fn reset(&self) {
        *self.cusum_pos.lock().unwrap() = 0.0;
    }
}

// =============================================================================
// MAD Detector
// =============================================================================

/// Median Absolute Deviation detector.
///
/// Robust outlier detection using median-based statistics.
/// Less sensitive to outliers than mean-based methods.
pub struct MadDetector {
    /// Window of recent values.
    window: Mutex<VecDeque<f64>>,
    /// Window size.
    window_size: usize,
    #[allow(dead_code)]
    /// Threshold multiplier.
    threshold: f64,
}

impl MadDetector {
    /// Creates a new MAD detector.
    pub fn new(window_size: usize, threshold: f64) -> Self {
        Self {
            window: Mutex::new(VecDeque::with_capacity(window_size)),
            window_size,
            threshold,
        }
    }

    /// Creates a MAD detector with recommended defaults.
    pub fn default_recommended() -> Self {
        Self::new(100, 3.0)
    }

    /// Calculates the median of a sorted slice.
    fn median(sorted: &[f64]) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 0 {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        } else {
            sorted[mid]
        }
    }

    /// Calculates the MAD (Median Absolute Deviation).
    fn calculate_mad(window: &VecDeque<f64>) -> f64 {
        if window.len() < 2 {
            return 0.0;
        }

        let mut sorted: Vec<f64> = window.iter().cloned().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let median = Self::median(&sorted);

        let mut deviations: Vec<f64> = window.iter().map(|v| (v - median).abs()).collect();
        deviations.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        Self::median(&deviations)
    }
}

impl Detector for MadDetector {
    fn detect(&self, value: f64) -> AnomalyScore {
        let mut window = self.window.lock().unwrap();

        if window.len() >= self.window_size {
            window.pop_front();
        }
        window.push_back(value);

        if window.len() < 10 {
            return AnomalyScore::new(0.0, 0.3, "MAD");
        }

        let mad = Self::calculate_mad(&window);
        let mut sorted: Vec<f64> = window.iter().cloned().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = Self::median(&sorted);

        let deviation = (value - median).abs();
        let score = if mad > 0.0 {
            deviation / (mad * 1.4826)
        } else {
            0.0
        };

        // Compute confidence inline to avoid re-locking the window Mutex
        let conf = if window.len() < self.window_size / 2 {
            0.5
        } else {
            0.9
        };

        AnomalyScore::new(score, conf, "MAD")
    }

    fn confidence(&self) -> f64 {
        let window = self.window.lock().unwrap();
        if window.len() < self.window_size / 2 {
            0.5
        } else {
            0.9
        }
    }

    fn name(&self) -> &str {
        "MAD"
    }

    fn reset(&self) {
        self.window.lock().unwrap().clear();
    }
}

// =============================================================================
// Change Point Detector
// =============================================================================

/// Change Point detector.
///
/// Detects sudden behavioral changes using window comparison.
/// Good for detecting abrupt shifts in metric behavior.
pub struct ChangePointDetector {
    /// Size of the comparison windows.
    window_size: usize,
    /// Previous window values.
    previous_window: Mutex<VecDeque<f64>>,
    /// Current window values.
    current_window: Mutex<VecDeque<f64>>,
    /// Threshold for change detection.
    threshold: f64,
}

impl ChangePointDetector {
    /// Creates a new change point detector.
    pub fn new(window_size: usize, threshold: f64) -> Self {
        Self {
            window_size,
            previous_window: Mutex::new(VecDeque::with_capacity(window_size)),
            current_window: Mutex::new(VecDeque::with_capacity(window_size)),
            threshold,
        }
    }

    /// Creates a change point detector with recommended defaults.
    pub fn default_recommended() -> Self {
        Self::new(50, 2.0)
    }

    /// Calculates the mean of a window.
    fn window_mean(window: &VecDeque<f64>) -> f64 {
        if window.is_empty() {
            return 0.0;
        }
        window.iter().sum::<f64>() / window.len() as f64
    }

    /// Calculates the variance of a window.
    fn window_variance(window: &VecDeque<f64>) -> f64 {
        if window.len() < 2 {
            return 0.0;
        }
        let mean = Self::window_mean(window);
        let sum_sq_diff: f64 = window.iter().map(|v| (v - mean).powi(2)).sum();
        sum_sq_diff / (window.len() - 1) as f64
    }
}

impl Detector for ChangePointDetector {
    fn detect(&self, value: f64) -> AnomalyScore {
        let mut current = self.current_window.lock().unwrap();
        let mut previous = self.previous_window.lock().unwrap();

        if current.len() >= self.window_size {
            *previous = current.clone();
            current.clear();
        }
        current.push_back(value);

        if previous.len() < self.window_size / 2 || current.len() < self.window_size / 2 {
            return AnomalyScore::new(0.0, 0.3, "ChangePoint");
        }

        let prev_mean = Self::window_mean(&previous);
        let curr_mean = Self::window_mean(&current);
        let prev_var = Self::window_variance(&previous);
        let curr_var = Self::window_variance(&current);

        let pooled_std = ((prev_var + curr_var) / 2.0).sqrt();
        let mean_shift = if pooled_std > 0.0 {
            (curr_mean - prev_mean).abs() / pooled_std
        } else {
            0.0
        };

        let var_ratio = if prev_var > 0.0 {
            curr_var / prev_var
        } else {
            1.0
        };
        let var_change = (var_ratio - 1.0).abs();

        let score = (mean_shift + var_change) / self.threshold;

        AnomalyScore::new(score, self.confidence(), "ChangePoint")
    }

    fn confidence(&self) -> f64 {
        0.75
    }

    fn name(&self) -> &str {
        "ChangePoint"
    }

    fn reset(&self) {
        self.previous_window.lock().unwrap().clear();
        self.current_window.lock().unwrap().clear();
    }
}

// =============================================================================
// Tail Analysis Detector
// =============================================================================

/// Tail Analysis detector.
///
/// Detects tail latency spikes by monitoring percentile behavior.
/// Good for detecting intermittent performance issues.
pub struct TailAnalysisDetector {
    /// Window of recent values.
    window: Mutex<VecDeque<f64>>,
    /// Window size.
    window_size: usize,
    /// Baseline p99 value.
    baseline_p99: Mutex<f64>,
    #[allow(dead_code)]
    /// Threshold for spike detection.
    threshold: f64,
}

impl TailAnalysisDetector {
    /// Creates a new tail analysis detector.
    pub fn new(window_size: usize, threshold: f64) -> Self {
        Self {
            window: Mutex::new(VecDeque::with_capacity(window_size)),
            window_size,
            baseline_p99: Mutex::new(0.0),
            threshold,
        }
    }

    /// Creates a tail analysis detector with recommended defaults.
    pub fn default_recommended() -> Self {
        Self::new(200, 3.0)
    }

    /// Calculates the p99 percentile.
    fn calculate_p99(window: &VecDeque<f64>) -> f64 {
        if window.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<f64> = window.iter().cloned().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = (sorted.len() as f64 * 0.99) as usize;
        sorted[idx.min(sorted.len() - 1)]
    }
}

impl Detector for TailAnalysisDetector {
    fn detect(&self, value: f64) -> AnomalyScore {
        let mut window = self.window.lock().unwrap();

        if window.len() >= self.window_size {
            window.pop_front();
        }
        window.push_back(value);

        if window.len() < 20 {
            return AnomalyScore::new(0.0, 0.3, "TailAnalysis");
        }

        let current_p99 = Self::calculate_p99(&window);

        let baseline = {
            let baseline = self.baseline_p99.lock().unwrap();
            if *baseline > 0.0 {
                *baseline
            } else {
                drop(baseline);
                let mut b = self.baseline_p99.lock().unwrap();
                *b = current_p99;
                current_p99
            }
        };

        let score = if baseline > 0.0 {
            value / baseline
        } else {
            0.0
        };

        AnomalyScore::new(score, self.confidence(), "TailAnalysis")
    }

    fn confidence(&self) -> f64 {
        0.85
    }

    fn name(&self) -> &str {
        "TailAnalysis"
    }

    fn reset(&self) {
        self.window.lock().unwrap().clear();
        *self.baseline_p99.lock().unwrap() = 0.0;
    }
}

// =============================================================================
// Rate of Change Detector
// =============================================================================

/// Rate of Change detector.
///
/// Detects rapid changes in metric values.
/// Good for detecting sudden spikes or drops.
pub struct RateOfChangeDetector {
    /// Previous value.
    previous_value: Mutex<f64>,
    /// Whether we have a previous value.
    has_previous: Mutex<bool>,
    /// Threshold for rate of change.
    threshold: f64,
}

impl RateOfChangeDetector {
    /// Creates a new rate of change detector.
    pub fn new(threshold: f64) -> Self {
        Self {
            previous_value: Mutex::new(0.0),
            has_previous: Mutex::new(false),
            threshold,
        }
    }

    /// Creates a rate of change detector with recommended defaults.
    pub fn default_recommended() -> Self {
        Self::new(2.0)
    }
}

impl Detector for RateOfChangeDetector {
    fn detect(&self, value: f64) -> AnomalyScore {
        let mut has_prev = self.has_previous.lock().unwrap();
        let mut prev_val = self.previous_value.lock().unwrap();

        if !*has_prev {
            *prev_val = value;
            *has_prev = true;
            return AnomalyScore::new(0.0, 0.3, "RateOfChange");
        }

        let change = (value - *prev_val).abs();
        let score = change / self.threshold;

        *prev_val = value;

        AnomalyScore::new(score, self.confidence(), "RateOfChange")
    }

    fn confidence(&self) -> f64 {
        0.7
    }

    fn name(&self) -> &str {
        "RateOfChange"
    }

    fn reset(&self) {
        *self.previous_value.lock().unwrap() = 0.0;
        *self.has_previous.lock().unwrap() = false;
    }
}

// =============================================================================
// Detection Result
// =============================================================================

/// Result of ensemble detection.
#[derive(Debug, Clone)]
pub struct DetectionResult {
    /// Whether an anomaly was detected.
    pub is_anomaly: bool,
    /// Weighted anomaly score.
    pub score: f64,
    /// Number of detectors that voted for anomaly.
    pub votes: usize,
    /// Total number of detectors.
    pub total_detectors: usize,
    /// Individual detector scores.
    pub detector_scores: Vec<AnomalyScore>,
}

impl DetectionResult {
    /// Returns the vote ratio (votes / total).
    pub fn vote_ratio(&self) -> f64 {
        if self.total_detectors == 0 {
            0.0
        } else {
            self.votes as f64 / self.total_detectors as f64
        }
    }

    /// Returns the confidence-weighted score.
    pub fn confidence_weighted_score(&self) -> f64 {
        if self.detector_scores.is_empty() {
            return 0.0;
        }
        let total_confidence: f64 = self.detector_scores.iter().map(|s| s.confidence).sum();
        let weighted_sum: f64 = self
            .detector_scores
            .iter()
            .map(|s| s.score * s.confidence)
            .sum();
        if total_confidence > 0.0 {
            weighted_sum / total_confidence
        } else {
            0.0
        }
    }
}

impl fmt::Display for DetectionResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DetectionResult(anomaly={}, score={:.3}, votes={}/{}, confidence_weighted={:.3})",
            self.is_anomaly,
            self.score,
            self.votes,
            self.total_detectors,
            self.confidence_weighted_score()
        )
    }
}

// =============================================================================
// Anomaly Detector Ensemble
// =============================================================================

/// Configuration for the anomaly detector ensemble.
#[derive(Debug, Clone)]
pub struct EnsembleConfig {
    /// Threshold for individual detectors.
    pub detector_threshold: f64,
    /// Minimum votes required to declare anomaly.
    pub min_votes: usize,
    /// Weight for each detector type.
    pub detector_weights: Vec<(String, f64)>,
}

impl Default for EnsembleConfig {
    fn default() -> Self {
        Self {
            detector_threshold: 1.5,
            min_votes: 2,
            detector_weights: vec![
                ("EWMA".to_string(), 1.0),
                ("CUSUM".to_string(), 1.2),
                ("MAD".to_string(), 1.5),
                ("ChangePoint".to_string(), 1.3),
                ("TailAnalysis".to_string(), 1.1),
                ("RateOfChange".to_string(), 1.0),
            ],
        }
    }
}

/// Ensemble of anomaly detectors with voting.
pub struct AnomalyDetectorEnsemble {
    /// Active detectors.
    detectors: Vec<Box<dyn Detector>>,
    /// Weights for each detector.
    ensemble_weights: Vec<f64>,
    /// Threshold for individual detectors.
    threshold: f64,
    /// Minimum votes required.
    min_votes: usize,
    /// Detection history.
    history: Mutex<Vec<DetectionResult>>,
}

impl AnomalyDetectorEnsemble {
    /// Creates a new ensemble with default detectors.
    pub fn new() -> Self {
        Self::with_config(EnsembleConfig::default())
    }

    /// Creates an ensemble with the given configuration.
    pub fn with_config(config: EnsembleConfig) -> Self {
        let mut detectors: Vec<Box<dyn Detector>> = Vec::new();
        let mut weights: Vec<f64> = Vec::new();

        detectors.push(Box::new(EwmaDetector::default_recommended()));
        detectors.push(Box::new(CusumDetector::default_recommended()));
        detectors.push(Box::new(MadDetector::default_recommended()));
        detectors.push(Box::new(ChangePointDetector::default_recommended()));
        detectors.push(Box::new(TailAnalysisDetector::default_recommended()));
        detectors.push(Box::new(RateOfChangeDetector::default_recommended()));

        for &(_, weight) in &config.detector_weights {
            weights.push(weight);
        }

        while weights.len() < detectors.len() {
            weights.push(1.0);
        }

        Self {
            detectors,
            ensemble_weights: weights,
            threshold: config.detector_threshold,
            min_votes: config.min_votes,
            history: Mutex::new(Vec::new()),
        }
    }

    /// Creates an ensemble with custom detectors.
    pub fn with_detectors(
        detectors: Vec<Box<dyn Detector>>,
        weights: Vec<f64>,
        threshold: f64,
        min_votes: usize,
    ) -> Self {
        Self {
            detectors,
            ensemble_weights: weights,
            threshold,
            min_votes,
            history: Mutex::new(Vec::new()),
        }
    }

    /// Detects anomalies using ensemble voting.
    pub fn detect_anomaly(&self, value: f64) -> DetectionResult {
        let mut votes = 0;
        let mut total_weighted_score = 0.0;
        let mut total_weight = 0.0;
        let mut detector_scores = Vec::new();

        for (detector, weight) in self.detectors.iter().zip(&self.ensemble_weights) {
            let score = detector.detect(value);
            if score.score > self.threshold {
                votes += 1;
            }
            total_weighted_score += score.score * weight;
            total_weight += weight;
            detector_scores.push(score);
        }

        let weighted_avg = if total_weight > 0.0 {
            total_weighted_score / total_weight
        } else {
            0.0
        };

        let is_anomaly = votes >= self.min_votes && weighted_avg > self.threshold;

        let result = DetectionResult {
            is_anomaly,
            score: weighted_avg,
            votes,
            total_detectors: self.detectors.len(),
            detector_scores,
        };

        if let Ok(mut history) = self.history.lock() {
            history.push(result.clone());
            if history.len() > 10000 {
                history.drain(0..5000);
            }
        }

        result
    }

    /// Returns the number of detectors.
    pub fn detector_count(&self) -> usize {
        self.detectors.len()
    }

    /// Returns detector names.
    pub fn detector_names(&self) -> Vec<&str> {
        self.detectors.iter().map(|d| d.name()).collect()
    }

    /// Returns detection history.
    pub fn history(&self) -> Vec<DetectionResult> {
        self.history.lock().map(|h| h.clone()).unwrap_or_default()
    }

    /// Calculates false positive rate from history (assuming first N points are normal).
    pub fn false_positive_rate(&self, normal_count: usize) -> f64 {
        let history = match self.history.lock() {
            Ok(h) => h,
            Err(_) => return 0.0,
        };
        if history.len() < normal_count || normal_count == 0 {
            return 0.0;
        }

        let false_positives = history[0..normal_count]
            .iter()
            .filter(|r| r.is_anomaly)
            .count();

        false_positives as f64 / normal_count as f64
    }
}

impl Default for AnomalyDetectorEnsemble {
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
    fn test_anomaly_score() {
        let score = AnomalyScore::new(2.5, 0.9, "Test");
        assert!(score.is_anomaly(1.0));
        assert!(!score.is_anomaly(3.0));
        assert_eq!(score.confidence, 0.9);
    }

    #[test]
    fn test_ewma_detector_normal() {
        let detector = EwmaDetector::default_recommended();
        let mut last_score = 0.0;
        for i in 0..100 {
            last_score = detector.detect(10.0 + (i as f64 % 5.0) * 0.1).score;
        }
        assert!(last_score < 2.0);
    }

    #[test]
    fn test_ewma_detector_anomaly() {
        let detector = EwmaDetector::default_recommended();
        for _ in 0..50 {
            detector.detect(10.0);
        }
        let score = detector.detect(100.0);
        assert!(score.score > 1.0);
    }

    #[test]
    fn test_cusum_detector() {
        let detector = CusumDetector::default_recommended();
        for _ in 0..50 {
            let score = detector.detect(0.0);
            assert!(score.score < 1.0);
        }
        let mut anomaly_detected = false;
        for _ in 0..20 {
            let score = detector.detect(2.0);
            if score.score > 1.0 {
                anomaly_detected = true;
                break;
            }
        }
        assert!(anomaly_detected);
    }

    #[test]
    fn test_mad_detector() {
        let detector = MadDetector::default_recommended();
        for i in 0..100 {
            detector.detect(10.0 + (i as f64 % 10.0) * 0.1);
        }
        let score = detector.detect(100.0);
        assert!(score.score > 1.0);
    }

    #[test]
    fn test_change_point_detector() {
        let detector = ChangePointDetector::default_recommended();
        // Fill first window with noisy data around 10.0
        for i in 0..50 {
            detector.detect(10.0 + (i as f64 % 3.0) * 0.5);
        }
        // Fill second window with noisy data around 10.0
        for i in 0..50 {
            detector.detect(10.0 + (i as f64 % 3.0) * 0.5);
        }
        // Now shift to a very different distribution around 100.0
        for i in 0..30 {
            detector.detect(100.0 + (i as f64 % 3.0) * 0.5);
        }
        // The previous window has mean~10, current has mean~100
        let score = detector.detect(100.0);
        assert!(
            score.score > 0.0,
            "Expected change point detected, got score={}",
            score.score
        );
    }

    #[test]
    fn test_tail_analysis_detector() {
        let detector = TailAnalysisDetector::default_recommended();
        for i in 0..100 {
            detector.detect(i as f64 * 0.1);
        }
        let score = detector.detect(100.0);
        assert!(score.score > 1.0);
    }

    #[test]
    fn test_rate_of_change_detector() {
        let detector = RateOfChangeDetector::default_recommended();
        let score1 = detector.detect(10.0);
        assert_eq!(score1.score, 0.0);

        let score2 = detector.detect(10.5);
        assert!(score2.score < 1.0);

        let score3 = detector.detect(50.0);
        assert!(score3.score > 1.0);
    }

    #[test]
    fn test_ensemble_normal_data() {
        let ensemble = AnomalyDetectorEnsemble::new();
        for i in 0..200 {
            ensemble.detect_anomaly(10.0 + (i as f64 % 10.0) * 0.1);
        }
    }

    #[test]
    fn test_ensemble_anomaly_detection() {
        let ensemble = AnomalyDetectorEnsemble::new();
        for _ in 0..100 {
            ensemble.detect_anomaly(10.0);
        }
        let result = ensemble.detect_anomaly(100.0);
        assert!(result.score > 1.0);
    }

    #[test]
    fn test_detection_result() {
        let result = DetectionResult {
            is_anomaly: true,
            score: 2.5,
            votes: 4,
            total_detectors: 6,
            detector_scores: vec![],
        };
        assert_eq!(result.vote_ratio(), 4.0 / 6.0);
    }

    #[test]
    fn test_ensemble_detector_count() {
        let ensemble = AnomalyDetectorEnsemble::new();
        assert_eq!(ensemble.detector_count(), 6);
        assert_eq!(ensemble.detector_names().len(), 6);
    }

    #[test]
    fn test_detector_reset() {
        let detector = EwmaDetector::default_recommended();
        for _ in 0..50 {
            detector.detect(10.0);
        }
        detector.reset();
        let score = detector.detect(10.0);
        assert_eq!(score.score, 0.0);
    }

    #[test]
    fn test_false_positive_rate() {
        let ensemble = AnomalyDetectorEnsemble::new();
        for _ in 0..100 {
            ensemble.detect_anomaly(10.0);
        }
        let fpr = ensemble.false_positive_rate(100);
        assert!(fpr < 0.1);
    }

    #[test]
    fn test_confidence_weighted_score() {
        let result = DetectionResult {
            is_anomaly: true,
            score: 2.0,
            votes: 3,
            total_detectors: 6,
            detector_scores: vec![
                AnomalyScore::new(2.0, 0.8, "EWMA"),
                AnomalyScore::new(3.0, 0.9, "CUSUM"),
                AnomalyScore::new(0.5, 0.7, "MAD"),
            ],
        };
        let cws = result.confidence_weighted_score();
        assert!(cws > 0.0);
        assert!(cws < 5.0);
    }

    #[test]
    fn test_detector_thread_safety() {
        use std::sync::Arc;
        use std::thread;

        let ensemble = Arc::new(AnomalyDetectorEnsemble::new());
        let mut handles = vec![];

        for _ in 0..4 {
            let e = Arc::clone(&ensemble);
            handles.push(thread::spawn(move || {
                for i in 0..50 {
                    e.detect_anomaly(10.0 + (i as f64 % 5.0));
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        let history = ensemble.history();
        assert_eq!(history.len(), 200);
    }
}
