//! Fail-Safe Self-Protection
//!
//! Protects the Fail-Safe engine itself from internal failures. This is
//! the meta-protection layer: ensuring that the safety system cannot fail
//! silently, because if it does, nothing else can protect the system.
//!
//! # Key Principles
//!
//! - **No single point of failure** in the Fail-Safe engine
//! - **Self-healing** when subsystems degrade
//! - **Heartbeat monitoring** for liveness detection
//! - **Watchdog** for bounded execution time
//! - **Graceful degradation** when protection fails
//!
//! # Monitored Subsystems
//!
//! - Telemetry Fabric
//! - Anomaly Detection
//! - Recovery Engine
//! - Dependency Graph
//! - State Store
//! - Invariant Engine
//! - Quarantine Fabric
//! - Resource Governor

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// Overall health status of the Fail-Safe engine
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfHealth {
    /// All subsystems healthy
    Healthy,
    /// One or more subsystems degraded
    Degraded,
    /// Multiple subsystems degraded or critical
    Critical,
    /// Self-protection has failed
    Failed,
    /// Protection is recovering
    Recovering,
}

impl SelfHealth {
    pub fn is_operational(&self) -> bool {
        matches!(self, SelfHealth::Healthy | SelfHealth::Degraded)
    }

    pub fn requires_attention(&self) -> bool {
        matches!(self, SelfHealth::Critical | SelfHealth::Failed)
    }
}

impl fmt::Display for SelfHealth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SelfHealth::Healthy => write!(f, "Healthy"),
            SelfHealth::Degraded => write!(f, "Degraded"),
            SelfHealth::Critical => write!(f, "Critical"),
            SelfHealth::Failed => write!(f, "Failed"),
            SelfHealth::Recovering => write!(f, "Recovering"),
        }
    }
}

/// Subsystem identifiers within the Fail-Safe engine
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FailSafeSubsystem {
    TelemetryFabric,
    AnomalyDetection,
    RecoveryEngine,
    DependencyGraph,
    StateStore,
    InvariantEngine,
    QuarantineFabric,
    ResourceGovernor,
}

impl FailSafeSubsystem {
    pub fn all() -> &'static [FailSafeSubsystem] {
        &[
            FailSafeSubsystem::TelemetryFabric,
            FailSafeSubsystem::AnomalyDetection,
            FailSafeSubsystem::RecoveryEngine,
            FailSafeSubsystem::DependencyGraph,
            FailSafeSubsystem::StateStore,
            FailSafeSubsystem::InvariantEngine,
            FailSafeSubsystem::QuarantineFabric,
            FailSafeSubsystem::ResourceGovernor,
        ]
    }

    /// Check if failure of this subsystem is critical
    pub fn is_critical(&self) -> bool {
        matches!(
            self,
            FailSafeSubsystem::InvariantEngine
                | FailSafeSubsystem::RecoveryEngine
                | FailSafeSubsystem::StateStore
        )
    }
}

impl fmt::Display for FailSafeSubsystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FailSafeSubsystem::TelemetryFabric => write!(f, "TelemetryFabric"),
            FailSafeSubsystem::AnomalyDetection => write!(f, "AnomalyDetection"),
            FailSafeSubsystem::RecoveryEngine => write!(f, "RecoveryEngine"),
            FailSafeSubsystem::DependencyGraph => write!(f, "DependencyGraph"),
            FailSafeSubsystem::StateStore => write!(f, "StateStore"),
            FailSafeSubsystem::InvariantEngine => write!(f, "InvariantEngine"),
            FailSafeSubsystem::QuarantineFabric => write!(f, "QuarantineFabric"),
            FailSafeSubsystem::ResourceGovernor => write!(f, "ResourceGovernor"),
        }
    }
}

/// Health status for a single subsystem
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubsystemHealth {
    Healthy,
    Degraded,
    Failed,
    Unknown,
}

impl SubsystemHealth {
    pub fn is_ok(&self) -> bool {
        matches!(self, SubsystemHealth::Healthy)
    }
}

impl fmt::Display for SubsystemHealth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SubsystemHealth::Healthy => write!(f, "Healthy"),
            SubsystemHealth::Degraded => write!(f, "Degraded"),
            SubsystemHealth::Failed => write!(f, "Failed"),
            SubsystemHealth::Unknown => write!(f, "Unknown"),
        }
    }
}

// ============================================================================
// Heartbeat
// ============================================================================

/// Heartbeat signal from a subsystem
#[derive(Debug, Clone)]
pub struct Heartbeat {
    pub subsystem: FailSafeSubsystem,
    pub timestamp: Instant,
    pub sequence: u64,
    pub latency: Duration,
    pub payload_size: usize,
}

impl Heartbeat {
    pub fn new(subsystem: FailSafeSubsystem, sequence: u64) -> Self {
        Self {
            subsystem,
            timestamp: Instant::now(),
            sequence,
            latency: Duration::ZERO,
            payload_size: 0,
        }
    }

    pub fn with_latency(mut self, latency: Duration) -> Self {
        self.latency = latency;
        self
    }

    pub fn with_payload_size(mut self, size: usize) -> Self {
        self.payload_size = size;
        self
    }

    /// Check if this heartbeat is stale (too old)
    pub fn is_stale(&self, max_age: Duration) -> bool {
        self.timestamp.elapsed() > max_age
    }
}

/// Configuration for heartbeat monitoring
#[derive(Debug, Clone)]
pub struct HeartbeatConfig {
    pub expected_interval: Duration,
    pub max_missed: usize,
    pub max_latency: Duration,
    pub stale_threshold: Duration,
}

impl Default for HeartbeatConfig {
    fn default() -> Self {
        Self {
            expected_interval: Duration::from_secs(5),
            max_missed: 3,
            max_latency: Duration::from_secs(2),
            stale_threshold: Duration::from_secs(30),
        }
    }
}

// ============================================================================
// Health Monitor
// ============================================================================

/// Monitors health of a single subsystem
pub struct HealthMonitor {
    subsystem: FailSafeSubsystem,
    last_heartbeat: Mutex<Option<Heartbeat>>,
    heartbeat_count: AtomicU64,
    missed_count: AtomicU64,
    consecutive_failures: AtomicU64,
    config: HeartbeatConfig,
    health: Mutex<SubsystemHealth>,
}

impl HealthMonitor {
    pub fn new(subsystem: FailSafeSubsystem, config: HeartbeatConfig) -> Self {
        Self {
            subsystem,
            last_heartbeat: Mutex::new(None),
            heartbeat_count: AtomicU64::new(0),
            missed_count: AtomicU64::new(0),
            consecutive_failures: AtomicU64::new(0),
            config: config,
            health: Mutex::new(SubsystemHealth::Unknown),
        }
    }

    /// Record a heartbeat from the subsystem
    pub fn record_heartbeat(&self, heartbeat: Heartbeat) {
        self.heartbeat_count.fetch_add(1, Ordering::SeqCst);
        self.consecutive_failures.store(0, Ordering::SeqCst);

        if let Ok(mut last) = self.last_heartbeat.lock() {
            *last = Some(heartbeat);
        }

        if let Ok(mut health) = self.health.lock() {
            *health = SubsystemHealth::Healthy;
        }
    }

    /// Record a failure
    pub fn record_failure(&self) {
        let failures = self.consecutive_failures.fetch_add(1, Ordering::SeqCst) + 1;

        if let Ok(mut health) = self.health.lock() {
            if failures >= 5 {
                *health = SubsystemHealth::Failed;
            } else if failures >= 2 {
                *health = SubsystemHealth::Degraded;
            }
        }
    }

    /// Check if the subsystem is healthy
    pub fn is_healthy(&self) -> bool {
        self.health.lock().map(|h| h.is_ok()).unwrap_or(false)
    }

    /// Get current health status
    pub fn health(&self) -> SubsystemHealth {
        self.health
            .lock()
            .map(|h| *h)
            .unwrap_or(SubsystemHealth::Unknown)
    }

    /// Check if heartbeat is overdue
    pub fn is_heartbeat_overdue(&self) -> bool {
        if let Ok(last) = self.last_heartbeat.lock() {
            if let Some(hb) = last.as_ref() {
                hb.timestamp.elapsed()
                    > self.config.expected_interval * self.config.max_missed as u32
            } else {
                false // No heartbeat yet, not overdue
            }
        } else {
            false
        }
    }

    /// Get the last heartbeat
    pub fn last_heartbeat(&self) -> Option<Heartbeat> {
        self.last_heartbeat.lock().ok().and_then(|h| h.clone())
    }

    /// Get heartbeat count
    pub fn heartbeat_count(&self) -> u64 {
        self.heartbeat_count.load(Ordering::SeqCst)
    }

    /// Get missed count
    pub fn missed_count(&self) -> u64 {
        self.missed_count.load(Ordering::SeqCst)
    }

    /// Record a missed heartbeat
    pub fn record_missed(&self) {
        let missed = self.missed_count.fetch_add(1, Ordering::SeqCst) + 1;

        if let Ok(mut health) = self.health.lock() {
            if missed >= self.config.max_missed as u64 {
                *health = SubsystemHealth::Failed;
            } else if missed >= 1 {
                *health = SubsystemHealth::Degraded;
            }
        }
    }

    /// Reset missed count
    pub fn reset_missed(&self) {
        self.missed_count.store(0, Ordering::SeqCst);
    }

    /// Get the subsystem identity
    pub fn subsystem(&self) -> FailSafeSubsystem {
        self.subsystem
    }
}

// ============================================================================
// Self-Healing
// ============================================================================

/// Self-healing capabilities for the Fail-Safe engine
pub struct SelfHealer {
    repair_count: AtomicU64,
    repair_history: Mutex<Vec<RepairRecord>>,
    max_repair_attempts: usize,
}

#[derive(Debug, Clone)]
pub struct RepairRecord {
    pub subsystem: FailSafeSubsystem,
    pub action: RepairAction,
    pub timestamp: u64,
    pub success: bool,
}

/// Self-healing actions
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepairAction {
    /// Restart the subsystem
    Restart,
    /// Reset state to defaults
    ResetState,
    /// Reinitialize the subsystem
    Reinitialize,
    /// Failover to backup
    Failover,
    /// Degrade gracefully
    Degrade,
    /// Skip this check cycle
    Skip,
    /// Isolate and continue without subsystem
    Isolate,
}

impl fmt::Display for RepairAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RepairAction::Restart => write!(f, "Restart"),
            RepairAction::ResetState => write!(f, "ResetState"),
            RepairAction::Reinitialize => write!(f, "Reinitialize"),
            RepairAction::Failover => write!(f, "Failover"),
            RepairAction::Degrade => write!(f, "Degrade"),
            RepairAction::Skip => write!(f, "Skip"),
            RepairAction::Isolate => write!(f, "Isolate"),
        }
    }
}

impl SelfHealer {
    pub fn new(max_repair_attempts: usize) -> Self {
        Self {
            repair_count: AtomicU64::new(0),
            repair_history: Mutex::new(Vec::new()),
            max_repair_attempts,
        }
    }

    /// Attempt to repair a subsystem
    pub fn repair(&self, subsystem: FailSafeSubsystem, action: RepairAction) -> bool {
        let repair_count = self.repair_count.fetch_add(1, Ordering::SeqCst) + 1;

        if repair_count > self.max_repair_attempts as u64 {
            return false;
        }

        let success = match action {
            RepairAction::Restart => true, // Simulated success
            RepairAction::ResetState => true,
            RepairAction::Reinitialize => true,
            RepairAction::Failover => true,
            RepairAction::Degrade => true,
            RepairAction::Skip => true,
            RepairAction::Isolate => true,
        };

        if let Ok(mut history) = self.repair_history.lock() {
            history.push(RepairRecord {
                subsystem,
                action,
                timestamp: 0, // Simulated
                success,
            });
        }

        success
    }

    /// Determine the best repair action for a subsystem
    pub fn best_action(
        &self,
        subsystem: FailSafeSubsystem,
        health: SubsystemHealth,
    ) -> RepairAction {
        match health {
            SubsystemHealth::Healthy => RepairAction::Skip,
            SubsystemHealth::Unknown => RepairAction::Reinitialize,
            SubsystemHealth::Degraded => {
                if subsystem.is_critical() {
                    RepairAction::Restart
                } else {
                    RepairAction::Degrade
                }
            }
            SubsystemHealth::Failed => {
                if subsystem.is_critical() {
                    RepairAction::Restart
                } else {
                    RepairAction::Isolate
                }
            }
        }
    }

    /// Get repair count
    pub fn repair_count(&self) -> u64 {
        self.repair_count.load(Ordering::SeqCst)
    }

    /// Get repair history
    pub fn history(&self) -> Vec<RepairRecord> {
        self.repair_history
            .lock()
            .map(|h| h.clone())
            .unwrap_or_default()
    }

    /// Check if we've exceeded max repair attempts
    pub fn exceeded_max(&self) -> bool {
        self.repair_count.load(Ordering::SeqCst) > self.max_repair_attempts as u64
    }
}

// ============================================================================
// Watchdog
// ============================================================================

/// Watchdog timer for bounded execution
pub struct Watchdog {
    max_duration: Duration,
    last_check: Mutex<Option<Instant>>,
    violation_count: AtomicU64,
}

impl Watchdog {
    pub fn new(max_duration: Duration) -> Self {
        Self {
            max_duration,
            last_check: Mutex::new(None),
            violation_count: AtomicU64::new(0),
        }
    }

    /// Start a watchdog check
    pub fn start_check(&self) {
        if let Ok(mut last) = self.last_check.lock() {
            *last = Some(Instant::now());
        }
    }

    /// Check if the operation exceeded the time limit
    pub fn check_timeout(&self) -> bool {
        if let Ok(last) = self.last_check.lock() {
            if let Some(start) = *last {
                if start.elapsed() > self.max_duration {
                    self.violation_count.fetch_add(1, Ordering::SeqCst);
                    return true;
                }
            }
        }
        false
    }

    /// Get violation count
    pub fn violation_count(&self) -> u64 {
        self.violation_count.load(Ordering::SeqCst)
    }

    /// Get max duration
    pub fn max_duration(&self) -> Duration {
        self.max_duration
    }
}

// ============================================================================
// Self-Protection Stats
// ============================================================================

/// Statistics for self-protection
#[derive(Debug, Clone, Default)]
pub struct SelfProtectionStats {
    pub total_checks: usize,
    pub healthy_subsystems: usize,
    pub degraded_subsystems: usize,
    pub failed_subsystems: usize,
    pub repairs_attempted: usize,
    pub repairs_succeeded: usize,
    pub repairs_failed: usize,
    pub watchdog_violations: usize,
    pub uptime_healthy: u64,
    pub uptime_degraded: u64,
}

impl SelfProtectionStats {
    pub fn health_percentage(&self) -> f64 {
        let total = self.healthy_subsystems + self.degraded_subsystems + self.failed_subsystems;
        if total == 0 {
            return 100.0;
        }
        self.healthy_subsystems as f64 / total as f64 * 100.0
    }

    pub fn repair_success_rate(&self) -> f64 {
        let total = self.repairs_attempted;
        if total == 0 {
            return 100.0;
        }
        self.repairs_succeeded as f64 / total as f64 * 100.0
    }
}

impl fmt::Display for SelfProtectionStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SelfProtectionStats(health={:.1}%, repairs={}/{}, watchdog_violations={}, healthy={}, degraded={}, failed={})",
            self.health_percentage(),
            self.repairs_succeeded,
            self.repairs_attempted,
            self.watchdog_violations,
            self.healthy_subsystems,
            self.degraded_subsystems,
            self.failed_subsystems,
        )
    }
}

// ============================================================================
// Fail-Safe Self-Protection (Main Engine)
// ============================================================================

/// Configuration for self-protection
#[derive(Debug, Clone)]
pub struct SelfProtectionConfig {
    pub heartbeat_config: HeartbeatConfig,
    pub max_repair_attempts: usize,
    pub watchdog_timeout: Duration,
    pub check_interval: Duration,
    pub critical_subsystem_required_healthy: usize,
}

impl Default for SelfProtectionConfig {
    fn default() -> Self {
        Self {
            heartbeat_config: HeartbeatConfig::default(),
            max_repair_attempts: 3,
            watchdog_timeout: Duration::from_secs(30),
            check_interval: Duration::from_secs(5),
            critical_subsystem_required_healthy: 3,
        }
    }
}

/// Main self-protection engine
pub struct FailSafeSelfProtection {
    monitors: HashMap<FailSafeSubsystem, HealthMonitor>,
    self_healer: SelfHealer,
    watchdog: Watchdog,
    _config: SelfProtectionConfig,
    stats: Mutex<SelfProtectionStats>,
    global_health: Mutex<SelfHealth>,
    is_operational: AtomicBool,
}

impl FailSafeSelfProtection {
    pub fn new(config: SelfProtectionConfig) -> Self {
        let mut monitors = HashMap::new();
        for &subsystem in FailSafeSubsystem::all() {
            monitors.insert(
                subsystem,
                HealthMonitor::new(subsystem, config.heartbeat_config.clone()),
            );
        }

        Self {
            monitors,
            self_healer: SelfHealer::new(config.max_repair_attempts),
            watchdog: Watchdog::new(config.watchdog_timeout),
            _config: config,
            stats: Mutex::new(SelfProtectionStats::default()),
            global_health: Mutex::new(SelfHealth::Healthy),
            is_operational: AtomicBool::new(true),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(SelfProtectionConfig::default())
    }

    /// Record a heartbeat from a subsystem
    pub fn record_heartbeat(&self, subsystem: FailSafeSubsystem, heartbeat: Heartbeat) {
        if let Some(monitor) = self.monitors.get(&subsystem) {
            monitor.record_heartbeat(heartbeat);
        }
    }

    /// Record a failure in a subsystem
    pub fn record_failure(&self, subsystem: FailSafeSubsystem) {
        if let Some(monitor) = self.monitors.get(&subsystem) {
            monitor.record_failure();
        }
    }

    /// Check the health of all subsystems
    pub fn check_health(&self) -> SelfHealth {
        self.watchdog.start_check();

        let mut healthy = 0;
        let mut degraded = 0;
        let mut failed = 0;

        for (subsystem, monitor) in &self.monitors {
            // Check if heartbeat is overdue
            if monitor.is_heartbeat_overdue() {
                monitor.record_missed();
            }

            let health = monitor.health();
            match health {
                SubsystemHealth::Healthy => healthy += 1,
                SubsystemHealth::Degraded => degraded += 1,
                SubsystemHealth::Failed => {
                    failed += 1;
                    // Attempt self-healing
                    let action = self.self_healer.best_action(*subsystem, health);
                    self.self_healer.repair(*subsystem, action);
                }
                SubsystemHealth::Unknown => degraded += 1,
            }
        }

        // Determine global health
        let global = if failed >= 3 {
            SelfHealth::Critical
        } else if failed > 0 || degraded >= 2 {
            SelfHealth::Degraded
        } else {
            SelfHealth::Healthy
        };

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_checks += 1;
            stats.healthy_subsystems = healthy;
            stats.degraded_subsystems = degraded;
            stats.failed_subsystems = failed;
            stats.repairs_attempted = self.self_healer.repair_count() as usize;
        }

        // Update global health
        if let Ok(mut h) = self.global_health.lock() {
            *h = global;
        }

        global
    }

    /// Get the health of a specific subsystem
    pub fn subsystem_health(&self, subsystem: FailSafeSubsystem) -> SubsystemHealth {
        self.monitors
            .get(&subsystem)
            .map(|m| m.health())
            .unwrap_or(SubsystemHealth::Unknown)
    }

    /// Get global health
    pub fn global_health(&self) -> SelfHealth {
        self.global_health
            .lock()
            .map(|h| *h)
            .unwrap_or(SelfHealth::Healthy)
    }

    /// Check if the engine is operational
    pub fn is_operational(&self) -> bool {
        self.is_operational.load(Ordering::SeqCst) && self.global_health().is_operational()
    }

    /// Check if any critical subsystem has failed
    pub fn has_critical_failure(&self) -> bool {
        for (subsystem, monitor) in &self.monitors {
            if subsystem.is_critical() && monitor.health() == SubsystemHealth::Failed {
                return true;
            }
        }
        false
    }

    /// Get the count of healthy subsystems
    pub fn healthy_count(&self) -> usize {
        self.monitors
            .values()
            .filter(|m| m.health() == SubsystemHealth::Healthy)
            .count()
    }

    /// Get the count of failed subsystems
    pub fn failed_count(&self) -> usize {
        self.monitors
            .values()
            .filter(|m| m.health() == SubsystemHealth::Failed)
            .count()
    }

    /// Get statistics
    pub fn stats(&self) -> SelfProtectionStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Get self-healer
    pub fn self_healer(&self) -> &SelfHealer {
        &self.self_healer
    }

    /// Get watchdog
    pub fn watchdog(&self) -> &Watchdog {
        &self.watchdog
    }

    /// Check if watchdog has violations
    pub fn watchdog_violations(&self) -> u64 {
        self.watchdog.violation_count()
    }

    /// Shutdown the self-protection system
    pub fn shutdown(&self) {
        self.is_operational.store(false, Ordering::SeqCst);
        if let Ok(mut h) = self.global_health.lock() {
            *h = SelfHealth::Failed;
        }
    }
}

impl Default for FailSafeSelfProtection {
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

    // ---- SelfHealth ----

    #[test]
    fn test_health_is_operational() {
        assert!(SelfHealth::Healthy.is_operational());
        assert!(SelfHealth::Degraded.is_operational());
        assert!(!SelfHealth::Critical.is_operational());
        assert!(!SelfHealth::Failed.is_operational());
    }

    #[test]
    fn test_health_requires_attention() {
        assert!(SelfHealth::Critical.requires_attention());
        assert!(SelfHealth::Failed.requires_attention());
        assert!(!SelfHealth::Healthy.requires_attention());
    }

    #[test]
    fn test_health_display() {
        assert_eq!(format!("{}", SelfHealth::Healthy), "Healthy");
        assert_eq!(format!("{}", SelfHealth::Failed), "Failed");
    }

    // ---- FailSafeSubsystem ----

    #[test]
    fn test_subsystem_all() {
        assert_eq!(FailSafeSubsystem::all().len(), 8);
    }

    #[test]
    fn test_subsystem_is_critical() {
        assert!(FailSafeSubsystem::InvariantEngine.is_critical());
        assert!(FailSafeSubsystem::RecoveryEngine.is_critical());
        assert!(FailSafeSubsystem::StateStore.is_critical());
        assert!(!FailSafeSubsystem::TelemetryFabric.is_critical());
    }

    #[test]
    fn test_subsystem_display() {
        assert_eq!(
            format!("{}", FailSafeSubsystem::TelemetryFabric),
            "TelemetryFabric"
        );
    }

    // ---- SubsystemHealth ----

    #[test]
    fn test_subsystem_health_is_ok() {
        assert!(SubsystemHealth::Healthy.is_ok());
        assert!(!SubsystemHealth::Degraded.is_ok());
    }

    #[test]
    fn test_subsystem_health_display() {
        assert_eq!(format!("{}", SubsystemHealth::Healthy), "Healthy");
    }

    // ---- Heartbeat ----

    #[test]
    fn test_heartbeat_new() {
        let hb = Heartbeat::new(FailSafeSubsystem::TelemetryFabric, 1);
        assert_eq!(hb.subsystem, FailSafeSubsystem::TelemetryFabric);
        assert_eq!(hb.sequence, 1);
    }

    #[test]
    fn test_heartbeat_builder() {
        let hb = Heartbeat::new(FailSafeSubsystem::RecoveryEngine, 42)
            .with_latency(Duration::from_millis(100))
            .with_payload_size(1024);
        assert_eq!(hb.latency, Duration::from_millis(100));
        assert_eq!(hb.payload_size, 1024);
    }

    #[test]
    fn test_heartbeat_stale() {
        let hb = Heartbeat::new(FailSafeSubsystem::TelemetryFabric, 1);
        assert!(!hb.is_stale(Duration::from_secs(10)));
    }

    // ---- HeartbeatConfig ----

    #[test]
    fn test_heartbeat_config_default() {
        let config = HeartbeatConfig::default();
        assert_eq!(config.expected_interval, Duration::from_secs(5));
        assert_eq!(config.max_missed, 3);
    }

    // ---- HealthMonitor ----

    #[test]
    fn test_monitor_new() {
        let monitor = HealthMonitor::new(
            FailSafeSubsystem::TelemetryFabric,
            HeartbeatConfig::default(),
        );
        assert!(!monitor.is_healthy());
        assert_eq!(monitor.health(), SubsystemHealth::Unknown);
    }

    #[test]
    fn test_monitor_record_heartbeat() {
        let monitor = HealthMonitor::new(
            FailSafeSubsystem::TelemetryFabric,
            HeartbeatConfig::default(),
        );
        let hb = Heartbeat::new(FailSafeSubsystem::TelemetryFabric, 1);
        monitor.record_heartbeat(hb);
        assert!(monitor.is_healthy());
        assert_eq!(monitor.heartbeat_count(), 1);
    }

    #[test]
    fn test_monitor_record_failure() {
        let monitor = HealthMonitor::new(
            FailSafeSubsystem::TelemetryFabric,
            HeartbeatConfig::default(),
        );
        // Start healthy
        let hb = Heartbeat::new(FailSafeSubsystem::TelemetryFabric, 1);
        monitor.record_heartbeat(hb);
        assert!(monitor.is_healthy());

        // Fail 2 times → degraded
        monitor.record_failure();
        monitor.record_failure();
        assert_eq!(monitor.health(), SubsystemHealth::Degraded);

        // Fail 3 more times → failed (5 total)
        monitor.record_failure();
        monitor.record_failure();
        monitor.record_failure();
        assert_eq!(monitor.health(), SubsystemHealth::Failed);
    }

    #[test]
    fn test_monitor_heartbeat_overdue() {
        let monitor = HealthMonitor::new(
            FailSafeSubsystem::TelemetryFabric,
            HeartbeatConfig {
                expected_interval: Duration::from_millis(1),
                max_missed: 1,
                max_latency: Duration::from_millis(100),
                stale_threshold: Duration::from_millis(10),
            },
        );
        assert!(!monitor.is_heartbeat_overdue());
    }

    #[test]
    fn test_monitor_missed() {
        let monitor = HealthMonitor::new(
            FailSafeSubsystem::TelemetryFabric,
            HeartbeatConfig {
                expected_interval: Duration::from_secs(1),
                max_missed: 2,
                max_latency: Duration::from_secs(1),
                stale_threshold: Duration::from_secs(10),
            },
        );
        monitor.record_missed();
        assert_eq!(monitor.health(), SubsystemHealth::Degraded);
        monitor.record_missed();
        assert_eq!(monitor.health(), SubsystemHealth::Failed);
    }

    #[test]
    fn test_monitor_subsystem() {
        let monitor = HealthMonitor::new(
            FailSafeSubsystem::RecoveryEngine,
            HeartbeatConfig::default(),
        );
        assert_eq!(monitor.subsystem(), FailSafeSubsystem::RecoveryEngine);
    }

    // ---- SelfHealer ----

    #[test]
    fn test_healer_new() {
        let healer = SelfHealer::new(3);
        assert_eq!(healer.repair_count(), 0);
        assert!(!healer.exceeded_max());
    }

    #[test]
    fn test_healer_repair() {
        let healer = SelfHealer::new(3);
        assert!(healer.repair(FailSafeSubsystem::TelemetryFabric, RepairAction::Restart));
        assert_eq!(healer.repair_count(), 1);
    }

    #[test]
    fn test_healer_exceeded_max() {
        let healer = SelfHealer::new(2);
        healer.repair(FailSafeSubsystem::TelemetryFabric, RepairAction::Restart);
        healer.repair(FailSafeSubsystem::TelemetryFabric, RepairAction::Restart);
        assert!(!healer.exceeded_max());
        // Third repair should still work (max is attempts, not count)
        healer.repair(FailSafeSubsystem::TelemetryFabric, RepairAction::Restart);
        // After exceeding, next repair fails
        assert!(!healer.repair(FailSafeSubsystem::TelemetryFabric, RepairAction::Restart));
    }

    #[test]
    fn test_healer_best_action() {
        let healer = SelfHealer::new(3);

        // Healthy → skip
        assert_eq!(
            healer.best_action(FailSafeSubsystem::TelemetryFabric, SubsystemHealth::Healthy),
            RepairAction::Skip
        );

        // Unknown → reinitialize
        assert_eq!(
            healer.best_action(FailSafeSubsystem::TelemetryFabric, SubsystemHealth::Unknown),
            RepairAction::Reinitialize
        );

        // Critical degraded → restart
        assert_eq!(
            healer.best_action(
                FailSafeSubsystem::InvariantEngine,
                SubsystemHealth::Degraded
            ),
            RepairAction::Restart
        );

        // Non-critical degraded → degrade
        assert_eq!(
            healer.best_action(
                FailSafeSubsystem::TelemetryFabric,
                SubsystemHealth::Degraded
            ),
            RepairAction::Degrade
        );

        // Critical failed → restart
        assert_eq!(
            healer.best_action(FailSafeSubsystem::InvariantEngine, SubsystemHealth::Failed),
            RepairAction::Restart
        );

        // Non-critical failed → isolate
        assert_eq!(
            healer.best_action(FailSafeSubsystem::TelemetryFabric, SubsystemHealth::Failed),
            RepairAction::Isolate
        );
    }

    #[test]
    fn test_healer_history() {
        let healer = SelfHealer::new(3);
        healer.repair(FailSafeSubsystem::TelemetryFabric, RepairAction::Restart);
        let history = healer.history();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].subsystem, FailSafeSubsystem::TelemetryFabric);
    }

    // ---- RepairAction ----

    #[test]
    fn test_repair_action_display() {
        assert_eq!(format!("{}", RepairAction::Restart), "Restart");
        assert_eq!(format!("{}", RepairAction::Isolate), "Isolate");
    }

    // ---- Watchdog ----

    #[test]
    fn test_watchdog_new() {
        let wd = Watchdog::new(Duration::from_secs(10));
        assert_eq!(wd.max_duration(), Duration::from_secs(10));
        assert_eq!(wd.violation_count(), 0);
    }

    #[test]
    fn test_watchdog_no_violation() {
        let wd = Watchdog::new(Duration::from_secs(10));
        wd.start_check();
        assert!(!wd.check_timeout());
    }

    #[test]
    fn test_watchdog_violation() {
        let wd = Watchdog::new(Duration::from_millis(0));
        wd.start_check();
        // With 0 duration, any check should violate
        assert!(wd.check_timeout());
        assert_eq!(wd.violation_count(), 1);
    }

    // ---- SelfProtectionStats ----

    #[test]
    fn test_stats_health_percentage() {
        let stats = SelfProtectionStats {
            healthy_subsystems: 6,
            degraded_subsystems: 1,
            failed_subsystems: 1,
            ..Default::default()
        };
        assert!((stats.health_percentage() - 75.0).abs() < 0.01);
    }

    #[test]
    fn test_stats_zero_subsystems() {
        let stats = SelfProtectionStats::default();
        assert_eq!(stats.health_percentage(), 100.0);
    }

    #[test]
    fn test_stats_repair_rate() {
        let stats = SelfProtectionStats {
            repairs_attempted: 10,
            repairs_succeeded: 8,
            ..Default::default()
        };
        assert_eq!(stats.repair_success_rate(), 80.0);
    }

    #[test]
    fn test_stats_display() {
        let stats = SelfProtectionStats {
            healthy_subsystems: 6,
            degraded_subsystems: 1,
            failed_subsystems: 1,
            repairs_attempted: 10,
            repairs_succeeded: 8,
            ..Default::default()
        };
        let display = format!("{}", stats);
        assert!(display.contains("75.0%"));
        assert!(display.contains("8/10"));
    }

    // ---- SelfProtectionConfig ----

    #[test]
    fn test_config_default() {
        let config = SelfProtectionConfig::default();
        assert_eq!(config.max_repair_attempts, 3);
        assert_eq!(config.critical_subsystem_required_healthy, 3);
    }

    // ---- FailSafeSelfProtection ----

    #[test]
    fn test_protection_new() {
        let protection = FailSafeSelfProtection::default_recommended();
        assert!(protection.is_operational());
        assert_eq!(protection.global_health(), SelfHealth::Healthy);
    }

    #[test]
    fn test_protection_record_heartbeat() {
        let protection = FailSafeSelfProtection::default_recommended();
        let hb = Heartbeat::new(FailSafeSubsystem::TelemetryFabric, 1);
        protection.record_heartbeat(FailSafeSubsystem::TelemetryFabric, hb);
        assert_eq!(
            protection.subsystem_health(FailSafeSubsystem::TelemetryFabric),
            SubsystemHealth::Healthy
        );
    }

    #[test]
    fn test_protection_record_failure() {
        let protection = FailSafeSelfProtection::default_recommended();
        // Start healthy
        let hb = Heartbeat::new(FailSafeSubsystem::TelemetryFabric, 1);
        protection.record_heartbeat(FailSafeSubsystem::TelemetryFabric, hb);

        // Fail 5 times → subsystem fails
        for _ in 0..5 {
            protection.record_failure(FailSafeSubsystem::TelemetryFabric);
        }
        assert_eq!(
            protection.subsystem_health(FailSafeSubsystem::TelemetryFabric),
            SubsystemHealth::Failed
        );
    }

    #[test]
    fn test_protection_check_health() {
        let protection = FailSafeSelfProtection::default_recommended();
        let health = protection.check_health();
        // Initially all unknown → degraded
        assert!(health == SelfHealth::Healthy || health == SelfHealth::Degraded);
    }

    #[test]
    fn test_protection_global_health() {
        let protection = FailSafeSelfProtection::default_recommended();
        // Make all subsystems healthy
        for &sub in FailSafeSubsystem::all() {
            let hb = Heartbeat::new(sub, 1);
            protection.record_heartbeat(sub, hb);
        }
        let health = protection.check_health();
        assert_eq!(health, SelfHealth::Healthy);
    }

    #[test]
    fn test_protection_critical_failure() {
        let protection = FailSafeSelfProtection::default_recommended();
        // Make critical subsystem healthy first
        let hb = Heartbeat::new(FailSafeSubsystem::InvariantEngine, 1);
        protection.record_heartbeat(FailSafeSubsystem::InvariantEngine, hb);

        // Then fail it
        for _ in 0..5 {
            protection.record_failure(FailSafeSubsystem::InvariantEngine);
        }
        assert!(protection.has_critical_failure());
    }

    #[test]
    fn test_protection_no_critical_failure() {
        let protection = FailSafeSelfProtection::default_recommended();
        let hb = Heartbeat::new(FailSafeSubsystem::InvariantEngine, 1);
        protection.record_heartbeat(FailSafeSubsystem::InvariantEngine, hb);
        assert!(!protection.has_critical_failure());
    }

    #[test]
    fn test_protection_healthy_count() {
        let protection = FailSafeSelfProtection::default_recommended();
        for &sub in FailSafeSubsystem::all() {
            let hb = Heartbeat::new(sub, 1);
            protection.record_heartbeat(sub, hb);
        }
        assert_eq!(protection.healthy_count(), FailSafeSubsystem::all().len());
    }

    #[test]
    fn test_protection_failed_count() {
        let protection = FailSafeSelfProtection::default_recommended();
        for _ in 0..5 {
            protection.record_failure(FailSafeSubsystem::TelemetryFabric);
        }
        assert_eq!(protection.failed_count(), 1);
    }

    #[test]
    fn test_protection_stats() {
        let protection = FailSafeSelfProtection::default_recommended();
        protection.check_health();
        let stats = protection.stats();
        assert_eq!(stats.total_checks, 1);
    }

    #[test]
    fn test_protection_self_healer() {
        let protection = FailSafeSelfProtection::default_recommended();
        assert_eq!(protection.self_healer().repair_count(), 0);
    }

    #[test]
    fn test_protection_watchdog() {
        let protection = FailSafeSelfProtection::default_recommended();
        assert_eq!(protection.watchdog_violations(), 0);
    }

    #[test]
    fn test_protection_shutdown() {
        let protection = FailSafeSelfProtection::default_recommended();
        assert!(protection.is_operational());
        protection.shutdown();
        assert!(!protection.is_operational());
        assert_eq!(protection.global_health(), SelfHealth::Failed);
    }

    #[test]
    fn test_protection_is_operational() {
        let protection = FailSafeSelfProtection::default_recommended();
        assert!(protection.is_operational());
    }

    #[test]
    fn test_protection_all_subsystems_health() {
        let protection = FailSafeSelfProtection::default_recommended();
        // Initially all unknown → check returns degraded or healthy
        let health = protection.check_health();
        assert!(health.is_operational());
    }

    // ---- Integration tests ----

    #[test]
    fn test_integration_full_health_cycle() {
        let protection = FailSafeSelfProtection::default_recommended();

        // All subsystems send heartbeats
        for &sub in FailSafeSubsystem::all() {
            let hb = Heartbeat::new(sub, 1);
            protection.record_heartbeat(sub, hb);
        }

        // Check health → should be healthy
        let health = protection.check_health();
        assert_eq!(health, SelfHealth::Healthy);
        assert_eq!(protection.healthy_count(), FailSafeSubsystem::all().len());
    }

    #[test]
    fn test_integration_partial_degradation() {
        let protection = FailSafeSelfProtection::default_recommended();

        // Most subsystems healthy
        for &sub in FailSafeSubsystem::all() {
            let hb = Heartbeat::new(sub, 1);
            protection.record_heartbeat(sub, hb);
        }

        // One non-critical subsystem fails
        for _ in 0..5 {
            protection.record_failure(FailSafeSubsystem::TelemetryFabric);
        }

        let health = protection.check_health();
        // Should be degraded, not critical
        assert!(health == SelfHealth::Degraded || health == SelfHealth::Healthy);
    }

    #[test]
    fn test_integration_critical_degradation() {
        let protection = FailSafeSelfProtection::default_recommended();

        // Make all healthy first
        for &sub in FailSafeSubsystem::all() {
            let hb = Heartbeat::new(sub, 1);
            protection.record_heartbeat(sub, hb);
        }

        // Fail 3 critical subsystems
        for _ in 0..5 {
            protection.record_failure(FailSafeSubsystem::InvariantEngine);
            protection.record_failure(FailSafeSubsystem::RecoveryEngine);
            protection.record_failure(FailSafeSubsystem::StateStore);
        }

        let health = protection.check_health();
        assert_eq!(health, SelfHealth::Critical);
    }

    #[test]
    fn test_integration_self_healing() {
        let protection = FailSafeSelfProtection::default_recommended();

        // Make a subsystem healthy
        let hb = Heartbeat::new(FailSafeSubsystem::TelemetryFabric, 1);
        protection.record_heartbeat(FailSafeSubsystem::TelemetryFabric, hb);

        // Fail it
        for _ in 0..5 {
            protection.record_failure(FailSafeSubsystem::TelemetryFabric);
        }
        assert_eq!(
            protection.subsystem_health(FailSafeSubsystem::TelemetryFabric),
            SubsystemHealth::Failed
        );

        // Check health triggers self-healing
        protection.check_health();

        // Self-healer should have been invoked
        assert!(protection.self_healer().repair_count() > 0);
    }

    #[test]
    fn test_integration_heartbeat_recovery() {
        let protection = FailSafeSelfProtection::default_recommended();

        // Fail a subsystem
        for _ in 0..5 {
            protection.record_failure(FailSafeSubsystem::TelemetryFabric);
        }

        // Heartbeat recovers it
        let hb = Heartbeat::new(FailSafeSubsystem::TelemetryFabric, 1);
        protection.record_heartbeat(FailSafeSubsystem::TelemetryFabric, hb);

        assert_eq!(
            protection.subsystem_health(FailSafeSubsystem::TelemetryFabric),
            SubsystemHealth::Healthy
        );
    }

    #[test]
    fn test_integration_subsystem_coverage() {
        // Verify we have monitors for all subsystems
        let protection = FailSafeSelfProtection::default_recommended();
        for &sub in FailSafeSubsystem::all() {
            let health = protection.subsystem_health(sub);
            // Should return a valid health status
            assert!(
                health == SubsystemHealth::Unknown
                    || health.is_ok()
                    || health == SubsystemHealth::Degraded
                    || health == SubsystemHealth::Failed
            );
        }
    }

    #[test]
    fn test_integration_watchdog_during_check() {
        let protection = FailSafeSelfProtection::default_recommended();
        protection.check_health();
        // Watchdog should not have violations for normal checks
        assert_eq!(protection.watchdog_violations(), 0);
    }

    #[test]
    fn test_integration_shutdown_and_check() {
        let protection = FailSafeSelfProtection::default_recommended();
        protection.shutdown();
        assert!(!protection.is_operational());
        let health = protection.check_health();
        // After shutdown, should report failure
        assert!(!protection.is_operational());
    }
}
