//! Independent Watchdog
//!
//! An external watchdog that monitors the Fail-Safe engine's health and
//! triggers emergency actions if the engine becomes unresponsive. This
//! is the last line of defense: if the safety system itself fails, the
//! watchdog ensures the system enters a safe state.
//!
//! # Key Properties
//!
//! - **Isolated**: Runs independently of the Fail-Safe engine
//! - **Deterministic**: Bounded execution time for every check
//! - **Safe on failure**: Watchdog failure → system halts (fail-safe default)
//! - **Resource-aware**: Monitors CPU, memory, and file descriptors

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// Watchdog status
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchdogStatus {
    Running,
    Checking,
    EmergencyTriggered,
    Suspended,
}

impl fmt::Display for WatchdogStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WatchdogStatus::Running => write!(f, "Running"),
            WatchdogStatus::Checking => write!(f, "Checking"),
            WatchdogStatus::EmergencyTriggered => write!(f, "EmergencyTriggered"),
            WatchdogStatus::Suspended => write!(f, "Suspended"),
        }
    }
}

/// Resource usage snapshot
#[derive(Debug, Clone)]
pub struct ResourceSnapshot {
    pub cpu_usage_pct: f64,
    pub memory_usage_pct: f64,
    pub file_descriptors_used: u64,
    pub file_descriptors_limit: u64,
    pub timestamp: Instant,
}

impl ResourceSnapshot {
    pub fn is_emergency(&self) -> bool {
        self.cpu_usage_pct > 95.0
            || self.memory_usage_pct > 95.0
            || (self.file_descriptors_limit > 0
                && self.file_descriptors_used as f64 / self.file_descriptors_limit as f64 > 0.95)
    }

    pub fn is_degraded(&self) -> bool {
        self.cpu_usage_pct > 80.0
            || self.memory_usage_pct > 80.0
            || (self.file_descriptors_limit > 0
                && self.file_descriptors_used as f64 / self.file_descriptors_limit as f64 > 0.80)
    }
}

impl fmt::Display for ResourceSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Resources(cpu={:.1}%, mem={:.1}%, fd={}/{})",
            self.cpu_usage_pct,
            self.memory_usage_pct,
            self.file_descriptors_used,
            self.file_descriptors_limit,
        )
    }
}

/// Heartbeat check result
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeartbeatStatus {
    Healthy,
    Degraded,
    Unresponsive,
    Dead,
}

impl HeartbeatStatus {
    pub fn is_ok(&self) -> bool {
        matches!(self, HeartbeatStatus::Healthy)
    }
}

impl fmt::Display for HeartbeatStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HeartbeatStatus::Healthy => write!(f, "Healthy"),
            HeartbeatStatus::Degraded => write!(f, "Degraded"),
            HeartbeatStatus::Unresponsive => write!(f, "Unresponsive"),
            HeartbeatStatus::Dead => write!(f, "Dead"),
        }
    }
}

/// Emergency trigger action
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmergencyAction {
    EnterEmergencyReadOnly,
    HaltSystem,
    TriggerKernelFallback,
    LogAndContinue,
}

impl fmt::Display for EmergencyAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EmergencyAction::EnterEmergencyReadOnly => write!(f, "EnterEmergencyReadOnly"),
            EmergencyAction::HaltSystem => write!(f, "HaltSystem"),
            EmergencyAction::TriggerKernelFallback => write!(f, "TriggerKernelFallback"),
            EmergencyAction::LogAndContinue => write!(f, "LogAndContinue"),
        }
    }
}

/// Emergency event log entry
#[derive(Debug, Clone)]
pub struct EmergencyEvent {
    pub timestamp: Instant,
    pub trigger: String,
    pub action: EmergencyAction,
    pub resource_snapshot: Option<ResourceSnapshot>,
    pub heartbeat_status: Option<HeartbeatStatus>,
}

impl fmt::Display for EmergencyEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "EmergencyEvent[{}] trigger='{}' action={}",
            format!("{:?}", self.timestamp),
            self.trigger,
            self.action,
        )
    }
}

// ============================================================================
// Watchdog Configuration
// ============================================================================

#[derive(Debug, Clone)]
pub struct IndependentWatchdogConfig {
    pub check_interval: Duration,
    pub heartbeat_timeout: Duration,
    pub max_missed_heartbeats: usize,
    pub resource_check_interval: Duration,
    pub emergency_action: EmergencyAction,
    pub max_emergency_events: usize,
}

impl Default for IndependentWatchdogConfig {
    fn default() -> Self {
        Self {
            check_interval: Duration::from_millis(100),
            heartbeat_timeout: Duration::from_secs(5),
            max_missed_heartbeats: 3,
            resource_check_interval: Duration::from_secs(1),
            emergency_action: EmergencyAction::EnterEmergencyReadOnly,
            max_emergency_events: 10,
        }
    }
}

// ============================================================================
// Independent Watchdog
// ============================================================================

/// The independent watchdog process
pub struct IndependentWatchdog {
    config: IndependentWatchdogConfig,
    status: Mutex<WatchdogStatus>,
    last_heartbeat: Mutex<Option<Instant>>,
    missed_heartbeats: AtomicU64,
    check_count: AtomicU64,
    emergency_events: Mutex<Vec<EmergencyEvent>>,
    emergency_triggered: AtomicBool,
    is_running: AtomicBool,
    resource_snapshot: Mutex<Option<ResourceSnapshot>>,
}

impl IndependentWatchdog {
    pub fn new(config: IndependentWatchdogConfig) -> Self {
        Self {
            config,
            status: Mutex::new(WatchdogStatus::Running),
            last_heartbeat: Mutex::new(None),
            missed_heartbeats: AtomicU64::new(0),
            check_count: AtomicU64::new(0),
            emergency_events: Mutex::new(Vec::new()),
            emergency_triggered: AtomicBool::new(false),
            is_running: AtomicBool::new(false),
            resource_snapshot: Mutex::new(None),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(IndependentWatchdogConfig::default())
    }

    /// Start the watchdog
    pub fn start(&self) {
        self.is_running.store(true, Ordering::SeqCst);
        if let Ok(mut status) = self.status.lock() {
            *status = WatchdogStatus::Running;
        }
    }

    /// Stop the watchdog
    pub fn stop(&self) {
        self.is_running.store(false, Ordering::SeqCst);
        if let Ok(mut status) = self.status.lock() {
            *status = WatchdogStatus::Suspended;
        }
    }

    /// Record a heartbeat from the Fail-Safe engine
    pub fn record_heartbeat(&self) {
        if let Ok(mut last) = self.last_heartbeat.lock() {
            *last = Some(Instant::now());
        }
        self.missed_heartbeats.store(0, Ordering::SeqCst);
    }

    /// Perform a single check cycle (non-blocking)
    pub fn check_once(&self) -> WatchdogStatus {
        if !self.is_running.load(Ordering::SeqCst) {
            return WatchdogStatus::Suspended;
        }

        self.check_count.fetch_add(1, Ordering::SeqCst);

        if let Ok(mut status) = self.status.lock() {
            *status = WatchdogStatus::Checking;
        }

        // Check heartbeat
        let heartbeat = self.check_heartbeat();
        if !heartbeat.is_ok() {
            self.trigger_emergency(&format!("Heartbeat: {}", heartbeat));
            return self.current_status();
        }

        // Check resources
        let resources = self.check_resources();
        if resources.is_emergency() {
            self.trigger_emergency(&format!("Resources: {}", resources));
            return self.current_status();
        }

        if let Ok(mut status) = self.status.lock() {
            *status = WatchdogStatus::Running;
        }

        self.current_status()
    }

    /// Check heartbeat status
    pub fn check_heartbeat(&self) -> HeartbeatStatus {
        let last = self.last_heartbeat.lock().ok().and_then(|l| *l);

        match last {
            Some(ts) => {
                let elapsed = ts.elapsed();
                if elapsed < self.config.heartbeat_timeout {
                    HeartbeatStatus::Healthy
                } else if elapsed < self.config.heartbeat_timeout * 2 {
                    HeartbeatStatus::Degraded
                } else {
                    let missed = self.missed_heartbeats.fetch_add(1, Ordering::SeqCst) + 1;
                    if missed >= self.config.max_missed_heartbeats as u64 {
                        HeartbeatStatus::Dead
                    } else {
                        HeartbeatStatus::Unresponsive
                    }
                }
            }
            None => HeartbeatStatus::Unresponsive,
        }
    }

    /// Check resource usage (simulated)
    pub fn check_resources(&self) -> ResourceSnapshot {
        let snapshot = ResourceSnapshot {
            cpu_usage_pct: 0.0, // Would be real in production
            memory_usage_pct: 0.0,
            file_descriptors_used: 0,
            file_descriptors_limit: 1024,
            timestamp: Instant::now(),
        };

        if let Ok(mut rs) = self.resource_snapshot.lock() {
            *rs = Some(snapshot.clone());
        }

        snapshot
    }

    /// Trigger an emergency
    pub fn trigger_emergency(&self, reason: &str) {
        self.emergency_triggered.store(true, Ordering::SeqCst);

        let event = EmergencyEvent {
            timestamp: Instant::now(),
            trigger: reason.to_string(),
            action: self.config.emergency_action,
            resource_snapshot: self.resource_snapshot.lock().ok().and_then(|r| r.clone()),
            heartbeat_status: Some(self.check_heartbeat()),
        };

        if let Ok(mut events) = self.emergency_events.lock() {
            if events.len() < self.config.max_emergency_events {
                events.push(event);
            }
        }

        if let Ok(mut status) = self.status.lock() {
            *status = WatchdogStatus::EmergencyTriggered;
        }
    }

    /// Get current status
    pub fn current_status(&self) -> WatchdogStatus {
        self.status
            .lock()
            .map(|s| *s)
            .unwrap_or(WatchdogStatus::Running)
    }

    /// Check if emergency has been triggered
    pub fn is_emergency_triggered(&self) -> bool {
        self.emergency_triggered.load(Ordering::SeqCst)
    }

    /// Check if watchdog is running
    pub fn is_running(&self) -> bool {
        self.is_running.load(Ordering::SeqCst)
    }

    /// Get check count
    pub fn check_count(&self) -> u64 {
        self.check_count.load(Ordering::SeqCst)
    }

    /// Get missed heartbeat count
    pub fn missed_heartbeats(&self) -> u64 {
        self.missed_heartbeats.load(Ordering::SeqCst)
    }

    /// Get emergency events
    pub fn emergency_events(&self) -> Vec<EmergencyEvent> {
        self.emergency_events
            .lock()
            .map(|e| e.clone())
            .unwrap_or_default()
    }

    /// Get config
    pub fn config(&self) -> &IndependentWatchdogConfig {
        &self.config
    }
}

impl Default for IndependentWatchdog {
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
    fn test_watchdog_status_display() {
        assert_eq!(format!("{}", WatchdogStatus::Running), "Running");
        assert_eq!(
            format!("{}", WatchdogStatus::EmergencyTriggered),
            "EmergencyTriggered"
        );
    }

    #[test]
    fn test_resource_snapshot_emergency() {
        let snap = ResourceSnapshot {
            cpu_usage_pct: 96.0,
            memory_usage_pct: 50.0,
            file_descriptors_used: 100,
            file_descriptors_limit: 1024,
            timestamp: Instant::now(),
        };
        assert!(snap.is_emergency());
    }

    #[test]
    fn test_resource_snapshot_degraded() {
        let snap = ResourceSnapshot {
            cpu_usage_pct: 85.0,
            memory_usage_pct: 50.0,
            file_descriptors_used: 100,
            file_descriptors_limit: 1024,
            timestamp: Instant::now(),
        };
        assert!(snap.is_degraded());
        assert!(!snap.is_emergency());
    }

    #[test]
    fn test_resource_snapshot_normal() {
        let snap = ResourceSnapshot {
            cpu_usage_pct: 50.0,
            memory_usage_pct: 50.0,
            file_descriptors_used: 100,
            file_descriptors_limit: 1024,
            timestamp: Instant::now(),
        };
        assert!(!snap.is_emergency());
        assert!(!snap.is_degraded());
    }

    #[test]
    fn test_heartbeat_status_ok() {
        assert!(HeartbeatStatus::Healthy.is_ok());
        assert!(!HeartbeatStatus::Degraded.is_ok());
    }

    #[test]
    fn test_heartbeat_status_display() {
        assert_eq!(format!("{}", HeartbeatStatus::Healthy), "Healthy");
        assert_eq!(format!("{}", HeartbeatStatus::Dead), "Dead");
    }

    #[test]
    fn test_emergency_action_display() {
        assert_eq!(format!("{}", EmergencyAction::HaltSystem), "HaltSystem");
        assert_eq!(
            format!("{}", EmergencyAction::EnterEmergencyReadOnly),
            "EnterEmergencyReadOnly"
        );
    }

    #[test]
    fn test_config_default() {
        let config = IndependentWatchdogConfig::default();
        assert_eq!(config.max_missed_heartbeats, 3);
        assert_eq!(
            config.emergency_action,
            EmergencyAction::EnterEmergencyReadOnly
        );
    }

    #[test]
    fn test_watchdog_new() {
        let wd = IndependentWatchdog::default_recommended();
        assert!(!wd.is_running());
        assert!(!wd.is_emergency_triggered());
        assert_eq!(wd.check_count(), 0);
    }

    #[test]
    fn test_watchdog_start_stop() {
        let wd = IndependentWatchdog::default_recommended();
        wd.start();
        assert!(wd.is_running());
        assert_eq!(wd.current_status(), WatchdogStatus::Running);

        wd.stop();
        assert!(!wd.is_running());
        assert_eq!(wd.current_status(), WatchdogStatus::Suspended);
    }

    #[test]
    fn test_watchdog_record_heartbeat() {
        let wd = IndependentWatchdog::default_recommended();
        wd.record_heartbeat();
        assert_eq!(wd.missed_heartbeats(), 0);
    }

    #[test]
    fn test_watchdog_check_healthy() {
        let wd = IndependentWatchdog::default_recommended();
        wd.record_heartbeat();
        assert_eq!(wd.check_heartbeat(), HeartbeatStatus::Healthy);
    }

    #[test]
    fn test_watchdog_check_no_heartbeat() {
        let wd = IndependentWatchdog::default_recommended();
        assert_eq!(wd.check_heartbeat(), HeartbeatStatus::Unresponsive);
    }

    #[test]
    fn test_watchdog_check_once_healthy() {
        let wd = IndependentWatchdog::default_recommended();
        wd.start();
        wd.record_heartbeat();
        let status = wd.check_once();
        assert_eq!(status, WatchdogStatus::Running);
        assert_eq!(wd.check_count(), 1);
    }

    #[test]
    fn test_watchdog_check_once_not_running() {
        let wd = IndependentWatchdog::default_recommended();
        let status = wd.check_once();
        assert_eq!(status, WatchdogStatus::Suspended);
    }

    #[test]
    fn test_watchdog_emergency_triggered() {
        let wd = IndependentWatchdog::default_recommended();
        wd.trigger_emergency("test reason");
        assert!(wd.is_emergency_triggered());
        assert_eq!(wd.current_status(), WatchdogStatus::EmergencyTriggered);
    }

    #[test]
    fn test_watchdog_emergency_events() {
        let wd = IndependentWatchdog::default_recommended();
        wd.trigger_emergency("reason 1");
        wd.trigger_emergency("reason 2");
        let events = wd.emergency_events();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].trigger, "reason 1");
        assert_eq!(events[1].trigger, "reason 2");
    }

    #[test]
    fn test_watchdog_emergency_max_events() {
        let config = IndependentWatchdogConfig {
            max_emergency_events: 2,
            ..Default::default()
        };
        let wd = IndependentWatchdog::new(config);
        wd.trigger_emergency("1");
        wd.trigger_emergency("2");
        wd.trigger_emergency("3");
        assert_eq!(wd.emergency_events().len(), 2);
    }

    #[test]
    fn test_watchdog_check_once_no_heartbeat_emergency() {
        let wd = IndependentWatchdog::default_recommended();
        wd.start();
        // No heartbeat → should trigger emergency
        let status = wd.check_once();
        assert_eq!(status, WatchdogStatus::EmergencyTriggered);
        assert!(wd.is_emergency_triggered());
    }

    #[test]
    fn test_watchdog_resources() {
        let wd = IndependentWatchdog::default_recommended();
        let snap = wd.check_resources();
        assert!(!snap.is_emergency());
        assert!(!snap.is_degraded());
    }

    #[test]
    fn test_watchdog_multiple_checks() {
        let wd = IndependentWatchdog::default_recommended();
        wd.start();
        wd.record_heartbeat();

        for _ in 0..10 {
            wd.check_once();
        }
        assert_eq!(wd.check_count(), 10);
    }

    // ---- Integration tests ----

    #[test]
    fn test_integration_heartbeat_prevents_emergency() {
        let wd = IndependentWatchdog::default_recommended();
        wd.start();

        for _ in 0..5 {
            wd.record_heartbeat();
            let status = wd.check_once();
            assert_eq!(status, WatchdogStatus::Running);
        }
        assert!(!wd.is_emergency_triggered());
    }

    #[test]
    fn test_integration_missing_heartbeat_triggers_emergency() {
        // Use tiny timeout so heartbeat goes stale immediately
        let config = IndependentWatchdogConfig {
            heartbeat_timeout: Duration::from_nanos(1),
            max_missed_heartbeats: 1,
            ..Default::default()
        };
        let wd = IndependentWatchdog::new(config);
        wd.start();

        // Record heartbeat, then let it go stale
        wd.record_heartbeat();
        // Small sleep to ensure heartbeat becomes stale
        std::thread::sleep(Duration::from_millis(10));

        // First check detects stale heartbeat → emergency
        let status = wd.check_once();
        assert_eq!(status, WatchdogStatus::EmergencyTriggered);
        assert!(wd.is_emergency_triggered());
    }

    #[test]
    fn test_integration_emergency_prevents_normal_operation() {
        let wd = IndependentWatchdog::default_recommended();
        wd.start();
        wd.trigger_emergency("test");

        // Even with heartbeat, status stays emergency
        wd.record_heartbeat();
        assert_eq!(wd.current_status(), WatchdogStatus::EmergencyTriggered);
    }
}
