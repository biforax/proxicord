//! Resource Governor — Prevents resource exhaustion failures
//!
//! This module enforces SAFETY-010: Subsystem cannot exceed resource envelope.
//! It provides comprehensive resource tracking, admission control, priority
//! scheduling, load shedding, and memory pressure response.
//!
//! # Design Principles
//!
//! - **Bounded Execution**: All operations complete within defined time limits
//! - **Admission Control**: Requests validated against all resource budgets
//! - **Priority Scheduling**: 6-level priority with guaranteed acceptance for critical
//! - **Load Shedding**: Pressure-based rejection of low-priority requests
//! - **Memory Pressure Response**: 4-level graduated response to memory pressure
//! - **Backpressure**: Retry budgets prevent retry storms
//! - **Thread-safe**: Safe for concurrent access from multiple threads
//! - **No unsafe**: Enforced by `#[forbid(unsafe_code)]`

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::Mutex;
use std::time::{Duration, Instant};

// =============================================================================
// Resource Type
// =============================================================================

/// Types of resources the governor tracks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceType {
    Cpu,
    Ram,
    Vram,
    Io,
    Concurrency,
    Queue,
    Retry,
    Connection,
    Latency,
    Storage,
}

impl fmt::Display for ResourceType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResourceType::Cpu => write!(f, "CPU"),
            ResourceType::Ram => write!(f, "RAM"),
            ResourceType::Vram => write!(f, "VRAM"),
            ResourceType::Io => write!(f, "IO"),
            ResourceType::Concurrency => write!(f, "Concurrency"),
            ResourceType::Queue => write!(f, "Queue"),
            ResourceType::Retry => write!(f, "Retry"),
            ResourceType::Connection => write!(f, "Connection"),
            ResourceType::Latency => write!(f, "Latency"),
            ResourceType::Storage => write!(f, "Storage"),
        }
    }
}

// =============================================================================
// Resource Budget
// =============================================================================

/// A tracked resource budget with capacity and usage.
#[derive(Debug, Clone)]
pub struct ResourceBudget {
    /// Maximum capacity.
    pub capacity: f64,
    /// Current usage.
    pub usage: f64,
    /// Budget name for logging.
    pub name: String,
}

impl ResourceBudget {
    /// Creates a new resource budget.
    pub fn new(name: impl Into<String>, capacity: f64) -> Self {
        Self {
            capacity,
            usage: 0.0,
            name: name.into(),
        }
    }

    /// Creates with initial usage.
    pub fn with_usage(name: impl Into<String>, capacity: f64, usage: f64) -> Self {
        Self {
            capacity,
            usage: usage.min(capacity),
            name: name.into(),
        }
    }

    /// Returns the remaining capacity.
    pub fn remaining(&self) -> f64 {
        (self.capacity - self.usage).max(0.0)
    }

    /// Returns the usage ratio (0.0 - 1.0+).
    pub fn usage_ratio(&self) -> f64 {
        if self.capacity == 0.0 {
            if self.usage == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            self.usage / self.capacity
        }
    }

    /// Returns true if the budget has remaining capacity for the given amount.
    pub fn can_acquire(&self, amount: f64) -> bool {
        self.remaining() >= amount
    }

    /// Acquires capacity from the budget. Returns true if successful.
    pub fn acquire(&mut self, amount: f64) -> bool {
        if self.can_acquire(amount) {
            self.usage += amount;
            true
        } else {
            false
        }
    }

    /// Releases capacity back to the budget.
    pub fn release(&mut self, amount: f64) {
        self.usage = (self.usage - amount).max(0.0);
    }

    /// Sets usage directly.
    pub fn set_usage(&mut self, usage: f64) {
        self.usage = usage.min(self.capacity);
    }
}

impl Default for ResourceBudget {
    fn default() -> Self {
        Self::new("unnamed", f64::INFINITY)
    }
}

// =============================================================================
// Resource Priority
// =============================================================================

/// Priority levels for resource allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourcePriority {
    /// Must always be accepted. Safety kernel operations.
    Critical,
    /// Should almost always be accepted. Core safety operations.
    Important,
    /// Standard operations.
    Normal,
    /// Can be deferred if under pressure.
    Deferred,
    /// May be shed under moderate pressure.
    Optional,
    /// First to be shed under any pressure.
    Speculative,
}

impl ResourcePriority {
    /// Returns numeric priority (0 = highest).
    pub fn numeric(&self) -> u8 {
        match self {
            ResourcePriority::Critical => 0,
            ResourcePriority::Important => 1,
            ResourcePriority::Normal => 2,
            ResourcePriority::Deferred => 3,
            ResourcePriority::Optional => 4,
            ResourcePriority::Speculative => 5,
        }
    }

    /// Returns the queue depth for this priority.
    pub fn queue_depth(&self) -> usize {
        match self {
            ResourcePriority::Critical => 0, // Never queued
            ResourcePriority::Important => 1,
            ResourcePriority::Normal => 2,
            ResourcePriority::Deferred => 3,
            ResourcePriority::Optional => 4,
            ResourcePriority::Speculative => 5,
        }
    }
}

impl fmt::Display for ResourcePriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResourcePriority::Critical => write!(f, "CRITICAL"),
            ResourcePriority::Important => write!(f, "IMPORTANT"),
            ResourcePriority::Normal => write!(f, "NORMAL"),
            ResourcePriority::Deferred => write!(f, "DEFERRED"),
            ResourcePriority::Optional => write!(f, "OPTIONAL"),
            ResourcePriority::Speculative => write!(f, "SPECULATIVE"),
        }
    }
}

// =============================================================================
// Admission Result
// =============================================================================

/// Result of an admission control check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmissionResult {
    /// Request admitted immediately.
    Admitted,
    /// Request queued at the given position.
    Queued {
        position: usize,
        estimated_wait_ms: u64,
    },
    /// Request rejected.
    Rejected {
        reason: String,
        resource: ResourceType,
    },
    /// Request shed due to load.
    Shed { reason: String },
}

impl fmt::Display for AdmissionResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdmissionResult::Admitted => write!(f, "ADMITTED"),
            AdmissionResult::Queued {
                position,
                estimated_wait_ms,
            } => {
                write!(f, "QUEUED (pos={}, wait={}ms)", position, estimated_wait_ms)
            }
            AdmissionResult::Rejected { reason, resource } => {
                write!(f, "REJECTED ({}: {})", resource, reason)
            }
            AdmissionResult::Shed { reason } => {
                write!(f, "SHED ({})", reason)
            }
        }
    }
}

// =============================================================================
// Admission Request
// =============================================================================

/// A request for resource admission.
#[derive(Debug, Clone)]
pub struct AdmissionRequest {
    /// Unique request ID.
    pub id: String,
    /// Component making the request.
    pub component: String,
    /// Priority of the request.
    pub priority: ResourcePriority,
    /// CPU estimate (0.0 - 1.0).
    pub cpu_estimate: f64,
    /// RAM estimate in bytes.
    pub ram_estimate: u64,
    /// VRAM estimate in bytes.
    pub vram_estimate: u64,
    /// IO operations estimate.
    pub io_estimate: f64,
    /// Connection slots needed.
    pub connection_estimate: u32,
    /// Latency budget in milliseconds.
    pub latency_budget_ms: u64,
    /// Storage bytes needed.
    pub storage_estimate: u64,
    /// When the request was created.
    pub created_at: Instant,
}

impl AdmissionRequest {
    /// Creates a new admission request.
    pub fn new(
        id: impl Into<String>,
        component: impl Into<String>,
        priority: ResourcePriority,
    ) -> Self {
        Self {
            id: id.into(),
            component: component.into(),
            priority,
            cpu_estimate: 0.01,
            ram_estimate: 1024,
            vram_estimate: 0,
            io_estimate: 0.0,
            connection_estimate: 0,
            latency_budget_ms: 5000,
            storage_estimate: 0,
            created_at: Instant::now(),
        }
    }

    /// Sets CPU estimate.
    pub fn with_cpu(mut self, cpu: f64) -> Self {
        self.cpu_estimate = cpu;
        self
    }

    /// Sets RAM estimate.
    pub fn with_ram(mut self, ram: u64) -> Self {
        self.ram_estimate = ram;
        self
    }

    /// Sets VRAM estimate.
    pub fn with_vram(mut self, vram: u64) -> Self {
        self.vram_estimate = vram;
        self
    }

    /// Sets IO estimate.
    pub fn with_io(mut self, io: f64) -> Self {
        self.io_estimate = io;
        self
    }

    /// Sets connection estimate.
    pub fn with_connections(mut self, conns: u32) -> Self {
        self.connection_estimate = conns;
        self
    }

    /// Sets latency budget.
    pub fn with_latency_budget(mut self, ms: u64) -> Self {
        self.latency_budget_ms = ms;
        self
    }

    /// Sets storage estimate.
    pub fn with_storage(mut self, bytes: u64) -> Self {
        self.storage_estimate = bytes;
        self
    }

    /// Returns the age of this request.
    pub fn age(&self) -> Duration {
        self.created_at.elapsed()
    }
}

// =============================================================================
// Memory Pressure Level
// =============================================================================

/// Levels of memory pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemoryPressureLevel {
    Low,
    Medium,
    High,
    Critical,
}

impl Default for MemoryPressureLevel {
    fn default() -> Self {
        MemoryPressureLevel::Low
    }
}

impl fmt::Display for MemoryPressureLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryPressureLevel::Low => write!(f, "LOW"),
            MemoryPressureLevel::Medium => write!(f, "MEDIUM"),
            MemoryPressureLevel::High => write!(f, "HIGH"),
            MemoryPressureLevel::Critical => write!(f, "CRITICAL"),
        }
    }
}

// =============================================================================
// Memory Action
// =============================================================================

/// Actions to take in response to memory pressure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryAction {
    /// No action needed.
    NoAction,
    /// Flush in-memory caches.
    FlushCache,
    /// Flush all caches.
    FlushAllCaches,
    /// Evict low-priority cached data.
    EvictLowPriority,
    /// Trigger consolidation of fragmented data.
    TriggerConsolidation,
    /// Archive cold data to persistent storage.
    ArchiveColdData,
    /// Reject new write operations.
    RejectNewWrites,
    /// Enter emergency read-only mode.
    EmergencyReadOnly,
    /// Trigger full archive of all data.
    TriggerFullArchive,
    /// Clear speculative/prefetch state.
    ClearSpeculativeState,
}

impl fmt::Display for MemoryAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryAction::NoAction => write!(f, "NO_ACTION"),
            MemoryAction::FlushCache => write!(f, "FLUSH_CACHE"),
            MemoryAction::FlushAllCaches => write!(f, "FLUSH_ALL_CACHES"),
            MemoryAction::EvictLowPriority => write!(f, "EVICT_LOW_PRIORITY"),
            MemoryAction::TriggerConsolidation => write!(f, "TRIGGER_CONSOLIDATION"),
            MemoryAction::ArchiveColdData => write!(f, "ARCHIVE_COLD_DATA"),
            MemoryAction::RejectNewWrites => write!(f, "REJECT_NEW_WRITES"),
            MemoryAction::EmergencyReadOnly => write!(f, "EMERGENCY_READ_ONLY"),
            MemoryAction::TriggerFullArchive => write!(f, "TRIGGER_FULL_ARCHIVE"),
            MemoryAction::ClearSpeculativeState => write!(f, "CLEAR_SPECULATIVE_STATE"),
        }
    }
}

// =============================================================================
// Resource Limits (expanded)
// =============================================================================

/// Resource limits for a component or the system.
#[derive(Debug, Clone)]
pub struct ResourceLimits {
    /// Maximum CPU usage (0.0 - 1.0).
    pub cpu_limit: f64,
    /// Maximum RAM usage in bytes.
    pub ram_limit: u64,
    /// Maximum VRAM usage in bytes.
    pub vram_limit: u64,
    /// Maximum number of concurrent operations.
    pub max_concurrent_operations: u32,
    /// Maximum operation duration.
    pub max_operation_duration: Duration,
    /// Maximum memory allocation per operation.
    pub max_allocation_per_op: u64,
    /// Maximum IO operations per second.
    pub max_io_ops_per_sec: f64,
    /// Maximum queue depth.
    pub max_queue_depth: usize,
    /// Maximum retry count per operation.
    pub max_retries: u32,
    /// Maximum connections.
    pub max_connections: u32,
    /// Maximum latency in milliseconds.
    pub max_latency_ms: u64,
    /// Maximum storage in bytes.
    pub max_storage_bytes: u64,
    /// Load shed threshold (0.0 - 1.0). Shed optional/speculative above this.
    pub load_shed_threshold: f64,
    /// Critical load threshold (0.0 - 1.0). Shed all non-critical above this.
    pub critical_threshold: f64,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            cpu_limit: 1.0,
            ram_limit: u64::MAX,
            vram_limit: u64::MAX,
            max_concurrent_operations: 1000,
            max_operation_duration: Duration::from_secs(30),
            max_allocation_per_op: 1024 * 1024 * 1024,
            max_io_ops_per_sec: f64::INFINITY,
            max_queue_depth: 10_000,
            max_retries: 5,
            max_connections: 1000,
            max_latency_ms: 30_000,
            max_storage_bytes: u64::MAX,
            load_shed_threshold: 0.8,
            critical_threshold: 0.95,
        }
    }
}

impl ResourceLimits {
    /// Creates conservative limits for safety-critical operations.
    pub fn conservative() -> Self {
        Self {
            cpu_limit: 0.5,
            ram_limit: 512 * 1024 * 1024,
            vram_limit: 256 * 1024 * 1024,
            max_concurrent_operations: 100,
            max_operation_duration: Duration::from_secs(5),
            max_allocation_per_op: 64 * 1024 * 1024,
            max_io_ops_per_sec: 1000.0,
            max_queue_depth: 500,
            max_retries: 3,
            max_connections: 100,
            max_latency_ms: 5_000,
            max_storage_bytes: 1024 * 1024 * 1024,
            load_shed_threshold: 0.7,
            critical_threshold: 0.9,
        }
    }

    /// Creates limits for the safety kernel (minimal resources).
    pub fn kernel() -> Self {
        Self {
            cpu_limit: 0.1,
            ram_limit: 64 * 1024 * 1024,
            vram_limit: 0,
            max_concurrent_operations: 10,
            max_operation_duration: Duration::from_millis(100),
            max_allocation_per_op: 1024 * 1024,
            max_io_ops_per_sec: 100.0,
            max_queue_depth: 50,
            max_retries: 1,
            max_connections: 10,
            max_latency_ms: 100,
            max_storage_bytes: 1024 * 1024,
            load_shed_threshold: 0.6,
            critical_threshold: 0.8,
        }
    }
}

// =============================================================================
// Resource Usage
// =============================================================================

/// Current resource usage.
#[derive(Debug, Clone, Default)]
pub struct ResourceUsage {
    /// Current CPU usage (0.0 - 1.0).
    pub cpu: f64,
    /// Current RAM usage in bytes.
    pub ram_bytes: u64,
    /// Current VRAM usage in bytes.
    pub vram_bytes: u64,
    /// Number of concurrent operations.
    pub concurrent_operations: u32,
}

impl ResourceUsage {
    /// Returns true if usage is within limits.
    pub fn within_limits(&self, limits: &ResourceLimits) -> bool {
        self.cpu <= limits.cpu_limit
            && self.ram_bytes <= limits.ram_limit
            && self.vram_bytes <= limits.vram_limit
            && self.concurrent_operations <= limits.max_concurrent_operations
    }

    /// Returns the most exceeded resource (if any).
    pub fn most_exceeded(&self, limits: &ResourceLimits) -> Option<String> {
        let mut max_ratio = 0.0;
        let mut max_resource = None;

        let cpu_ratio = self.cpu / limits.cpu_limit;
        if cpu_ratio > max_ratio {
            max_ratio = cpu_ratio;
            max_resource = Some(format!("CPU: {:.1}%", self.cpu * 100.0));
        }

        let ram_ratio = self.ram_bytes as f64 / limits.ram_limit as f64;
        if ram_ratio > max_ratio {
            max_ratio = ram_ratio;
            max_resource = Some(format!("RAM: {} bytes", self.ram_bytes));
        }

        if max_ratio > 1.0 {
            max_resource
        } else {
            None
        }
    }

    /// Returns the pressure ratio (0.0 - 1.0+).
    pub fn pressure_ratio(&self, limits: &ResourceLimits) -> f64 {
        let cpu_ratio = if limits.cpu_limit > 0.0 {
            self.cpu / limits.cpu_limit
        } else {
            0.0
        };
        let ram_ratio = if limits.ram_limit > 0 {
            self.ram_bytes as f64 / limits.ram_limit as f64
        } else {
            0.0
        };
        let conn_ratio = if limits.max_concurrent_operations > 0 {
            self.concurrent_operations as f64 / limits.max_concurrent_operations as f64
        } else {
            0.0
        };

        cpu_ratio.max(ram_ratio).max(conn_ratio)
    }
}

// =============================================================================
// Execution Timer
// =============================================================================

/// Timer for tracking operation duration.
#[derive(Debug)]
pub struct ExecutionTimer {
    started_at: Instant,
    max_duration: Duration,
}

impl ExecutionTimer {
    /// Creates a new execution timer.
    pub fn new(max_duration: Duration) -> Self {
        Self {
            started_at: Instant::now(),
            max_duration,
        }
    }

    /// Returns the elapsed time.
    pub fn elapsed(&self) -> Duration {
        self.started_at.elapsed()
    }

    /// Returns true if expired.
    pub fn is_expired(&self) -> bool {
        self.started_at.elapsed() > self.max_duration
    }

    /// Returns remaining time.
    pub fn remaining(&self) -> Duration {
        self.max_duration.saturating_sub(self.elapsed())
    }

    /// Returns the percentage of time used.
    pub fn usage_ratio(&self) -> f64 {
        self.elapsed().as_secs_f64() / self.max_duration.as_secs_f64()
    }
}

// =============================================================================
// Admission Controller
// =============================================================================

/// Validates and processes admission requests.
pub struct AdmissionController {
    /// Total requests admitted.
    admitted: Mutex<u64>,
    /// Total requests rejected.
    rejected: Mutex<u64>,
    /// Total requests shed.
    shed: Mutex<u64>,
    /// Total requests queued.
    queued: Mutex<u64>,
    /// Rejection reasons.
    rejection_reasons: Mutex<HashMap<String, u64>>,
}

impl AdmissionController {
    /// Creates a new admission controller.
    pub fn new() -> Self {
        Self {
            admitted: Mutex::new(0),
            rejected: Mutex::new(0),
            shed: Mutex::new(0),
            queued: Mutex::new(0),
            rejection_reasons: Mutex::new(HashMap::new()),
        }
    }

    /// Records an admission.
    pub fn record_admit(&self) {
        if let Ok(mut count) = self.admitted.lock() {
            *count += 1;
        }
    }

    /// Records a rejection.
    pub fn record_reject(&self, reason: &str) {
        if let Ok(mut count) = self.rejected.lock() {
            *count += 1;
        }
        if let Ok(mut reasons) = self.rejection_reasons.lock() {
            *reasons.entry(reason.to_string()).or_insert(0) += 1;
        }
    }

    /// Records a shed.
    pub fn record_shed(&self) {
        if let Ok(mut count) = self.shed.lock() {
            *count += 1;
        }
    }

    /// Records a queue.
    pub fn record_queue(&self) {
        if let Ok(mut count) = self.queued.lock() {
            *count += 1;
        }
    }

    /// Returns admission statistics.
    pub fn stats(&self) -> AdmissionStats {
        AdmissionStats {
            admitted: self.admitted.lock().map(|c| *c).unwrap_or(0),
            rejected: self.rejected.lock().map(|c| *c).unwrap_or(0),
            shed: self.shed.lock().map(|c| *c).unwrap_or(0),
            queued: self.queued.lock().map(|c| *c).unwrap_or(0),
        }
    }
}

impl Default for AdmissionController {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Admission Stats
// =============================================================================

/// Statistics for admission control.
#[derive(Debug, Clone, Default)]
pub struct AdmissionStats {
    pub admitted: u64,
    pub rejected: u64,
    pub shed: u64,
    pub queued: u64,
}

impl fmt::Display for AdmissionStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AdmissionStats[admitted={}, rejected={}, shed={}, queued={}]",
            self.admitted, self.rejected, self.shed, self.queued
        )
    }
}

// =============================================================================
// Priority Queues
// =============================================================================

/// Request queued for later processing.
#[derive(Debug, Clone)]
pub struct QueuedRequest {
    pub request: AdmissionRequest,
    pub queued_at: Instant,
}

/// Priority-based request queues.
pub struct PriorityQueues {
    /// One queue per priority level (0=Critical .. 5=Speculative).
    queues: Mutex<Vec<Vec<QueuedRequest>>>,
    /// Maximum total queue depth.
    max_depth: usize,
}

impl PriorityQueues {
    /// Creates priority queues with the given max depth.
    pub fn new(max_depth: usize) -> Self {
        Self {
            queues: Mutex::new(vec![Vec::new(); 6]),
            max_depth,
        }
    }

    /// Enqueues a request. Returns position if successful.
    pub fn enqueue(&self, request: AdmissionRequest) -> Result<usize, String> {
        let mut queues = self.queues.lock().map_err(|e| e.to_string())?;
        let total: usize = queues.iter().map(|q| q.len()).sum();
        if total >= self.max_depth {
            return Err("Queue full".to_string());
        }

        let priority = request.priority.numeric() as usize;
        let position: usize = queues.iter().take(priority).map(|q| q.len()).sum();
        queues[priority].push(QueuedRequest {
            request,
            queued_at: Instant::now(),
        });

        Ok(position)
    }

    /// Dequeues the highest-priority request.
    pub fn dequeue(&self) -> Option<QueuedRequest> {
        let mut queues = self.queues.lock().ok()?;
        for queue in queues.iter_mut() {
            if !queue.is_empty() {
                return Some(queue.remove(0));
            }
        }
        None
    }

    /// Returns the total queue depth.
    pub fn depth(&self) -> usize {
        self.queues
            .lock()
            .map(|q| q.iter().map(|q| q.len()).sum())
            .unwrap_or(0)
    }

    /// Returns depth for a specific priority level.
    pub fn depth_at(&self, priority: ResourcePriority) -> usize {
        let idx = priority.numeric() as usize;
        self.queues
            .lock()
            .map(|q| q.get(idx).map(|q| q.len()).unwrap_or(0))
            .unwrap_or(0)
    }

    /// Drains all queues.
    pub fn clear(&self) {
        if let Ok(mut queues) = self.queues.lock() {
            for queue in queues.iter_mut() {
                queue.clear();
            }
        }
    }
}

// =============================================================================
// Load Shedder
// =============================================================================

/// Shed load based on system pressure.
pub struct LoadShedder {
    /// Current pressure level (0.0 - 1.0).
    pressure: Mutex<f64>,
    /// Shed count.
    shed_count: Mutex<u64>,
}

impl LoadShedder {
    /// Creates a new load shedder.
    pub fn new() -> Self {
        Self {
            pressure: Mutex::new(0.0),
            shed_count: Mutex::new(0),
        }
    }

    /// Updates the current pressure level.
    pub fn set_pressure(&self, pressure: f64) {
        if let Ok(mut p) = self.pressure.lock() {
            *p = pressure.clamp(0.0, 1.0);
        }
    }

    /// Returns the current pressure level.
    pub fn pressure(&self) -> f64 {
        self.pressure.lock().map(|p| *p).unwrap_or(0.0)
    }

    /// Decides if a request should be shed based on its priority.
    pub fn should_shed(
        &self,
        priority: &ResourcePriority,
        shed_threshold: f64,
        critical_threshold: f64,
    ) -> bool {
        let pressure = self.pressure();

        match priority {
            ResourcePriority::Critical => false, // Never shed critical
            ResourcePriority::Important => pressure > critical_threshold,
            ResourcePriority::Normal => pressure > shed_threshold,
            ResourcePriority::Deferred => pressure > shed_threshold * 0.9,
            ResourcePriority::Optional => pressure > shed_threshold * 0.7,
            ResourcePriority::Speculative => pressure > shed_threshold * 0.5,
        }
    }

    /// Records a shed.
    pub fn record_shed(&self) {
        if let Ok(mut count) = self.shed_count.lock() {
            *count += 1;
        }
    }

    /// Returns the total shed count.
    pub fn shed_count(&self) -> u64 {
        self.shed_count.lock().map(|c| *c).unwrap_or(0)
    }

    /// Resets the shedder.
    pub fn reset(&self) {
        if let Ok(mut p) = self.pressure.lock() {
            *p = 0.0;
        }
        if let Ok(mut c) = self.shed_count.lock() {
            *c = 0;
        }
    }
}

impl Default for LoadShedder {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Governor Stats
// =============================================================================

/// Comprehensive statistics for the resource governor.
#[derive(Debug, Clone, Default)]
pub struct GovernorStats {
    /// Total admission requests.
    pub total_requests: u64,
    /// Requests admitted.
    pub admitted: u64,
    /// Requests rejected.
    pub rejected: u64,
    /// Requests queued.
    pub queued: u64,
    /// Requests shed.
    pub shed: u64,
    /// Current pressure level.
    pub pressure: f64,
    /// Current memory pressure level.
    pub memory_pressure: MemoryPressureLevel,
    /// Active operations.
    pub active_operations: u32,
}

impl fmt::Display for GovernorStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GovernorStats[total={}, admitted={}, rejected={}, queued={}, shed={}, pressure={:.2}, mem={}]",
            self.total_requests, self.admitted, self.rejected, self.queued,
            self.shed, self.pressure, self.memory_pressure
        )
    }
}

// =============================================================================
// Resource Governor (expanded)
// =============================================================================

/// Comprehensive resource governor with admission control, priority scheduling,
/// load shedding, and memory pressure response.
pub struct ResourceGovernor {
    /// Resource budgets.
    budgets: Mutex<HashMap<ResourceType, ResourceBudget>>,
    /// Resource limits.
    limits: Mutex<ResourceLimits>,
    /// Current resource usage per component.
    usage: Mutex<HashMap<String, ResourceUsage>>,
    /// Total resource usage.
    total_usage: Mutex<ResourceUsage>,
    /// Active operations.
    active_operations: Mutex<HashMap<String, Instant>>,
    /// Admission controller.
    admission_controller: AdmissionController,
    /// Priority queues.
    priority_queues: PriorityQueues,
    /// Load shedder.
    load_shedder: LoadShedder,
    /// Retry budgets per component.
    retry_budgets: Mutex<HashMap<String, u32>>,
    /// Memory pressure level.
    memory_pressure: Mutex<MemoryPressureLevel>,
    /// Memory pressure history.
    pressure_history: Mutex<Vec<(Instant, MemoryPressureLevel)>>,
    /// Stats.
    stats: Mutex<GovernorStats>,
}

impl ResourceGovernor {
    /// Creates a new resource governor with default limits.
    pub fn new() -> Self {
        Self::with_limits(ResourceLimits::default())
    }

    /// Creates a resource governor with custom limits.
    pub fn with_limits(limits: ResourceLimits) -> Self {
        let max_queue = limits.max_queue_depth;
        let mut budgets = HashMap::new();

        budgets.insert(
            ResourceType::Cpu,
            ResourceBudget::new("cpu", limits.cpu_limit),
        );
        budgets.insert(
            ResourceType::Ram,
            ResourceBudget::new("ram", limits.ram_limit as f64),
        );
        budgets.insert(
            ResourceType::Vram,
            ResourceBudget::new("vram", limits.vram_limit as f64),
        );
        budgets.insert(
            ResourceType::Io,
            ResourceBudget::new("io", limits.max_io_ops_per_sec),
        );
        budgets.insert(
            ResourceType::Concurrency,
            ResourceBudget::new("concurrency", limits.max_concurrent_operations as f64),
        );
        budgets.insert(
            ResourceType::Queue,
            ResourceBudget::new("queue", max_queue as f64),
        );
        budgets.insert(
            ResourceType::Retry,
            ResourceBudget::new("retry", limits.max_retries as f64),
        );
        budgets.insert(
            ResourceType::Connection,
            ResourceBudget::new("connection", limits.max_connections as f64),
        );
        budgets.insert(
            ResourceType::Latency,
            ResourceBudget::new("latency", limits.max_latency_ms as f64),
        );
        budgets.insert(
            ResourceType::Storage,
            ResourceBudget::new("storage", limits.max_storage_bytes as f64),
        );

        Self {
            budgets: Mutex::new(budgets),
            limits: Mutex::new(limits),
            usage: Mutex::new(HashMap::new()),
            total_usage: Mutex::new(ResourceUsage::default()),
            active_operations: Mutex::new(HashMap::new()),
            admission_controller: AdmissionController::new(),
            priority_queues: PriorityQueues::new(max_queue),
            load_shedder: LoadShedder::new(),
            retry_budgets: Mutex::new(HashMap::new()),
            memory_pressure: Mutex::new(MemoryPressureLevel::Low),
            pressure_history: Mutex::new(Vec::new()),
            stats: Mutex::new(GovernorStats::default()),
        }
    }

    /// Creates a resource governor with kernel-level limits.
    pub fn kernel() -> Self {
        Self::with_limits(ResourceLimits::kernel())
    }

    // -------------------------------------------------------------------------
    // Admission Control
    // -------------------------------------------------------------------------

    /// Admits a request, checking all resource budgets.
    pub fn admit(&self, request: &AdmissionRequest) -> AdmissionResult {
        let limits = match self.limits.lock() {
            Ok(l) => l.clone(),
            Err(_) => {
                return AdmissionResult::Rejected {
                    reason: "Governor locked".to_string(),
                    resource: ResourceType::Concurrency,
                }
            }
        };

        // Critical requests are always admitted (but may trigger load shedding for others)
        if request.priority == ResourcePriority::Critical {
            self.admission_controller.record_admit();
            self.update_stats_admit();
            return AdmissionResult::Admitted;
        }

        // Check load shedding
        if self.load_shedder.should_shed(
            &request.priority,
            limits.load_shed_threshold,
            limits.critical_threshold,
        ) {
            self.admission_controller.record_shed();
            self.load_shedder.record_shed();
            self.update_stats_shed();
            return AdmissionResult::Shed {
                reason: format!(
                    "Load pressure {:.2} exceeds threshold for priority {}",
                    self.load_shedder.pressure(),
                    request.priority
                ),
            };
        }

        // Check all budgets
        if let Some(budgets) = self.budgets.lock().ok() {
            // CPU
            if let Some(cpu) = budgets.get(&ResourceType::Cpu) {
                if !cpu.can_acquire(request.cpu_estimate) {
                    self.admission_controller
                        .record_reject("CPU budget exhausted");
                    self.update_stats_reject();
                    return AdmissionResult::Rejected {
                        reason: format!("CPU budget exhausted (remaining: {:.4})", cpu.remaining()),
                        resource: ResourceType::Cpu,
                    };
                }
            }

            // RAM
            if let Some(ram) = budgets.get(&ResourceType::Ram) {
                if !ram.can_acquire(request.ram_estimate as f64) {
                    self.admission_controller
                        .record_reject("RAM budget exhausted");
                    self.update_stats_reject();
                    return AdmissionResult::Rejected {
                        reason: format!(
                            "RAM budget exhausted (remaining: {})",
                            ram.remaining() as u64
                        ),
                        resource: ResourceType::Ram,
                    };
                }
            }

            // VRAM
            if let Some(vram) = budgets.get(&ResourceType::Vram) {
                if !vram.can_acquire(request.vram_estimate as f64) {
                    self.admission_controller
                        .record_reject("VRAM budget exhausted");
                    self.update_stats_reject();
                    return AdmissionResult::Rejected {
                        reason: format!(
                            "VRAM budget exhausted (remaining: {})",
                            vram.remaining() as u64
                        ),
                        resource: ResourceType::Vram,
                    };
                }
            }

            // Concurrency
            if let Some(conc) = budgets.get(&ResourceType::Concurrency) {
                if !conc.can_acquire(1.0) {
                    self.admission_controller
                        .record_reject("Concurrency limit reached");
                    self.update_stats_reject();
                    return AdmissionResult::Rejected {
                        reason: format!(
                            "Concurrency limit reached (remaining: {})",
                            conc.remaining() as u32
                        ),
                        resource: ResourceType::Concurrency,
                    };
                }
            }

            // Connections
            if request.connection_estimate > 0 {
                if let Some(conn) = budgets.get(&ResourceType::Connection) {
                    if !conn.can_acquire(request.connection_estimate as f64) {
                        self.admission_controller
                            .record_reject("Connection limit reached");
                        self.update_stats_reject();
                        return AdmissionResult::Rejected {
                            reason: format!(
                                "Connection limit reached (remaining: {})",
                                conn.remaining() as u32
                            ),
                            resource: ResourceType::Connection,
                        };
                    }
                }
            }

            // Storage
            if request.storage_estimate > 0 {
                if let Some(stor) = budgets.get(&ResourceType::Storage) {
                    if !stor.can_acquire(request.storage_estimate as f64) {
                        self.admission_controller
                            .record_reject("Storage budget exhausted");
                        self.update_stats_reject();
                        return AdmissionResult::Rejected {
                            reason: format!(
                                "Storage budget exhausted (remaining: {})",
                                stor.remaining() as u64
                            ),
                            resource: ResourceType::Storage,
                        };
                    }
                }
            }
        }

        // Check queue capacity
        let queue_depth = self.priority_queues.depth();
        if queue_depth >= limits.max_queue_depth {
            self.admission_controller.record_reject("Queue full");
            self.update_stats_reject();
            return AdmissionResult::Rejected {
                reason: format!("Queue full (depth: {})", queue_depth),
                resource: ResourceType::Queue,
            };
        }

        // Admit the request
        self.admission_controller.record_admit();
        self.update_stats_admit();
        AdmissionResult::Admitted
    }

    /// Queues a request for later processing.
    pub fn queue_request(&self, request: AdmissionRequest) -> AdmissionResult {
        match self.priority_queues.enqueue(request) {
            Ok(position) => {
                self.admission_controller.record_queue();
                self.update_stats_queue();
                AdmissionResult::Queued {
                    position,
                    estimated_wait_ms: position as u64 * 100, // rough estimate
                }
            }
            Err(reason) => AdmissionResult::Rejected {
                reason,
                resource: ResourceType::Queue,
            },
        }
    }

    /// Dequeues the next request for processing.
    pub fn next_request(&self) -> Option<AdmissionRequest> {
        self.priority_queues.dequeue().map(|qr| qr.request)
    }

    // -------------------------------------------------------------------------
    // Budget Management
    // -------------------------------------------------------------------------

    /// Acquires resources from a budget.
    pub fn acquire(&self, resource: ResourceType, amount: f64) -> bool {
        self.budgets
            .lock()
            .ok()
            .and_then(|mut budgets| budgets.get_mut(&resource).map(|b| b.acquire(amount)))
            .unwrap_or(false)
    }

    /// Releases resources back to a budget.
    pub fn release(&self, resource: ResourceType, amount: f64) {
        if let Ok(mut budgets) = self.budgets.lock() {
            if let Some(budget) = budgets.get_mut(&resource) {
                budget.release(amount);
            }
        }
    }

    /// Returns the remaining capacity for a resource.
    pub fn remaining(&self, resource: ResourceType) -> f64 {
        self.budgets
            .lock()
            .ok()
            .and_then(|budgets| budgets.get(&resource).map(|b| b.remaining()))
            .unwrap_or(0.0)
    }

    /// Returns the usage ratio for a resource.
    pub fn usage_ratio(&self, resource: ResourceType) -> f64 {
        self.budgets
            .lock()
            .ok()
            .and_then(|budgets| budgets.get(&resource).map(|b| b.usage_ratio()))
            .unwrap_or(0.0)
    }

    // -------------------------------------------------------------------------
    // Memory Pressure Response
    // -------------------------------------------------------------------------

    /// Evaluates memory pressure from current usage and returns the pressure level.
    pub fn evaluate_memory_pressure(&self) -> MemoryPressureLevel {
        let usage = match self.total_usage.lock() {
            Ok(u) => u.clone(),
            Err(_) => return MemoryPressureLevel::Low,
        };
        let limits = match self.limits.lock() {
            Ok(l) => l.clone(),
            Err(_) => return MemoryPressureLevel::Low,
        };

        let pressure = usage.pressure_ratio(&limits);

        let level = if pressure > limits.critical_threshold {
            MemoryPressureLevel::Critical
        } else if pressure > limits.load_shed_threshold {
            MemoryPressureLevel::High
        } else if pressure > 0.5 {
            MemoryPressureLevel::Medium
        } else {
            MemoryPressureLevel::Low
        };

        // Update state
        if let Ok(mut mp) = self.memory_pressure.lock() {
            *mp = level;
        }
        if let Ok(mut history) = self.pressure_history.lock() {
            history.push((Instant::now(), level));
            if history.len() > 1000 {
                let drain_to = history.len() - 500;
                history.drain(..drain_to);
            }
        }

        // Update load shedder pressure
        self.load_shedder.set_pressure(pressure);

        level
    }

    /// Returns the actions to take for a given memory pressure level.
    pub fn handle_memory_pressure(&self, level: MemoryPressureLevel) -> Vec<MemoryAction> {
        match level {
            MemoryPressureLevel::Low => vec![MemoryAction::NoAction],
            MemoryPressureLevel::Medium => {
                vec![MemoryAction::FlushCache, MemoryAction::EvictLowPriority]
            }
            MemoryPressureLevel::High => vec![
                MemoryAction::FlushAllCaches,
                MemoryAction::TriggerConsolidation,
                MemoryAction::ArchiveColdData,
                MemoryAction::RejectNewWrites,
            ],
            MemoryPressureLevel::Critical => vec![
                MemoryAction::EmergencyReadOnly,
                MemoryAction::TriggerFullArchive,
                MemoryAction::ClearSpeculativeState,
            ],
        }
    }

    /// Returns the current memory pressure level.
    pub fn memory_pressure_level(&self) -> MemoryPressureLevel {
        self.memory_pressure
            .lock()
            .map(|mp| *mp)
            .unwrap_or(MemoryPressureLevel::Low)
    }

    // -------------------------------------------------------------------------
    // Retry Budget
    // -------------------------------------------------------------------------

    /// Checks if a component has retry budget remaining.
    pub fn has_retry_budget(&self, component: &str) -> bool {
        let max_retries = self.limits.lock().map(|l| l.max_retries).unwrap_or(5);
        self.retry_budgets
            .lock()
            .ok()
            .map(|budgets| budgets.get(component).copied().unwrap_or(0) < max_retries)
            .unwrap_or(true)
    }

    /// Consumes a retry budget unit.
    pub fn consume_retry(&self, component: &str) -> bool {
        if !self.has_retry_budget(component) {
            return false;
        }
        if let Ok(mut budgets) = self.retry_budgets.lock() {
            let count = budgets.entry(component.to_string()).or_insert(0);
            *count += 1;
            true
        } else {
            false
        }
    }

    /// Resets retry budget for a component.
    pub fn reset_retry(&self, component: &str) {
        if let Ok(mut budgets) = self.retry_budgets.lock() {
            budgets.remove(component);
        }
    }

    // -------------------------------------------------------------------------
    // Operation Tracking
    // -------------------------------------------------------------------------

    /// Records the start of an operation.
    pub fn record_operation_start(&self, operation_id: &str) -> Result<(), String> {
        let mut active = self.active_operations.lock().map_err(|e| e.to_string())?;
        active.insert(operation_id.to_string(), Instant::now());

        let mut total = self.total_usage.lock().map_err(|e| e.to_string())?;
        total.concurrent_operations += 1;

        if let Ok(mut budgets) = self.budgets.lock() {
            if let Some(b) = budgets.get_mut(&ResourceType::Concurrency) {
                b.acquire(1.0);
            }
        }

        Ok(())
    }

    /// Records the completion of an operation.
    pub fn record_operation_end(&self, operation_id: &str) -> Result<Duration, String> {
        let mut active = self.active_operations.lock().map_err(|e| e.to_string())?;
        let started = active
            .remove(operation_id)
            .ok_or_else(|| format!("Operation {} not found", operation_id))?;

        let mut total = self.total_usage.lock().map_err(|e| e.to_string())?;
        total.concurrent_operations = total.concurrent_operations.saturating_sub(1);

        if let Ok(mut budgets) = self.budgets.lock() {
            if let Some(b) = budgets.get_mut(&ResourceType::Concurrency) {
                b.release(1.0);
            }
        }

        Ok(started.elapsed())
    }

    /// Checks if an operation can start.
    pub fn check_admission(&self, component: &str, allocation_bytes: u64) -> Result<(), String> {
        let limits = self.limits.lock().map_err(|e| e.to_string())?;
        let total = self.total_usage.lock().map_err(|e| e.to_string())?;

        if total.concurrent_operations >= limits.max_concurrent_operations {
            return Err(format!(
                "Max concurrent operations ({}) reached",
                limits.max_concurrent_operations
            ));
        }

        if allocation_bytes > limits.max_allocation_per_op {
            return Err(format!(
                "Allocation ({} bytes) exceeds per-op limit ({} bytes)",
                allocation_bytes, limits.max_allocation_per_op
            ));
        }

        if total.ram_bytes + allocation_bytes > limits.ram_limit {
            return Err(format!(
                "RAM ({} + {} bytes) would exceed limit ({})",
                total.ram_bytes, allocation_bytes, limits.ram_limit
            ));
        }

        let _ = component;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Usage Tracking
    // -------------------------------------------------------------------------

    /// Updates resource usage for a component.
    pub fn update_usage(&self, component: &str, usage: ResourceUsage) -> Result<(), String> {
        let mut usage_map = self.usage.lock().map_err(|e| e.to_string())?;
        usage_map.insert(component.to_string(), usage);

        let mut total = self.total_usage.lock().map_err(|e| e.to_string())?;
        *total = usage_map
            .values()
            .fold(ResourceUsage::default(), |mut acc, u| {
                acc.cpu += u.cpu;
                acc.ram_bytes += u.ram_bytes;
                acc.vram_bytes += u.vram_bytes;
                acc.concurrent_operations = acc.concurrent_operations.max(u.concurrent_operations);
                acc
            });

        Ok(())
    }

    /// Checks if any component is exceeding its resource limits.
    pub fn check_violations(&self) -> Vec<(String, String)> {
        let limits = match self.limits.lock() {
            Ok(l) => l.clone(),
            Err(_) => return Vec::new(),
        };
        let usage_map = match self.usage.lock() {
            Ok(u) => u.clone(),
            Err(_) => return Vec::new(),
        };

        usage_map
            .iter()
            .filter_map(|(comp, usage)| usage.most_exceeded(&limits).map(|r| (comp.clone(), r)))
            .collect()
    }

    /// Creates an execution timer.
    pub fn create_timer(&self) -> ExecutionTimer {
        let max_duration = self
            .limits
            .lock()
            .map(|l| l.max_operation_duration)
            .unwrap_or_else(|_| ResourceLimits::default().max_operation_duration);
        ExecutionTimer::new(max_duration)
    }

    /// Returns usage for a component.
    pub fn get_usage(&self, component: &str) -> Option<ResourceUsage> {
        self.usage.lock().ok()?.get(component).cloned()
    }

    /// Returns total usage.
    pub fn total_usage(&self) -> ResourceUsage {
        self.total_usage
            .lock()
            .map(|u| u.clone())
            .unwrap_or_default()
    }

    /// Returns active operation count.
    pub fn active_operation_count(&self) -> usize {
        self.active_operations.lock().map(|m| m.len()).unwrap_or(0)
    }

    /// Returns the current resource limits.
    pub fn limits(&self) -> ResourceLimits {
        self.limits.lock().map(|l| l.clone()).unwrap_or_default()
    }

    /// Returns admission controller stats.
    pub fn admission_stats(&self) -> AdmissionStats {
        self.admission_controller.stats()
    }

    /// Returns load shedder pressure.
    pub fn pressure(&self) -> f64 {
        self.load_shedder.pressure()
    }

    /// Returns comprehensive governor stats.
    pub fn governor_stats(&self) -> GovernorStats {
        let admission = self.admission_stats();
        GovernorStats {
            total_requests: admission.admitted
                + admission.rejected
                + admission.shed
                + admission.queued,
            admitted: admission.admitted,
            rejected: admission.rejected,
            queued: admission.queued,
            shed: admission.shed,
            pressure: self.pressure(),
            memory_pressure: self.memory_pressure_level(),
            active_operations: self.active_operation_count() as u32,
        }
    }

    /// Resets all state.
    pub fn reset(&self) {
        if let Ok(mut budgets) = self.budgets.lock() {
            for budget in budgets.values_mut() {
                budget.usage = 0.0;
            }
        }
        if let Ok(mut usage) = self.usage.lock() {
            usage.clear();
        }
        if let Ok(mut total) = self.total_usage.lock() {
            *total = ResourceUsage::default();
        }
        if let Ok(mut active) = self.active_operations.lock() {
            active.clear();
        }
        self.priority_queues.clear();
        self.load_shedder.reset();
        if let Ok(mut retries) = self.retry_budgets.lock() {
            retries.clear();
        }
        if let Ok(mut mp) = self.memory_pressure.lock() {
            *mp = MemoryPressureLevel::Low;
        }
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    fn update_stats_admit(&self) {
        if let Ok(mut s) = self.stats.lock() {
            s.admitted += 1;
            s.total_requests += 1;
        }
    }

    fn update_stats_reject(&self) {
        if let Ok(mut s) = self.stats.lock() {
            s.rejected += 1;
            s.total_requests += 1;
        }
    }

    fn update_stats_shed(&self) {
        if let Ok(mut s) = self.stats.lock() {
            s.shed += 1;
            s.total_requests += 1;
        }
    }

    fn update_stats_queue(&self) {
        if let Ok(mut s) = self.stats.lock() {
            s.queued += 1;
            s.total_requests += 1;
        }
    }
}

impl Default for ResourceGovernor {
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
    fn test_resource_budget_basic() {
        let mut budget = ResourceBudget::new("test", 100.0);
        assert_eq!(budget.remaining(), 100.0);
        assert!(budget.can_acquire(50.0));
        assert!(budget.acquire(50.0));
        assert_eq!(budget.remaining(), 50.0);
        assert!(!budget.can_acquire(60.0));
        budget.release(30.0);
        assert_eq!(budget.remaining(), 80.0);
    }

    #[test]
    fn test_resource_budget_usage_ratio() {
        let mut budget = ResourceBudget::new("test", 100.0);
        budget.acquire(25.0);
        assert!((budget.usage_ratio() - 0.25).abs() < 0.001);
    }

    #[test]
    fn test_resource_budget_set_usage() {
        let mut budget = ResourceBudget::new("test", 100.0);
        budget.set_usage(150.0); // clamped to capacity
        assert_eq!(budget.usage, 100.0);
    }

    #[test]
    fn test_priority_ordering() {
        assert!(ResourcePriority::Critical < ResourcePriority::Important);
        assert!(ResourcePriority::Important < ResourcePriority::Normal);
        assert!(ResourcePriority::Speculative > ResourcePriority::Critical);
    }

    #[test]
    fn test_admission_request_builder() {
        let req = AdmissionRequest::new("R1", "comp", ResourcePriority::Normal)
            .with_cpu(0.5)
            .with_ram(1024 * 1024)
            .with_vram(512 * 1024)
            .with_connections(5)
            .with_storage(1024);

        assert_eq!(req.cpu_estimate, 0.5);
        assert_eq!(req.ram_estimate, 1024 * 1024);
        assert_eq!(req.connection_estimate, 5);
    }

    #[test]
    fn test_governor_admission_normal() {
        let governor = ResourceGovernor::new();
        let req = AdmissionRequest::new("R1", "comp", ResourcePriority::Normal);
        assert_eq!(governor.admit(&req), AdmissionResult::Admitted);
    }

    #[test]
    fn test_governor_admission_critical_always() {
        let governor = ResourceGovernor::new();
        // Set high pressure
        governor.load_shedder.set_pressure(0.99);

        let req = AdmissionRequest::new("R1", "comp", ResourcePriority::Critical);
        assert_eq!(governor.admit(&req), AdmissionResult::Admitted);
    }

    #[test]
    fn test_governor_shed_speculative() {
        let governor = ResourceGovernor::new();
        governor.load_shedder.set_pressure(0.9);

        let req = AdmissionRequest::new("R1", "comp", ResourcePriority::Speculative);
        let result = governor.admit(&req);
        assert!(matches!(result, AdmissionResult::Shed { .. }));
    }

    #[test]
    fn test_governor_queue() {
        let governor = ResourceGovernor::new();
        let req = AdmissionRequest::new("R1", "comp", ResourcePriority::Normal);
        let result = governor.queue_request(req);
        assert!(matches!(result, AdmissionResult::Queued { .. }));
        assert_eq!(governor.priority_queues.depth(), 1);
    }

    #[test]
    fn test_governor_dequeue_priority() {
        let governor = ResourceGovernor::new();

        let r1 = AdmissionRequest::new("R1", "comp", ResourcePriority::Normal);
        let r2 = AdmissionRequest::new("R2", "comp", ResourcePriority::Critical);
        let _ = governor.queue_request(r1);
        let _ = governor.queue_request(r2);

        // Critical should come first
        let next = governor.next_request().unwrap();
        assert_eq!(next.id, "R2");
    }

    #[test]
    fn test_priority_queue_depth() {
        let queues = PriorityQueues::new(10);
        let r1 = AdmissionRequest::new("R1", "c", ResourcePriority::Normal);
        let r2 = AdmissionRequest::new("R2", "c", ResourcePriority::Important);
        queues.enqueue(r1).unwrap();
        queues.enqueue(r2).unwrap();

        assert_eq!(queues.depth(), 2);
        assert!(queues.depth_at(ResourcePriority::Normal) > 0);
    }

    #[test]
    fn test_priority_queue_overflow() {
        let queues = PriorityQueues::new(1);
        let r1 = AdmissionRequest::new("R1", "c", ResourcePriority::Normal);
        let r2 = AdmissionRequest::new("R2", "c", ResourcePriority::Normal);
        queues.enqueue(r1).unwrap();
        let result = queues.enqueue(r2);
        assert!(result.is_err());
    }

    #[test]
    fn test_load_shedder() {
        let shedder = LoadShedder::new();
        shedder.set_pressure(0.85);

        assert!(!shedder.should_shed(&ResourcePriority::Critical, 0.8, 0.95));
        assert!(shedder.should_shed(&ResourcePriority::Speculative, 0.8, 0.95));
    }

    #[test]
    fn test_memory_pressure_low() {
        let governor = ResourceGovernor::new();
        let level = governor.evaluate_memory_pressure();
        assert_eq!(level, MemoryPressureLevel::Low);
    }

    #[test]
    fn test_memory_pressure_high() {
        let governor = ResourceGovernor::new();
        // Set high usage
        governor
            .update_usage(
                "test",
                ResourceUsage {
                    cpu: 0.9,
                    ram_bytes: 900 * 1024 * 1024,
                    vram_bytes: 0,
                    concurrent_operations: 0,
                },
            )
            .unwrap();

        let level = governor.evaluate_memory_pressure();
        assert!(level == MemoryPressureLevel::High || level == MemoryPressureLevel::Critical);
    }

    #[test]
    fn test_memory_actions() {
        let governor = ResourceGovernor::new();

        let low = governor.handle_memory_pressure(MemoryPressureLevel::Low);
        assert_eq!(low, vec![MemoryAction::NoAction]);

        let medium = governor.handle_memory_pressure(MemoryPressureLevel::Medium);
        assert!(medium.contains(&MemoryAction::FlushCache));

        let high = governor.handle_memory_pressure(MemoryPressureLevel::High);
        assert!(high.contains(&MemoryAction::RejectNewWrites));

        let critical = governor.handle_memory_pressure(MemoryPressureLevel::Critical);
        assert!(critical.contains(&MemoryAction::EmergencyReadOnly));
    }

    #[test]
    fn test_retry_budget() {
        let governor = ResourceGovernor::new();
        assert!(governor.has_retry_budget("comp"));
        assert!(governor.consume_retry("comp"));
        assert!(governor.consume_retry("comp"));
        governor.reset_retry("comp");
        assert!(governor.has_retry_budget("comp"));
    }

    #[test]
    fn test_retry_budget_exhausted() {
        let limits = ResourceLimits {
            max_retries: 2,
            ..Default::default()
        };
        let governor = ResourceGovernor::with_limits(limits);
        assert!(governor.consume_retry("comp"));
        assert!(governor.consume_retry("comp"));
        assert!(!governor.has_retry_budget("comp"));
        assert!(!governor.consume_retry("comp"));
    }

    #[test]
    fn test_operation_tracking() {
        let governor = ResourceGovernor::new();
        governor.record_operation_start("op1").unwrap();
        assert_eq!(governor.active_operation_count(), 1);

        let duration = governor.record_operation_end("op1").unwrap();
        assert!(duration < Duration::from_secs(1));
        assert_eq!(governor.active_operation_count(), 0);
    }

    #[test]
    fn test_usage_tracking() {
        let governor = ResourceGovernor::new();
        let usage = ResourceUsage {
            cpu: 0.3,
            ram_bytes: 1024,
            vram_bytes: 0,
            concurrent_operations: 0,
        };
        governor.update_usage("test", usage).unwrap();
        let retrieved = governor.get_usage("test").unwrap();
        assert_eq!(retrieved.cpu, 0.3);
    }

    #[test]
    fn test_violations() {
        let governor = ResourceGovernor::new();
        let usage = ResourceUsage {
            cpu: 1.5,
            ram_bytes: 0,
            vram_bytes: 0,
            concurrent_operations: 0,
        };
        governor.update_usage("test", usage).unwrap();
        let violations = governor.check_violations();
        assert_eq!(violations.len(), 1);
    }

    #[test]
    fn test_budget_acquire_release() {
        let governor = ResourceGovernor::new();
        assert!(governor.acquire(ResourceType::Cpu, 0.5));
        assert!((governor.usage_ratio(ResourceType::Cpu) - 0.5).abs() < 0.01);
        governor.release(ResourceType::Cpu, 0.3);
        assert!((governor.usage_ratio(ResourceType::Cpu) - 0.2).abs() < 0.01);
    }

    #[test]
    fn test_governor_stats() {
        let governor = ResourceGovernor::new();
        let req1 = AdmissionRequest::new("R1", "c", ResourcePriority::Normal);
        governor.admit(&req1);

        let stats = governor.governor_stats();
        assert_eq!(stats.admitted, 1);
        assert_eq!(stats.total_requests, 1);
    }

    #[test]
    fn test_admission_stats() {
        let controller = AdmissionController::new();
        controller.record_admit();
        controller.record_reject("test");
        controller.record_shed();

        let stats = controller.stats();
        assert_eq!(stats.admitted, 1);
        assert_eq!(stats.rejected, 1);
        assert_eq!(stats.shed, 1);
    }

    #[test]
    fn test_reset() {
        let governor = ResourceGovernor::new();
        governor.record_operation_start("op1").unwrap();
        governor
            .update_usage(
                "test",
                ResourceUsage {
                    cpu: 0.5,
                    ram_bytes: 1024,
                    vram_bytes: 0,
                    concurrent_operations: 1,
                },
            )
            .unwrap();

        governor.reset();
        assert_eq!(governor.active_operation_count(), 0);
        assert_eq!(governor.total_usage().cpu, 0.0);
    }

    #[test]
    fn test_limits_conservative() {
        let limits = ResourceLimits::conservative();
        assert_eq!(limits.cpu_limit, 0.5);
        assert_eq!(limits.max_concurrent_operations, 100);
    }

    #[test]
    fn test_limits_kernel() {
        let limits = ResourceLimits::kernel();
        assert_eq!(limits.cpu_limit, 0.1);
        assert_eq!(limits.max_retries, 1);
    }

    #[test]
    fn test_execution_timer() {
        let timer = ExecutionTimer::new(Duration::from_millis(100));
        assert!(!timer.is_expired());
        assert!(timer.remaining() <= Duration::from_millis(100));
    }

    #[test]
    fn test_pressure_history_bounded() {
        let governor = ResourceGovernor::new();
        for _ in 0..1200 {
            governor.evaluate_memory_pressure();
        }
        let history = governor.pressure_history.lock().unwrap();
        assert!(history.len() < 1000);
    }

    #[test]
    fn test_cross_thread_safety() {
        let governor = Arc::new(ResourceGovernor::new());

        let handles: Vec<_> = (0..4)
            .map(|i| {
                let gov = governor.clone();
                thread::spawn(move || {
                    let req =
                        AdmissionRequest::new(format!("R{}", i), "comp", ResourcePriority::Normal);
                    let _ = gov.admit(&req);
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }

        let stats = governor.governor_stats();
        assert_eq!(stats.total_requests, 4);
    }

    #[test]
    fn test_resource_type_display() {
        assert_eq!(format!("{}", ResourceType::Cpu), "CPU");
        assert_eq!(format!("{}", ResourceType::Ram), "RAM");
    }

    #[test]
    fn test_admission_result_display() {
        assert_eq!(format!("{}", AdmissionResult::Admitted), "ADMITTED");
    }

    #[test]
    fn test_memory_pressure_display() {
        assert_eq!(format!("{}", MemoryPressureLevel::Low), "LOW");
        assert_eq!(format!("{}", MemoryPressureLevel::Critical), "CRITICAL");
    }

    #[test]
    fn test_memory_action_display() {
        assert_eq!(format!("{}", MemoryAction::FlushCache), "FLUSH_CACHE");
        assert_eq!(
            format!("{}", MemoryAction::EmergencyReadOnly),
            "EMERGENCY_READ_ONLY"
        );
    }

    #[test]
    fn test_priority_display() {
        assert_eq!(format!("{}", ResourcePriority::Critical), "CRITICAL");
        assert_eq!(format!("{}", ResourcePriority::Speculative), "SPECULATIVE");
    }
}
