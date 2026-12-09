//! Retry Storm Protection
//!
//! Prevents cascading retry failures through exponential backoff with jitter,
//! per-operation retry budgets, global rate limiting, circuit breakers,
//! idempotency enforcement, and request deduplication.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// =============================================================================
// Exponential Backoff
// =============================================================================

/// Exponential backoff calculator.
#[derive(Debug, Clone)]
pub struct ExponentialBackoff {
    /// Base delay in milliseconds.
    pub base_delay_ms: u64,
    /// Multiplier per attempt.
    pub multiplier: f64,
    /// Maximum delay in milliseconds.
    pub max_delay_ms: u64,
    /// Maximum number of attempts.
    pub max_attempts: u32,
}

impl ExponentialBackoff {
    /// Creates a new exponential backoff with defaults.
    pub fn new() -> Self {
        Self {
            base_delay_ms: 100,
            multiplier: 2.0,
            max_delay_ms: 30_000,
            max_attempts: 5,
        }
    }

    /// Creates with custom parameters.
    pub fn with_params(base_ms: u64, multiplier: f64, max_ms: u64, max_attempts: u32) -> Self {
        Self {
            base_delay_ms: base_ms,
            multiplier: multiplier.clamp(1.0, 10.0),
            max_delay_ms: max_ms,
            max_attempts,
        }
    }

    /// Creates aggressive backoff for critical operations.
    pub fn aggressive() -> Self {
        Self {
            base_delay_ms: 50,
            multiplier: 2.0,
            max_delay_ms: 10_000,
            max_attempts: 3,
        }
    }

    /// Creates conservative backoff for non-critical operations.
    pub fn conservative() -> Self {
        Self {
            base_delay_ms: 200,
            multiplier: 3.0,
            max_delay_ms: 60_000,
            max_attempts: 7,
        }
    }

    /// Calculates the delay for a given attempt number (0-indexed).
    pub fn delay(&self, attempt: u32) -> Duration {
        let delay_ms = (self.base_delay_ms as f64) * self.multiplier.powi(attempt as i32);
        let capped = (delay_ms as u64).min(self.max_delay_ms);
        Duration::from_millis(capped)
    }

    /// Returns true if more attempts are allowed.
    pub fn can_retry(&self, attempt: u32) -> bool {
        attempt < self.max_attempts
    }

    /// Returns the maximum delay.
    pub fn max_delay(&self) -> Duration {
        Duration::from_millis(self.max_delay_ms)
    }
}

impl Default for ExponentialBackoff {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Full Jitter
// =============================================================================

/// Full jitter for randomizing backoff delays.
#[derive(Debug)]
pub struct FullJitter {
    /// Random seed (for deterministic testing).
    seed: Mutex<u64>,
}

impl FullJitter {
    /// Creates a new jitter with a random seed.
    pub fn new() -> Self {
        Self {
            seed: Mutex::new(Instant::now().elapsed().as_nanos() as u64),
        }
    }

    /// Creates with a specific seed (for testing).
    pub fn with_seed(seed: u64) -> Self {
        Self {
            seed: Mutex::new(seed),
        }
    }

    /// Applies full jitter to a delay: random value between 0 and delay.
    pub fn apply(&self, delay: Duration) -> Duration {
        let max_ms = delay.as_millis() as u64;
        if max_ms == 0 {
            return Duration::ZERO;
        }

        // Simple PRNG (xorshift64)
        let random = self.next_random();
        let jittered_ms = random % max_ms;

        Duration::from_millis(jittered_ms)
    }

    /// Returns a random value using xorshift64.
    fn next_random(&self) -> u64 {
        let mut seed = self.seed.lock().unwrap_or_else(|e| e.into_inner());
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }
}

impl Default for FullJitter {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Retry Budget
// =============================================================================

/// Retry budget for a specific operation type.
#[derive(Debug, Clone)]
pub struct RetryBudget {
    /// Maximum retries allowed.
    pub max_retries: u32,
    /// Current retry count.
    pub used: u32,
    /// Time window for budget reset.
    pub window: Duration,
    /// When the budget was last reset.
    pub last_reset: Instant,
}

impl RetryBudget {
    /// Creates a new retry budget.
    pub fn new(max_retries: u32, window: Duration) -> Self {
        Self {
            max_retries,
            used: 0,
            window,
            last_reset: Instant::now(),
        }
    }

    /// Returns remaining retries.
    pub fn remaining(&self) -> u32 {
        self.max_retries.saturating_sub(self.used)
    }

    /// Tries to consume a retry. Returns true if successful.
    pub fn consume(&mut self) -> bool {
        self.maybe_reset();

        if self.used < self.max_retries {
            self.used += 1;
            true
        } else {
            false
        }
    }

    /// Resets the budget if the window has elapsed.
    fn maybe_reset(&mut self) {
        if self.last_reset.elapsed() >= self.window {
            self.used = 0;
            self.last_reset = Instant::now();
        }
    }

    /// Force resets the budget.
    pub fn reset(&mut self) {
        self.used = 0;
        self.last_reset = Instant::now();
    }

    /// Returns usage ratio (0.0 - 1.0+).
    pub fn usage_ratio(&self) -> f64 {
        if self.max_retries == 0 {
            if self.used == 0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            self.used as f64 / self.max_retries as f64
        }
    }
}

// =============================================================================
// Circuit Breaker State
// =============================================================================

/// State of a circuit breaker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitBreakerState {
    /// Normal operation, requests pass through.
    Closed,
    /// Failure threshold exceeded, requests blocked.
    Open,
    /// Testing if the service has recovered.
    HalfOpen,
}

impl fmt::Display for CircuitBreakerState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CircuitBreakerState::Closed => write!(f, "CLOSED"),
            CircuitBreakerState::Open => write!(f, "OPEN"),
            CircuitBreakerState::HalfOpen => write!(f, "HALF_OPEN"),
        }
    }
}

// =============================================================================
// Circuit Breaker
// =============================================================================

/// Circuit breaker to prevent cascading failures.
#[derive(Debug)]
pub struct CircuitBreaker {
    /// Current state.
    state: Mutex<CircuitBreakerState>,
    /// Failure count in current window.
    failure_count: Mutex<u32>,
    /// Success count in half-open state.
    success_count: Mutex<u32>,
    /// Failure threshold to open the circuit.
    failure_threshold: u32,
    /// Success threshold in half-open to close the circuit.
    success_threshold: u32,
    /// Time to wait before trying half-open.
    open_duration: Duration,
    /// When the circuit was opened.
    opened_at: Mutex<Option<Instant>>,
    /// Request count for statistics.
    request_count: Mutex<u64>,
    /// Failure count for statistics.
    total_failures: Mutex<u64>,
}

impl CircuitBreaker {
    /// Creates a new circuit breaker.
    pub fn new(failure_threshold: u32, success_threshold: u32, open_duration: Duration) -> Self {
        Self {
            state: Mutex::new(CircuitBreakerState::Closed),
            failure_count: Mutex::new(0),
            success_count: Mutex::new(0),
            failure_threshold,
            success_threshold,
            open_duration,
            opened_at: Mutex::new(None),
            request_count: Mutex::new(0),
            total_failures: Mutex::new(0),
        }
    }

    /// Creates with default settings (5 failures, 3 successes, 30s open).
    pub fn default_settings() -> Self {
        Self::new(5, 3, Duration::from_secs(30))
    }

    /// Creates with aggressive settings (3 failures, 2 successes, 60s open).
    pub fn aggressive() -> Self {
        Self::new(3, 2, Duration::from_secs(60))
    }

    /// Creates with conservative settings (10 failures, 5 successes, 15s open).
    pub fn conservative() -> Self {
        Self::new(10, 5, Duration::from_secs(15))
    }

    /// Checks if the circuit is open (requests should be blocked).
    pub fn is_open(&self) -> bool {
        let state = self
            .state
            .lock()
            .map(|s| *s)
            .unwrap_or(CircuitBreakerState::Open);

        if state == CircuitBreakerState::Open {
            // Check if we should transition to half-open
            if let Ok(opened_at) = self.opened_at.lock() {
                if let Some(time) = *opened_at {
                    if time.elapsed() >= self.open_duration {
                        drop(opened_at);
                        self.transition_to_half_open();
                        return false;
                    }
                }
            }
            return true;
        }

        false
    }

    /// Records a successful request.
    pub fn record_success(&self) {
        let mut state = self.state.lock().unwrap();

        if *state == CircuitBreakerState::HalfOpen {
            let mut success_count = self.success_count.lock().unwrap();
            *success_count += 1;

            if *success_count >= self.success_threshold {
                // Close the circuit
                *state = CircuitBreakerState::Closed;
                *success_count = 0;
                if let Ok(mut fc) = self.failure_count.lock() {
                    *fc = 0;
                }
            }
        } else {
            // In closed state, reset failure count on success
            if let Ok(mut fc) = self.failure_count.lock() {
                *fc = 0;
            }
        }

        if let Ok(mut rc) = self.request_count.lock() {
            *rc += 1;
        }
    }

    /// Records a failed request.
    pub fn record_failure(&self) {
        let mut state = self.state.lock().unwrap();

        match *state {
            CircuitBreakerState::Closed => {
                let mut failure_count = self.failure_count.lock().unwrap();
                *failure_count += 1;

                if *failure_count >= self.failure_threshold {
                    // Open the circuit
                    *state = CircuitBreakerState::Open;
                    if let Ok(mut opened) = self.opened_at.lock() {
                        *opened = Some(Instant::now());
                    }
                }
            }
            CircuitBreakerState::HalfOpen => {
                // Any failure in half-open reopens the circuit
                *state = CircuitBreakerState::Open;
                if let Ok(mut opened) = self.opened_at.lock() {
                    *opened = Some(Instant::now());
                }
                if let Ok(mut sc) = self.success_count.lock() {
                    *sc = 0;
                }
            }
            CircuitBreakerState::Open => {
                // Already open, just count
            }
        }

        if let Ok(mut rc) = self.request_count.lock() {
            *rc += 1;
        }
        if let Ok(mut tf) = self.total_failures.lock() {
            *tf += 1;
        }
    }

    /// Returns the current state.
    pub fn state(&self) -> CircuitBreakerState {
        self.state
            .lock()
            .map(|s| *s)
            .unwrap_or(CircuitBreakerState::Open)
    }

    /// Returns the failure count.
    pub fn failure_count(&self) -> u32 {
        self.failure_count.lock().map(|c| *c).unwrap_or(0)
    }

    /// Returns request statistics.
    pub fn stats(&self) -> CircuitBreakerStats {
        CircuitBreakerStats {
            state: self.state(),
            failure_count: self.failure_count(),
            request_count: self.request_count.lock().map(|c| *c).unwrap_or(0),
            total_failures: self.total_failures.lock().map(|c| *c).unwrap_or(0),
        }
    }

    /// Force resets the circuit breaker.
    pub fn reset(&self) {
        if let Ok(mut state) = self.state.lock() {
            *state = CircuitBreakerState::Closed;
        }
        if let Ok(mut fc) = self.failure_count.lock() {
            *fc = 0;
        }
        if let Ok(mut sc) = self.success_count.lock() {
            *sc = 0;
        }
        if let Ok(mut opened) = self.opened_at.lock() {
            *opened = None;
        }
    }

    /// Transitions to half-open state.
    fn transition_to_half_open(&self) {
        if let Ok(mut state) = self.state.lock() {
            *state = CircuitBreakerState::HalfOpen;
        }
        if let Ok(mut sc) = self.success_count.lock() {
            *sc = 0;
        }
    }
}

// =============================================================================
// Circuit Breaker Stats
// =============================================================================

/// Statistics for a circuit breaker.
#[derive(Debug, Clone)]
pub struct CircuitBreakerStats {
    pub state: CircuitBreakerState,
    pub failure_count: u32,
    pub request_count: u64,
    pub total_failures: u64,
}

impl fmt::Display for CircuitBreakerStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CircuitBreaker[{}, failures={}, requests={}, total_failures={}]",
            self.state, self.failure_count, self.request_count, self.total_failures
        )
    }
}

// =============================================================================
// Idempotency Store
// =============================================================================

/// Stores idempotency keys to detect duplicate requests.
pub struct IdempotencyStore {
    /// Stored keys with expiry.
    entries: Mutex<HashMap<String, Instant>>,
    /// Time-to-live for entries.
    ttl: Duration,
    /// Maximum entries.
    max_entries: usize,
}

impl IdempotencyStore {
    /// Creates a new idempotency store.
    pub fn new(ttl: Duration, max_entries: usize) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            ttl,
            max_entries,
        }
    }

    /// Creates with default settings (5 minute TTL, 10000 entries).
    pub fn default_settings() -> Self {
        Self::new(Duration::from_secs(300), 10_000)
    }

    /// Checks if a key is a duplicate.
    pub fn has_duplicate(&self, key: &str) -> bool {
        let entries = self.entries.lock().unwrap();

        if let Some(timestamp) = entries.get(key) {
            return timestamp.elapsed() < self.ttl;
        }

        false
    }

    /// Records a key. Returns true if it's a new key (not duplicate).
    pub fn record(&self, key: &str) -> bool {
        let mut entries = self.entries.lock().unwrap();

        // Check for existing valid entry
        if let Some(timestamp) = entries.get(key) {
            if timestamp.elapsed() < self.ttl {
                return false; // Duplicate
            }
        }

        // Evict expired entries if at capacity
        if entries.len() >= self.max_entries {
            let now = Instant::now();
            entries.retain(|_, ts| now.duration_since(*ts) < self.ttl);
        }

        entries.insert(key.to_string(), Instant::now());
        true
    }

    /// Returns the number of stored entries.
    pub fn len(&self) -> usize {
        self.entries.lock().map(|e| e.len()).unwrap_or(0)
    }

    /// Returns true if the store is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clears all entries.
    pub fn clear(&self) {
        if let Ok(mut entries) = self.entries.lock() {
            entries.clear();
        }
    }
}

// =============================================================================
// Deduplicator
// =============================================================================

/// Deduplicates requests based on content hash.
pub struct Deduplicator {
    /// Seen request hashes with timestamps.
    seen: Mutex<HashMap<u64, Instant>>,
    /// Time window for deduplication.
    window: Duration,
    /// Maximum entries.
    max_entries: usize,
}

impl Deduplicator {
    /// Creates a new deduplicator.
    pub fn new(window: Duration, max_entries: usize) -> Self {
        Self {
            seen: Mutex::new(HashMap::new()),
            window,
            max_entries,
        }
    }

    /// Creates with default settings (60 second window, 5000 entries).
    pub fn default_settings() -> Self {
        Self::new(Duration::from_secs(60), 5_000)
    }

    /// Checks if a request hash has been seen recently.
    pub fn is_duplicate(&self, hash: u64) -> bool {
        let seen = self.seen.lock().unwrap();

        if let Some(timestamp) = seen.get(&hash) {
            return timestamp.elapsed() < self.window;
        }

        false
    }

    /// Records a request hash. Returns true if it's new (not duplicate).
    pub fn record(&self, hash: u64) -> bool {
        let mut seen = self.seen.lock().unwrap();

        // Check for existing valid entry
        if let Some(timestamp) = seen.get(&hash) {
            if timestamp.elapsed() < self.window {
                return false; // Duplicate
            }
        }

        // Evict expired entries if at capacity
        if seen.len() >= self.max_entries {
            let now = Instant::now();
            seen.retain(|_, ts| now.duration_since(*ts) < self.window);
        }

        seen.insert(hash, Instant::now());
        true
    }

    /// Returns the number of tracked entries.
    pub fn len(&self) -> usize {
        self.seen.lock().map(|s| s.len()).unwrap_or(0)
    }

    /// Clears all entries.
    pub fn clear(&self) {
        if let Ok(mut seen) = self.seen.lock() {
            seen.clear();
        }
    }
}

// =============================================================================
// Operation Type
// =============================================================================

/// Types of operations for retry budget tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RetryOperationType {
    Read,
    Write,
    Delete,
    Query,
    Mutation,
    Transaction,
    Replication,
    External,
}

impl fmt::Display for RetryOperationType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RetryOperationType::Read => write!(f, "READ"),
            RetryOperationType::Write => write!(f, "WRITE"),
            RetryOperationType::Delete => write!(f, "DELETE"),
            RetryOperationType::Query => write!(f, "QUERY"),
            RetryOperationType::Mutation => write!(f, "MUTATION"),
            RetryOperationType::Transaction => write!(f, "TRANSACTION"),
            RetryOperationType::Replication => write!(f, "REPLICATION"),
            RetryOperationType::External => write!(f, "EXTERNAL"),
        }
    }
}

// =============================================================================
// Retry Decision
// =============================================================================

/// Decision on whether to retry a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RetryDecision {
    /// Retry after the specified delay.
    Retry {
        delay: Duration,
        attempt: u32,
        max_attempts: u32,
    },
    /// Reject the request.
    Reject { reason: String },
}

impl fmt::Display for RetryDecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RetryDecision::Retry {
                delay,
                attempt,
                max_attempts,
            } => {
                write!(
                    f,
                    "RETRY (delay={:?}, attempt={}/{})",
                    delay, attempt, max_attempts
                )
            }
            RetryDecision::Reject { reason } => {
                write!(f, "REJECT ({})", reason)
            }
        }
    }
}

// =============================================================================
// Retry Request
// =============================================================================

/// A request that may need retry.
#[derive(Debug, Clone)]
pub struct RetryRequest {
    /// Unique request ID.
    pub id: String,
    /// Operation type.
    pub operation_type: RetryOperationType,
    /// Current attempt number (0 = first attempt).
    pub attempt: u32,
    /// Idempotency key (if any).
    pub idempotency_key: Option<String>,
    /// Request content hash for deduplication.
    pub content_hash: u64,
    /// Destination identifier.
    pub destination: String,
}

impl RetryRequest {
    /// Creates a new retry request.
    pub fn new(
        id: impl Into<String>,
        operation_type: RetryOperationType,
        destination: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            operation_type,
            attempt: 0,
            idempotency_key: None,
            content_hash: 0,
            destination: destination.into(),
        }
    }

    /// Sets idempotency key.
    pub fn with_idempotency_key(mut self, key: impl Into<String>) -> Self {
        self.idempotency_key = Some(key.into());
        self
    }

    /// Sets content hash.
    pub fn with_content_hash(mut self, hash: u64) -> Self {
        self.content_hash = hash;
        self
    }

    /// Sets attempt number.
    pub fn with_attempt(mut self, attempt: u32) -> Self {
        self.attempt = attempt;
        self
    }
}

// =============================================================================
// Storm Protection Stats
// =============================================================================

/// Statistics for retry storm protection.
#[derive(Debug, Clone, Default)]
pub struct StormProtectionStats {
    /// Total requests processed.
    pub total_requests: u64,
    /// Requests that were retried.
    pub retried: u64,
    /// Requests rejected.
    pub rejected: u64,
    /// Rejections due to global rate limit.
    pub global_rate_rejects: u64,
    /// Rejections due to budget exhaustion.
    pub budget_rejects: u64,
    /// Rejections due to circuit breaker.
    pub circuit_breaker_rejects: u64,
    /// Rejections due to idempotency.
    pub idempotency_rejects: u64,
    /// Rejections due to deduplication.
    pub dedup_rejects: u64,
}

impl fmt::Display for StormProtectionStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "StormStats[total={}, retried={}, rejected={}, global={}, budget={}, circuit={}, idemp={}, dedup={}]",
            self.total_requests, self.retried, self.rejected,
            self.global_rate_rejects, self.budget_rejects,
            self.circuit_breaker_rejects, self.idempotency_rejects,
            self.dedup_rejects
        )
    }
}

// =============================================================================
// Retry Storm Protection
// =============================================================================

/// Prevents cascading retry failures through multiple protection mechanisms.
pub struct RetryStormProtection {
    /// Exponential backoff calculator.
    backoff: ExponentialBackoff,
    /// Full jitter for randomization.
    jitter: FullJitter,
    /// Retry budgets per operation type.
    retry_budgets: Mutex<HashMap<RetryOperationType, RetryBudget>>,
    /// Global retry rate limiter (retries per second).
    global_retry_rate: Mutex<f64>,
    /// Maximum global retry rate.
    max_global_rate: f64,
    /// Circuit breakers per destination.
    circuit_breakers: Mutex<HashMap<String, Arc<CircuitBreaker>>>,
    /// Idempotency store.
    idempotency_store: IdempotencyStore,
    /// Request deduplicator.
    deduplicator: Deduplicator,
    /// Statistics.
    stats: Mutex<StormProtectionStats>,
}

impl RetryStormProtection {
    /// Creates a new retry storm protection system.
    pub fn new() -> Self {
        Self {
            backoff: ExponentialBackoff::new(),
            jitter: FullJitter::new(),
            retry_budgets: Mutex::new(HashMap::new()),
            global_retry_rate: Mutex::new(0.0),
            max_global_rate: 100.0,
            circuit_breakers: Mutex::new(HashMap::new()),
            idempotency_store: IdempotencyStore::default_settings(),
            deduplicator: Deduplicator::default_settings(),
            stats: Mutex::new(StormProtectionStats::default()),
        }
    }

    /// Creates with custom backoff.
    pub fn with_backoff(backoff: ExponentialBackoff) -> Self {
        Self {
            backoff,
            jitter: FullJitter::new(),
            retry_budgets: Mutex::new(HashMap::new()),
            global_retry_rate: Mutex::new(0.0),
            max_global_rate: 100.0,
            circuit_breakers: Mutex::new(HashMap::new()),
            idempotency_store: IdempotencyStore::default_settings(),
            deduplicator: Deduplicator::default_settings(),
            stats: Mutex::new(StormProtectionStats::default()),
        }
    }

    /// Creates with custom max global rate.
    pub fn with_max_rate(max_rate: f64) -> Self {
        Self {
            backoff: ExponentialBackoff::new(),
            jitter: FullJitter::new(),
            retry_budgets: Mutex::new(HashMap::new()),
            global_retry_rate: Mutex::new(0.0),
            max_global_rate: max_rate,
            circuit_breakers: Mutex::new(HashMap::new()),
            idempotency_store: IdempotencyStore::default_settings(),
            deduplicator: Deduplicator::default_settings(),
            stats: Mutex::new(StormProtectionStats::default()),
        }
    }

    /// Sets a retry budget for an operation type.
    pub fn set_retry_budget(&self, op_type: RetryOperationType, budget: RetryBudget) {
        if let Ok(mut budgets) = self.retry_budgets.lock() {
            budgets.insert(op_type, budget);
        }
    }

    /// Gets or creates a retry budget for an operation type.
    pub fn get_or_create_budget(&self, op_type: RetryOperationType) -> RetryBudget {
        if let Ok(mut budgets) = self.retry_budgets.lock() {
            budgets
                .entry(op_type)
                .or_insert_with(|| RetryBudget::new(5, Duration::from_secs(60)))
                .clone()
        } else {
            RetryBudget::new(5, Duration::from_secs(60))
        }
    }

    /// Gets or creates a circuit breaker for a destination.
    pub fn get_or_create_breaker(&self, destination: &str) -> Arc<CircuitBreaker> {
        let mut breakers = self.circuit_breakers.lock().unwrap();
        breakers
            .entry(destination.to_string())
            .or_insert_with(|| Arc::new(CircuitBreaker::default_settings()))
            .clone()
    }

    /// Handles a retry request and returns a decision.
    pub fn handle_retry(&self, request: &RetryRequest) -> RetryDecision {
        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_requests += 1;
        }

        // 1. Check global retry rate
        let current_rate = self.global_retry_rate.lock().map(|r| *r).unwrap_or(0.0);
        if current_rate > self.max_global_rate {
            self.record_reject("global_rate");
            return RetryDecision::Reject {
                reason: format!(
                    "Global retry rate ({:.1}/s) exceeds limit ({:.1}/s)",
                    current_rate, self.max_global_rate
                ),
            };
        }

        // 2. Check idempotency
        if let Some(ref key) = request.idempotency_key {
            if self.idempotency_store.has_duplicate(key) {
                self.record_reject("idempotency");
                return RetryDecision::Reject {
                    reason: format!("Duplicate idempotent request: {}", key),
                };
            }
        }

        // 3. Check deduplication
        if request.content_hash != 0 && self.deduplicator.is_duplicate(request.content_hash) {
            self.record_reject("dedup");
            return RetryDecision::Reject {
                reason: format!("Duplicate request (hash: {:x})", request.content_hash),
            };
        }

        // 4. Check circuit breaker
        {
            let breakers = self.circuit_breakers.lock().unwrap();
            if let Some(breaker) = breakers.get(&request.destination) {
                if breaker.is_open() {
                    self.record_reject("circuit_breaker");
                    return RetryDecision::Reject {
                        reason: format!("Circuit breaker open for {}", request.destination),
                    };
                }
            }
        }

        // 5. Check per-operation retry budget
        {
            let mut budgets = self.retry_budgets.lock().unwrap();
            let budget = budgets
                .entry(request.operation_type)
                .or_insert_with(|| RetryBudget::new(5, Duration::from_secs(60)));

            if budget.remaining() == 0 {
                self.record_reject("budget");
                return RetryDecision::Reject {
                    reason: format!(
                        "Retry budget exhausted for {:?} (used: {}, max: {})",
                        request.operation_type, budget.used, budget.max_retries
                    ),
                };
            }

            // Consume from budget
            budget.consume();
        }

        // 6. Check if max attempts reached
        if !self.backoff.can_retry(request.attempt) {
            self.record_reject("max_attempts");
            return RetryDecision::Reject {
                reason: format!("Max attempts ({}) reached", self.backoff.max_attempts),
            };
        }

        // 7. Calculate backoff with jitter
        let base_delay = self.backoff.delay(request.attempt);
        let jittered_delay = self.jitter.apply(base_delay);

        // Record idempotency key and content hash
        if let Some(ref key) = request.idempotency_key {
            self.idempotency_store.record(key);
        }
        if request.content_hash != 0 {
            self.deduplicator.record(request.content_hash);
        }

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.retried += 1;
        }

        RetryDecision::Retry {
            delay: jittered_delay,
            attempt: request.attempt + 1,
            max_attempts: self.backoff.max_attempts,
        }
    }

    /// Records a success for a destination's circuit breaker.
    pub fn record_success(&self, destination: &str) {
        let breaker = self.get_or_create_breaker(destination);
        breaker.record_success();
    }

    /// Records a failure for a destination's circuit breaker.
    pub fn record_failure(&self, destination: &str) {
        let breaker = self.get_or_create_breaker(destination);
        breaker.record_failure();
    }

    /// Updates the global retry rate.
    pub fn set_global_rate(&self, rate: f64) {
        if let Ok(mut r) = self.global_retry_rate.lock() {
            *r = rate;
        }
    }

    /// Returns the current global retry rate.
    pub fn global_rate(&self) -> f64 {
        self.global_retry_rate.lock().map(|r| *r).unwrap_or(0.0)
    }

    /// Returns statistics.
    pub fn stats(&self) -> StormProtectionStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Resets all state.
    pub fn reset(&self) {
        if let Ok(mut budgets) = self.retry_budgets.lock() {
            for budget in budgets.values_mut() {
                budget.reset();
            }
        }
        if let Ok(mut rate) = self.global_retry_rate.lock() {
            *rate = 0.0;
        }
        if let Ok(breakers) = self.circuit_breakers.lock() {
            for breaker in breakers.values() {
                breaker.reset();
            }
        }
        self.idempotency_store.clear();
        self.deduplicator.clear();
        if let Ok(mut stats) = self.stats.lock() {
            *stats = StormProtectionStats::default();
        }
    }

    /// Records a rejection in stats.
    fn record_reject(&self, category: &str) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.rejected += 1;
            match category {
                "global_rate" => stats.global_rate_rejects += 1,
                "budget" => stats.budget_rejects += 1,
                "circuit_breaker" => stats.circuit_breaker_rejects += 1,
                "idempotency" => stats.idempotency_rejects += 1,
                "dedup" => stats.dedup_rejects += 1,
                _ => {}
            }
        }
    }
}

impl Default for RetryStormProtection {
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

    // --- ExponentialBackoff Tests ---

    #[test]
    fn test_backoff_basic() {
        let backoff = ExponentialBackoff::new();
        assert_eq!(backoff.delay(0), Duration::from_millis(100));
        assert_eq!(backoff.delay(1), Duration::from_millis(200));
        assert_eq!(backoff.delay(2), Duration::from_millis(400));
    }

    #[test]
    fn test_backoff_max_delay() {
        let backoff = ExponentialBackoff::with_params(100, 2.0, 1000, 10);
        assert_eq!(backoff.delay(10), Duration::from_millis(1000));
        assert_eq!(backoff.delay(20), Duration::from_millis(1000));
    }

    #[test]
    fn test_backoff_can_retry() {
        let backoff = ExponentialBackoff::with_params(100, 2.0, 30000, 5);
        assert!(backoff.can_retry(0));
        assert!(backoff.can_retry(4));
        assert!(!backoff.can_retry(5));
    }

    #[test]
    fn test_backoff_aggressive() {
        let backoff = ExponentialBackoff::aggressive();
        assert_eq!(backoff.delay(0), Duration::from_millis(50));
        assert!(!backoff.can_retry(3));
    }

    #[test]
    fn test_backoff_conservative() {
        let backoff = ExponentialBackoff::conservative();
        assert_eq!(backoff.delay(0), Duration::from_millis(200));
        assert!(backoff.can_retry(6));
    }

    #[test]
    fn test_backoff_default() {
        let backoff = ExponentialBackoff::default();
        assert_eq!(backoff.delay(0), Duration::from_millis(100));
    }

    // --- FullJitter Tests ---

    #[test]
    fn test_jitter_range() {
        let jitter = FullJitter::with_seed(42);
        let delay = Duration::from_millis(1000);
        let jittered = jitter.apply(delay);
        assert!(jittered < delay);
    }

    #[test]
    fn test_jitter_zero_delay() {
        let jitter = FullJitter::new();
        let jittered = jitter.apply(Duration::ZERO);
        assert_eq!(jittered, Duration::ZERO);
    }

    #[test]
    fn test_jitter_deterministic() {
        let j1 = FullJitter::with_seed(42);
        let j2 = FullJitter::with_seed(42);
        assert_eq!(
            j1.apply(Duration::from_millis(100)),
            j2.apply(Duration::from_millis(100))
        );
    }

    #[test]
    fn test_jitter_default() {
        let jitter = FullJitter::default();
        let jittered = jitter.apply(Duration::from_millis(100));
        assert!(jittered < Duration::from_millis(100));
    }

    // --- RetryBudget Tests ---

    #[test]
    fn test_budget_basic() {
        let mut budget = RetryBudget::new(3, Duration::from_secs(60));
        assert_eq!(budget.remaining(), 3);
        assert!(budget.consume());
        assert!(budget.consume());
        assert!(budget.consume());
        assert_eq!(budget.remaining(), 0);
        assert!(!budget.consume());
    }

    #[test]
    fn test_budget_usage_ratio() {
        let mut budget = RetryBudget::new(4, Duration::from_secs(60));
        budget.consume();
        assert!((budget.usage_ratio() - 0.25).abs() < 0.001);
    }

    #[test]
    fn test_budget_reset() {
        let mut budget = RetryBudget::new(2, Duration::from_secs(60));
        budget.consume();
        budget.consume();
        assert_eq!(budget.remaining(), 0);
        budget.reset();
        assert_eq!(budget.remaining(), 2);
    }

    #[test]
    fn test_budget_window_reset() {
        let mut budget = RetryBudget::new(1, Duration::from_millis(0));
        budget.consume();
        assert_eq!(budget.remaining(), 0);
        // Window is 0ms, so next consume should reset
        assert!(budget.consume());
    }

    // --- CircuitBreaker Tests ---

    #[test]
    fn test_circuit_breaker_closed() {
        let cb = CircuitBreaker::default_settings();
        assert_eq!(cb.state(), CircuitBreakerState::Closed);
        assert!(!cb.is_open());
    }

    #[test]
    fn test_circuit_breaker_opens_on_failures() {
        let cb = CircuitBreaker::new(3, 2, Duration::from_secs(30));
        cb.record_failure();
        cb.record_failure();
        assert_eq!(cb.state(), CircuitBreakerState::Closed);
        cb.record_failure();
        assert_eq!(cb.state(), CircuitBreakerState::Open);
        assert!(cb.is_open());
    }

    #[test]
    fn test_circuit_breaker_half_open_after_timeout() {
        let cb = CircuitBreaker::new(2, 1, Duration::from_millis(10));
        cb.record_failure();
        cb.record_failure();
        assert_eq!(cb.state(), CircuitBreakerState::Open);

        // Wait for timeout
        thread::sleep(Duration::from_millis(20));

        // Should transition to half-open
        assert!(!cb.is_open());
        assert_eq!(cb.state(), CircuitBreakerState::HalfOpen);
    }

    #[test]
    fn test_circuit_breaker_closes_on_success() {
        let cb = CircuitBreaker::new(2, 2, Duration::from_millis(10));
        cb.record_failure();
        cb.record_failure();
        assert_eq!(cb.state(), CircuitBreakerState::Open);

        thread::sleep(Duration::from_millis(20));
        assert!(!cb.is_open()); // transitions to half-open

        cb.record_success();
        cb.record_success();
        assert_eq!(cb.state(), CircuitBreakerState::Closed);
    }

    #[test]
    fn test_circuit_breaker_reopens_on_failure_in_half_open() {
        let cb = CircuitBreaker::new(2, 2, Duration::from_millis(10));
        cb.record_failure();
        cb.record_failure();

        thread::sleep(Duration::from_millis(20));
        assert!(!cb.is_open()); // half-open

        cb.record_failure();
        assert_eq!(cb.state(), CircuitBreakerState::Open);
    }

    #[test]
    fn test_circuit_breaker_success_resets_failures() {
        let cb = CircuitBreaker::new(3, 2, Duration::from_secs(30));
        cb.record_failure();
        cb.record_failure();
        cb.record_success(); // resets failure count
        cb.record_failure();
        assert_eq!(cb.failure_count(), 1);
        assert_eq!(cb.state(), CircuitBreakerState::Closed);
    }

    #[test]
    fn test_circuit_breaker_stats() {
        let cb = CircuitBreaker::default_settings();
        cb.record_success();
        cb.record_failure();

        let stats = cb.stats();
        assert_eq!(stats.request_count, 2);
        assert_eq!(stats.total_failures, 1);
    }

    #[test]
    fn test_circuit_breaker_reset() {
        let cb = CircuitBreaker::new(2, 1, Duration::from_secs(30));
        cb.record_failure();
        cb.record_failure();
        assert_eq!(cb.state(), CircuitBreakerState::Open);

        cb.reset();
        assert_eq!(cb.state(), CircuitBreakerState::Closed);
    }

    #[test]
    fn test_circuit_breaker_display() {
        assert_eq!(format!("{}", CircuitBreakerState::Closed), "CLOSED");
        assert_eq!(format!("{}", CircuitBreakerState::Open), "OPEN");
        assert_eq!(format!("{}", CircuitBreakerState::HalfOpen), "HALF_OPEN");
    }

    // --- IdempotencyStore Tests ---

    #[test]
    fn test_idempotency_store_basic() {
        let store = IdempotencyStore::default_settings();
        assert!(store.record("key1"));
        assert!(!store.record("key1")); // duplicate
        assert!(store.record("key2"));
    }

    #[test]
    fn test_idempotency_store_has_duplicate() {
        let store = IdempotencyStore::default_settings();
        assert!(!store.has_duplicate("key1"));
        store.record("key1");
        assert!(store.has_duplicate("key1"));
    }

    #[test]
    fn test_idempotency_store_expiry() {
        let store = IdempotencyStore::new(Duration::from_millis(10), 100);
        store.record("key1");
        assert!(store.has_duplicate("key1"));

        thread::sleep(Duration::from_millis(20));
        assert!(!store.has_duplicate("key1")); // expired
    }

    #[test]
    fn test_idempotency_store_clear() {
        let store = IdempotencyStore::default_settings();
        store.record("key1");
        store.record("key2");
        assert_eq!(store.len(), 2);

        store.clear();
        assert_eq!(store.len(), 0);
    }

    #[test]
    fn test_idempotency_store_len() {
        let store = IdempotencyStore::default_settings();
        assert!(store.is_empty());
        store.record("key1");
        assert_eq!(store.len(), 1);
        assert!(!store.is_empty());
    }

    // --- Deduplicator Tests ---

    #[test]
    fn test_deduplicator_basic() {
        let dedup = Deduplicator::default_settings();
        assert!(dedup.record(12345));
        assert!(!dedup.record(12345)); // duplicate
        assert!(dedup.record(67890));
    }

    #[test]
    fn test_deduplicator_is_duplicate() {
        let dedup = Deduplicator::default_settings();
        assert!(!dedup.is_duplicate(12345));
        dedup.record(12345);
        assert!(dedup.is_duplicate(12345));
    }

    #[test]
    fn test_deduplicator_expiry() {
        let dedup = Deduplicator::new(Duration::from_millis(10), 100);
        dedup.record(12345);
        assert!(dedup.is_duplicate(12345));

        thread::sleep(Duration::from_millis(20));
        assert!(!dedup.is_duplicate(12345));
    }

    #[test]
    fn test_deduplicator_clear() {
        let dedup = Deduplicator::default_settings();
        dedup.record(1);
        dedup.record(2);
        assert_eq!(dedup.len(), 2);
        dedup.clear();
        assert_eq!(dedup.len(), 0);
    }

    // --- RetryOperationType Tests ---

    #[test]
    fn test_operation_type_display() {
        assert_eq!(format!("{}", RetryOperationType::Read), "READ");
        assert_eq!(format!("{}", RetryOperationType::Write), "WRITE");
        assert_eq!(format!("{}", RetryOperationType::External), "EXTERNAL");
    }

    // --- RetryDecision Tests ---

    #[test]
    fn test_retry_decision_display() {
        let retry = RetryDecision::Retry {
            delay: Duration::from_millis(100),
            attempt: 1,
            max_attempts: 5,
        };
        assert!(format!("{}", retry).contains("RETRY"));

        let reject = RetryDecision::Reject {
            reason: "test".to_string(),
        };
        assert!(format!("{}", reject).contains("REJECT"));
    }

    // --- RetryRequest Tests ---

    #[test]
    fn test_retry_request_builder() {
        let req = RetryRequest::new("R1", RetryOperationType::Write, "dest")
            .with_idempotency_key("idem-key")
            .with_content_hash(0xDEADBEEF)
            .with_attempt(2);

        assert_eq!(req.id, "R1");
        assert_eq!(req.operation_type, RetryOperationType::Write);
        assert_eq!(req.idempotency_key, Some("idem-key".to_string()));
        assert_eq!(req.content_hash, 0xDEADBEEF);
        assert_eq!(req.attempt, 2);
    }

    // --- StormProtectionStats Tests ---

    #[test]
    fn test_storm_stats_display() {
        let stats = StormProtectionStats::default();
        let display = format!("{}", stats);
        assert!(display.contains("total=0"));
    }

    // --- RetryStormProtection Integration Tests ---

    #[test]
    fn test_protection_creates() {
        let protection = RetryStormProtection::new();
        let stats = protection.stats();
        assert_eq!(stats.total_requests, 0);
    }

    #[test]
    fn test_protection_allows_first_retry() {
        let protection = RetryStormProtection::new();
        let req = RetryRequest::new("R1", RetryOperationType::Read, "dest");

        let decision = protection.handle_retry(&req);
        match decision {
            RetryDecision::Retry { delay, attempt, .. } => {
                assert!(delay < Duration::from_secs(1));
                assert_eq!(attempt, 1);
            }
            _ => panic!("Expected Retry decision"),
        }
    }

    #[test]
    fn test_protection_rejects_max_attempts() {
        let backoff = ExponentialBackoff::with_params(100, 2.0, 1000, 3);
        let protection = RetryStormProtection::with_backoff(backoff);

        let req = RetryRequest::new("R1", RetryOperationType::Read, "dest").with_attempt(3);
        let decision = protection.handle_retry(&req);
        assert!(matches!(decision, RetryDecision::Reject { .. }));
    }

    #[test]
    fn test_protection_rejects_global_rate() {
        let protection = RetryStormProtection::with_max_rate(10.0);
        protection.set_global_rate(15.0);

        let req = RetryRequest::new("R1", RetryOperationType::Read, "dest");
        let decision = protection.handle_retry(&req);
        assert!(matches!(decision, RetryDecision::Reject { .. }));

        let stats = protection.stats();
        assert_eq!(stats.global_rate_rejects, 1);
    }

    #[test]
    fn test_protection_rejects_idempotency() {
        let protection = RetryStormProtection::new();

        let req1 =
            RetryRequest::new("R1", RetryOperationType::Write, "dest").with_idempotency_key("key1");
        let _ = protection.handle_retry(&req1);

        let req2 =
            RetryRequest::new("R2", RetryOperationType::Write, "dest").with_idempotency_key("key1");
        let decision = protection.handle_retry(&req2);
        assert!(matches!(decision, RetryDecision::Reject { .. }));

        let stats = protection.stats();
        assert_eq!(stats.idempotency_rejects, 1);
    }

    #[test]
    fn test_protection_rejects_dedup() {
        let protection = RetryStormProtection::new();

        let req1 =
            RetryRequest::new("R1", RetryOperationType::Read, "dest").with_content_hash(0x1234);
        let _ = protection.handle_retry(&req1);

        let req2 =
            RetryRequest::new("R2", RetryOperationType::Read, "dest").with_content_hash(0x1234);
        let decision = protection.handle_retry(&req2);
        assert!(matches!(decision, RetryDecision::Reject { .. }));

        let stats = protection.stats();
        assert_eq!(stats.dedup_rejects, 1);
    }

    #[test]
    fn test_protection_rejects_circuit_breaker() {
        let protection = RetryStormProtection::new();

        // Get the breaker and trip it
        {
            let mut breakers = protection.circuit_breakers.lock().unwrap();
            let breaker = breakers
                .entry("dest".to_string())
                .or_insert_with(|| Arc::new(CircuitBreaker::new(2, 1, Duration::from_secs(30))));
            let b = breaker.clone();
            b.record_failure();
            b.record_failure();
        }

        let req = RetryRequest::new("R1", RetryOperationType::Read, "dest");
        let decision = protection.handle_retry(&req);
        assert!(matches!(decision, RetryDecision::Reject { .. }));

        let stats = protection.stats();
        assert_eq!(stats.circuit_breaker_rejects, 1);
    }

    #[test]
    fn test_protection_rejects_budget_exhaustion() {
        let protection = RetryStormProtection::new();
        protection.set_retry_budget(
            RetryOperationType::Write,
            RetryBudget::new(2, Duration::from_secs(60)),
        );

        let req1 = RetryRequest::new("R1", RetryOperationType::Write, "dest");
        let _ = protection.handle_retry(&req1);
        let req2 = RetryRequest::new("R2", RetryOperationType::Write, "dest");
        let _ = protection.handle_retry(&req2);
        let req3 = RetryRequest::new("R3", RetryOperationType::Write, "dest");
        let decision = protection.handle_retry(&req3);

        assert!(matches!(decision, RetryDecision::Reject { .. }));
        let stats = protection.stats();
        assert_eq!(stats.budget_rejects, 1);
    }

    #[test]
    fn test_protection_success_records() {
        let protection = RetryStormProtection::new();
        protection.record_success("dest");

        let breakers = protection.circuit_breakers.lock().unwrap();
        let breaker = breakers.get("dest").unwrap();
        assert_eq!(breaker.failure_count(), 0);
    }

    #[test]
    fn test_protection_failure_records() {
        let protection = RetryStormProtection::new();
        protection.record_failure("dest");
        protection.record_failure("dest");

        let breakers = protection.circuit_breakers.lock().unwrap();
        let breaker = breakers.get("dest").unwrap();
        assert_eq!(breaker.failure_count(), 2);
    }

    #[test]
    fn test_protection_stats() {
        let protection = RetryStormProtection::new();
        let req = RetryRequest::new("R1", RetryOperationType::Read, "dest");
        let _ = protection.handle_retry(&req);

        let stats = protection.stats();
        assert_eq!(stats.total_requests, 1);
        assert_eq!(stats.retried, 1);
    }

    #[test]
    fn test_protection_reset() {
        let protection = RetryStormProtection::new();
        let req = RetryRequest::new("R1", RetryOperationType::Read, "dest");
        let _ = protection.handle_retry(&req);

        protection.reset();
        let stats = protection.stats();
        assert_eq!(stats.total_requests, 0);
        assert_eq!(stats.retried, 0);
    }

    #[test]
    fn test_protection_multiple_operations() {
        let protection = RetryStormProtection::new();

        // Different operation types have independent budgets
        let req_read = RetryRequest::new("R1", RetryOperationType::Read, "dest");
        let req_write = RetryRequest::new("W1", RetryOperationType::Write, "dest");

        let d1 = protection.handle_retry(&req_read);
        let d2 = protection.handle_retry(&req_write);

        assert!(matches!(d1, RetryDecision::Retry { .. }));
        assert!(matches!(d2, RetryDecision::Retry { .. }));
    }

    #[test]
    fn test_protection_cross_thread_safety() {
        let protection = Arc::new(RetryStormProtection::new());

        let handles: Vec<_> = (0..4)
            .map(|i| {
                let prot = protection.clone();
                thread::spawn(move || {
                    for j in 0..10 {
                        let req = RetryRequest::new(
                            format!("R{}-{}", i, j),
                            RetryOperationType::Read,
                            "dest",
                        );
                        let _ = prot.handle_retry(&req);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }

        let stats = protection.stats();
        assert_eq!(stats.total_requests, 40);
    }

    #[test]
    fn test_budget_stats_display() {
        let stats = CircuitBreakerStats {
            state: CircuitBreakerState::Closed,
            failure_count: 2,
            request_count: 10,
            total_failures: 2,
        };
        let display = format!("{}", stats);
        assert!(display.contains("CLOSED"));
        assert!(display.contains("failures=2"));
    }

    #[test]
    fn test_protection_default() {
        let protection = RetryStormProtection::default();
        let req = RetryRequest::new("R1", RetryOperationType::Read, "dest");
        let decision = protection.handle_retry(&req);
        assert!(matches!(decision, RetryDecision::Retry { .. }));
    }
}
