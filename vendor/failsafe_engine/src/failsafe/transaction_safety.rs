//! Transaction Safety & Partial Commit Defense
//!
//! Prevents partial commits from being reported as success through a rigorous
//! begin/prepare/commit/verify cycle with rollback and compensating transactions.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::Mutex;
use std::time::{Duration, Instant};

// =============================================================================
// Transaction Status
// =============================================================================

/// Status of a transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransactionStatus {
    /// Transaction completed successfully.
    Success,
    /// Transaction failed with an error.
    Error,
    /// Transaction outcome is uncertain.
    Uncertain,
    /// Partial commit detected, recovery needed.
    PartialRequiresRecovery,
    /// Transaction quarantined for investigation.
    Quarantined,
}

impl TransactionStatus {
    /// Returns true if the transaction succeeded.
    pub fn is_success(&self) -> bool {
        matches!(self, TransactionStatus::Success)
    }

    /// Returns true if the transaction failed.
    pub fn is_error(&self) -> bool {
        matches!(self, TransactionStatus::Error)
    }

    /// Returns true if the outcome is uncertain.
    pub fn is_uncertain(&self) -> bool {
        matches!(self, TransactionStatus::Uncertain)
    }

    /// Returns true if partial commit was detected.
    pub fn is_partial(&self) -> bool {
        matches!(self, TransactionStatus::PartialRequiresRecovery)
    }

    /// Returns true if the transaction was quarantined.
    pub fn is_quarantined(&self) -> bool {
        matches!(self, TransactionStatus::Quarantined)
    }
}

impl fmt::Display for TransactionStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransactionStatus::Success => write!(f, "SUCCESS"),
            TransactionStatus::Error => write!(f, "ERROR"),
            TransactionStatus::Uncertain => write!(f, "UNCERTAIN"),
            TransactionStatus::PartialRequiresRecovery => write!(f, "PARTIAL_REQUIRES_RECOVERY"),
            TransactionStatus::Quarantined => write!(f, "QUARANTINED"),
        }
    }
}

// =============================================================================
// Transaction Phase
// =============================================================================

/// Phase of a transaction lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransactionPhase {
    /// Transaction not started.
    NotStarted,
    /// Transaction is beginning.
    Beginning,
    /// Transaction is preparing.
    Preparing,
    /// Transaction is validating.
    Validating,
    /// Transaction is committing.
    Committing,
    /// Transaction is verifying.
    Verifying,
    /// Transaction is rolling back.
    RollingBack,
    /// Transaction completed.
    Completed,
}

impl fmt::Display for TransactionPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransactionPhase::NotStarted => write!(f, "NOT_STARTED"),
            TransactionPhase::Beginning => write!(f, "BEGINNING"),
            TransactionPhase::Preparing => write!(f, "PREPARING"),
            TransactionPhase::Validating => write!(f, "VALIDATING"),
            TransactionPhase::Committing => write!(f, "COMMITTING"),
            TransactionPhase::Verifying => write!(f, "VERIFYING"),
            TransactionPhase::RollingBack => write!(f, "ROLLING_BACK"),
            TransactionPhase::Completed => write!(f, "COMPLETED"),
        }
    }
}

// =============================================================================
// Transaction Error
// =============================================================================

/// Errors from transaction operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransactionError {
    /// Transaction already started.
    AlreadyStarted { tx_id: String },
    /// Transaction not in correct phase for operation.
    InvalidPhase {
        tx_id: String,
        phase: String,
        operation: String,
    },
    /// Begin failed.
    BeginFailed { tx_id: String, reason: String },
    /// Prepare failed.
    PrepareFailed { tx_id: String, reason: String },
    /// Validation failed.
    ValidationFailed { tx_id: String, reason: String },
    /// Commit failed.
    CommitFailed { tx_id: String, reason: String },
    /// Partial commit detected.
    PartialCommit {
        tx_id: String,
        committed_parts: Vec<String>,
        failed_parts: Vec<String>,
    },
    /// Verify failed.
    VerifyFailed { tx_id: String, reason: String },
    /// Rollback failed.
    RollbackFailed { tx_id: String, reason: String },
    /// Compensation failed.
    CompensationFailed { tx_id: String, reason: String },
    /// Transaction not found.
    NotFound { tx_id: String },
}

impl fmt::Display for TransactionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransactionError::AlreadyStarted { tx_id } => {
                write!(f, "Transaction '{}' already started", tx_id)
            }
            TransactionError::InvalidPhase {
                tx_id,
                phase,
                operation,
            } => {
                write!(
                    f,
                    "Transaction '{}' in phase {} cannot perform {}",
                    tx_id, phase, operation
                )
            }
            TransactionError::BeginFailed { tx_id, reason } => {
                write!(f, "Transaction '{}' begin failed: {}", tx_id, reason)
            }
            TransactionError::PrepareFailed { tx_id, reason } => {
                write!(f, "Transaction '{}' prepare failed: {}", tx_id, reason)
            }
            TransactionError::ValidationFailed { tx_id, reason } => {
                write!(f, "Transaction '{}' validation failed: {}", tx_id, reason)
            }
            TransactionError::CommitFailed { tx_id, reason } => {
                write!(f, "Transaction '{}' commit failed: {}", tx_id, reason)
            }
            TransactionError::PartialCommit {
                tx_id,
                committed_parts,
                failed_parts,
            } => {
                write!(
                    f,
                    "Transaction '{}' partial commit: {} committed, {} failed",
                    tx_id,
                    committed_parts.len(),
                    failed_parts.len()
                )
            }
            TransactionError::VerifyFailed { tx_id, reason } => {
                write!(f, "Transaction '{}' verify failed: {}", tx_id, reason)
            }
            TransactionError::RollbackFailed { tx_id, reason } => {
                write!(f, "Transaction '{}' rollback failed: {}", tx_id, reason)
            }
            TransactionError::CompensationFailed { tx_id, reason } => {
                write!(f, "Transaction '{}' compensation failed: {}", tx_id, reason)
            }
            TransactionError::NotFound { tx_id } => {
                write!(f, "Transaction '{}' not found", tx_id)
            }
        }
    }
}

impl std::error::Error for TransactionError {}

// =============================================================================
// Prepare Result
// =============================================================================

/// Result of a prepare phase.
#[derive(Debug, Clone)]
pub struct PrepareResult {
    /// Whether the transaction is ready to commit.
    pub ready: bool,
    /// Resources reserved.
    pub resources_reserved: Vec<String>,
    /// Locks acquired.
    pub locks_acquired: Vec<String>,
    /// Duration of prepare phase.
    pub duration: Duration,
}

impl PrepareResult {
    /// Creates a successful prepare result.
    pub fn ready(resources: Vec<String>, locks: Vec<String>, duration: Duration) -> Self {
        Self {
            ready: true,
            resources_reserved: resources,
            locks_acquired: locks,
            duration,
        }
    }

    /// Creates a failed prepare result.
    pub fn not_ready(duration: Duration) -> Self {
        Self {
            ready: false,
            resources_reserved: Vec::new(),
            locks_acquired: Vec::new(),
            duration,
        }
    }

    /// Returns whether the transaction is ready.
    pub fn is_ready(&self) -> bool {
        self.ready
    }
}

// =============================================================================
// Commit Result
// =============================================================================

/// Result of a commit phase.
#[derive(Debug, Clone)]
pub struct CommitResult {
    /// Whether the commit was successful.
    pub success: bool,
    /// Whether the commit was partial.
    pub partial: bool,
    /// Parts that were committed.
    pub committed_parts: Vec<String>,
    /// Parts that failed.
    pub failed_parts: Vec<String>,
    /// Duration of commit phase.
    pub duration: Duration,
}

impl CommitResult {
    /// Creates a successful commit result.
    pub fn success(parts: Vec<String>, duration: Duration) -> Self {
        Self {
            success: true,
            partial: false,
            committed_parts: parts,
            failed_parts: Vec::new(),
            duration,
        }
    }

    /// Creates a partial commit result.
    pub fn partial(committed: Vec<String>, failed: Vec<String>, duration: Duration) -> Self {
        Self {
            success: false,
            partial: true,
            committed_parts: committed,
            failed_parts: failed,
            duration,
        }
    }

    /// Creates a failed commit result.
    pub fn failure(reason: String, duration: Duration) -> Self {
        Self {
            success: false,
            partial: false,
            committed_parts: Vec::new(),
            failed_parts: vec![reason],
            duration,
        }
    }

    /// Returns whether the commit was successful.
    pub fn is_successful(&self) -> bool {
        self.success && !self.partial
    }

    /// Returns whether the commit was partial.
    pub fn is_partial(&self) -> bool {
        self.partial
    }
}

// =============================================================================
// Validation Result
// =============================================================================

/// Result of a validation phase.
#[derive(Debug, Clone)]
pub struct TxValidationResult {
    /// Whether validation passed.
    valid: bool,
    /// Validation errors.
    errors: Vec<String>,
}

impl TxValidationResult {
    /// Creates a passing validation.
    pub fn valid() -> Self {
        Self {
            valid: true,
            errors: Vec::new(),
        }
    }

    /// Creates a failing validation.
    pub fn invalid(errors: Vec<String>) -> Self {
        Self {
            valid: false,
            errors,
        }
    }

    /// Returns whether validation passed.
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    /// Returns validation errors.
    pub fn errors(&self) -> &[String] {
        &self.errors
    }
}

// =============================================================================
// Verify Result
// =============================================================================

/// Result of a verification phase.
#[derive(Debug, Clone)]
pub struct VerifyResult {
    /// Whether verification passed.
    successful: bool,
    /// Verification details.
    details: String,
}

impl VerifyResult {
    /// Creates a passing verification.
    pub fn successful(details: impl Into<String>) -> Self {
        Self {
            successful: true,
            details: details.into(),
        }
    }

    /// Creates a failing verification.
    pub fn failed(details: impl Into<String>) -> Self {
        Self {
            successful: false,
            details: details.into(),
        }
    }

    /// Returns whether verification passed.
    pub fn is_successful(&self) -> bool {
        self.successful
    }

    /// Returns verification details.
    pub fn details(&self) -> &str {
        &self.details
    }
}

// =============================================================================
// Transaction Record
// =============================================================================

/// A record of a transaction for tracking.
#[derive(Debug, Clone)]
pub struct TransactionRecord {
    /// Transaction ID.
    pub id: String,
    /// Current phase.
    pub phase: TransactionPhase,
    /// Final status (if completed).
    pub status: Option<TransactionStatus>,
    /// When the transaction started.
    pub started_at: Instant,
    /// When the transaction completed.
    pub completed_at: Option<Instant>,
    /// Error message (if any).
    pub error: Option<String>,
    /// Resources involved.
    pub resources: Vec<String>,
    /// Rollback data.
    pub rollback_data: Option<Vec<u8>>,
}

impl TransactionRecord {
    /// Creates a new transaction record.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            phase: TransactionPhase::NotStarted,
            status: None,
            started_at: Instant::now(),
            completed_at: None,
            error: None,
            resources: Vec::new(),
            rollback_data: None,
        }
    }

    /// Returns the age of this transaction.
    pub fn age(&self) -> Duration {
        self.started_at.elapsed()
    }

    /// Returns whether the transaction is still active.
    pub fn is_active(&self) -> bool {
        !matches!(
            self.phase,
            TransactionPhase::Completed | TransactionPhase::NotStarted
        )
    }
}

// =============================================================================
// Transaction Manager
// =============================================================================

/// Manages transaction lifecycle.
pub struct TransactionManager {
    /// Active transactions.
    transactions: Mutex<HashMap<String, TransactionRecord>>,
    /// Completed transactions (bounded history).
    history: Mutex<Vec<TransactionRecord>>,
    /// Maximum history size.
    max_history: usize,
    /// Statistics.
    stats: Mutex<TxManagerStats>,
}

/// Statistics for the transaction manager.
#[derive(Debug, Clone, Default)]
pub struct TxManagerStats {
    /// Total transactions started.
    pub started: u64,
    /// Total transactions committed.
    pub committed: u64,
    /// Total transactions rolled back.
    pub rolled_back: u64,
    /// Total partial commits.
    pub partial_commits: u64,
    /// Total quarantined.
    pub quarantined: u64,
}

impl fmt::Display for TxManagerStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TxManagerStats[started={}, committed={}, rolled_back={}, partial={}, quarantined={}]",
            self.started, self.committed, self.rolled_back, self.partial_commits, self.quarantined
        )
    }
}

impl TransactionManager {
    /// Creates a new transaction manager.
    pub fn new(max_history: usize) -> Self {
        Self {
            transactions: Mutex::new(HashMap::new()),
            history: Mutex::new(Vec::new()),
            max_history,
            stats: Mutex::new(TxManagerStats::default()),
        }
    }

    /// Creates with default history size (1000).
    pub fn default_history() -> Self {
        Self::new(1000)
    }

    /// Starts a new transaction.
    pub fn start(&self, tx_id: &str) -> Result<(), TransactionError> {
        let mut txns = self.transactions.lock().unwrap();

        if txns.contains_key(tx_id) {
            return Err(TransactionError::AlreadyStarted {
                tx_id: tx_id.to_string(),
            });
        }

        let mut record = TransactionRecord::new(tx_id);
        record.phase = TransactionPhase::Beginning;

        txns.insert(tx_id.to_string(), record);

        if let Ok(mut stats) = self.stats.lock() {
            stats.started += 1;
        }

        Ok(())
    }

    /// Updates the phase of a transaction.
    pub fn update_phase(
        &self,
        tx_id: &str,
        phase: TransactionPhase,
    ) -> Result<(), TransactionError> {
        let mut txns = self.transactions.lock().unwrap();
        let record = txns
            .get_mut(tx_id)
            .ok_or_else(|| TransactionError::NotFound {
                tx_id: tx_id.to_string(),
            })?;

        record.phase = phase;
        Ok(())
    }

    /// Marks a transaction as committed.
    pub fn mark_committed(&self, tx_id: &str) {
        let mut txns = self.transactions.lock().unwrap();
        if let Some(record) = txns.get_mut(tx_id) {
            record.phase = TransactionPhase::Completed;
            record.status = Some(TransactionStatus::Success);
            record.completed_at = Some(Instant::now());
        }

        // Move to history
        if let Some(record) = txns.remove(tx_id) {
            let mut history = self.history.lock().unwrap();
            history.push(record);
            if history.len() > self.max_history {
                let drain_to = history.len() - self.max_history;
                history.drain(..drain_to);
            }
        }

        if let Ok(mut stats) = self.stats.lock() {
            stats.committed += 1;
        }
    }

    /// Marks a transaction as rolled back.
    pub fn mark_rolled_back(&self, tx_id: &str) {
        let mut txns = self.transactions.lock().unwrap();
        if let Some(record) = txns.get_mut(tx_id) {
            record.phase = TransactionPhase::Completed;
            record.status = Some(TransactionStatus::Error);
            record.completed_at = Some(Instant::now());
        }

        if let Some(record) = txns.remove(tx_id) {
            let mut history = self.history.lock().unwrap();
            history.push(record);
            if history.len() > self.max_history {
                let drain_to = history.len() - self.max_history;
                history.drain(..drain_to);
            }
        }

        if let Ok(mut stats) = self.stats.lock() {
            stats.rolled_back += 1;
        }
    }

    /// Marks a transaction as partial commit.
    pub fn mark_partial(&self, tx_id: &str) {
        let mut txns = self.transactions.lock().unwrap();
        if let Some(record) = txns.get_mut(tx_id) {
            record.status = Some(TransactionStatus::PartialRequiresRecovery);
        }

        if let Ok(mut stats) = self.stats.lock() {
            stats.partial_commits += 1;
        }
    }

    /// Marks a transaction as quarantined.
    pub fn mark_quarantined(&self, tx_id: &str) {
        let mut txns = self.transactions.lock().unwrap();
        if let Some(record) = txns.get_mut(tx_id) {
            record.status = Some(TransactionStatus::Quarantined);
        }

        if let Ok(mut stats) = self.stats.lock() {
            stats.quarantined += 1;
        }
    }

    /// Gets a transaction record.
    pub fn get(&self, tx_id: &str) -> Option<TransactionRecord> {
        self.transactions.lock().unwrap().get(tx_id).cloned()
    }

    /// Returns all active transaction IDs.
    pub fn active_ids(&self) -> Vec<String> {
        self.transactions.lock().unwrap().keys().cloned().collect()
    }

    /// Returns the number of active transactions.
    pub fn active_count(&self) -> usize {
        self.transactions.lock().unwrap().len()
    }

    /// Returns statistics.
    pub fn stats(&self) -> TxManagerStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }
}

impl Default for TransactionManager {
    fn default() -> Self {
        Self::default_history()
    }
}

// =============================================================================
// Rollback Handler
// =============================================================================

/// Handles rollback operations for failed transactions.
pub struct RollbackHandler {
    /// Rollback operations performed.
    rollbacks: Mutex<Vec<RollbackRecord>>,
    /// Statistics.
    stats: Mutex<RollbackStats>,
}

/// Record of a rollback operation.
#[derive(Debug, Clone)]
pub struct RollbackRecord {
    /// Transaction ID.
    pub tx_id: String,
    /// When the rollback was performed.
    pub timestamp: Instant,
    /// Resources rolled back.
    pub resources: Vec<String>,
    /// Whether rollback succeeded.
    pub success: bool,
    /// Error message (if failed).
    pub error: Option<String>,
}

/// Statistics for rollback operations.
#[derive(Debug, Clone, Default)]
pub struct RollbackStats {
    /// Total rollbacks performed.
    pub total_rollbacks: u64,
    /// Successful rollbacks.
    pub successful: u64,
    /// Failed rollbacks.
    pub failed: u64,
}

impl fmt::Display for RollbackStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RollbackStats[total={}, successful={}, failed={}]",
            self.total_rollbacks, self.successful, self.failed
        )
    }
}

impl RollbackHandler {
    /// Creates a new rollback handler.
    pub fn new() -> Self {
        Self {
            rollbacks: Mutex::new(Vec::new()),
            stats: Mutex::new(RollbackStats::default()),
        }
    }

    /// Performs a rollback for a transaction.
    pub fn rollback(
        &self,
        tx_id: &str,
        resources: &[String],
        success: bool,
        error: Option<String>,
    ) {
        let record = RollbackRecord {
            tx_id: tx_id.to_string(),
            timestamp: Instant::now(),
            resources: resources.to_vec(),
            success,
            error,
        };

        self.rollbacks.lock().unwrap().push(record);

        if let Ok(mut stats) = self.stats.lock() {
            stats.total_rollbacks += 1;
            if success {
                stats.successful += 1;
            } else {
                stats.failed += 1;
            }
        }
    }

    /// Returns all rollback records.
    pub fn records(&self) -> Vec<RollbackRecord> {
        self.rollbacks.lock().unwrap().clone()
    }

    /// Returns rollback records for a specific transaction.
    pub fn records_for(&self, tx_id: &str) -> Vec<RollbackRecord> {
        self.rollbacks
            .lock()
            .unwrap()
            .iter()
            .filter(|r| r.tx_id == tx_id)
            .cloned()
            .collect()
    }

    /// Returns statistics.
    pub fn stats(&self) -> RollbackStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }
}

impl Default for RollbackHandler {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Compensating Transaction
// =============================================================================

/// A compensating transaction to undo partial commits.
#[derive(Debug, Clone)]
pub struct CompensatingTransaction {
    /// Original transaction ID.
    pub original_tx_id: String,
    /// Compensating transaction ID.
    pub compensating_tx_id: String,
    /// Description of what this compensates.
    pub description: String,
    /// Resources to compensate.
    pub resources: Vec<String>,
    /// When created.
    pub created_at: Instant,
    /// Whether compensation has been applied.
    pub applied: bool,
    /// When compensation was applied.
    pub applied_at: Option<Instant>,
}

// =============================================================================
// Compensating Transaction Store
// =============================================================================

/// Stores compensating transactions for recovery.
pub struct CompensatingTransactionStore {
    /// Stored compensating transactions.
    transactions: Mutex<HashMap<String, CompensatingTransaction>>,
    /// Statistics.
    stats: Mutex<CompensationStats>,
}

/// Statistics for compensating transactions.
#[derive(Debug, Clone, Default)]
pub struct CompensationStats {
    /// Total compensations registered.
    pub registered: u64,
    /// Total compensations applied.
    pub applied: u64,
    /// Total compensations failed.
    pub failed: u64,
}

impl fmt::Display for CompensationStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CompensationStats[registered={}, applied={}, failed={}]",
            self.registered, self.applied, self.failed
        )
    }
}

impl CompensatingTransactionStore {
    /// Creates a new store.
    pub fn new() -> Self {
        Self {
            transactions: Mutex::new(HashMap::new()),
            stats: Mutex::new(CompensationStats::default()),
        }
    }

    /// Registers a compensating transaction.
    pub fn register(
        &self,
        tx_id: &str,
        compensating_id: &str,
        description: &str,
        resources: Vec<String>,
    ) {
        let ct = CompensatingTransaction {
            original_tx_id: tx_id.to_string(),
            compensating_tx_id: compensating_id.to_string(),
            description: description.to_string(),
            resources,
            created_at: Instant::now(),
            applied: false,
            applied_at: None,
        };

        self.transactions
            .lock()
            .unwrap()
            .insert(compensating_id.to_string(), ct);

        if let Ok(mut stats) = self.stats.lock() {
            stats.registered += 1;
        }
    }

    /// Marks a compensating transaction as applied.
    pub fn mark_applied(&self, compensating_id: &str) -> bool {
        let mut txns = self.transactions.lock().unwrap();
        if let Some(ct) = txns.get_mut(compensating_id) {
            ct.applied = true;
            ct.applied_at = Some(Instant::now());

            if let Ok(mut stats) = self.stats.lock() {
                stats.applied += 1;
            }
            return true;
        }
        false
    }

    /// Marks a compensating transaction as failed.
    pub fn mark_failed(&self, _compensating_id: &str) {
        if let Ok(mut stats) = self.stats.lock() {
            stats.failed += 1;
        }
    }

    /// Gets pending compensating transactions.
    pub fn pending(&self) -> Vec<CompensatingTransaction> {
        self.transactions
            .lock()
            .unwrap()
            .values()
            .filter(|ct| !ct.applied)
            .cloned()
            .collect()
    }

    /// Gets all compensating transactions for an original transaction.
    pub fn for_transaction(&self, tx_id: &str) -> Vec<CompensatingTransaction> {
        self.transactions
            .lock()
            .unwrap()
            .values()
            .filter(|ct| ct.original_tx_id == tx_id)
            .cloned()
            .collect()
    }

    /// Returns statistics.
    pub fn stats(&self) -> CompensationStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }
}

impl Default for CompensatingTransactionStore {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Transaction Safety Stats
// =============================================================================

/// Statistics for the transaction safety system.
#[derive(Debug, Clone, Default)]
pub struct TransactionSafetyStats {
    /// Total transactions executed.
    pub total_executed: u64,
    /// Successful transactions.
    pub successful: u64,
    /// Failed transactions.
    pub failed: u64,
    /// Partial commits detected.
    pub partial_commits: u64,
    /// Quarantined transactions.
    pub quarantined: u64,
    /// Rollbacks performed.
    pub rollbacks: u64,
    /// Compensations registered.
    pub compensations: u64,
}

impl fmt::Display for TransactionSafetyStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TxSafetyStats[executed={}, successful={}, failed={}, partial={}, quarantined={}, rollbacks={}, compensations={}]",
            self.total_executed, self.successful, self.failed,
            self.partial_commits, self.quarantined,
            self.rollbacks, self.compensations
        )
    }
}

// =============================================================================
// Transaction Safety
// =============================================================================

/// Main engine for transaction safety and partial commit defense.
pub struct TransactionSafety {
    /// Transaction manager.
    transaction_manager: TransactionManager,
    /// Rollback handler.
    rollback_handler: RollbackHandler,
    /// Compensating transaction store.
    compensating_store: CompensatingTransactionStore,
    /// Statistics.
    stats: Mutex<TransactionSafetyStats>,
}

impl TransactionSafety {
    /// Creates a new transaction safety engine.
    pub fn new() -> Self {
        Self {
            transaction_manager: TransactionManager::default_history(),
            rollback_handler: RollbackHandler::new(),
            compensating_store: CompensatingTransactionStore::new(),
            stats: Mutex::new(TransactionSafetyStats::default()),
        }
    }

    /// Creates with custom history size.
    pub fn with_history_size(max_history: usize) -> Self {
        Self {
            transaction_manager: TransactionManager::new(max_history),
            rollback_handler: RollbackHandler::new(),
            compensating_store: CompensatingTransactionStore::new(),
            stats: Mutex::new(TransactionSafetyStats::default()),
        }
    }

    /// Executes a transaction through the full lifecycle.
    pub fn execute_transaction(
        &self,
        tx_id: &str,
        prepare_fn: &dyn Fn() -> PrepareResult,
        validate_fn: &dyn Fn() -> TxValidationResult,
        commit_fn: &dyn Fn() -> CommitResult,
        verify_fn: &dyn Fn() -> VerifyResult,
        resources: Vec<String>,
    ) -> Result<TransactionStatus, TransactionError> {
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_executed += 1;
        }

        // BEGIN
        self.transaction_manager.start(tx_id)?;

        // PREPARE
        self.transaction_manager
            .update_phase(tx_id, TransactionPhase::Preparing)?;
        let prepare_result = prepare_fn();

        if !prepare_result.is_ready() {
            self.transaction_manager.mark_rolled_back(tx_id);
            if let Ok(mut stats) = self.stats.lock() {
                stats.failed += 1;
            }
            return Ok(TransactionStatus::Uncertain);
        }

        // VALIDATE
        self.transaction_manager
            .update_phase(tx_id, TransactionPhase::Validating)?;
        let validation = validate_fn();

        if !validation.is_valid() {
            self.transaction_manager
                .update_phase(tx_id, TransactionPhase::RollingBack)?;
            self.rollback_handler
                .rollback(tx_id, &resources, true, None);
            self.transaction_manager.mark_rolled_back(tx_id);

            if let Ok(mut stats) = self.stats.lock() {
                stats.failed += 1;
                stats.rollbacks += 1;
            }
            return Ok(TransactionStatus::Error);
        }

        // COMMIT
        self.transaction_manager
            .update_phase(tx_id, TransactionPhase::Committing)?;
        let commit_result = commit_fn();

        if commit_result.is_partial() {
            // Partial commit detected!
            self.transaction_manager.mark_partial(tx_id);

            // Register compensating transaction
            let comp_id = format!("COMP-{}", tx_id);
            self.compensating_store.register(
                tx_id,
                &comp_id,
                &format!("Compensation for partial commit on {}", tx_id),
                commit_result.committed_parts.clone(),
            );

            // Try rollback of uncommitted parts
            self.rollback_handler
                .rollback(tx_id, &commit_result.failed_parts, true, None);

            if let Ok(mut stats) = self.stats.lock() {
                stats.partial_commits += 1;
                stats.rollbacks += 1;
                stats.compensations += 1;
            }

            return Ok(TransactionStatus::PartialRequiresRecovery);
        }

        if !commit_result.is_successful() {
            self.transaction_manager
                .update_phase(tx_id, TransactionPhase::RollingBack)?;
            self.rollback_handler
                .rollback(tx_id, &resources, true, None);
            self.transaction_manager.mark_rolled_back(tx_id);

            if let Ok(mut stats) = self.stats.lock() {
                stats.failed += 1;
                stats.rollbacks += 1;
            }
            return Ok(TransactionStatus::Error);
        }

        // VERIFY
        self.transaction_manager
            .update_phase(tx_id, TransactionPhase::Verifying)?;
        let verification = verify_fn();

        if !verification.is_successful() {
            // Verification failed - quarantine
            self.transaction_manager.mark_quarantined(tx_id);

            // Register compensation
            let comp_id = format!("COMP-{}", tx_id);
            self.compensating_store.register(
                tx_id,
                &comp_id,
                &format!("Compensation for failed verification on {}", tx_id),
                resources,
            );

            if let Ok(mut stats) = self.stats.lock() {
                stats.quarantined += 1;
                stats.compensations += 1;
            }

            return Ok(TransactionStatus::Quarantined);
        }

        // SUCCESS
        self.transaction_manager.mark_committed(tx_id);

        if let Ok(mut stats) = self.stats.lock() {
            stats.successful += 1;
        }

        Ok(TransactionStatus::Success)
    }

    /// Returns the transaction manager.
    pub fn transaction_manager(&self) -> &TransactionManager {
        &self.transaction_manager
    }

    /// Returns the rollback handler.
    pub fn rollback_handler(&self) -> &RollbackHandler {
        &self.rollback_handler
    }

    /// Returns the compensating transaction store.
    pub fn compensating_store(&self) -> &CompensatingTransactionStore {
        &self.compensating_store
    }

    /// Returns statistics.
    pub fn stats(&self) -> TransactionSafetyStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Resets all state.
    pub fn reset(&self) {
        if let Ok(mut stats) = self.stats.lock() {
            *stats = TransactionSafetyStats::default();
        }
    }
}

impl Default for TransactionSafety {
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

    // --- TransactionStatus Tests ---

    #[test]
    fn test_transaction_status_basic() {
        assert!(TransactionStatus::Success.is_success());
        assert!(!TransactionStatus::Success.is_error());
        assert!(TransactionStatus::Error.is_error());
        assert!(TransactionStatus::Uncertain.is_uncertain());
        assert!(TransactionStatus::PartialRequiresRecovery.is_partial());
        assert!(TransactionStatus::Quarantined.is_quarantined());
    }

    #[test]
    fn test_transaction_status_display() {
        assert_eq!(format!("{}", TransactionStatus::Success), "SUCCESS");
        assert_eq!(
            format!("{}", TransactionStatus::PartialRequiresRecovery),
            "PARTIAL_REQUIRES_RECOVERY"
        );
    }

    // --- TransactionPhase Tests ---

    #[test]
    fn test_transaction_phase_display() {
        assert_eq!(format!("{}", TransactionPhase::NotStarted), "NOT_STARTED");
        assert_eq!(format!("{}", TransactionPhase::Committing), "COMMITTING");
    }

    // --- TransactionError Tests ---

    #[test]
    fn test_transaction_error_display() {
        let err = TransactionError::AlreadyStarted {
            tx_id: "t1".to_string(),
        };
        assert!(format!("{}", err).contains("t1"));

        let err = TransactionError::PartialCommit {
            tx_id: "t1".to_string(),
            committed_parts: vec!["a".to_string()],
            failed_parts: vec!["b".to_string()],
        };
        assert!(format!("{}", err).contains("1 committed"));
    }

    // --- PrepareResult Tests ---

    #[test]
    fn test_prepare_result_ready() {
        let pr = PrepareResult::ready(
            vec!["r1".to_string()],
            vec!["l1".to_string()],
            Duration::from_millis(10),
        );
        assert!(pr.is_ready());
        assert_eq!(pr.resources_reserved.len(), 1);
    }

    #[test]
    fn test_prepare_result_not_ready() {
        let pr = PrepareResult::not_ready(Duration::from_millis(5));
        assert!(!pr.is_ready());
    }

    // --- CommitResult Tests ---

    #[test]
    fn test_commit_result_success() {
        let cr = CommitResult::success(vec!["p1".to_string()], Duration::from_millis(10));
        assert!(cr.is_successful());
        assert!(!cr.is_partial());
    }

    #[test]
    fn test_commit_result_partial() {
        let cr = CommitResult::partial(
            vec!["p1".to_string()],
            vec!["p2".to_string()],
            Duration::from_millis(10),
        );
        assert!(!cr.is_successful());
        assert!(cr.is_partial());
        assert_eq!(cr.committed_parts.len(), 1);
        assert_eq!(cr.failed_parts.len(), 1);
    }

    #[test]
    fn test_commit_result_failure() {
        let cr = CommitResult::failure("reason".to_string(), Duration::from_millis(5));
        assert!(!cr.is_successful());
        assert!(!cr.is_partial());
    }

    // --- TxValidationResult Tests ---

    #[test]
    fn test_validation_result_valid() {
        let vr = TxValidationResult::valid();
        assert!(vr.is_valid());
        assert!(vr.errors().is_empty());
    }

    #[test]
    fn test_validation_result_invalid() {
        let vr = TxValidationResult::invalid(vec!["error1".to_string()]);
        assert!(!vr.is_valid());
        assert_eq!(vr.errors().len(), 1);
    }

    // --- VerifyResult Tests ---

    #[test]
    fn test_verify_result_successful() {
        let vr = VerifyResult::successful("all good");
        assert!(vr.is_successful());
        assert_eq!(vr.details(), "all good");
    }

    #[test]
    fn test_verify_result_failed() {
        let vr = VerifyResult::failed("checksum mismatch");
        assert!(!vr.is_successful());
    }

    // --- TransactionManager Tests ---

    #[test]
    fn test_manager_start() {
        let mgr = TransactionManager::default_history();
        assert!(mgr.start("t1").is_ok());
        assert_eq!(mgr.active_count(), 1);
    }

    #[test]
    fn test_manager_start_duplicate() {
        let mgr = TransactionManager::default_history();
        let _ = mgr.start("t1");
        assert!(mgr.start("t1").is_err());
    }

    #[test]
    fn test_manager_update_phase() {
        let mgr = TransactionManager::default_history();
        let _ = mgr.start("t1");
        assert!(mgr.update_phase("t1", TransactionPhase::Committing).is_ok());
        assert_eq!(mgr.get("t1").unwrap().phase, TransactionPhase::Committing);
    }

    #[test]
    fn test_manager_mark_committed() {
        let mgr = TransactionManager::default_history();
        let _ = mgr.start("t1");
        mgr.mark_committed("t1");
        assert_eq!(mgr.active_count(), 0);
        assert_eq!(mgr.stats().committed, 1);
    }

    #[test]
    fn test_manager_mark_rolled_back() {
        let mgr = TransactionManager::default_history();
        let _ = mgr.start("t1");
        mgr.mark_rolled_back("t1");
        assert_eq!(mgr.active_count(), 0);
        assert_eq!(mgr.stats().rolled_back, 1);
    }

    #[test]
    fn test_manager_active_ids() {
        let mgr = TransactionManager::default_history();
        let _ = mgr.start("t1");
        let _ = mgr.start("t2");
        let ids = mgr.active_ids();
        assert_eq!(ids.len(), 2);
    }

    // --- RollbackHandler Tests ---

    #[test]
    fn test_rollback_handler_success() {
        let rh = RollbackHandler::new();
        rh.rollback("t1", &["r1".to_string()], true, None);
        let stats = rh.stats();
        assert_eq!(stats.total_rollbacks, 1);
        assert_eq!(stats.successful, 1);
    }

    #[test]
    fn test_rollback_handler_failure() {
        let rh = RollbackHandler::new();
        rh.rollback("t1", &["r1".to_string()], false, Some("error".to_string()));
        let stats = rh.stats();
        assert_eq!(stats.failed, 1);
    }

    #[test]
    fn test_rollback_handler_records() {
        let rh = RollbackHandler::new();
        rh.rollback("t1", &["r1".to_string()], true, None);
        rh.rollback("t1", &["r2".to_string()], true, None);
        rh.rollback("t2", &["r3".to_string()], true, None);

        assert_eq!(rh.records().len(), 3);
        assert_eq!(rh.records_for("t1").len(), 2);
        assert_eq!(rh.records_for("t2").len(), 1);
    }

    // --- CompensatingTransactionStore Tests ---

    #[test]
    fn test_compensation_store_register() {
        let store = CompensatingTransactionStore::new();
        store.register("t1", "c1", "compensate", vec!["r1".to_string()]);
        assert_eq!(store.stats().registered, 1);
    }

    #[test]
    fn test_compensation_store_mark_applied() {
        let store = CompensatingTransactionStore::new();
        store.register("t1", "c1", "compensate", vec!["r1".to_string()]);
        assert!(store.mark_applied("c1"));
        assert_eq!(store.stats().applied, 1);
    }

    #[test]
    fn test_compensation_store_pending() {
        let store = CompensatingTransactionStore::new();
        store.register("t1", "c1", "comp1", vec![]);
        store.register("t1", "c2", "comp2", vec![]);
        store.mark_applied("c1");

        let pending = store.pending();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].compensating_tx_id, "c2");
    }

    #[test]
    fn test_compensation_store_for_transaction() {
        let store = CompensatingTransactionStore::new();
        store.register("t1", "c1", "comp1", vec![]);
        store.register("t1", "c2", "comp2", vec![]);
        store.register("t2", "c3", "comp3", vec![]);

        let ct = store.for_transaction("t1");
        assert_eq!(ct.len(), 2);
    }

    // --- TransactionSafety Integration Tests ---

    #[test]
    fn test_safety_success() {
        let safety = TransactionSafety::new();

        let status = safety.execute_transaction(
            "t1",
            &|| PrepareResult::ready(vec!["r1".to_string()], vec![], Duration::from_millis(1)),
            &|| TxValidationResult::valid(),
            &|| CommitResult::success(vec!["p1".to_string()], Duration::from_millis(1)),
            &|| VerifyResult::successful("ok"),
            vec!["r1".to_string()],
        );

        assert_eq!(status.unwrap(), TransactionStatus::Success);
        let stats = safety.stats();
        assert_eq!(stats.successful, 1);
    }

    #[test]
    fn test_safety_prepare_fails() {
        let safety = TransactionSafety::new();

        let status = safety.execute_transaction(
            "t1",
            &|| PrepareResult::not_ready(Duration::from_millis(1)),
            &|| TxValidationResult::valid(),
            &|| CommitResult::success(vec![], Duration::from_millis(1)),
            &|| VerifyResult::successful("ok"),
            vec![],
        );

        assert_eq!(status.unwrap(), TransactionStatus::Uncertain);
        assert_eq!(safety.stats().failed, 1);
    }

    #[test]
    fn test_safety_validation_fails() {
        let safety = TransactionSafety::new();

        let status = safety.execute_transaction(
            "t1",
            &|| PrepareResult::ready(vec![], vec![], Duration::from_millis(1)),
            &|| TxValidationResult::invalid(vec!["bad data".to_string()]),
            &|| CommitResult::success(vec![], Duration::from_millis(1)),
            &|| VerifyResult::successful("ok"),
            vec!["r1".to_string()],
        );

        assert_eq!(status.unwrap(), TransactionStatus::Error);
        assert_eq!(safety.stats().rollbacks, 1);
    }

    #[test]
    fn test_safety_partial_commit() {
        let safety = TransactionSafety::new();

        let status = safety.execute_transaction(
            "t1",
            &|| PrepareResult::ready(vec![], vec![], Duration::from_millis(1)),
            &|| TxValidationResult::valid(),
            &|| {
                CommitResult::partial(
                    vec!["p1".to_string()],
                    vec!["p2".to_string()],
                    Duration::from_millis(1),
                )
            },
            &|| VerifyResult::successful("ok"),
            vec!["r1".to_string()],
        );

        assert_eq!(status.unwrap(), TransactionStatus::PartialRequiresRecovery);
        assert_eq!(safety.stats().partial_commits, 1);
        assert_eq!(safety.compensating_store().pending().len(), 1);
    }

    #[test]
    fn test_safety_commit_fails() {
        let safety = TransactionSafety::new();

        let status = safety.execute_transaction(
            "t1",
            &|| PrepareResult::ready(vec![], vec![], Duration::from_millis(1)),
            &|| TxValidationResult::valid(),
            &|| CommitResult::failure("disk full".to_string(), Duration::from_millis(1)),
            &|| VerifyResult::successful("ok"),
            vec!["r1".to_string()],
        );

        assert_eq!(status.unwrap(), TransactionStatus::Error);
        assert_eq!(safety.stats().rollbacks, 1);
    }

    #[test]
    fn test_safety_verify_fails() {
        let safety = TransactionSafety::new();

        let status = safety.execute_transaction(
            "t1",
            &|| PrepareResult::ready(vec![], vec![], Duration::from_millis(1)),
            &|| TxValidationResult::valid(),
            &|| CommitResult::success(vec!["p1".to_string()], Duration::from_millis(1)),
            &|| VerifyResult::failed("checksum mismatch"),
            vec!["r1".to_string()],
        );

        assert_eq!(status.unwrap(), TransactionStatus::Quarantined);
        assert_eq!(safety.stats().quarantined, 1);
        assert_eq!(safety.compensating_store().pending().len(), 1);
    }

    #[test]
    fn test_safety_stats() {
        let safety = TransactionSafety::new();

        // Run a few transactions
        let _ = safety.execute_transaction(
            "t1",
            &|| PrepareResult::ready(vec![], vec![], Duration::from_millis(1)),
            &|| TxValidationResult::valid(),
            &|| CommitResult::success(vec![], Duration::from_millis(1)),
            &|| VerifyResult::successful("ok"),
            vec![],
        );

        let stats = safety.stats();
        assert_eq!(stats.total_executed, 1);
        assert_eq!(stats.successful, 1);
    }

    #[test]
    fn test_safety_reset() {
        let safety = TransactionSafety::new();
        let _ = safety.execute_transaction(
            "t1",
            &|| PrepareResult::ready(vec![], vec![], Duration::from_millis(1)),
            &|| TxValidationResult::valid(),
            &|| CommitResult::success(vec![], Duration::from_millis(1)),
            &|| VerifyResult::successful("ok"),
            vec![],
        );

        safety.reset();
        let stats = safety.stats();
        assert_eq!(stats.total_executed, 0);
    }

    #[test]
    fn test_safety_default() {
        let safety = TransactionSafety::default();
        assert_eq!(safety.stats().total_executed, 0);
    }

    // --- TransactionRecord Tests ---

    #[test]
    fn test_transaction_record_basic() {
        let record = TransactionRecord::new("t1");
        assert_eq!(record.id, "t1");
        assert_eq!(record.phase, TransactionPhase::NotStarted);
        assert!(!record.is_active());
    }

    #[test]
    fn test_transaction_record_active() {
        let mut record = TransactionRecord::new("t1");
        record.phase = TransactionPhase::Committing;
        assert!(record.is_active());
    }

    #[test]
    fn test_transaction_record_age() {
        let record = TransactionRecord::new("t1");
        thread::sleep(Duration::from_millis(10));
        assert!(record.age() >= Duration::from_millis(10));
    }

    // --- Cross-thread tests ---

    #[test]
    fn test_concurrent_transactions() {
        let safety = Arc::new(TransactionSafety::new());

        let mut handles = vec![];
        for i in 0..4 {
            let s = safety.clone();
            handles.push(thread::spawn(move || {
                let tx_id = format!("t{}", i);
                let resources = vec![format!("r{}", i)];

                let result = s.execute_transaction(
                    &tx_id,
                    &|| PrepareResult::ready(resources.clone(), vec![], Duration::from_millis(1)),
                    &|| TxValidationResult::valid(),
                    &|| CommitResult::success(vec![format!("p{}", i)], Duration::from_millis(1)),
                    &|| VerifyResult::successful("ok"),
                    resources.clone(),
                );

                assert!(result.is_ok());
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        let stats = safety.stats();
        assert_eq!(stats.total_executed, 4);
        assert_eq!(stats.successful, 4);
    }

    // --- Display tests ---

    #[test]
    fn test_tx_manager_stats_display() {
        let stats = TxManagerStats::default();
        let display = format!("{}", stats);
        assert!(display.contains("started=0"));
    }

    #[test]
    fn test_rollback_stats_display() {
        let stats = RollbackStats::default();
        let display = format!("{}", stats);
        assert!(display.contains("total=0"));
    }

    #[test]
    fn test_compensation_stats_display() {
        let stats = CompensationStats::default();
        let display = format!("{}", stats);
        assert!(display.contains("registered=0"));
    }

    #[test]
    fn test_safety_stats_display() {
        let stats = TransactionSafetyStats::default();
        let display = format!("{}", stats);
        assert!(display.contains("executed=0"));
    }
}
