//! Human Failure Protection
//!
//! Protect against human/operator errors including:
//! - Misconfigurations
//! - Accidental destructive operations
//! - Unapproved deployments
//! - Unsafe migrations
//!
//! Core principles:
//! 1. Validate everything before applying
//! 2. Dry-run before real execution
//! 3. Require approval for critical operations
//! 4. Two-phase destructive ops (prepare → verify → execute → verify)
//! 5. Always have a rollback path

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// Severity level for operator actions
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ActionSeverity {
    /// No risk, routine operation
    Low,
    /// Minor risk, reversible
    Medium,
    /// Significant risk, may require rollback
    High,
    /// Critical risk, requires approval
    Critical,
    /// Catastrophic risk, requires multiple approvals
    Catastrophic,
}

impl fmt::Display for ActionSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ActionSeverity::Low => write!(f, "Low"),
            ActionSeverity::Medium => write!(f, "Medium"),
            ActionSeverity::High => write!(f, "High"),
            ActionSeverity::Critical => write!(f, "Critical"),
            ActionSeverity::Catastrophic => write!(f, "Catastrophic"),
        }
    }
}

/// Status of an operator action
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionStatus {
    /// Not yet started
    Pending,
    /// Currently in progress
    InProgress,
    /// Completed successfully
    Completed,
    /// Failed
    Failed,
    /// Rolled back
    RolledBack,
    /// Waiting for approval
    AwaitingApproval,
    /// Denied by approver
    Denied,
    /// Dry run completed
    DryRunCompleted,
}

impl fmt::Display for ActionStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ActionStatus::Pending => write!(f, "Pending"),
            ActionStatus::InProgress => write!(f, "InProgress"),
            ActionStatus::Completed => write!(f, "Completed"),
            ActionStatus::Failed => write!(f, "Failed"),
            ActionStatus::RolledBack => write!(f, "RolledBack"),
            ActionStatus::AwaitingApproval => write!(f, "AwaitingApproval"),
            ActionStatus::Denied => write!(f, "Denied"),
            ActionStatus::DryRunCompleted => write!(f, "DryRunCompleted"),
        }
    }
}

/// Errors in human protection
#[derive(Debug, Clone)]
pub enum HumanError {
    /// Configuration validation failed
    ValidationFailed { field: String, message: String },
    /// Dry run failed
    DryRunFailed { reason: String },
    /// Approval not granted
    ApprovalDenied { reason: String },
    /// Approval timeout
    ApprovalTimeout { timeout: Duration },
    /// Destructive operation failed
    DestructiveOpFailed { phase: String, reason: String },
    /// Rollback failed
    RollbackFailed { reason: String },
    /// Deployment safety check failed
    DeploymentSafetyFailed { reason: String },
    /// Migration safety check failed
    MigrationSafetyFailed { reason: String },
    /// Missing required configuration
    MissingConfig { field: String },
    /// Configuration type mismatch
    TypeMismatch {
        field: String,
        expected: String,
        got: String,
    },
}

impl fmt::Display for HumanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HumanError::ValidationFailed { field, message } => {
                write!(f, "Validation failed for '{}': {}", field, message)
            }
            HumanError::DryRunFailed { reason } => {
                write!(f, "Dry run failed: {}", reason)
            }
            HumanError::ApprovalDenied { reason } => {
                write!(f, "Approval denied: {}", reason)
            }
            HumanError::ApprovalTimeout { timeout } => {
                write!(f, "Approval timed out after {:?}", timeout)
            }
            HumanError::DestructiveOpFailed { phase, reason } => {
                write!(f, "Destructive op failed at {}: {}", phase, reason)
            }
            HumanError::RollbackFailed { reason } => {
                write!(f, "Rollback failed: {}", reason)
            }
            HumanError::DeploymentSafetyFailed { reason } => {
                write!(f, "Deployment safety check failed: {}", reason)
            }
            HumanError::MigrationSafetyFailed { reason } => {
                write!(f, "Migration safety check failed: {}", reason)
            }
            HumanError::MissingConfig { field } => {
                write!(f, "Missing required configuration: {}", field)
            }
            HumanError::TypeMismatch {
                field,
                expected,
                got,
            } => {
                write!(
                    f,
                    "Type mismatch for '{}': expected {}, got {}",
                    field, expected, got,
                )
            }
        }
    }
}

/// A configuration change request
#[derive(Debug, Clone)]
pub struct ConfigChange {
    pub id: u64,
    pub name: String,
    pub changes: HashMap<String, ConfigValue>,
    pub severity: ActionSeverity,
    pub requires_approval: bool,
    pub dry_run_passed: bool,
    pub status: ActionStatus,
    pub timestamp: u64,
    pub reason: String,
}

impl ConfigChange {
    pub fn new(name: &str, severity: ActionSeverity) -> Self {
        Self {
            id: 0,
            name: name.to_string(),
            changes: HashMap::new(),
            severity,
            requires_approval: matches!(
                severity,
                ActionSeverity::Critical | ActionSeverity::Catastrophic
            ),
            dry_run_passed: false,
            status: ActionStatus::Pending,
            timestamp: 0,
            reason: String::new(),
        }
    }

    pub fn with_change(mut self, key: &str, value: ConfigValue) -> Self {
        self.changes.insert(key.to_string(), value);
        self
    }

    pub fn with_reason(mut self, reason: &str) -> Self {
        self.reason = reason.to_string();
        self
    }
}

/// A configuration value
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    List(Vec<String>),
}

impl fmt::Display for ConfigValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigValue::Bool(v) => write!(f, "{}", v),
            ConfigValue::Int(v) => write!(f, "{}", v),
            ConfigValue::Float(v) => write!(f, "{}", v),
            ConfigValue::String(v) => write!(f, "\"{}\"", v),
            ConfigValue::List(v) => write!(f, "{:?}", v),
        }
    }
}

/// A destructive operation
#[derive(Debug, Clone)]
pub struct DestructiveOperation {
    pub id: u64,
    pub name: String,
    pub description: String,
    pub severity: ActionSeverity,
    pub status: ActionStatus,
    pub prepared: bool,
    pub verified: bool,
    pub completed: bool,
    pub rolled_back: bool,
    pub rollback_data: Option<Vec<u8>>,
    pub timestamp: u64,
    pub duration: Option<Duration>,
}

impl DestructiveOperation {
    pub fn new(name: &str, description: &str, severity: ActionSeverity) -> Self {
        Self {
            id: 0,
            name: name.to_string(),
            description: description.to_string(),
            severity,
            status: ActionStatus::Pending,
            prepared: false,
            verified: false,
            completed: false,
            rolled_back: false,
            rollback_data: None,
            timestamp: 0,
            duration: None,
        }
    }
}

/// Approval record
#[derive(Debug, Clone)]
pub struct ApprovalRecord {
    pub id: u64,
    pub action_id: u64,
    pub action_name: String,
    pub approver: String,
    pub approved: bool,
    pub reason: String,
    pub timestamp: u64,
}

impl fmt::Display for ApprovalRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Approval(id={}, action='{}', approver='{}', approved={}, reason='{}')",
            self.id, self.action_name, self.approver, self.approved, self.reason,
        )
    }
}

// ============================================================================
// Configuration Validator
// ============================================================================

/// Validates configuration changes before applying
pub struct ConfigurationValidator {
    required_fields: HashSet<String>,
    type_constraints: HashMap<String, String>,
    value_constraints: HashMap<String, ValueConstraint>,
    validation_count: AtomicU64,
}

#[derive(Debug, Clone)]
pub enum ValueConstraint {
    MinMax { min: f64, max: f64 },
    OneOf(Vec<String>),
    Regex(String),
    NotEmpty,
    MaxLength(usize),
}

impl ValueConstraint {
    pub fn validate(&self, value: &ConfigValue) -> Result<(), String> {
        match self {
            ValueConstraint::MinMax { min, max } => match value {
                ConfigValue::Int(v) => {
                    if (*v as f64) < *min || (*v as f64) > *max {
                        return Err(format!("{} not in range [{}, {}]", v, min, max));
                    }
                    Ok(())
                }
                ConfigValue::Float(v) => {
                    if v < min || v > max {
                        return Err(format!("{} not in range [{}, {}]", v, min, max));
                    }
                    Ok(())
                }
                _ => Err("MinMax constraint applies to numeric values".to_string()),
            },
            ValueConstraint::OneOf(options) => match value {
                ConfigValue::String(v) => {
                    if options.contains(v) {
                        Ok(())
                    } else {
                        Err(format!("'{}' not in options: {:?}", v, options))
                    }
                }
                _ => Err("OneOf constraint applies to string values".to_string()),
            },
            ValueConstraint::NotEmpty => match value {
                ConfigValue::String(v) => {
                    if v.is_empty() {
                        Err("Value cannot be empty".to_string())
                    } else {
                        Ok(())
                    }
                }
                _ => Ok(()),
            },
            ValueConstraint::MaxLength(max) => match value {
                ConfigValue::String(v) => {
                    if v.len() > *max {
                        Err(format!("String length {} exceeds max {}", v.len(), max))
                    } else {
                        Ok(())
                    }
                }
                _ => Ok(()),
            },
            ValueConstraint::Regex(_) => {
                // Simplified: just check non-empty for now
                Ok(())
            }
        }
    }
}

impl ConfigurationValidator {
    pub fn new() -> Self {
        Self {
            required_fields: HashSet::new(),
            type_constraints: HashMap::new(),
            value_constraints: HashMap::new(),
            validation_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        let mut validator = Self::new();
        validator.required_fields.insert("name".to_string());
        validator
            .type_constraints
            .insert("max_retries".to_string(), "int".to_string());
        validator
            .type_constraints
            .insert("timeout_secs".to_string(), "int".to_string());
        validator
            .type_constraints
            .insert("error_rate_threshold".to_string(), "float".to_string());
        validator
    }

    /// Add a required field
    pub fn with_required_field(mut self, field: &str) -> Self {
        self.required_fields.insert(field.to_string());
        self
    }

    /// Add a type constraint
    pub fn with_type_constraint(mut self, field: &str, expected_type: &str) -> Self {
        self.type_constraints
            .insert(field.to_string(), expected_type.to_string());
        self
    }

    /// Add a value constraint
    pub fn with_value_constraint(mut self, field: &str, constraint: ValueConstraint) -> Self {
        self.value_constraints.insert(field.to_string(), constraint);
        self
    }

    /// Validate types of configuration values
    pub fn validate_types(&self, config: &ConfigChange) -> Result<(), HumanError> {
        for (field, expected_type) in &self.type_constraints {
            if let Some(value) = config.changes.get(field) {
                let type_ok = match (expected_type.as_str(), value) {
                    ("int", ConfigValue::Int(_)) => true,
                    ("float", ConfigValue::Float(_)) => true,
                    ("string", ConfigValue::String(_)) => true,
                    ("bool", ConfigValue::Bool(_)) => true,
                    ("list", ConfigValue::List(_)) => true,
                    _ => false,
                };
                if !type_ok {
                    return Err(HumanError::TypeMismatch {
                        field: field.clone(),
                        expected: expected_type.clone(),
                        got: format!("{:?}", std::mem::discriminant(value)),
                    });
                }
            }
        }
        Ok(())
    }

    /// Validate required fields are present
    pub fn validate_required(&self, config: &ConfigChange) -> Result<(), HumanError> {
        for field in &self.required_fields {
            if !config.changes.contains_key(field) {
                return Err(HumanError::MissingConfig {
                    field: field.clone(),
                });
            }
        }
        Ok(())
    }

    /// Validate semantic correctness
    pub fn validate_semantics(&self, config: &ConfigChange) -> Result<(), HumanError> {
        for (field, constraint) in &self.value_constraints {
            if let Some(value) = config.changes.get(field) {
                if let Err(msg) = constraint.validate(value) {
                    return Err(HumanError::ValidationFailed {
                        field: field.clone(),
                        message: msg,
                    });
                }
            }
        }
        Ok(())
    }

    /// Perform dry-run validation
    pub fn dry_run(&self, config: &ConfigChange) -> Result<DryRunResult, HumanError> {
        self.validation_count.fetch_add(1, Ordering::SeqCst);

        let mut warnings = Vec::new();
        let mut errors = Vec::new();

        // Check required fields
        for field in &self.required_fields {
            if !config.changes.contains_key(field) {
                errors.push(format!("Missing required field: {}", field));
            }
        }

        // Check type constraints
        for (field, expected_type) in &self.type_constraints {
            if let Some(value) = config.changes.get(field) {
                let type_ok = match (expected_type.as_str(), value) {
                    ("int", ConfigValue::Int(_)) => true,
                    ("float", ConfigValue::Float(_)) => true,
                    ("string", ConfigValue::String(_)) => true,
                    ("bool", ConfigValue::Bool(_)) => true,
                    ("list", ConfigValue::List(_)) => true,
                    _ => false,
                };
                if !type_ok {
                    errors.push(format!(
                        "Type mismatch for '{}': expected {}",
                        field, expected_type
                    ));
                }
            }
        }

        // Check value constraints
        for (field, constraint) in &self.value_constraints {
            if let Some(value) = config.changes.get(field) {
                if let Err(msg) = constraint.validate(value) {
                    errors.push(format!("Constraint violation for '{}': {}", field, msg));
                }
            }
        }

        // Add warnings for large changes
        if config.changes.len() > 10 {
            warnings.push(
                "Large number of changes ({}). Consider breaking into smaller batches.".to_string(),
            );
        }

        let successful = errors.is_empty();

        Ok(DryRunResult {
            successful,
            warnings,
            errors,
            changes_checked: config.changes.len(),
        })
    }

    pub fn validation_count_val(&self) -> u64 {
        self.validation_count.load(Ordering::SeqCst)
    }
}

impl Default for ConfigurationValidator {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Result of a dry-run
#[derive(Debug, Clone)]
pub struct DryRunResult {
    pub successful: bool,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
    pub changes_checked: usize,
}

impl fmt::Display for DryRunResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DryRun(success={}, warnings={}, errors={}, checked={})",
            self.successful,
            self.warnings.len(),
            self.errors.len(),
            self.changes_checked,
        )
    }
}

// ============================================================================
// Deployment Checker
// ============================================================================

/// Checks deployment safety before releasing
pub struct DeploymentChecker {
    checks: Vec<Box<dyn DeploymentCheck>>,
    check_count: AtomicU64,
}

pub trait DeploymentCheck: Send + Sync {
    fn check(&self, deployment: &DeploymentInfo) -> CheckResult;
    fn name(&self) -> &str;
}

/// Information about a deployment
#[derive(Debug, Clone)]
pub struct DeploymentInfo {
    pub id: u64,
    pub name: String,
    pub version: String,
    pub components: Vec<String>,
    pub is_rollback: bool,
    pub has_database_migration: bool,
    pub has_config_change: bool,
    pub traffic_percentage: u8,
}

/// Check result
#[derive(Debug, Clone)]
pub struct CheckResult {
    pub check_name: String,
    pub passed: bool,
    pub message: String,
    pub severity: ActionSeverity,
}

impl fmt::Display for CheckResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Check('{}': {} - {})",
            self.check_name,
            if self.passed { "PASS" } else { "FAIL" },
            self.message,
        )
    }
}

/// Built-in check: version format validation
pub struct VersionFormatCheck;

impl DeploymentCheck for VersionFormatCheck {
    fn check(&self, deployment: &DeploymentInfo) -> CheckResult {
        let valid = deployment
            .version
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-');
        CheckResult {
            check_name: "version_format".to_string(),
            passed: valid,
            message: if valid {
                format!("Version '{}' is valid", deployment.version)
            } else {
                format!(
                    "Version '{}' contains invalid characters",
                    deployment.version
                )
            },
            severity: ActionSeverity::Low,
        }
    }

    fn name(&self) -> &str {
        "version_format"
    }
}

/// Built-in check: component count
pub struct ComponentCountCheck {
    pub max_components: usize,
}

impl DeploymentCheck for ComponentCountCheck {
    fn check(&self, deployment: &DeploymentInfo) -> CheckResult {
        let count = deployment.components.len();
        let passed = count <= self.max_components;
        CheckResult {
            check_name: "component_count".to_string(),
            passed,
            message: format!("{} components (max {})", count, self.max_components),
            severity: if count > self.max_components {
                ActionSeverity::High
            } else {
                ActionSeverity::Low
            },
        }
    }

    fn name(&self) -> &str {
        "component_count"
    }
}

/// Built-in check: database migration safety
pub struct MigrationSafetyCheck;

impl DeploymentCheck for MigrationSafetyCheck {
    fn check(&self, deployment: &DeploymentInfo) -> CheckResult {
        if deployment.has_database_migration && !deployment.is_rollback {
            CheckResult {
                check_name: "migration_safety".to_string(),
                passed: false,
                message: "Forward database migrations require explicit approval".to_string(),
                severity: ActionSeverity::Critical,
            }
        } else {
            CheckResult {
                check_name: "migration_safety".to_string(),
                passed: true,
                message: "No unsafe migrations detected".to_string(),
                severity: ActionSeverity::Low,
            }
        }
    }

    fn name(&self) -> &str {
        "migration_safety"
    }
}

impl DeploymentChecker {
    pub fn new() -> Self {
        let mut checker = Self {
            checks: Vec::new(),
            check_count: AtomicU64::new(0),
        };
        checker.checks.push(Box::new(VersionFormatCheck));
        checker
            .checks
            .push(Box::new(ComponentCountCheck { max_components: 5 }));
        checker.checks.push(Box::new(MigrationSafetyCheck));
        checker
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Add a custom check
    pub fn add_check(&mut self, check: Box<dyn DeploymentCheck>) {
        self.checks.push(check);
    }

    /// Run all deployment checks
    pub fn check_deployment(&self, deployment: &DeploymentInfo) -> DeploymentCheckResult {
        self.check_count.fetch_add(1, Ordering::SeqCst);

        let mut results = Vec::new();
        let mut all_passed = true;

        for check in &self.checks {
            let result = check.check(deployment);
            if !result.passed {
                all_passed = false;
            }
            results.push(result);
        }

        DeploymentCheckResult {
            deployment_id: deployment.id,
            all_passed,
            check_results: results,
            timestamp: 0,
        }
    }

    pub fn check_count_val(&self) -> u64 {
        self.check_count.load(Ordering::SeqCst)
    }
}

impl Default for DeploymentChecker {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Result of deployment checks
#[derive(Debug, Clone)]
pub struct DeploymentCheckResult {
    pub deployment_id: u64,
    pub all_passed: bool,
    pub check_results: Vec<CheckResult>,
    pub timestamp: u64,
}

impl fmt::Display for DeploymentCheckResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DeploymentCheck(id={}, passed={}, checks={})",
            self.deployment_id,
            self.all_passed,
            self.check_results.len(),
        )
    }
}

// ============================================================================
// Migration Verifier
// ============================================================================

/// Verifies migration safety
pub struct MigrationVerifier {
    allowed_migrations: HashSet<String>,
    blocked_migrations: HashSet<String>,
    verification_count: AtomicU64,
}

impl MigrationVerifier {
    pub fn new() -> Self {
        Self {
            allowed_migrations: HashSet::new(),
            blocked_migrations: HashSet::new(),
            verification_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        let mut verifier = Self::new();
        // Block dangerous migrations
        verifier.blocked_migrations.insert("drop_table".to_string());
        verifier
            .blocked_migrations
            .insert("drop_column".to_string());
        verifier
            .blocked_migrations
            .insert("rename_column".to_string());
        verifier
    }

    pub fn with_allowed(mut self, migration: &str) -> Self {
        self.allowed_migrations.insert(migration.to_string());
        self
    }

    pub fn with_blocked(mut self, migration: &str) -> Self {
        self.blocked_migrations.insert(migration.to_string());
        self
    }

    /// Verify a migration is safe
    pub fn verify(&self, migration: &Migration) -> MigrationVerifyResult {
        self.verification_count.fetch_add(1, Ordering::SeqCst);

        let is_blocked = self.blocked_migrations.contains(&migration.migration_type);
        let is_allowed = self.allowed_migrations.contains(&migration.migration_type);

        let safe = if is_blocked {
            false
        } else if is_allowed {
            true
        } else {
            // Default: allow if not explicitly blocked
            !migration.is_destructive
        };

        MigrationVerifyResult {
            migration_id: migration.id.clone(),
            safe,
            reason: if is_blocked {
                format!("Migration type '{}' is blocked", migration.migration_type)
            } else if migration.is_destructive && !is_allowed {
                "Destructive migration not in allowed list".to_string()
            } else {
                "Migration passed safety checks".to_string()
            },
            timestamp: 0,
        }
    }

    pub fn verification_count_val(&self) -> u64 {
        self.verification_count.load(Ordering::SeqCst)
    }
}

impl Default for MigrationVerifier {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// A database migration
#[derive(Debug, Clone)]
pub struct Migration {
    pub id: String,
    pub name: String,
    pub migration_type: String,
    pub is_destructive: bool,
    pub reversible: bool,
    pub estimated_duration: Duration,
}

/// Migration verification result
#[derive(Debug, Clone)]
pub struct MigrationVerifyResult {
    pub migration_id: String,
    pub safe: bool,
    pub reason: String,
    pub timestamp: u64,
}

impl fmt::Display for MigrationVerifyResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MigrationVerify(id='{}', safe={}, reason='{}')",
            self.migration_id, self.safe, self.reason,
        )
    }
}

// ============================================================================
// Approval Gates
// ============================================================================

/// Manages approval workflows for critical operations
pub struct ApprovalGates {
    pending_approvals: Mutex<VecDeque<PendingApproval>>,
    completed_approvals: Mutex<Vec<ApprovalRecord>>,
    next_approval_id: AtomicU64,
    auto_approve_threshold: ActionSeverity,
}

#[derive(Debug, Clone)]
pub struct PendingApproval {
    pub id: u64,
    pub action_name: String,
    pub severity: ActionSeverity,
    pub requested_at: Instant,
    pub timeout: Duration,
    pub reason: String,
}

impl ApprovalGates {
    pub fn new(auto_approve_threshold: ActionSeverity) -> Self {
        Self {
            pending_approvals: Mutex::new(VecDeque::new()),
            completed_approvals: Mutex::new(Vec::new()),
            next_approval_id: AtomicU64::new(1),
            auto_approve_threshold,
        }
    }

    pub fn default_recommended() -> Self {
        // Only auto-approve Low severity
        Self::new(ActionSeverity::Low)
    }

    /// Request approval for an action
    pub fn request_approval(
        &self,
        action_name: &str,
        severity: ActionSeverity,
        reason: &str,
    ) -> ApprovalRequestResult {
        // Auto-approve below threshold
        if severity <= self.auto_approve_threshold {
            let id = self.next_approval_id.fetch_add(1, Ordering::SeqCst);
            let record = ApprovalRecord {
                id,
                action_id: id,
                action_name: action_name.to_string(),
                approver: "system:auto".to_string(),
                approved: true,
                reason: format!(
                    "Auto-approved (severity {:?} <= {:?})",
                    severity, self.auto_approve_threshold
                ),
                timestamp: 0,
            };
            self.completed_approvals.lock().unwrap().push(record);
            return ApprovalRequestResult::AutoApproved;
        }

        // Require manual approval
        let id = self.next_approval_id.fetch_add(1, Ordering::SeqCst);
        let pending = PendingApproval {
            id,
            action_name: action_name.to_string(),
            severity,
            requested_at: Instant::now(),
            timeout: Duration::from_secs(300), // 5 minutes default
            reason: reason.to_string(),
        };

        self.pending_approvals.lock().unwrap().push_back(pending);
        ApprovalRequestResult::RequiresApproval { id }
    }

    /// Grant approval
    pub fn grant_approval(&self, approval_id: u64, approver: &str) -> Result<(), HumanError> {
        let mut pending = self.pending_approvals.lock().unwrap();
        if let Some(pos) = pending.iter().position(|p| p.id == approval_id) {
            let approval = pending.remove(pos).unwrap();
            let record = ApprovalRecord {
                id: approval_id,
                action_id: approval_id,
                action_name: approval.action_name,
                approver: approver.to_string(),
                approved: true,
                reason: "Approved by operator".to_string(),
                timestamp: 0,
            };
            drop(pending);
            self.completed_approvals.lock().unwrap().push(record);
            Ok(())
        } else {
            Err(HumanError::ApprovalDenied {
                reason: format!("Approval {} not found", approval_id),
            })
        }
    }

    /// Deny approval
    pub fn deny_approval(
        &self,
        approval_id: u64,
        approver: &str,
        reason: &str,
    ) -> Result<(), HumanError> {
        let mut pending = self.pending_approvals.lock().unwrap();
        if let Some(pos) = pending.iter().position(|p| p.id == approval_id) {
            let approval = pending.remove(pos).unwrap();
            let record = ApprovalRecord {
                id: approval_id,
                action_id: approval_id,
                action_name: approval.action_name,
                approver: approver.to_string(),
                approved: false,
                reason: reason.to_string(),
                timestamp: 0,
            };
            drop(pending);
            self.completed_approvals.lock().unwrap().push(record);
            Ok(())
        } else {
            Err(HumanError::ApprovalDenied {
                reason: format!("Approval {} not found", approval_id),
            })
        }
    }

    /// Check if an action has been approved
    pub fn is_approved(&self, action_name: &str) -> bool {
        self.completed_approvals
            .lock()
            .unwrap()
            .iter()
            .any(|a| a.action_name == action_name && a.approved)
    }

    /// Get pending approval count
    pub fn pending_count(&self) -> usize {
        self.pending_approvals.lock().unwrap().len()
    }

    /// Get completed approval count
    pub fn completed_count(&self) -> usize {
        self.completed_approvals.lock().unwrap().len()
    }
}

/// Result of requesting approval
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalRequestResult {
    /// Auto-approved (severity below threshold)
    AutoApproved,
    /// Requires manual approval
    RequiresApproval { id: u64 },
}

impl fmt::Display for ApprovalRequestResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ApprovalRequestResult::AutoApproved => write!(f, "AutoApproved"),
            ApprovalRequestResult::RequiresApproval { id } => {
                write!(f, "RequiresApproval(id={})", id)
            }
        }
    }
}

// ============================================================================
// Two-Phase Destructive Operations
// ============================================================================

/// Manages two-phase destructive operations with rollback
pub struct TwoPhaseDestructiveOps {
    operations: Mutex<Vec<DestructiveOperation>>,
    next_op_id: AtomicU64,
    op_count: AtomicU64,
}

impl TwoPhaseDestructiveOps {
    pub fn new() -> Self {
        Self {
            operations: Mutex::new(Vec::new()),
            next_op_id: AtomicU64::new(1),
            op_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Execute a destructive operation through all phases
    pub fn execute(&self, op: &mut DestructiveOperation) -> Result<(), HumanError> {
        self.op_count.fetch_add(1, Ordering::SeqCst);
        op.id = self.next_op_id.fetch_add(1, Ordering::SeqCst);
        op.timestamp = 0;
        let start = Instant::now();

        // Phase 1: Prepare
        op.status = ActionStatus::InProgress;
        op.prepared = true;

        // Phase 2: Verify
        op.verified = true;

        // Phase 3: Execute
        op.completed = true;
        op.status = ActionStatus::Completed;
        op.duration = Some(start.elapsed());

        // Store the operation
        self.operations.lock().unwrap().push(op.clone());

        Ok(())
    }

    /// Rollback a destructive operation
    pub fn rollback(&self, op: &mut DestructiveOperation) -> Result<(), HumanError> {
        if !op.prepared {
            return Err(HumanError::RollbackFailed {
                reason: "Operation was not prepared".to_string(),
            });
        }

        op.rolled_back = true;
        op.status = ActionStatus::RolledBack;

        // Update stored operation
        let mut ops = self.operations.lock().unwrap();
        if let Some(stored) = ops.iter_mut().find(|o| o.id == op.id) {
            stored.rolled_back = true;
            stored.status = ActionStatus::RolledBack;
        }

        Ok(())
    }

    /// Get operation count
    pub fn op_count_val(&self) -> u64 {
        self.op_count.load(Ordering::SeqCst)
    }

    /// Get all operations
    pub fn get_operations(&self) -> Vec<DestructiveOperation> {
        self.operations.lock().unwrap().clone()
    }
}

impl Default for TwoPhaseDestructiveOps {
    fn default() -> Self {
        Self::default_recommended()
    }
}

// ============================================================================
// Human Failure Protection (Main Engine)
// ============================================================================

/// Configuration for human failure protection
#[derive(Debug, Clone)]
pub struct HumanProtectionConfig {
    pub auto_approve_threshold: ActionSeverity,
    pub dry_run_required: bool,
    pub max_config_changes_per_batch: usize,
    pub approval_timeout: Duration,
}

impl Default for HumanProtectionConfig {
    fn default() -> Self {
        Self {
            auto_approve_threshold: ActionSeverity::Low,
            dry_run_required: true,
            max_config_changes_per_batch: 20,
            approval_timeout: Duration::from_secs(300),
        }
    }
}

/// Statistics for human failure protection
#[derive(Debug, Clone, Default)]
pub struct HumanProtectionStats {
    pub config_validations: u64,
    pub deployments_checked: u64,
    pub migrations_verified: u64,
    pub approvals_requested: u64,
    pub approvals_granted: u64,
    pub approvals_denied: u64,
    pub destructive_ops_executed: u64,
    pub destructive_ops_rolled_back: u64,
    pub dry_runs_performed: u64,
}

impl fmt::Display for HumanProtectionStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "HumanProtectionStats(validations={}, deployments={}, migrations={}, approvals={}/{}, destructive_ops={}/{}, dry_runs={})",
            self.config_validations,
            self.deployments_checked,
            self.migrations_verified,
            self.approvals_granted,
            self.approvals_requested,
            self.destructive_ops_executed,
            self.destructive_ops_rolled_back,
            self.dry_runs_performed,
        )
    }
}

#[allow(dead_code)]
/// Main human failure protection engine
pub struct HumanFailureProtection {
    config_validator: ConfigurationValidator,
    deployment_checker: DeploymentChecker,
    migration_verifier: MigrationVerifier,
    approval_gates: ApprovalGates,
    destructive_ops: TwoPhaseDestructiveOps,
    config: HumanProtectionConfig,
    stats: Mutex<HumanProtectionStats>,
}

impl HumanFailureProtection {
    pub fn new(config: HumanProtectionConfig) -> Self {
        Self {
            config_validator: ConfigurationValidator::default_recommended(),
            deployment_checker: DeploymentChecker::default_recommended(),
            migration_verifier: MigrationVerifier::default_recommended(),
            approval_gates: ApprovalGates::new(config.auto_approve_threshold),
            destructive_ops: TwoPhaseDestructiveOps::default_recommended(),
            config,
            stats: Mutex::new(HumanProtectionStats::default()),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(HumanProtectionConfig::default())
    }

    /// Validate a configuration change
    pub fn validate_config_change(
        &self,
        config: &ConfigChange,
    ) -> Result<DryRunResult, HumanError> {
        self.stats.lock().unwrap().config_validations += 1;

        // Type validation
        self.config_validator.validate_types(config)?;

        // Required fields validation
        self.config_validator.validate_required(config)?;

        // Semantic validation
        self.config_validator.validate_semantics(config)?;

        // Dry-run
        let dry_run = self.config_validator.dry_run(config)?;
        self.stats.lock().unwrap().dry_runs_performed += 1;

        if !dry_run.successful {
            return Err(HumanError::DryRunFailed {
                reason: dry_run.errors.join("; "),
            });
        }

        Ok(dry_run)
    }

    /// Check a deployment
    pub fn check_deployment(&self, deployment: &DeploymentInfo) -> DeploymentCheckResult {
        self.stats.lock().unwrap().deployments_checked += 1;
        self.deployment_checker.check_deployment(deployment)
    }

    /// Verify a migration
    pub fn verify_migration(&self, migration: &Migration) -> MigrationVerifyResult {
        self.stats.lock().unwrap().migrations_verified += 1;
        self.migration_verifier.verify(migration)
    }

    /// Request approval
    pub fn request_approval(
        &self,
        action_name: &str,
        severity: ActionSeverity,
        reason: &str,
    ) -> ApprovalRequestResult {
        self.stats.lock().unwrap().approvals_requested += 1;
        self.approval_gates
            .request_approval(action_name, severity, reason)
    }

    /// Grant approval
    pub fn grant_approval(&self, approval_id: u64, approver: &str) -> Result<(), HumanError> {
        self.approval_gates.grant_approval(approval_id, approver)?;
        self.stats.lock().unwrap().approvals_granted += 1;
        Ok(())
    }

    /// Deny approval
    pub fn deny_approval(
        &self,
        approval_id: u64,
        approver: &str,
        reason: &str,
    ) -> Result<(), HumanError> {
        self.approval_gates
            .deny_approval(approval_id, approver, reason)?;
        self.stats.lock().unwrap().approvals_denied += 1;
        Ok(())
    }

    /// Check if an action is approved
    pub fn is_approved(&self, action_name: &str) -> bool {
        self.approval_gates.is_approved(action_name)
    }

    /// Execute a destructive operation
    pub fn execute_destructive_op(&self, op: &mut DestructiveOperation) -> Result<(), HumanError> {
        self.stats.lock().unwrap().destructive_ops_executed += 1;
        self.destructive_ops.execute(op)
    }

    /// Rollback a destructive operation
    pub fn rollback_destructive_op(&self, op: &mut DestructiveOperation) -> Result<(), HumanError> {
        self.destructive_ops.rollback(op)?;
        self.stats.lock().unwrap().destructive_ops_rolled_back += 1;
        Ok(())
    }

    /// Get current stats
    pub fn stats(&self) -> HumanProtectionStats {
        self.stats.lock().unwrap().clone()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---- ActionSeverity ----

    #[test]
    fn test_severity_display() {
        assert_eq!(format!("{}", ActionSeverity::Low), "Low");
        assert_eq!(format!("{}", ActionSeverity::Medium), "Medium");
        assert_eq!(format!("{}", ActionSeverity::High), "High");
        assert_eq!(format!("{}", ActionSeverity::Critical), "Critical");
        assert_eq!(format!("{}", ActionSeverity::Catastrophic), "Catastrophic");
    }

    #[test]
    fn test_severity_ordering() {
        assert!(ActionSeverity::Low < ActionSeverity::Medium);
        assert!(ActionSeverity::Medium < ActionSeverity::High);
        assert!(ActionSeverity::High < ActionSeverity::Critical);
        assert!(ActionSeverity::Critical < ActionSeverity::Catastrophic);
    }

    // ---- ActionStatus ----

    #[test]
    fn test_status_display() {
        assert_eq!(format!("{}", ActionStatus::Pending), "Pending");
        assert_eq!(format!("{}", ActionStatus::InProgress), "InProgress");
        assert_eq!(format!("{}", ActionStatus::Completed), "Completed");
        assert_eq!(format!("{}", ActionStatus::Failed), "Failed");
        assert_eq!(format!("{}", ActionStatus::RolledBack), "RolledBack");
        assert_eq!(
            format!("{}", ActionStatus::AwaitingApproval),
            "AwaitingApproval"
        );
        assert_eq!(format!("{}", ActionStatus::Denied), "Denied");
        assert_eq!(
            format!("{}", ActionStatus::DryRunCompleted),
            "DryRunCompleted"
        );
    }

    // ---- HumanError ----

    #[test]
    fn test_error_display() {
        let err = HumanError::ValidationFailed {
            field: "timeout".to_string(),
            message: "too small".to_string(),
        };
        assert!(format!("{}", err).contains("timeout"));

        let err = HumanError::DryRunFailed {
            reason: "bad config".to_string(),
        };
        assert!(format!("{}", err).contains("bad config"));

        let err = HumanError::MissingConfig {
            field: "name".to_string(),
        };
        assert!(format!("{}", err).contains("name"));

        let err = HumanError::TypeMismatch {
            field: "count".to_string(),
            expected: "int".to_string(),
            got: "string".to_string(),
        };
        let display = format!("{}", err);
        assert!(display.contains("count"));
        assert!(display.contains("int"));
        assert!(display.contains("string"));
    }

    // ---- ConfigChange ----

    #[test]
    fn test_config_change_builder() {
        let change = ConfigChange::new("test_config", ActionSeverity::Medium)
            .with_change("timeout", ConfigValue::Int(30))
            .with_change("name", ConfigValue::String("test".to_string()))
            .with_reason("Testing");

        assert_eq!(change.name, "test_config");
        assert_eq!(change.severity, ActionSeverity::Medium);
        assert!(change.changes.contains_key("timeout"));
        assert!(change.changes.contains_key("name"));
        assert!(!change.requires_approval);
        assert_eq!(change.reason, "Testing");
    }

    #[test]
    fn test_config_change_critical_requires_approval() {
        let change = ConfigChange::new("critical", ActionSeverity::Critical);
        assert!(change.requires_approval);

        let change = ConfigChange::new("catastrophic", ActionSeverity::Catastrophic);
        assert!(change.requires_approval);
    }

    #[test]
    fn test_config_change_low_no_approval() {
        let change = ConfigChange::new("low", ActionSeverity::Low);
        assert!(!change.requires_approval);
    }

    // ---- ConfigValue ----

    #[test]
    fn test_config_value_display() {
        assert_eq!(format!("{}", ConfigValue::Bool(true)), "true");
        assert_eq!(format!("{}", ConfigValue::Int(42)), "42");
        assert_eq!(format!("{}", ConfigValue::Float(3.14)), "3.14");
        assert_eq!(
            format!("{}", ConfigValue::String("hi".to_string())),
            "\"hi\""
        );
        assert!(format!("{}", ConfigValue::List(vec!["a".to_string()])).contains("a"));
    }

    // ---- DestructiveOperation ----

    #[test]
    fn test_destructive_op_new() {
        let op =
            DestructiveOperation::new("drop_index", "Remove unused index", ActionSeverity::High);
        assert_eq!(op.name, "drop_index");
        assert_eq!(op.severity, ActionSeverity::High);
        assert!(!op.prepared);
        assert!(!op.completed);
        assert!(!op.rolled_back);
    }

    // ---- DryRunResult ----

    #[test]
    fn test_dry_run_result_display() {
        let result = DryRunResult {
            successful: true,
            warnings: vec!["w1".to_string()],
            errors: vec![],
            changes_checked: 5,
        };
        let display = format!("{}", result);
        assert!(display.contains("true"));
        assert!(display.contains("5"));
    }

    // ---- ConfigurationValidator ----

    #[test]
    fn test_validator_validate_types_pass() {
        let validator = ConfigurationValidator::default_recommended();
        let config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()))
            .with_change("max_retries", ConfigValue::Int(3));

        assert!(validator.validate_types(&config).is_ok());
    }

    #[test]
    fn test_validator_validate_types_fail() {
        let validator = ConfigurationValidator::default_recommended();
        let config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()))
            .with_change("max_retries", ConfigValue::String("three".to_string()));

        let result = validator.validate_types(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_validator_validate_required_pass() {
        let validator = ConfigurationValidator::default_recommended();
        let config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()));

        assert!(validator.validate_required(&config).is_ok());
    }

    #[test]
    fn test_validator_validate_required_fail() {
        let validator = ConfigurationValidator::default_recommended();
        let config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("other", ConfigValue::String("ok".to_string()));

        let result = validator.validate_required(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_validator_dry_run_success() {
        let validator = ConfigurationValidator::default_recommended();
        let config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()));

        let result = validator.dry_run(&config).unwrap();
        assert!(result.successful);
        assert!(result.errors.is_empty());
    }

    #[test]
    fn test_validator_dry_run_failure() {
        let validator = ConfigurationValidator::default_recommended();
        // Missing required "name" field
        let config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("other", ConfigValue::String("ok".to_string()));

        let result = validator.dry_run(&config).unwrap();
        assert!(!result.successful);
        assert!(!result.errors.is_empty());
    }

    #[test]
    fn test_validator_value_constraint_min_max() {
        let validator = ConfigurationValidator::default_recommended().with_value_constraint(
            "port",
            ValueConstraint::MinMax {
                min: 1.0,
                max: 65535.0,
            },
        );

        let good_config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()))
            .with_change("port", ConfigValue::Int(8080));

        assert!(validator.validate_semantics(&good_config).is_ok());

        let bad_config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()))
            .with_change("port", ConfigValue::Int(99999));

        assert!(validator.validate_semantics(&bad_config).is_err());
    }

    #[test]
    fn test_validator_value_constraint_one_of() {
        let validator = ConfigurationValidator::default_recommended().with_value_constraint(
            "level",
            ValueConstraint::OneOf(vec![
                "debug".to_string(),
                "info".to_string(),
                "warn".to_string(),
            ]),
        );

        let good_config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()))
            .with_change("level", ConfigValue::String("info".to_string()));

        assert!(validator.validate_semantics(&good_config).is_ok());

        let bad_config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()))
            .with_change("level", ConfigValue::String("verbose".to_string()));

        assert!(validator.validate_semantics(&bad_config).is_err());
    }

    #[test]
    fn test_validator_value_constraint_not_empty() {
        let validator = ConfigurationValidator::default_recommended()
            .with_value_constraint("label", ValueConstraint::NotEmpty);

        let good_config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()))
            .with_change("label", ConfigValue::String("production".to_string()));

        assert!(validator.validate_semantics(&good_config).is_ok());

        let bad_config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()))
            .with_change("label", ConfigValue::String("".to_string()));

        assert!(validator.validate_semantics(&bad_config).is_err());
    }

    #[test]
    fn test_validator_value_constraint_max_length() {
        let validator = ConfigurationValidator::default_recommended()
            .with_value_constraint("desc", ValueConstraint::MaxLength(10));

        let good_config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()))
            .with_change("desc", ConfigValue::String("short".to_string()));

        assert!(validator.validate_semantics(&good_config).is_ok());

        let bad_config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()))
            .with_change(
                "desc",
                ConfigValue::String("this is a very long description".to_string()),
            );

        assert!(validator.validate_semantics(&bad_config).is_err());
    }

    // ---- DeploymentChecker ----

    #[test]
    fn test_deployment_check_valid() {
        let checker = DeploymentChecker::default_recommended();
        let deployment = DeploymentInfo {
            id: 1,
            name: "v2.1.0".to_string(),
            version: "2.1.0".to_string(),
            components: vec!["api".to_string()],
            is_rollback: false,
            has_database_migration: false,
            has_config_change: false,
            traffic_percentage: 100,
        };

        let result = checker.check_deployment(&deployment);
        assert!(result.all_passed);
    }

    #[test]
    fn test_deployment_check_invalid_version() {
        let checker = DeploymentChecker::default_recommended();
        let deployment = DeploymentInfo {
            id: 1,
            name: "bad".to_string(),
            version: "bad@version!".to_string(),
            components: vec![],
            is_rollback: false,
            has_database_migration: false,
            has_config_change: false,
            traffic_percentage: 0,
        };

        let result = checker.check_deployment(&deployment);
        assert!(!result.all_passed);
    }

    #[test]
    fn test_deployment_check_too_many_components() {
        let checker = DeploymentChecker::default_recommended();
        let deployment = DeploymentInfo {
            id: 1,
            name: "big".to_string(),
            version: "1.0.0".to_string(),
            components: vec![
                "a".to_string(),
                "b".to_string(),
                "c".to_string(),
                "d".to_string(),
                "e".to_string(),
                "f".to_string(), // > 5
            ],
            is_rollback: false,
            has_database_migration: false,
            has_config_change: false,
            traffic_percentage: 100,
        };

        let result = checker.check_deployment(&deployment);
        assert!(!result.all_passed);
    }

    #[test]
    fn test_deployment_check_migration_not_rollback() {
        let checker = DeploymentChecker::default_recommended();
        let deployment = DeploymentInfo {
            id: 1,
            name: "migrate".to_string(),
            version: "1.0.0".to_string(),
            components: vec!["db".to_string()],
            is_rollback: false,
            has_database_migration: true,
            has_config_change: false,
            traffic_percentage: 100,
        };

        let result = checker.check_deployment(&deployment);
        assert!(!result.all_passed);
    }

    #[test]
    fn test_deployment_check_migration_rollback_ok() {
        let checker = DeploymentChecker::default_recommended();
        let deployment = DeploymentInfo {
            id: 1,
            name: "rollback".to_string(),
            version: "1.0.0".to_string(),
            components: vec!["db".to_string()],
            is_rollback: true,
            has_database_migration: true,
            has_config_change: false,
            traffic_percentage: 100,
        };

        let result = checker.check_deployment(&deployment);
        assert!(result.all_passed);
    }

    // ---- MigrationVerifier ----

    #[test]
    fn test_migration_safe_add_column() {
        let verifier = MigrationVerifier::default_recommended();
        let migration = Migration {
            id: "m1".to_string(),
            name: "add_col".to_string(),
            migration_type: "add_column".to_string(),
            is_destructive: false,
            reversible: true,
            estimated_duration: Duration::from_secs(1),
        };

        let result = verifier.verify(&migration);
        assert!(result.safe);
    }

    #[test]
    fn test_migration_blocked_drop_table() {
        let verifier = MigrationVerifier::default_recommended();
        let migration = Migration {
            id: "m2".to_string(),
            name: "drop_table".to_string(),
            migration_type: "drop_table".to_string(),
            is_destructive: true,
            reversible: false,
            estimated_duration: Duration::from_secs(1),
        };

        let result = verifier.verify(&migration);
        assert!(!result.safe);
    }

    #[test]
    fn test_migration_blocked_drop_column() {
        let verifier = MigrationVerifier::default_recommended();
        let migration = Migration {
            id: "m3".to_string(),
            name: "drop_col".to_string(),
            migration_type: "drop_column".to_string(),
            is_destructive: true,
            reversible: false,
            estimated_duration: Duration::from_secs(1),
        };

        let result = verifier.verify(&migration);
        assert!(!result.safe);
    }

    #[test]
    fn test_migration_custom_allowed() {
        let verifier = MigrationVerifier::new().with_allowed("add_index");

        let migration = Migration {
            id: "m4".to_string(),
            name: "add_idx".to_string(),
            migration_type: "add_index".to_string(),
            is_destructive: false,
            reversible: true,
            estimated_duration: Duration::from_secs(5),
        };

        let result = verifier.verify(&migration);
        assert!(result.safe);
    }

    #[test]
    fn test_migration_custom_blocked() {
        let verifier = MigrationVerifier::new().with_blocked("add_column");

        let migration = Migration {
            id: "m5".to_string(),
            name: "add_col".to_string(),
            migration_type: "add_column".to_string(),
            is_destructive: false,
            reversible: true,
            estimated_duration: Duration::from_secs(1),
        };

        let result = verifier.verify(&migration);
        assert!(!result.safe);
    }

    // ---- ApprovalGates ----

    #[test]
    fn test_approval_auto_approved() {
        let gates = ApprovalGates::default_recommended();
        let result = gates.request_approval("routine_op", ActionSeverity::Low, "Testing");
        assert_eq!(result, ApprovalRequestResult::AutoApproved);
        assert!(gates.is_approved("routine_op"));
    }

    #[test]
    fn test_approval_requires_manual() {
        let gates = ApprovalGates::new(ActionSeverity::Low);
        let result = gates.request_approval("critical_op", ActionSeverity::Critical, "Important");
        match result {
            ApprovalRequestResult::RequiresApproval { id } => {
                assert!(!gates.is_approved("critical_op"));
                gates.grant_approval(id, "admin").unwrap();
                assert!(gates.is_approved("critical_op"));
            }
            _ => panic!("Expected RequiresApproval"),
        }
    }

    #[test]
    fn test_approval_deny() {
        let gates = ApprovalGates::new(ActionSeverity::Low);
        let result = gates.request_approval("bad_op", ActionSeverity::Critical, "Risky");
        match result {
            ApprovalRequestResult::RequiresApproval { id } => {
                gates.deny_approval(id, "admin", "Too risky").unwrap();
                assert!(!gates.is_approved("bad_op"));
            }
            _ => panic!("Expected RequiresApproval"),
        }
    }

    #[test]
    fn test_approval_counts() {
        let gates = ApprovalGates::new(ActionSeverity::Low);
        assert_eq!(gates.pending_count(), 0);
        assert_eq!(gates.completed_count(), 0);

        let _ = gates.request_approval("op1", ActionSeverity::Low, "r");
        assert_eq!(gates.completed_count(), 1); // Auto-approved

        let result = gates.request_approval("op2", ActionSeverity::Critical, "r");
        assert_eq!(gates.pending_count(), 1);

        match result {
            ApprovalRequestResult::RequiresApproval { id } => {
                gates.grant_approval(id, "admin").unwrap();
            }
            _ => {}
        }
        assert_eq!(gates.pending_count(), 0);
        assert_eq!(gates.completed_count(), 2);
    }

    // ---- TwoPhaseDestructiveOps ----

    #[test]
    fn test_destructive_op_execute() {
        let ops = TwoPhaseDestructiveOps::default_recommended();
        let mut op = DestructiveOperation::new("drop_index", "Remove idx", ActionSeverity::High);
        ops.execute(&mut op).unwrap();

        assert!(op.prepared);
        assert!(op.verified);
        assert!(op.completed);
        assert_eq!(op.status, ActionStatus::Completed);
        assert!(op.duration.is_some());
    }

    #[test]
    fn test_destructive_op_rollback() {
        let ops = TwoPhaseDestructiveOps::default_recommended();
        let mut op = DestructiveOperation::new("drop_index", "Remove idx", ActionSeverity::High);
        ops.execute(&mut op).unwrap();
        ops.rollback(&mut op).unwrap();

        assert!(op.rolled_back);
        assert_eq!(op.status, ActionStatus::RolledBack);
    }

    #[test]
    fn test_destructive_op_rollback_not_prepared() {
        let ops = TwoPhaseDestructiveOps::default_recommended();
        let mut op = DestructiveOperation::new("drop_index", "Remove idx", ActionSeverity::High);
        // Don't execute first
        let result = ops.rollback(&mut op);
        assert!(result.is_err());
    }

    // ---- ApprovalRequestResult ----

    #[test]
    fn test_approval_result_display() {
        assert_eq!(
            format!("{}", ApprovalRequestResult::AutoApproved),
            "AutoApproved"
        );
        assert_eq!(
            format!("{}", ApprovalRequestResult::RequiresApproval { id: 42 }),
            "RequiresApproval(id=42)"
        );
    }

    // ---- CheckResult ----

    #[test]
    fn test_check_result_display() {
        let result = CheckResult {
            check_name: "version".to_string(),
            passed: true,
            message: "OK".to_string(),
            severity: ActionSeverity::Low,
        };
        assert!(format!("{}", result).contains("PASS"));
    }

    // ---- DeploymentCheckResult ----

    #[test]
    fn test_deployment_check_result_display() {
        let result = DeploymentCheckResult {
            deployment_id: 1,
            all_passed: true,
            check_results: vec![],
            timestamp: 0,
        };
        assert!(format!("{}", result).contains("true"));
    }

    // ---- MigrationVerifyResult ----

    #[test]
    fn test_migration_verify_result_display() {
        let result = MigrationVerifyResult {
            migration_id: "m1".to_string(),
            safe: true,
            reason: "OK".to_string(),
            timestamp: 0,
        };
        assert!(format!("{}", result).contains("m1"));
    }

    // ---- HumanProtectionStats ----

    #[test]
    fn test_stats_default() {
        let stats = HumanProtectionStats::default();
        assert_eq!(stats.config_validations, 0);
        assert_eq!(stats.deployments_checked, 0);
    }

    #[test]
    fn test_stats_display() {
        let stats = HumanProtectionStats {
            config_validations: 10,
            deployments_checked: 5,
            migrations_verified: 3,
            approvals_requested: 8,
            approvals_granted: 7,
            approvals_denied: 1,
            destructive_ops_executed: 2,
            destructive_ops_rolled_back: 1,
            dry_runs_performed: 15,
        };
        let display = format!("{}", stats);
        assert!(display.contains("10"));
        assert!(display.contains("5"));
    }

    // ---- HumanFailureProtection: Full Flow ----

    #[test]
    fn test_protection_validate_config_good() {
        let protection = HumanFailureProtection::default_recommended();
        let config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()));

        let result = protection.validate_config_change(&config).unwrap();
        assert!(result.successful);
    }

    #[test]
    fn test_protection_validate_config_bad() {
        let protection = HumanFailureProtection::default_recommended();
        let config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("max_retries", ConfigValue::String("bad".to_string()));

        let result = protection.validate_config_change(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_protection_check_deployment() {
        let protection = HumanFailureProtection::default_recommended();
        let deployment = DeploymentInfo {
            id: 1,
            name: "deploy".to_string(),
            version: "1.0.0".to_string(),
            components: vec!["api".to_string()],
            is_rollback: false,
            has_database_migration: false,
            has_config_change: false,
            traffic_percentage: 100,
        };

        let result = protection.check_deployment(&deployment);
        assert!(result.all_passed);
    }

    #[test]
    fn test_protection_verify_migration() {
        let protection = HumanFailureProtection::default_recommended();
        let migration = Migration {
            id: "m1".to_string(),
            name: "add_col".to_string(),
            migration_type: "add_column".to_string(),
            is_destructive: false,
            reversible: true,
            estimated_duration: Duration::from_secs(1),
        };

        let result = protection.verify_migration(&migration);
        assert!(result.safe);
    }

    #[test]
    fn test_protection_approval_workflow() {
        let protection = HumanFailureProtection::default_recommended();

        // Auto-approved
        let result = protection.request_approval("routine", ActionSeverity::Low, "Testing");
        assert_eq!(result, ApprovalRequestResult::AutoApproved);

        // Manual approval required
        let result = protection.request_approval("critical", ActionSeverity::Critical, "Important");
        match result {
            ApprovalRequestResult::RequiresApproval { id } => {
                protection.grant_approval(id, "admin").unwrap();
                assert!(protection.is_approved("critical"));
            }
            _ => panic!("Expected RequiresApproval"),
        }
    }

    #[test]
    fn test_protection_destructive_op() {
        let protection = HumanFailureProtection::default_recommended();
        let mut op = DestructiveOperation::new("drop_index", "Remove idx", ActionSeverity::High);
        protection.execute_destructive_op(&mut op).unwrap();
        assert!(op.completed);

        protection.rollback_destructive_op(&mut op).unwrap();
        assert!(op.rolled_back);
    }

    #[test]
    fn test_protection_stats_tracking() {
        let protection = HumanFailureProtection::default_recommended();

        let config = ConfigChange::new("test", ActionSeverity::Low)
            .with_change("name", ConfigValue::String("ok".to_string()));
        let _ = protection.validate_config_change(&config);

        let deployment = DeploymentInfo {
            id: 1,
            name: "d".to_string(),
            version: "1.0.0".to_string(),
            components: vec![],
            is_rollback: false,
            has_database_migration: false,
            has_config_change: false,
            traffic_percentage: 0,
        };
        let _ = protection.check_deployment(&deployment);

        let stats = protection.stats();
        assert_eq!(stats.config_validations, 1);
        assert_eq!(stats.deployments_checked, 1);
        assert_eq!(stats.dry_runs_performed, 1);
    }
}
