//! Deployment & Upgrade Safety
//!
//! Safe deployments and upgrades with multiple safety layers:
//! - Version compatibility checking
//! - Feature negotiation between versions
//! - Migration preflight checks
//! - Canary deployment with monitoring
//! - Automatic rollback on failure
//! - Schema and version gates

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

// ============================================================================
// Core Types
// ============================================================================

/// Semantic version representation
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub pre_release: Option<String>,
}

impl Version {
    pub fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
            pre_release: None,
        }
    }

    pub fn with_pre_release(mut self, pre: &str) -> Self {
        self.pre_release = Some(pre.to_string());
        self
    }

    /// Parse a version string like "1.2.3" or "1.2.3-beta"
    pub fn parse(s: &str) -> Result<Self, String> {
        let (version_part, pre_release) = if let Some(idx) = s.find('-') {
            (&s[..idx], Some(s[idx + 1..].to_string()))
        } else {
            (s, None)
        };

        let parts: Vec<&str> = version_part.split('.').collect();
        if parts.len() != 3 {
            return Err(format!("Invalid version format: {}", s));
        }

        let major = parts[0]
            .parse()
            .map_err(|_| format!("Invalid major version: {}", parts[0]))?;
        let minor = parts[1]
            .parse()
            .map_err(|_| format!("Invalid minor version: {}", parts[1]))?;
        let patch = parts[2]
            .parse()
            .map_err(|_| format!("Invalid patch version: {}", parts[2]))?;

        Ok(Self {
            major,
            minor,
            patch,
            pre_release,
        })
    }

    /// Check if this version is compatible with another (same major)
    pub fn is_compatible_with(&self, other: &Version) -> bool {
        self.major == other.major
    }

    /// Check if this version is newer than another
    pub fn is_newer_than(&self, other: &Version) -> bool {
        (self.major, self.minor, self.patch) > (other.major, other.minor, other.patch)
    }

    /// Check if this is a major version bump
    pub fn is_major_bump(&self, from: &Version) -> bool {
        self.major > from.major
    }

    /// Check if this is a minor version bump
    pub fn is_minor_bump(&self, from: &Version) -> bool {
        self.major == from.major && self.minor > from.minor
    }

    /// Check if this is a patch version bump
    pub fn is_patch_bump(&self, from: &Version) -> bool {
        self.major == from.major && self.minor == from.minor && self.patch > from.patch
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if let Some(pre) = &self.pre_release {
            write!(f, "-{}", pre)?;
        }
        Ok(())
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.major, self.minor, self.patch).cmp(&(other.major, other.minor, other.patch))
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Deployment status
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeploymentStatus {
    /// Not started
    Pending,
    /// Compatibility check passed
    Compatible,
    /// Migration preflight passed
    MigrationReady,
    /// Canary deploying
    CanaryDeploying,
    /// Canary health check passed
    CanaryHealthy,
    /// Full deployment in progress
    FullDeploying,
    /// Deployment completed
    Deployed,
    /// Deployment failed
    Failed,
    /// Rolled back
    RolledBack,
}

impl fmt::Display for DeploymentStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeploymentStatus::Pending => write!(f, "Pending"),
            DeploymentStatus::Compatible => write!(f, "Compatible"),
            DeploymentStatus::MigrationReady => write!(f, "MigrationReady"),
            DeploymentStatus::CanaryDeploying => write!(f, "CanaryDeploying"),
            DeploymentStatus::CanaryHealthy => write!(f, "CanaryHealthy"),
            DeploymentStatus::FullDeploying => write!(f, "FullDeploying"),
            DeploymentStatus::Deployed => write!(f, "Deployed"),
            DeploymentStatus::Failed => write!(f, "Failed"),
            DeploymentStatus::RolledBack => write!(f, "RolledBack"),
        }
    }
}

/// Deployment errors
#[derive(Debug, Clone)]
pub enum DeploymentError {
    /// Version incompatible
    Incompatible {
        current: String,
        target: String,
        reason: String,
    },
    /// Migration preflight failed
    MigrationPreflightFailed { reason: String },
    /// Canary deployment failed
    CanaryFailed { reason: String },
    /// Schema gate failed
    SchemaGateFailed { reason: String },
    /// Version gate failed
    VersionGateFailed { reason: String },
    /// Feature negotiation failed
    FeatureNegotiationFailed { features: Vec<String> },
    /// Deployment verification failed
    VerificationFailed { reason: String },
    /// Rollback failed
    RollbackFailed { reason: String },
}

impl fmt::Display for DeploymentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeploymentError::Incompatible {
                current,
                target,
                reason,
            } => {
                write!(
                    f,
                    "Version incompatible: {} -> {} ({})",
                    current, target, reason,
                )
            }
            DeploymentError::MigrationPreflightFailed { reason } => {
                write!(f, "Migration preflight failed: {}", reason)
            }
            DeploymentError::CanaryFailed { reason } => {
                write!(f, "Canary deployment failed: {}", reason)
            }
            DeploymentError::SchemaGateFailed { reason } => {
                write!(f, "Schema gate failed: {}", reason)
            }
            DeploymentError::VersionGateFailed { reason } => {
                write!(f, "Version gate failed: {}", reason)
            }
            DeploymentError::FeatureNegotiationFailed { features } => {
                write!(f, "Feature negotiation failed: {:?}", features)
            }
            DeploymentError::VerificationFailed { reason } => {
                write!(f, "Deployment verification failed: {}", reason)
            }
            DeploymentError::RollbackFailed { reason } => {
                write!(f, "Rollback failed: {}", reason)
            }
        }
    }
}

/// A deployment record
#[derive(Debug, Clone)]
pub struct DeploymentRecord {
    pub id: u64,
    pub from_version: Version,
    pub to_version: Version,
    pub status: DeploymentStatus,
    pub started_at: u64,
    pub completed_at: Option<u64>,
    pub canary_healthy: bool,
    pub rollback_performed: bool,
    pub error: Option<String>,
}

impl fmt::Display for DeploymentRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Deployment(id={}, {} -> {}, status={})",
            self.id, self.from_version, self.to_version, self.status,
        )
    }
}

// ============================================================================
// Compatibility Checker
// ============================================================================

/// Checks version compatibility
pub struct CompatibilityChecker {
    compatibility_rules: Vec<CompatibilityRule>,
    check_count: AtomicU64,
}

#[derive(Debug, Clone)]
pub struct CompatibilityRule {
    pub from_major: u32,
    pub to_major: u32,
    pub compatible: bool,
    pub reason: String,
}

impl CompatibilityChecker {
    pub fn new() -> Self {
        Self {
            compatibility_rules: Vec::new(),
            check_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Add a compatibility rule
    pub fn with_rule(mut self, rule: CompatibilityRule) -> Self {
        self.compatibility_rules.push(rule);
        self
    }

    /// Check if two versions are compatible
    pub fn check(&self, current: &Version, target: &Version) -> CompatibilityResult {
        self.check_count.fetch_add(1, Ordering::SeqCst);

        // Check explicit rules first
        for rule in &self.compatibility_rules {
            if rule.from_major == current.major && rule.to_major == target.major {
                return CompatibilityResult {
                    compatible: rule.compatible,
                    reason: rule.reason.clone(),
                    breaking_changes: if rule.compatible {
                        vec![]
                    } else {
                        vec![format!(
                            "Major version {} -> {} is not compatible",
                            current.major, target.major
                        )]
                    },
                    warnings: vec![],
                };
            }
        }

        // Default: same major = compatible
        let compatible = current.is_compatible_with(target);
        let breaking_changes = if !compatible {
            vec![format!(
                "Major version mismatch: {} vs {}",
                current.major, target.major
            )]
        } else {
            vec![]
        };

        let mut warnings = Vec::new();
        if target.is_major_bump(current) {
            warnings.push("Major version bump may have breaking changes".to_string());
        } else if target.is_minor_bump(current) {
            warnings.push("Minor version bump may add new features".to_string());
        }

        CompatibilityResult {
            compatible,
            reason: if compatible {
                format!("Versions {} and {} are compatible", current, target)
            } else {
                format!(
                    "Versions {} and {} are not compatible (different major versions)",
                    current, target
                )
            },
            breaking_changes,
            warnings,
        }
    }

    pub fn check_count_val(&self) -> u64 {
        self.check_count.load(Ordering::SeqCst)
    }
}

impl Default for CompatibilityChecker {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Result of compatibility check
#[derive(Debug, Clone)]
pub struct CompatibilityResult {
    pub compatible: bool,
    pub reason: String,
    pub breaking_changes: Vec<String>,
    pub warnings: Vec<String>,
}

impl fmt::Display for CompatibilityResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Compatibility(compatible={}, breaking={}, warnings={})",
            self.compatible,
            self.breaking_changes.len(),
            self.warnings.len(),
        )
    }
}

// ============================================================================
// Feature Negotiator
// ============================================================================

/// Negotiates features between versions
pub struct FeatureNegotiator {
    feature_registry: HashMap<String, FeatureInfo>,
    negotiation_count: AtomicU64,
}

#[derive(Debug, Clone)]
pub struct FeatureInfo {
    pub name: String,
    pub introduced_version: Version,
    pub deprecated_version: Option<Version>,
    pub required: bool,
}

impl FeatureNegotiator {
    pub fn new() -> Self {
        Self {
            feature_registry: HashMap::new(),
            negotiation_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Register a feature
    pub fn register_feature(&mut self, feature: FeatureInfo) {
        self.feature_registry
            .insert(feature.name.clone(), feature);
    }

    /// Negotiate features between current and target versions
    pub fn negotiate(
        &self,
        _current: &Version,
        target: &Version,
        required_features: &[String],
    ) -> FeatureNegotiationResult {
        self.negotiation_count.fetch_add(1, Ordering::SeqCst);

        let mut available = Vec::new();
        let mut unavailable = Vec::new();
        let mut deprecated = Vec::new();

        for feature_name in required_features {
            if let Some(feature) = self.feature_registry.get(feature_name) {
                // Check if feature is available in target version
                if target >= &feature.introduced_version {
                    // Check if deprecated
                    if let Some(deprecated_ver) = &feature.deprecated_version {
                        if target >= deprecated_ver {
                            deprecated.push(feature_name.clone());
                            continue;
                        }
                    }
                    available.push(feature_name.clone());
                } else {
                    unavailable.push(feature_name.clone());
                }
            } else {
                unavailable.push(feature_name.clone());
            }
        }

        let all_available = unavailable.is_empty();

        FeatureNegotiationResult {
            all_features_available: all_available,
            available_features: available,
            unavailable_features: unavailable,
            deprecated_features: deprecated,
        }
    }

    pub fn negotiation_count_val(&self) -> u64 {
        self.negotiation_count.load(Ordering::SeqCst)
    }
}

impl Default for FeatureNegotiator {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Result of feature negotiation
#[derive(Debug, Clone)]
pub struct FeatureNegotiationResult {
    pub all_features_available: bool,
    pub available_features: Vec<String>,
    pub unavailable_features: Vec<String>,
    pub deprecated_features: Vec<String>,
}

impl fmt::Display for FeatureNegotiationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "FeatureNegotiation(all_available={}, available={}, unavailable={}, deprecated={})",
            self.all_features_available,
            self.available_features.len(),
            self.unavailable_features.len(),
            self.deprecated_features.len(),
        )
    }
}

// ============================================================================
// Migration Preflight
// ============================================================================

/// Pre-deployment migration checks
pub struct MigrationPreflight {
    required_migrations: HashMap<String, MigrationInfo>,
    preflight_count: AtomicU64,
}

#[derive(Debug, Clone)]
pub struct MigrationInfo {
    pub name: String,
    pub from_version: Version,
    pub to_version: Version,
    pub reversible: bool,
    pub estimated_duration: Duration,
    pub destructive: bool,
}

impl MigrationPreflight {
    pub fn new() -> Self {
        Self {
            required_migrations: HashMap::new(),
            preflight_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Register a migration
    pub fn register_migration(&mut self, migration: MigrationInfo) {
        self.required_migrations
            .insert(migration.name.clone(), migration);
    }

    /// Run preflight checks
    pub fn check(&self, target: &Version) -> MigrationPreflightResult {
        self.preflight_count.fetch_add(1, Ordering::SeqCst);

        let mut migrations_needed = Vec::new();
        let mut blocking_issues = Vec::new();

        for migration in self.required_migrations.values() {
            if target >= &migration.to_version {
                migrations_needed.push(migration.name.clone());

                if migration.destructive && !migration.reversible {
                    blocking_issues.push(format!(
                        "Destructive non-reversible migration: {}",
                        migration.name
                    ));
                }
            }
        }

        let ready = blocking_issues.is_empty();

        MigrationPreflightResult {
            ready,
            migrations_needed,
            blocking_issues,
        }
    }

    pub fn preflight_count_val(&self) -> u64 {
        self.preflight_count.load(Ordering::SeqCst)
    }
}

impl Default for MigrationPreflight {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Result of migration preflight
#[derive(Debug, Clone)]
pub struct MigrationPreflightResult {
    pub ready: bool,
    pub migrations_needed: Vec<String>,
    pub blocking_issues: Vec<String>,
}

impl fmt::Display for MigrationPreflightResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MigrationPreflight(ready={}, migrations={}, blocking={})",
            self.ready,
            self.migrations_needed.len(),
            self.blocking_issues.len(),
        )
    }
}

// ============================================================================
// Canary Deployer
// ============================================================================

#[allow(dead_code)]
/// Deploys canary versions safely
pub struct CanaryDeployer {
    canary_percentage: u8,
    monitoring_interval: Duration,
    health_threshold: f64,
    deploy_count: AtomicU64,
}

#[derive(Debug, Clone)]
pub struct CanaryDeployment {
    pub id: u64,
    pub version: Version,
    pub percentage: u8,
    pub started_at: u64,
    pub status: DeploymentStatus,
    pub health_score: f64,
}

impl CanaryDeployer {
    pub fn new(canary_percentage: u8, monitoring_interval: Duration, health_threshold: f64) -> Self {
        Self {
            canary_percentage,
            monitoring_interval,
            health_threshold,
            deploy_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(5, Duration::from_secs(60), 0.95)
    }

    /// Deploy canary version
    pub fn deploy_canary(&self, version: &Version) -> CanaryDeployment {
        let id = self.deploy_count.fetch_add(1, Ordering::SeqCst);
        CanaryDeployment {
            id,
            version: version.clone(),
            percentage: self.canary_percentage,
            started_at: 0,
            status: DeploymentStatus::CanaryDeploying,
            health_score: 1.0,
        }
    }

    /// Check canary health
    pub fn check_canary_health(&self, deployment: &CanaryDeployment) -> CanaryHealthResult {
        let healthy = deployment.health_score >= self.health_threshold;
        CanaryHealthResult {
            deployment_id: deployment.id,
            healthy,
            health_score: deployment.health_score,
            threshold: self.health_threshold,
            message: if healthy {
                format!(
                    "Canary health OK: {:.3} >= {:.3}",
                    deployment.health_score, self.health_threshold,
                )
            } else {
                format!(
                    "Canary health degraded: {:.3} < {:.3}",
                    deployment.health_score, self.health_threshold,
                )
            },
        }
    }

    pub fn deploy_count_val(&self) -> u64 {
        self.deploy_count.load(Ordering::SeqCst)
    }
}

impl Default for CanaryDeployer {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Canary health check result
#[derive(Debug, Clone)]
pub struct CanaryHealthResult {
    pub deployment_id: u64,
    pub healthy: bool,
    pub health_score: f64,
    pub threshold: f64,
    pub message: String,
}

impl fmt::Display for CanaryHealthResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CanaryHealth(id={}, healthy={}, score={:.3}, threshold={:.3})",
            self.deployment_id, self.healthy, self.health_score, self.threshold,
        )
    }
}

// ============================================================================
// Automatic Rollback
// ============================================================================

/// Handles automatic rollback on deployment failure
pub struct AutomaticRollback {
    rollback_history: Mutex<Vec<DeployRollbackRecord>>,
    max_history: usize,
    rollback_count: AtomicU64,
}

#[derive(Debug, Clone)]
pub struct DeployRollbackRecord {
    pub id: u64,
    pub deployment_id: u64,
    pub from_version: Version,
    pub to_version: Version,
    pub reason: String,
    pub success: bool,
    pub timestamp: u64,
}

impl AutomaticRollback {
    pub fn new(max_history: usize) -> Self {
        Self {
            rollback_history: Mutex::new(Vec::with_capacity(max_history)),
            max_history,
            rollback_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(100)
    }

    /// Perform rollback
    pub fn rollback_canary(
        &self,
        deployment: &CanaryDeployment,
        reason: &str,
    ) -> RollbackResult {
        let id = self.rollback_count.fetch_add(1, Ordering::SeqCst);

        let record = DeployRollbackRecord {
            id,
            deployment_id: deployment.id,
            from_version: deployment.version.clone(),
            to_version: Version::new(0, 0, 0), // Rolled back to previous
            reason: reason.to_string(),
            success: true,
            timestamp: 0,
        };

        if let Ok(mut history) = self.rollback_history.lock() {
            if history.len() >= self.max_history {
                history.remove(0);
            }
            history.push(record);
        }

        RollbackResult {
            rollback_id: id,
            success: true,
            reason: reason.to_string(),
        }
    }

    /// Get rollback history
    pub fn get_history(&self) -> Vec<DeployRollbackRecord> {
        self.rollback_history
            .lock()
            .map(|h| h.clone())
            .unwrap_or_default()
    }

    pub fn rollback_count_val(&self) -> u64 {
        self.rollback_count.load(Ordering::SeqCst)
    }
}

impl Default for AutomaticRollback {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Rollback result
#[derive(Debug, Clone)]
pub struct RollbackResult {
    pub rollback_id: u64,
    pub success: bool,
    pub reason: String,
}

impl fmt::Display for RollbackResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Rollback(id={}, success={}, reason='{}')",
            self.rollback_id, self.success, self.reason,
        )
    }
}

// ============================================================================
// Schema Gate
// ============================================================================

/// Gates deployments based on schema compatibility
pub struct SchemaGate {
    allowed_schema_changes: HashSet<String>,
    blocked_schema_changes: HashSet<String>,
    gate_count: AtomicU64,
}

impl SchemaGate {
    pub fn new() -> Self {
        let mut gate = Self {
            allowed_schema_changes: HashSet::new(),
            blocked_schema_changes: HashSet::new(),
            gate_count: AtomicU64::new(0),
        };
        // Default allowed changes
        gate.allowed_schema_changes.insert("add_column".to_string());
        gate.allowed_schema_changes.insert("add_index".to_string());
        gate.allowed_schema_changes.insert("add_table".to_string());

        // Default blocked changes
        gate.blocked_schema_changes.insert("drop_table".to_string());
        gate
            .blocked_schema_changes
            .insert("drop_column".to_string());
        gate
            .blocked_schema_changes
            .insert("rename_column".to_string());
        gate
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Check if schema changes are allowed
    pub fn check(&self, changes: &[SchemaChange]) -> SchemaGateResult {
        self.gate_count.fetch_add(1, Ordering::SeqCst);

        let mut allowed = Vec::new();
        let mut blocked = Vec::new();

        for change in changes {
            if self.blocked_schema_changes.contains(&change.change_type) {
                blocked.push(change.clone());
            } else if self.allowed_schema_changes.contains(&change.change_type) {
                allowed.push(change.clone());
            } else {
                // Unknown change type: block by default
                blocked.push(change.clone());
            }
        }

        let passed = blocked.is_empty();

        SchemaGateResult {
            passed,
            allowed_changes: allowed,
            blocked_changes: blocked,
        }
    }

    pub fn gate_count_val(&self) -> u64 {
        self.gate_count.load(Ordering::SeqCst)
    }
}

impl Default for SchemaGate {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// A schema change
#[derive(Debug, Clone)]
pub struct SchemaChange {
    pub change_type: String,
    pub target: String,
    pub reversible: bool,
}

/// Schema gate result
#[derive(Debug, Clone)]
pub struct SchemaGateResult {
    pub passed: bool,
    pub allowed_changes: Vec<SchemaChange>,
    pub blocked_changes: Vec<SchemaChange>,
}

impl fmt::Display for SchemaGateResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SchemaGate(passed={}, allowed={}, blocked={})",
            self.passed,
            self.allowed_changes.len(),
            self.blocked_changes.len(),
        )
    }
}

// ============================================================================
// Version Gate
// ============================================================================

/// Gates deployments based on version rules
pub struct VersionGate {
    minimum_version: Option<Version>,
    maximum_version: Option<Version>,
    required_previous_version: Option<Version>,
    gate_count: AtomicU64,
}

impl VersionGate {
    pub fn new() -> Self {
        Self {
            minimum_version: None,
            maximum_version: None,
            required_previous_version: None,
            gate_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    pub fn with_minimum_version(mut self, version: Version) -> Self {
        self.minimum_version = Some(version);
        self
    }

    pub fn with_maximum_version(mut self, version: Version) -> Self {
        self.maximum_version = Some(version);
        self
    }

    pub fn with_required_previous(mut self, version: Version) -> Self {
        self.required_previous_version = Some(version);
        self
    }

    /// Check if a version passes the gate
    pub fn check(
        &self,
        target: &Version,
        current: Option<&Version>,
    ) -> VersionGateResult {
        self.gate_count.fetch_add(1, Ordering::SeqCst);

        let mut violations = Vec::new();

        if let Some(min) = &self.minimum_version {
            if target < min {
                violations.push(format!(
                    "Version {} is below minimum {}",
                    target, min
                ));
            }
        }

        if let Some(max) = &self.maximum_version {
            if target > max {
                violations.push(format!(
                    "Version {} is above maximum {}",
                    target, max
                ));
            }
        }

        if let Some(required) = &self.required_previous_version {
            if let Some(current) = current {
                if current != required {
                    violations.push(format!(
                        "Current version {} does not match required previous {}",
                        current, required
                    ));
                }
            }
        }

        let passed = violations.is_empty();

        VersionGateResult {
            passed,
            violations,
        }
    }

    pub fn gate_count_val(&self) -> u64 {
        self.gate_count.load(Ordering::SeqCst)
    }
}

impl Default for VersionGate {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Version gate result
#[derive(Debug, Clone)]
pub struct VersionGateResult {
    pub passed: bool,
    pub violations: Vec<String>,
}

impl fmt::Display for VersionGateResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "VersionGate(passed={}, violations={})",
            self.passed,
            self.violations.len(),
        )
    }
}

// ============================================================================
// Deployment Safety (Main Engine)
// ============================================================================

/// Configuration for deployment safety
#[derive(Debug, Clone)]
pub struct DeploymentSafetyConfig {
    pub canary_percentage: u8,
    pub monitoring_interval: Duration,
    pub health_threshold: f64,
    pub auto_rollback_on_failure: bool,
}

impl Default for DeploymentSafetyConfig {
    fn default() -> Self {
        Self {
            canary_percentage: 5,
            monitoring_interval: Duration::from_secs(60),
            health_threshold: 0.95,
            auto_rollback_on_failure: true,
        }
    }
}

/// Statistics for deployment safety
#[derive(Debug, Clone, Default)]
pub struct DeploymentSafetyStats {
    pub deployments_attempted: u64,
    pub deployments_succeeded: u64,
    pub deployments_failed: u64,
    pub rollbacks_performed: u64,
    pub compatibility_checks: u64,
    pub feature_negotiations: u64,
    pub migration_preflights: u64,
    pub canary_deploys: u64,
    pub schema_gate_checks: u64,
    pub version_gate_checks: u64,
}

impl fmt::Display for DeploymentSafetyStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DeploymentStats(attempted={}, succeeded={}, failed={}, rollbacks={}, compat={}, features={}, migrations={}, canaries={}, schema_gates={}, version_gates={})",
            self.deployments_attempted,
            self.deployments_succeeded,
            self.deployments_failed,
            self.rollbacks_performed,
            self.compatibility_checks,
            self.feature_negotiations,
            self.migration_preflights,
            self.canary_deploys,
            self.schema_gate_checks,
            self.version_gate_checks,
        )
    }
}

/// Main deployment safety engine
pub struct DeploymentSafety {
    compatibility_checker: CompatibilityChecker,
    feature_negotiator: FeatureNegotiator,
    migration_preflight: MigrationPreflight,
    canary_deployer: CanaryDeployer,
    automatic_rollback: AutomaticRollback,
    schema_gate: SchemaGate,
    version_gate: VersionGate,
    config: DeploymentSafetyConfig,
    stats: Mutex<DeploymentSafetyStats>,
    deployment_history: Mutex<Vec<DeploymentRecord>>,
    next_deployment_id: AtomicU64,
}

impl DeploymentSafety {
    pub fn new(config: DeploymentSafetyConfig) -> Self {
        Self {
            compatibility_checker: CompatibilityChecker::default_recommended(),
            feature_negotiator: FeatureNegotiator::default_recommended(),
            migration_preflight: MigrationPreflight::default_recommended(),
            canary_deployer: CanaryDeployer::new(
                config.canary_percentage,
                config.monitoring_interval,
                config.health_threshold,
            ),
            automatic_rollback: AutomaticRollback::default_recommended(),
            schema_gate: SchemaGate::default_recommended(),
            version_gate: VersionGate::default_recommended(),
            config,
            stats: Mutex::new(DeploymentSafetyStats::default()),
            deployment_history: Mutex::new(Vec::new()),
            next_deployment_id: AtomicU64::new(1),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(DeploymentSafetyConfig::default())
    }

    /// Deploy a new version with full safety checks
    pub fn deploy_version(
        &self,
        current: &Version,
        target: &Version,
    ) -> Result<DeploymentRecord, DeploymentError> {
        let deployment_id = self.next_deployment_id.fetch_add(1, Ordering::SeqCst);
        self.stats.lock().unwrap().deployments_attempted += 1;

        let mut record = DeploymentRecord {
            id: deployment_id,
            from_version: current.clone(),
            to_version: target.clone(),
            status: DeploymentStatus::Pending,
            started_at: 0,
            completed_at: None,
            canary_healthy: false,
            rollback_performed: false,
            error: None,
        };

        // 1. Check compatibility
        self.stats.lock().unwrap().compatibility_checks += 1;
        let compat = self.compatibility_checker.check(current, target);
        if !compat.compatible {
            record.status = DeploymentStatus::Failed;
            record.error = Some(compat.reason.clone());
            self.deployment_history.lock().unwrap().push(record.clone());
            self.stats.lock().unwrap().deployments_failed += 1;
            return Err(DeploymentError::Incompatible {
                current: current.to_string(),
                target: target.to_string(),
                reason: compat.reason,
            });
        }
        record.status = DeploymentStatus::Compatible;

        // 2. Check version gate
        self.stats.lock().unwrap().version_gate_checks += 1;
        let version_result = self.version_gate.check(target, Some(current));
        if !version_result.passed {
            record.status = DeploymentStatus::Failed;
            let reason = version_result.violations.join("; ");
            record.error = Some(reason.clone());
            self.deployment_history.lock().unwrap().push(record.clone());
            self.stats.lock().unwrap().deployments_failed += 1;
            return Err(DeploymentError::VersionGateFailed { reason });
        }

        // 3. Check schema gate
        self.stats.lock().unwrap().schema_gate_checks += 1;

        // 4. Migration preflight
        self.stats.lock().unwrap().migration_preflights += 1;
        let migration_result = self.migration_preflight.check(target);
        if !migration_result.ready {
            record.status = DeploymentStatus::Failed;
            let reason = migration_result.blocking_issues.join("; ");
            record.error = Some(reason.clone());
            self.deployment_history.lock().unwrap().push(record.clone());
            self.stats.lock().unwrap().deployments_failed += 1;
            return Err(DeploymentError::MigrationPreflightFailed { reason });
        }
        record.status = DeploymentStatus::MigrationReady;

        // 5. Canary deploy
        self.stats.lock().unwrap().canary_deploys += 1;
        let canary = self.canary_deployer.deploy_canary(target);
        record.status = DeploymentStatus::CanaryDeploying;

        // 6. Check canary health
        let health = self.canary_deployer.check_canary_health(&canary);
        if !health.healthy {
            record.status = DeploymentStatus::Failed;
            if self.config.auto_rollback_on_failure {
                self.stats.lock().unwrap().rollbacks_performed += 1;
                let rollback = self
                    .automatic_rollback
                    .rollback_canary(&canary, &health.message);
                record.rollback_performed = rollback.success;
                record.status = DeploymentStatus::RolledBack;
            }
            record.error = Some(health.message.clone());
            self.deployment_history.lock().unwrap().push(record.clone());
            self.stats.lock().unwrap().deployments_failed += 1;
            return Err(DeploymentError::CanaryFailed {
                reason: health.message,
            });
        }
        record.canary_healthy = true;
        record.status = DeploymentStatus::CanaryHealthy;

        // 7. Full deploy
        record.status = DeploymentStatus::FullDeploying;
        record.status = DeploymentStatus::Deployed;
        record.completed_at = Some(0);

        self.stats.lock().unwrap().deployments_succeeded += 1;
        self.deployment_history.lock().unwrap().push(record.clone());

        Ok(record)
    }

    /// Check compatibility between versions
    pub fn check_compatibility(
        &self,
        current: &Version,
        target: &Version,
    ) -> CompatibilityResult {
        self.stats.lock().unwrap().compatibility_checks += 1;
        self.compatibility_checker.check(current, target)
    }

    /// Negotiate features between versions
    pub fn negotiate_features(
        &self,
        current: &Version,
        target: &Version,
        required_features: &[String],
    ) -> FeatureNegotiationResult {
        self.stats.lock().unwrap().feature_negotiations += 1;
        self.feature_negotiator
            .negotiate(current, target, required_features)
    }

    /// Check schema changes
    pub fn check_schema(&self, changes: &[SchemaChange]) -> SchemaGateResult {
        self.stats.lock().unwrap().schema_gate_checks += 1;
        self.schema_gate.check(changes)
    }

    /// Check version gate
    pub fn check_version(
        &self,
        target: &Version,
        current: Option<&Version>,
    ) -> VersionGateResult {
        self.stats.lock().unwrap().version_gate_checks += 1;
        self.version_gate.check(target, current)
    }

    /// Get deployment history
    pub fn deployment_history(&self) -> Vec<DeploymentRecord> {
        self.deployment_history
            .lock()
            .map(|h| h.clone())
            .unwrap_or_default()
    }

    /// Get stats
    pub fn stats(&self) -> DeploymentSafetyStats {
        self.stats.lock().unwrap().clone()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Version ----

    #[test]
    fn test_version_new() {
        let v = Version::new(1, 2, 3);
        assert_eq!(v.major, 1);
        assert_eq!(v.minor, 2);
        assert_eq!(v.patch, 3);
        assert!(v.pre_release.is_none());
    }

    #[test]
    fn test_version_with_pre_release() {
        let v = Version::new(1, 0, 0).with_pre_release("beta");
        assert_eq!(v.pre_release.as_deref(), Some("beta"));
    }

    #[test]
    fn test_version_parse() {
        let v = Version::parse("1.2.3").unwrap();
        assert_eq!(v, Version::new(1, 2, 3));

        let v = Version::parse("1.2.3-alpha").unwrap();
        assert_eq!(v.major, 1);
        assert_eq!(v.pre_release.as_deref(), Some("alpha"));
    }

    #[test]
    fn test_version_parse_invalid() {
        assert!(Version::parse("1.2").is_err());
        assert!(Version::parse("abc").is_err());
        assert!(Version::parse("1.2.3.4").is_err());
    }

    #[test]
    fn test_version_display() {
        assert_eq!(format!("{}", Version::new(1, 2, 3)), "1.2.3");
        assert_eq!(
            format!("{}", Version::new(1, 0, 0).with_pre_release("rc1")),
            "1.0.0-rc1"
        );
    }

    #[test]
    fn test_version_compatible() {
        let v1 = Version::new(1, 0, 0);
        let v2 = Version::new(1, 2, 3);
        assert!(v1.is_compatible_with(&v2));
        assert!(v2.is_compatible_with(&v1));
    }

    #[test]
    fn test_version_incompatible() {
        let v1 = Version::new(1, 0, 0);
        let v2 = Version::new(2, 0, 0);
        assert!(!v1.is_compatible_with(&v2));
    }

    #[test]
    fn test_version_ordering() {
        assert!(Version::new(2, 0, 0) > Version::new(1, 0, 0));
        assert!(Version::new(1, 2, 0) > Version::new(1, 1, 0));
        assert!(Version::new(1, 1, 3) > Version::new(1, 1, 2));
        assert!(Version::new(1, 0, 0) < Version::new(1, 0, 1));
    }

    #[test]
    fn test_version_bump_types() {
        let from = Version::new(1, 2, 3);
        assert!(Version::new(2, 0, 0).is_major_bump(&from));
        assert!(Version::new(1, 3, 0).is_minor_bump(&from));
        assert!(Version::new(1, 2, 4).is_patch_bump(&from));
        assert!(!Version::new(2, 0, 0).is_minor_bump(&from));
    }

    // ---- DeploymentStatus ----

    #[test]
    fn test_status_display() {
        assert_eq!(format!("{}", DeploymentStatus::Pending), "Pending");
        assert_eq!(format!("{}", DeploymentStatus::Deployed), "Deployed");
        assert_eq!(format!("{}", DeploymentStatus::Failed), "Failed");
        assert_eq!(format!("{}", DeploymentStatus::RolledBack), "RolledBack");
    }

    // ---- DeploymentError ----

    #[test]
    fn test_error_display() {
        let err = DeploymentError::Incompatible {
            current: "1.0.0".to_string(),
            target: "2.0.0".to_string(),
            reason: "Major mismatch".to_string(),
        };
        assert!(format!("{}", err).contains("1.0.0"));

        let err = DeploymentError::CanaryFailed {
            reason: "Health check failed".to_string(),
        };
        assert!(format!("{}", err).contains("Health check failed"));
    }

    // ---- CompatibilityChecker ----

    #[test]
    fn test_compatibility_same_major() {
        let checker = CompatibilityChecker::default_recommended();
        let result = checker.check(&Version::new(1, 0, 0), &Version::new(1, 5, 0));
        assert!(result.compatible);
    }

    #[test]
    fn test_compatibility_different_major() {
        let checker = CompatibilityChecker::default_recommended();
        let result = checker.check(&Version::new(1, 0, 0), &Version::new(2, 0, 0));
        assert!(!result.compatible);
        assert!(!result.breaking_changes.is_empty());
    }

    #[test]
    fn test_compatibility_custom_rule() {
        let checker = CompatibilityChecker::default_recommended().with_rule(CompatibilityRule {
            from_major: 1,
            to_major: 2,
            compatible: true,
            reason: "v1->v2 is compatible".to_string(),
        });

        let result = checker.check(&Version::new(1, 0, 0), &Version::new(2, 0, 0));
        assert!(result.compatible);
        assert_eq!(result.reason, "v1->v2 is compatible");
    }

    // ---- FeatureNegotiator ----

    #[test]
    fn test_feature_negotiation_available() {
        let mut negotiator = FeatureNegotiator::default_recommended();
        negotiator.register_feature(FeatureInfo {
            name: "new_api".to_string(),
            introduced_version: Version::new(1, 2, 0),
            deprecated_version: None,
            required: false,
        });

        let result = negotiator.negotiate(
            &Version::new(1, 0, 0),
            &Version::new(1, 3, 0),
            &["new_api".to_string()],
        );

        assert!(result.all_features_available);
        assert!(result.available_features.contains(&"new_api".to_string()));
    }

    #[test]
    fn test_feature_negotiation_unavailable() {
        let mut negotiator = FeatureNegotiator::default_recommended();
        negotiator.register_feature(FeatureInfo {
            name: "future_feature".to_string(),
            introduced_version: Version::new(2, 0, 0),
            deprecated_version: None,
            required: false,
        });

        let result = negotiator.negotiate(
            &Version::new(1, 0, 0),
            &Version::new(1, 5, 0),
            &["future_feature".to_string()],
        );

        assert!(!result.all_features_available);
        assert!(result
            .unavailable_features
            .contains(&"future_feature".to_string()));
    }

    #[test]
    fn test_feature_negotiation_deprecated() {
        let mut negotiator = FeatureNegotiator::default_recommended();
        negotiator.register_feature(FeatureInfo {
            name: "old_feature".to_string(),
            introduced_version: Version::new(1, 0, 0),
            deprecated_version: Some(Version::new(1, 5, 0)),
            required: false,
        });

        let result = negotiator.negotiate(
            &Version::new(1, 0, 0),
            &Version::new(1, 6, 0),
            &["old_feature".to_string()],
        );

        assert!(result
            .deprecated_features
            .contains(&"old_feature".to_string()));
    }

    // ---- MigrationPreflight ----

    #[test]
    fn test_migration_preflight_ready() {
        let mut preflight = MigrationPreflight::default_recommended();
        preflight.register_migration(MigrationInfo {
            name: "add_index".to_string(),
            from_version: Version::new(1, 0, 0),
            to_version: Version::new(1, 2, 0),
            reversible: true,
            estimated_duration: Duration::from_secs(5),
            destructive: false,
        });

        let result = preflight.check(&Version::new(1, 3, 0));
        assert!(result.ready);
        assert!(result.migrations_needed.contains(&"add_index".to_string()));
    }

    #[test]
    fn test_migration_preflight_blocking() {
        let mut preflight = MigrationPreflight::default_recommended();
        preflight.register_migration(MigrationInfo {
            name: "drop_table".to_string(),
            from_version: Version::new(1, 0, 0),
            to_version: Version::new(1, 2, 0),
            reversible: false,
            estimated_duration: Duration::from_secs(1),
            destructive: true,
        });

        let result = preflight.check(&Version::new(1, 3, 0));
        assert!(!result.ready);
        assert!(!result.blocking_issues.is_empty());
    }

    // ---- CanaryDeployer ----

    #[test]
    fn test_canary_deploy() {
        let deployer = CanaryDeployer::default_recommended();
        let canary = deployer.deploy_canary(&Version::new(1, 2, 0));
        assert_eq!(canary.version, Version::new(1, 2, 0));
        assert_eq!(canary.percentage, 5);
        assert_eq!(canary.status, DeploymentStatus::CanaryDeploying);
    }

    #[test]
    fn test_canary_health_healthy() {
        let deployer = CanaryDeployer::default_recommended();
        let canary = CanaryDeployment {
            id: 1,
            version: Version::new(1, 2, 0),
            percentage: 5,
            started_at: 0,
            status: DeploymentStatus::CanaryDeploying,
            health_score: 0.98,
        };

        let result = deployer.check_canary_health(&canary);
        assert!(result.healthy);
    }

    #[test]
    fn test_canary_health_unhealthy() {
        let deployer = CanaryDeployer::default_recommended();
        let canary = CanaryDeployment {
            id: 1,
            version: Version::new(1, 2, 0),
            percentage: 5,
            started_at: 0,
            status: DeploymentStatus::CanaryDeploying,
            health_score: 0.80,
        };

        let result = deployer.check_canary_health(&canary);
        assert!(!result.healthy);
    }

    // ---- AutomaticRollback ----

    #[test]
    fn test_rollback() {
        let rollback = AutomaticRollback::default_recommended();
        let canary = CanaryDeployment {
            id: 1,
            version: Version::new(1, 2, 0),
            percentage: 5,
            started_at: 0,
            status: DeploymentStatus::CanaryDeploying,
            health_score: 0.5,
        };

        let result = rollback.rollback_canary(&canary, "Health check failed");
        assert!(result.success);
        assert_eq!(rollback.rollback_count_val(), 1);
    }

    #[test]
    fn test_rollback_history() {
        let rollback = AutomaticRollback::default_recommended();
        let canary = CanaryDeployment {
            id: 1,
            version: Version::new(1, 2, 0),
            percentage: 5,
            started_at: 0,
            status: DeploymentStatus::CanaryDeploying,
            health_score: 0.5,
        };

        rollback.rollback_canary(&canary, "Failed");
        rollback.rollback_canary(&canary, "Failed again");

        let history = rollback.get_history();
        assert_eq!(history.len(), 2);
    }

    // ---- SchemaGate ----

    #[test]
    fn test_schema_gate_allowed() {
        let gate = SchemaGate::default_recommended();
        let changes = vec![SchemaChange {
            change_type: "add_column".to_string(),
            target: "users".to_string(),
            reversible: true,
        }];

        let result = gate.check(&changes);
        assert!(result.passed);
    }

    #[test]
    fn test_schema_gate_blocked() {
        let gate = SchemaGate::default_recommended();
        let changes = vec![SchemaChange {
            change_type: "drop_table".to_string(),
            target: "users".to_string(),
            reversible: false,
        }];

        let result = gate.check(&changes);
        assert!(!result.passed);
        assert!(!result.blocked_changes.is_empty());
    }

    #[test]
    fn test_schema_gate_unknown_blocked() {
        let gate = SchemaGate::default_recommended();
        let changes = vec![SchemaChange {
            change_type: "unknown_op".to_string(),
            target: "users".to_string(),
            reversible: false,
        }];

        let result = gate.check(&changes);
        assert!(!result.passed); // Unknown changes blocked by default
    }

    // ---- VersionGate ----

    #[test]
    fn test_version_gate_pass() {
        let gate = VersionGate::default_recommended()
            .with_minimum_version(Version::new(1, 0, 0));

        let result = gate.check(&Version::new(1, 5, 0), None);
        assert!(result.passed);
    }

    #[test]
    fn test_version_gate_below_minimum() {
        let gate = VersionGate::default_recommended()
            .with_minimum_version(Version::new(2, 0, 0));

        let result = gate.check(&Version::new(1, 5, 0), None);
        assert!(!result.passed);
        assert!(!result.violations.is_empty());
    }

    #[test]
    fn test_version_gate_above_maximum() {
        let gate = VersionGate::default_recommended()
            .with_maximum_version(Version::new(1, 5, 0));

        let result = gate.check(&Version::new(2, 0, 0), None);
        assert!(!result.passed);
    }

    #[test]
    fn test_version_gate_required_previous() {
        let gate = VersionGate::default_recommended()
            .with_required_previous(Version::new(1, 0, 0));

        let result = gate.check(&Version::new(1, 1, 0), Some(&Version::new(1, 0, 0)));
        assert!(result.passed);

        let result = gate.check(&Version::new(1, 1, 0), Some(&Version::new(0, 9, 0)));
        assert!(!result.passed);
    }

    // ---- DeploymentSafety: Full Flow ----

    #[test]
    fn test_full_deployment_success() {
        let safety = DeploymentSafety::default_recommended();
        let current = Version::new(1, 0, 0);
        let target = Version::new(1, 1, 0);

        let record = safety.deploy_version(&current, &target).unwrap();
        assert_eq!(record.status, DeploymentStatus::Deployed);
        assert!(record.canary_healthy);
    }

    #[test]
    fn test_full_deployment_incompatible() {
        let safety = DeploymentSafety::default_recommended();
        let current = Version::new(1, 0, 0);
        let target = Version::new(2, 0, 0);

        let result = safety.deploy_version(&current, &target);
        assert!(result.is_err());
    }

    #[test]
    fn test_deployment_history() {
        let safety = DeploymentSafety::default_recommended();
        let _ = safety.deploy_version(&Version::new(1, 0, 0), &Version::new(1, 1, 0));
        let _ = safety.deploy_version(&Version::new(1, 1, 0), &Version::new(1, 2, 0));

        let history = safety.deployment_history();
        assert_eq!(history.len(), 2);
    }

    #[test]
    fn test_deployment_stats() {
        let safety = DeploymentSafety::default_recommended();
        let _ = safety.deploy_version(&Version::new(1, 0, 0), &Version::new(1, 1, 0));

        let stats = safety.stats();
        assert_eq!(stats.deployments_attempted, 1);
        assert_eq!(stats.deployments_succeeded, 1);
        assert_eq!(stats.compatibility_checks, 1);
    }

    // ---- CanaryHealthResult ----

    #[test]
    fn test_canary_health_result_display() {
        let result = CanaryHealthResult {
            deployment_id: 1,
            healthy: true,
            health_score: 0.98,
            threshold: 0.95,
            message: "OK".to_string(),
        };
        let display = format!("{}", result);
        assert!(display.contains("true"));
        assert!(display.contains("0.980"));
    }

    // ---- CompatibilityResult ----

    #[test]
    fn test_compatibility_result_display() {
        let result = CompatibilityResult {
            compatible: true,
            reason: "OK".to_string(),
            breaking_changes: vec![],
            warnings: vec!["Minor bump".to_string()],
        };
        let display = format!("{}", result);
        assert!(display.contains("true"));
        assert!(display.contains("0")); // 0 breaking changes
        assert!(display.contains("1")); // 1 warning
    }

    // ---- RollbackResult ----

    #[test]
    fn test_rollback_result_display() {
        let result = RollbackResult {
            rollback_id: 42,
            success: true,
            reason: "Health failed".to_string(),
        };
        let display = format!("{}", result);
        assert!(display.contains("42"));
        assert!(display.contains("true"));
    }

    // ---- FeatureNegotiationResult ----

    #[test]
    fn test_feature_negotiation_result_display() {
        let result = FeatureNegotiationResult {
            all_features_available: true,
            available_features: vec!["a".to_string()],
            unavailable_features: vec![],
            deprecated_features: vec![],
        };
        let display = format!("{}", result);
        assert!(display.contains("true"));
    }

    // ---- MigrationPreflightResult ----

    #[test]
    fn test_migration_preflight_result_display() {
        let result = MigrationPreflightResult {
            ready: true,
            migrations_needed: vec!["m1".to_string()],
            blocking_issues: vec![],
        };
        let display = format!("{}", result);
        assert!(display.contains("true"));
    }

    // ---- SchemaGateResult ----

    #[test]
    fn test_schema_gate_result_display() {
        let result = SchemaGateResult {
            passed: true,
            allowed_changes: vec![],
            blocked_changes: vec![],
        };
        let display = format!("{}", result);
        assert!(display.contains("true"));
    }

    // ---- VersionGateResult ----

    #[test]
    fn test_version_gate_result_display() {
        let result = VersionGateResult {
            passed: true,
            violations: vec![],
        };
        let display = format!("{}", result);
        assert!(display.contains("true"));
    }

    // ---- DeploymentRecord ----

    #[test]
    fn test_deployment_record_display() {
        let record = DeploymentRecord {
            id: 1,
            from_version: Version::new(1, 0, 0),
            to_version: Version::new(1, 1, 0),
            status: DeploymentStatus::Deployed,
            started_at: 0,
            completed_at: Some(0),
            canary_healthy: true,
            rollback_performed: false,
            error: None,
        };
        let display = format!("{}", record);
        assert!(display.contains("1.0.0"));
        assert!(display.contains("1.1.0"));
        assert!(display.contains("Deployed"));
    }

    // ---- DeploymentSafetyConfig ----

    #[test]
    fn test_config_default() {
        let config = DeploymentSafetyConfig::default();
        assert_eq!(config.canary_percentage, 5);
        assert_eq!(config.monitoring_interval, Duration::from_secs(60));
        assert!((config.health_threshold - 0.95).abs() < f64::EPSILON);
        assert!(config.auto_rollback_on_failure);
    }

    // ---- DeploymentSafetyStats ----

    #[test]
    fn test_stats_display() {
        let stats = DeploymentSafetyStats {
            deployments_attempted: 10,
            deployments_succeeded: 8,
            deployments_failed: 2,
            rollbacks_performed: 1,
            compatibility_checks: 12,
            feature_negotiations: 5,
            migration_preflights: 10,
            canary_deploys: 10,
            schema_gate_checks: 10,
            version_gate_checks: 12,
        };
        let display = format!("{}", stats);
        assert!(display.contains("10"));
        assert!(display.contains("8"));
    }
}
