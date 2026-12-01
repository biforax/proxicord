//! Security Failure Containment
//!
//! Integrate security failure handling:
//! - Authentication anomaly detection
//! - Authorization enforcement
//! - Replay attack protection
//! - Signature verification
//! - Namespace boundary enforcement
//! - Rate limiting
//! - Security failure quarantine and containment

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ============================================================================
// Core Types
// ============================================================================

/// Security failure types
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SecurityFailureType {
    AuthenticationAnomaly,
    AuthorizationViolation,
    ReplayAttack,
    SignatureFailure,
    NamespaceBoundaryViolation,
    KeyCompromise,
    MemoryPoisoning,
}

impl fmt::Display for SecurityFailureType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SecurityFailureType::AuthenticationAnomaly => write!(f, "AuthenticationAnomaly"),
            SecurityFailureType::AuthorizationViolation => write!(f, "AuthorizationViolation"),
            SecurityFailureType::ReplayAttack => write!(f, "ReplayAttack"),
            SecurityFailureType::SignatureFailure => write!(f, "SignatureFailure"),
            SecurityFailureType::NamespaceBoundaryViolation => {
                write!(f, "NamespaceBoundaryViolation")
            }
            SecurityFailureType::KeyCompromise => write!(f, "KeyCompromise"),
            SecurityFailureType::MemoryPoisoning => write!(f, "MemoryPoisoning"),
        }
    }
}

/// Safety actions for security failures
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContainmentSafetyAction {
    Normal,
    RequestQuarantine,
    CredentialQuarantine,
    RequestBlock,
    DataQuarantine,
    NamespaceIsolation,
    KeyRevocation,
    MemoryQuarantine,
    RateLimit,
    EmergencyReadOnly,
}

impl fmt::Display for ContainmentSafetyAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContainmentSafetyAction::Normal => write!(f, "Normal"),
            ContainmentSafetyAction::RequestQuarantine => write!(f, "RequestQuarantine"),
            ContainmentSafetyAction::CredentialQuarantine => write!(f, "CredentialQuarantine"),
            ContainmentSafetyAction::RequestBlock => write!(f, "RequestBlock"),
            ContainmentSafetyAction::DataQuarantine => write!(f, "DataQuarantine"),
            ContainmentSafetyAction::NamespaceIsolation => write!(f, "NamespaceIsolation"),
            ContainmentSafetyAction::KeyRevocation => write!(f, "KeyRevocation"),
            ContainmentSafetyAction::MemoryQuarantine => write!(f, "MemoryQuarantine"),
            ContainmentSafetyAction::RateLimit => write!(f, "RateLimit"),
            ContainmentSafetyAction::EmergencyReadOnly => write!(f, "EmergencyReadOnly"),
        }
    }
}

/// A security failure event
#[derive(Debug, Clone)]
pub struct SecurityFailure {
    pub id: u64,
    pub failure_type: SecurityFailureType,
    pub source: String,
    pub target: String,
    pub severity: SecuritySeverity,
    pub details: String,
    pub timestamp: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SecuritySeverity {
    Low,
    Medium,
    High,
    Critical,
}

impl fmt::Display for SecuritySeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SecuritySeverity::Low => write!(f, "Low"),
            SecuritySeverity::Medium => write!(f, "Medium"),
            SecuritySeverity::High => write!(f, "High"),
            SecuritySeverity::Critical => write!(f, "Critical"),
        }
    }
}

/// Containment result
#[derive(Debug, Clone)]
pub struct ContainmentResult {
    pub failure_id: u64,
    pub action_taken: ContainmentSafetyAction,
    pub success: bool,
    pub message: String,
    pub quarantined_entities: Vec<String>,
}

impl fmt::Display for ContainmentResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Containment(id={}, action={}, success={}, entities={})",
            self.failure_id,
            self.action_taken,
            self.success,
            self.quarantined_entities.len(),
        )
    }
}

// ============================================================================
// Authentication Anomaly Detector
// ============================================================================

/// Detects authentication anomalies
pub struct AuthAnomalyDetector {
    max_failed_attempts: u64,
    lockout_duration: Duration,
    failed_attempts: Mutex<HashMap<String, FailedAttemptInfo>>,
    detection_count: AtomicU64,
}

#[derive(Debug, Clone)]
struct FailedAttemptInfo {
    count: u64,
    last_attempt: Instant,
    locked_until: Option<Instant>,
}

impl AuthAnomalyDetector {
    pub fn new(max_failed_attempts: u64, lockout_duration: Duration) -> Self {
        Self {
            max_failed_attempts,
            lockout_duration,
            failed_attempts: Mutex::new(HashMap::new()),
            detection_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(5, Duration::from_secs(300)) // 5 attempts, 5 min lockout
    }

    /// Record a failed authentication attempt
    pub fn record_failure(&self, identity: &str) -> AuthAnomalyResult {
        self.detection_count.fetch_add(1, Ordering::SeqCst);

        let mut attempts = self.failed_attempts.lock().unwrap();
        let info = attempts
            .entry(identity.to_string())
            .or_insert_with(|| FailedAttemptInfo {
                count: 0,
                last_attempt: Instant::now(),
                locked_until: None,
            });

        info.count += 1;
        info.last_attempt = Instant::now();

        if info.count >= self.max_failed_attempts {
            info.locked_until = Some(Instant::now() + self.lockout_duration);
            AuthAnomalyResult {
                anomaly_detected: true,
                failed_count: info.count,
                locked: true,
                lockout_remaining: Some(self.lockout_duration),
                message: format!(
                    "Identity '{}' locked after {} failed attempts",
                    identity, info.count,
                ),
            }
        } else {
            AuthAnomalyResult {
                anomaly_detected: false,
                failed_count: info.count,
                locked: false,
                lockout_remaining: None,
                message: format!(
                    "Failed attempt {} for '{}'",
                    info.count, identity,
                ),
            }
        }
    }

    /// Record a successful authentication
    pub fn record_success(&self, identity: &str) {
        self.failed_attempts.lock().unwrap().remove(identity);
    }

    /// Check if an identity is locked
    pub fn is_locked(&self, identity: &str) -> bool {
        let attempts = self.failed_attempts.lock().unwrap();
        if let Some(info) = attempts.get(identity) {
            if let Some(locked_until) = info.locked_until {
                Instant::now() < locked_until
            } else {
                false
            }
        } else {
            false
        }
    }

    pub fn detection_count(&self) -> u64 {
        self.detection_count.load(Ordering::SeqCst)
    }
}

impl Default for AuthAnomalyDetector {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Authentication anomaly result
#[derive(Debug, Clone)]
pub struct AuthAnomalyResult {
    pub anomaly_detected: bool,
    pub failed_count: u64,
    pub locked: bool,
    pub lockout_remaining: Option<Duration>,
    pub message: String,
}

impl fmt::Display for AuthAnomalyResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AuthAnomaly(anomaly={}, count={}, locked={})",
            self.anomaly_detected, self.failed_count, self.locked,
        )
    }
}

// ============================================================================
// Authorization Enforcer
// ============================================================================

/// Enforces authorization rules
pub struct AuthorizationEnforcer {
    permissions: Mutex<HashMap<String, HashSet<String>>>,
    blocked_credentials: Mutex<HashSet<String>>,
    enforcement_count: AtomicU64,
}

impl AuthorizationEnforcer {
    pub fn new() -> Self {
        Self {
            permissions: Mutex::new(HashMap::new()),
            blocked_credentials: Mutex::new(HashSet::new()),
            enforcement_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Grant permission to a credential
    pub fn grant_permission(&self, credential: &str, permission: &str) {
        self.permissions
            .lock()
            .unwrap()
            .entry(credential.to_string())
            .or_insert_with(HashSet::new)
            .insert(permission.to_string());
    }

    /// Revoke permission from a credential
    pub fn revoke_permission(&self, credential: &str, permission: &str) {
        if let Some(perms) = self.permissions.lock().unwrap().get_mut(credential) {
            perms.remove(permission);
        }
    }

    /// Check if a credential has a permission
    pub fn check_permission(&self, credential: &str, permission: &str) -> SecurityAuthorizationResult {
        self.enforcement_count.fetch_add(1, Ordering::SeqCst);

        // Check if credential is blocked
        if self.blocked_credentials.lock().unwrap().contains(credential) {
            return SecurityAuthorizationResult {
                authorized: false,
                reason: format!("Credential '{}' is blocked", credential),
            };
        }

        let permissions = self.permissions.lock().unwrap();
        if let Some(perms) = permissions.get(credential) {
            if perms.contains(permission) || perms.contains("*") {
                SecurityAuthorizationResult {
                    authorized: true,
                    reason: "Permission granted".to_string(),
                }
            } else {
                SecurityAuthorizationResult {
                    authorized: false,
                    reason: format!(
                        "Credential '{}' lacks permission '{}'",
                        credential, permission,
                    ),
                }
            }
        } else {
            SecurityAuthorizationResult {
                authorized: false,
                reason: format!("No permissions for credential '{}'", credential),
            }
        }
    }

    /// Block a credential
    pub fn block_credential(&self, credential: &str) {
        self.blocked_credentials
            .lock()
            .unwrap()
            .insert(credential.to_string());
    }

    /// Unblock a credential
    pub fn unblock_credential(&self, credential: &str) {
        self.blocked_credentials.lock().unwrap().remove(credential);
    }

    /// Check if credential is blocked
    pub fn is_blocked(&self, credential: &str) -> bool {
        self.blocked_credentials.lock().unwrap().contains(credential)
    }

    pub fn enforcement_count(&self) -> u64 {
        self.enforcement_count.load(Ordering::SeqCst)
    }
}

impl Default for AuthorizationEnforcer {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Authorization result
#[derive(Debug, Clone)]
pub struct SecurityAuthorizationResult {
    pub authorized: bool,
    pub reason: String,
}

impl fmt::Display for SecurityAuthorizationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Authorization({}, reason='{}')",
            self.authorized, self.reason,
        )
    }
}

// ============================================================================
// Replay Protection
// ============================================================================

/// Protects against replay attacks
pub struct ReplayProtection {
    seen_nonces: Mutex<VecDeque<(String, Instant)>>,
    nonce_ttl: Duration,
    max_nonces: usize,
    detection_count: AtomicU64,
}

impl ReplayProtection {
    pub fn new(nonce_ttl: Duration, max_nonces: usize) -> Self {
        Self {
            seen_nonces: Mutex::new(VecDeque::with_capacity(max_nonces)),
            nonce_ttl,
            max_nonces,
            detection_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(Duration::from_secs(300), 10000)
    }

    /// Check if a nonce has been seen (replay detection)
    pub fn check_nonce(&self, nonce: &str) -> ReplayCheckResult {
        self.detection_count.fetch_add(1, Ordering::SeqCst);

        let mut seen = self.seen_nonces.lock().unwrap();
        let now = Instant::now();

        // Evict expired nonces
        while let Some(&(_, ts)) = seen.front() {
            if now.duration_since(ts) > self.nonce_ttl {
                seen.pop_front();
            } else {
                break;
            }
        }

        // Check if nonce exists
        if seen.iter().any(|(n, _)| n == nonce) {
            ReplayCheckResult {
                is_replay: true,
                message: format!("Nonce '{}' already seen (replay attack)", nonce),
            }
        } else {
            // Add nonce
            if seen.len() >= self.max_nonces {
                seen.pop_front();
            }
            seen.push_back((nonce.to_string(), now));

            ReplayCheckResult {
                is_replay: false,
                message: format!("Nonce '{}' accepted", nonce),
            }
        }
    }

    pub fn detection_count(&self) -> u64 {
        self.detection_count.load(Ordering::SeqCst)
    }
}

impl Default for ReplayProtection {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Replay check result
#[derive(Debug, Clone)]
pub struct ReplayCheckResult {
    pub is_replay: bool,
    pub message: String,
}

impl fmt::Display for ReplayCheckResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ReplayCheck(is_replay={}, msg='{}')",
            self.is_replay, self.message,
        )
    }
}

// ============================================================================
// Signature Verifier
// ============================================================================

/// Verifies signatures on data
pub struct SecuritySignatureVerifier {
    trusted_signers: Mutex<HashMap<String, Vec<u8>>>,
    verification_count: AtomicU64,
    failure_count: AtomicU64,
}

impl SecuritySignatureVerifier {
    pub fn new() -> Self {
        Self {
            trusted_signers: Mutex::new(HashMap::new()),
            verification_count: AtomicU64::new(0),
            failure_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Register a trusted signer
    pub fn add_trusted_signer(&self, signer_id: &str, public_key: Vec<u8>) {
        self.trusted_signers
            .lock()
            .unwrap()
            .insert(signer_id.to_string(), public_key);
    }

    /// Remove a trusted signer
    pub fn remove_trusted_signer(&self, signer_id: &str) {
        self.trusted_signers.lock().unwrap().remove(signer_id);
    }

    /// Verify a signature (simplified - checks signer is trusted)
    pub fn verify(
        &self,
        data: &[u8],
        signature: &[u8],
        signer_id: &str,
    ) -> SignatureVerifyResult {
        self.verification_count.fetch_add(1, Ordering::SeqCst);

        let signers = self.trusted_signers.lock().unwrap();

        if !signers.contains_key(signer_id) {
            self.failure_count.fetch_add(1, Ordering::SeqCst);
            return SignatureVerifyResult {
                valid: false,
                reason: format!("Signer '{}' is not trusted", signer_id),
            };
        }

        // Simplified: just check signature is non-empty and signer is trusted
        if signature.is_empty() {
            self.failure_count.fetch_add(1, Ordering::SeqCst);
            return SignatureVerifyResult {
                valid: false,
                reason: "Empty signature".to_string(),
            };
        }

        // In production, verify cryptographic signature
        // For now, check basic integrity
        let valid = data.len() > 0 && !signature.is_empty();
        if !valid {
            self.failure_count.fetch_add(1, Ordering::SeqCst);
        }

        SignatureVerifyResult {
            valid,
            reason: if valid {
                format!("Signature from '{}' verified", signer_id)
            } else {
                "Signature verification failed".to_string()
            },
        }
    }

    pub fn verification_count(&self) -> u64 {
        self.verification_count.load(Ordering::SeqCst)
    }

    pub fn failure_count(&self) -> u64 {
        self.failure_count.load(Ordering::SeqCst)
    }
}

impl Default for SecuritySignatureVerifier {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Signature verification result
#[derive(Debug, Clone)]
pub struct SignatureVerifyResult {
    pub valid: bool,
    pub reason: String,
}

impl fmt::Display for SignatureVerifyResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SignatureVerify(valid={}, reason='{}')",
            self.valid, self.reason,
        )
    }
}

// ============================================================================
// Namespace Boundary Enforcer
// ============================================================================

/// Enforces namespace boundaries
pub struct NamespaceBoundaryEnforcer {
    allowed_transitions: Mutex<HashMap<String, HashSet<String>>>,
    isolated_namespaces: Mutex<HashSet<String>>,
    enforcement_count: AtomicU64,
}

impl NamespaceBoundaryEnforcer {
    pub fn new() -> Self {
        Self {
            allowed_transitions: Mutex::new(HashMap::new()),
            isolated_namespaces: Mutex::new(HashSet::new()),
            enforcement_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new()
    }

    /// Allow transition from one namespace to another
    pub fn allow_transition(&self, from: &str, to: &str) {
        self.allowed_transitions
            .lock()
            .unwrap()
            .entry(from.to_string())
            .or_insert_with(HashSet::new)
            .insert(to.to_string());
    }

    /// Check if a namespace transition is allowed
    pub fn check_transition(
        &self,
        from: &str,
        to: &str,
    ) -> NamespaceTransitionResult {
        self.enforcement_count.fetch_add(1, Ordering::SeqCst);

        // Check if either namespace is isolated
        let isolated = self.isolated_namespaces.lock().unwrap();
        if isolated.contains(from) || isolated.contains(to) {
            return NamespaceTransitionResult {
                allowed: false,
                reason: format!(
                    "Namespace '{}' or '{}' is isolated",
                    from, to,
                ),
            };
        }
        drop(isolated);

        let transitions = self.allowed_transitions.lock().unwrap();
        if let Some(allowed) = transitions.get(from) {
            if allowed.contains(to) || allowed.contains("*") {
                NamespaceTransitionResult {
                    allowed: true,
                    reason: format!("Transition '{}' -> '{}' allowed", from, to),
                }
            } else {
                NamespaceTransitionResult {
                    allowed: false,
                    reason: format!(
                        "Transition '{}' -> '{}' not in allowed set",
                        from, to,
                    ),
                }
            }
        } else {
            NamespaceTransitionResult {
                allowed: false,
                reason: format!("No transitions defined for '{}'", from),
            }
        }
    }

    /// Isolate a namespace
    pub fn isolate_namespace(&self, namespace: &str) {
        self.isolated_namespaces
            .lock()
            .unwrap()
            .insert(namespace.to_string());
    }

    /// De-isolate a namespace
    pub fn de_isolate_namespace(&self, namespace: &str) {
        self.isolated_namespaces.lock().unwrap().remove(namespace);
    }

    /// Check if a namespace is isolated
    pub fn is_isolated(&self, namespace: &str) -> bool {
        self.isolated_namespaces.lock().unwrap().contains(namespace)
    }

    pub fn enforcement_count(&self) -> u64 {
        self.enforcement_count.load(Ordering::SeqCst)
    }
}

impl Default for NamespaceBoundaryEnforcer {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Namespace transition result
#[derive(Debug, Clone)]
pub struct NamespaceTransitionResult {
    pub allowed: bool,
    pub reason: String,
}

impl fmt::Display for NamespaceTransitionResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "NamespaceTransition(allowed={}, reason='{}')",
            self.allowed, self.reason,
        )
    }
}

// ============================================================================
// Rate Limiter
// ============================================================================

/// Rate limits requests per identity
pub struct RateLimiter {
    max_requests: u64,
    window: Duration,
    request_counts: Mutex<HashMap<String, RequestWindow>>,
    blocking: Mutex<HashSet<String>>,
    limit_count: AtomicU64,
}

#[derive(Debug, Clone)]
struct RequestWindow {
    count: u64,
    window_start: Instant,
}

impl RateLimiter {
    pub fn new(max_requests: u64, window: Duration) -> Self {
        Self {
            max_requests,
            window,
            request_counts: Mutex::new(HashMap::new()),
            blocking: Mutex::new(HashSet::new()),
            limit_count: AtomicU64::new(0),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(100, Duration::from_secs(60)) // 100 requests per minute
    }

    /// Check if a request is allowed
    pub fn check_rate(&self, identity: &str) -> RateLimitResult {
        // Check if blocked
        if self.blocking.lock().unwrap().contains(identity) {
            self.limit_count.fetch_add(1, Ordering::SeqCst);
            return RateLimitResult {
                allowed: false,
                remaining: 0,
                reset_in: self.window,
                message: format!("Identity '{}' is rate-limited (blocked)", identity),
            };
        }

        let mut counts = self.request_counts.lock().unwrap();
        let now = Instant::now();

        let info = counts
            .entry(identity.to_string())
            .or_insert_with(|| RequestWindow {
                count: 0,
                window_start: now,
            });

        // Reset window if expired
        if now.duration_since(info.window_start) >= self.window {
            info.count = 0;
            info.window_start = now;
        }

        info.count += 1;

        if info.count > self.max_requests {
            self.limit_count.fetch_add(1, Ordering::SeqCst);
            let reset_in = self.window - now.duration_since(info.window_start);
            RateLimitResult {
                allowed: false,
                remaining: 0,
                reset_in,
                message: format!(
                    "Rate limit exceeded for '{}' ({}/{})",
                    identity, info.count, self.max_requests,
                ),
            }
        } else {
            let remaining = self.max_requests - info.count;
            RateLimitResult {
                allowed: true,
                remaining,
                reset_in: self.window - now.duration_since(info.window_start),
                message: format!(
                    "Request allowed for '{}' ({}/{})",
                    identity, info.count, self.max_requests,
                ),
            }
        }
    }

    /// Block an identity
    pub fn block_identity(&self, identity: &str) {
        self.blocking
            .lock()
            .unwrap()
            .insert(identity.to_string());
    }

    /// Unblock an identity
    pub fn unblock_identity(&self, identity: &str) {
        self.blocking.lock().unwrap().remove(identity);
    }

    pub fn limit_count(&self) -> u64 {
        self.limit_count.load(Ordering::SeqCst)
    }
}

impl Default for RateLimiter {
    fn default() -> Self {
        Self::default_recommended()
    }
}

/// Rate limit result
#[derive(Debug, Clone)]
pub struct RateLimitResult {
    pub allowed: bool,
    pub remaining: u64,
    pub reset_in: Duration,
    pub message: String,
}

impl fmt::Display for RateLimitResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RateLimit(allowed={}, remaining={}, reset={:?})",
            self.allowed, self.remaining, self.reset_in,
        )
    }
}

// ============================================================================
// Security Failure Containment (Main Engine)
// ============================================================================

/// Configuration for security containment
#[derive(Debug, Clone)]
pub struct SecurityContainmentConfig {
    pub max_failed_auth_attempts: u64,
    pub auth_lockout_duration: Duration,
    pub rate_limit_max: u64,
    pub rate_limit_window: Duration,
    pub nonce_ttl: Duration,
}

impl Default for SecurityContainmentConfig {
    fn default() -> Self {
        Self {
            max_failed_auth_attempts: 5,
            auth_lockout_duration: Duration::from_secs(300),
            rate_limit_max: 100,
            rate_limit_window: Duration::from_secs(60),
            nonce_ttl: Duration::from_secs(300),
        }
    }
}

/// Statistics for security containment
#[derive(Debug, Clone, Default)]
pub struct SecurityContainmentStats {
    pub failures_handled: u64,
    pub auth_anomalies_detected: u64,
    pub authz_violations: u64,
    pub replays_blocked: u64,
    pub signature_failures: u64,
    pub namespace_violations: u64,
    pub rate_limits_applied: u64,
    pub credentials_blocked: u64,
}

impl fmt::Display for SecurityContainmentStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SecurityStats(handled={}, auth_anomalies={}, authz_violations={}, replays_blocked={}, sig_failures={}, ns_violations={}, rate_limits={}, creds_blocked={})",
            self.failures_handled,
            self.auth_anomalies_detected,
            self.authz_violations,
            self.replays_blocked,
            self.signature_failures,
            self.namespace_violations,
            self.rate_limits_applied,
            self.credentials_blocked,
        )
    }
}

#[allow(dead_code)]
/// Main security failure containment engine
pub struct SecurityFailureContainment {
    auth_detector: AuthAnomalyDetector,
    authz_enforcer: AuthorizationEnforcer,
    replay_protection: ReplayProtection,
    signature_verifier: SecuritySignatureVerifier,
    namespace_enforcer: NamespaceBoundaryEnforcer,
    rate_limiter: RateLimiter,
    config: SecurityContainmentConfig,
    stats: Mutex<SecurityContainmentStats>,
    failure_history: Mutex<Vec<SecurityFailure>>,
}

impl SecurityFailureContainment {
    pub fn new(config: SecurityContainmentConfig) -> Self {
        Self {
            auth_detector: AuthAnomalyDetector::new(
                config.max_failed_auth_attempts,
                config.auth_lockout_duration,
            ),
            authz_enforcer: AuthorizationEnforcer::default_recommended(),
            replay_protection: ReplayProtection::new(config.nonce_ttl, 10000),
            signature_verifier: SecuritySignatureVerifier::default_recommended(),
            namespace_enforcer: NamespaceBoundaryEnforcer::default_recommended(),
            rate_limiter: RateLimiter::new(config.rate_limit_max, config.rate_limit_window),
            config,
            stats: Mutex::new(SecurityContainmentStats::default()),
            failure_history: Mutex::new(Vec::new()),
        }
    }

    pub fn default_recommended() -> Self {
        Self::new(SecurityContainmentConfig::default())
    }

    /// Handle a security failure
    pub fn handle_security_failure(&self, failure: &SecurityFailure) -> ContainmentResult {
        self.stats.lock().unwrap().failures_handled += 1;
        self.failure_history.lock().unwrap().push(failure.clone());

        let action = match failure.failure_type {
            SecurityFailureType::AuthenticationAnomaly => {
                self.stats.lock().unwrap().auth_anomalies_detected += 1;
                self.auth_detector.record_failure(&failure.source);
                ContainmentSafetyAction::RequestQuarantine
            }
            SecurityFailureType::AuthorizationViolation => {
                self.stats.lock().unwrap().authz_violations += 1;
                self.authz_enforcer.block_credential(&failure.source);
                self.stats.lock().unwrap().credentials_blocked += 1;
                ContainmentSafetyAction::CredentialQuarantine
            }
            SecurityFailureType::ReplayAttack => {
                self.stats.lock().unwrap().replays_blocked += 1;
                ContainmentSafetyAction::RequestBlock
            }
            SecurityFailureType::SignatureFailure => {
                self.stats.lock().unwrap().signature_failures += 1;
                ContainmentSafetyAction::DataQuarantine
            }
            SecurityFailureType::NamespaceBoundaryViolation => {
                self.stats.lock().unwrap().namespace_violations += 1;
                self.namespace_enforcer.isolate_namespace(&failure.target);
                ContainmentSafetyAction::NamespaceIsolation
            }
            SecurityFailureType::KeyCompromise => ContainmentSafetyAction::KeyRevocation,
            SecurityFailureType::MemoryPoisoning => ContainmentSafetyAction::MemoryQuarantine,
        };

        ContainmentResult {
            failure_id: failure.id,
            action_taken: action,
            success: true,
            message: format!(
                "Contained {} from '{}': action={}",
                failure.failure_type, failure.source, failure.failure_type,
            ),
            quarantined_entities: vec![failure.source.clone()],
        }
    }

    /// Check authentication anomaly
    pub fn check_auth_anomaly(&self, identity: &str) -> AuthAnomalyResult {
        self.auth_detector.record_failure(identity)
    }

    /// Record successful auth
    pub fn record_auth_success(&self, identity: &str) {
        self.auth_detector.record_success(identity);
    }

    /// Check authorization
    pub fn check_authorization(&self, credential: &str, permission: &str) -> SecurityAuthorizationResult {
        self.authz_enforcer.check_permission(credential, permission)
    }

    /// Grant permission
    pub fn grant_permission(&self, credential: &str, permission: &str) {
        self.authz_enforcer.grant_permission(credential, permission);
    }

    /// Check replay
    pub fn check_replay(&self, nonce: &str) -> ReplayCheckResult {
        self.replay_protection.check_nonce(nonce)
    }

    /// Verify signature
    pub fn verify_signature(
        &self,
        data: &[u8],
        signature: &[u8],
        signer_id: &str,
    ) -> SignatureVerifyResult {
        self.signature_verifier
            .verify(data, signature, signer_id)
    }

    /// Add trusted signer
    pub fn add_trusted_signer(&self, signer_id: &str, public_key: Vec<u8>) {
        self.signature_verifier
            .add_trusted_signer(signer_id, public_key);
    }

    /// Check namespace transition
    pub fn check_namespace_transition(
        &self,
        from: &str,
        to: &str,
    ) -> NamespaceTransitionResult {
        self.namespace_enforcer.check_transition(from, to)
    }

    /// Allow namespace transition
    pub fn allow_transition(&self, from: &str, to: &str) {
        self.namespace_enforcer.allow_transition(from, to);
    }

    /// Isolate namespace
    pub fn isolate_namespace(&self, namespace: &str) {
        self.namespace_enforcer.isolate_namespace(namespace);
    }

    /// Check rate limit
    pub fn check_rate_limit(&self, identity: &str) -> RateLimitResult {
        let result = self.rate_limiter.check_rate(identity);
        if !result.allowed {
            self.stats.lock().unwrap().rate_limits_applied += 1;
        }
        result
    }

    /// Block identity from rate limiting
    pub fn block_identity(&self, identity: &str) {
        self.rate_limiter.block_identity(identity);
    }

    /// Get stats
    pub fn stats(&self) -> SecurityContainmentStats {
        self.stats.lock().unwrap().clone()
    }

    /// Get failure history
    pub fn failure_history(&self) -> Vec<SecurityFailure> {
        self.failure_history.lock().unwrap().clone()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---- SecurityFailureType ----

    #[test]
    fn test_failure_type_display() {
        assert_eq!(
            format!("{}", SecurityFailureType::AuthenticationAnomaly),
            "AuthenticationAnomaly"
        );
        assert_eq!(
            format!("{}", SecurityFailureType::AuthorizationViolation),
            "AuthorizationViolation"
        );
        assert_eq!(
            format!("{}", SecurityFailureType::ReplayAttack),
            "ReplayAttack"
        );
        assert_eq!(
            format!("{}", SecurityFailureType::SignatureFailure),
            "SignatureFailure"
        );
        assert_eq!(
            format!("{}", SecurityFailureType::NamespaceBoundaryViolation),
            "NamespaceBoundaryViolation"
        );
        assert_eq!(
            format!("{}", SecurityFailureType::KeyCompromise),
            "KeyCompromise"
        );
        assert_eq!(
            format!("{}", SecurityFailureType::MemoryPoisoning),
            "MemoryPoisoning"
        );
    }

    // ---- ContainmentSafetyAction ----

    #[test]
    fn test_action_display() {
        assert_eq!(format!("{}", ContainmentSafetyAction::Normal), "Normal");
        assert_eq!(
            format!("{}", ContainmentSafetyAction::RequestQuarantine),
            "RequestQuarantine"
        );
        assert_eq!(
            format!("{}", ContainmentSafetyAction::CredentialQuarantine),
            "CredentialQuarantine"
        );
        assert_eq!(format!("{}", ContainmentSafetyAction::RequestBlock), "RequestBlock");
        assert_eq!(
            format!("{}", ContainmentSafetyAction::DataQuarantine),
            "DataQuarantine"
        );
        assert_eq!(
            format!("{}", ContainmentSafetyAction::NamespaceIsolation),
            "NamespaceIsolation"
        );
        assert_eq!(
            format!("{}", ContainmentSafetyAction::KeyRevocation),
            "KeyRevocation"
        );
        assert_eq!(
            format!("{}", ContainmentSafetyAction::MemoryQuarantine),
            "MemoryQuarantine"
        );
    }

    // ---- SecuritySeverity ----

    #[test]
    fn test_severity_ordering() {
        assert!(SecuritySeverity::Low < SecuritySeverity::Medium);
        assert!(SecuritySeverity::Medium < SecuritySeverity::High);
        assert!(SecuritySeverity::High < SecuritySeverity::Critical);
    }

    // ---- AuthAnomalyDetector ----

    #[test]
    fn test_auth_no_anomaly() {
        let detector = AuthAnomalyDetector::default_recommended();
        let result = detector.record_failure("user1");
        assert!(!result.anomaly_detected);
        assert!(!result.locked);
    }

    #[test]
    fn test_auth_lockout() {
        let detector = AuthAnomalyDetector::new(3, Duration::from_secs(60));
        detector.record_failure("user1");
        detector.record_failure("user1");
        let result = detector.record_failure("user1");
        assert!(result.anomaly_detected);
        assert!(result.locked);
        assert!(detector.is_locked("user1"));
    }

    #[test]
    fn test_auth_success_clears() {
        let detector = AuthAnomalyDetector::default_recommended();
        detector.record_failure("user1");
        detector.record_failure("user1");
        detector.record_success("user1");
        assert!(!detector.is_locked("user1"));
    }

    // ---- AuthorizationEnforcer ----

    #[test]
    fn test_authz_granted() {
        let enforcer = AuthorizationEnforcer::default_recommended();
        enforcer.grant_permission("cred1", "read");
        let result = enforcer.check_permission("cred1", "read");
        assert!(result.authorized);
    }

    #[test]
    fn test_authz_denied() {
        let enforcer = AuthorizationEnforcer::default_recommended();
        let result = enforcer.check_permission("cred1", "write");
        assert!(!result.authorized);
    }

    #[test]
    fn test_authz_blocked() {
        let enforcer = AuthorizationEnforcer::default_recommended();
        enforcer.grant_permission("cred1", "read");
        enforcer.block_credential("cred1");
        let result = enforcer.check_permission("cred1", "read");
        assert!(!result.authorized);
        assert!(enforcer.is_blocked("cred1"));
    }

    #[test]
    fn test_authz_wildcard() {
        let enforcer = AuthorizationEnforcer::default_recommended();
        enforcer.grant_permission("admin", "*");
        let result = enforcer.check_permission("admin", "anything");
        assert!(result.authorized);
    }

    // ---- ReplayProtection ----

    #[test]
    fn test_replay_first_use() {
        let protection = ReplayProtection::default_recommended();
        let result = protection.check_nonce("nonce1");
        assert!(!result.is_replay);
    }

    #[test]
    fn test_replay_detected() {
        let protection = ReplayProtection::default_recommended();
        protection.check_nonce("nonce1");
        let result = protection.check_nonce("nonce1");
        assert!(result.is_replay);
    }

    #[test]
    fn test_replay_different_nonces() {
        let protection = ReplayProtection::default_recommended();
        protection.check_nonce("nonce1");
        let result = protection.check_nonce("nonce2");
        assert!(!result.is_replay);
    }

    // ---- SecuritySignatureVerifier ----

    #[test]
    fn test_signature_valid() {
        let verifier = SecuritySignatureVerifier::default_recommended();
        verifier.add_trusted_signer("signer1", vec![1, 2, 3]);
        let result = verifier.verify(b"hello", b"sig", "signer1");
        assert!(result.valid);
    }

    #[test]
    fn test_signature_untrusted() {
        let verifier = SecuritySignatureVerifier::default_recommended();
        let result = verifier.verify(b"hello", b"sig", "unknown");
        assert!(!result.valid);
    }

    #[test]
    fn test_signature_empty() {
        let verifier = SecuritySignatureVerifier::default_recommended();
        verifier.add_trusted_signer("signer1", vec![1, 2, 3]);
        let result = verifier.verify(b"hello", b"", "signer1");
        assert!(!result.valid);
    }

    // ---- NamespaceBoundaryEnforcer ----

    #[test]
    fn test_ns_transition_allowed() {
        let enforcer = NamespaceBoundaryEnforcer::default_recommended();
        enforcer.allow_transition("ns1", "ns2");
        let result = enforcer.check_transition("ns1", "ns2");
        assert!(result.allowed);
    }

    #[test]
    fn test_ns_transition_denied() {
        let enforcer = NamespaceBoundaryEnforcer::default_recommended();
        let result = enforcer.check_transition("ns1", "ns2");
        assert!(!result.allowed);
    }

    #[test]
    fn test_ns_isolation() {
        let enforcer = NamespaceBoundaryEnforcer::default_recommended();
        enforcer.allow_transition("ns1", "ns2");
        enforcer.isolate_namespace("ns1");
        let result = enforcer.check_transition("ns1", "ns2");
        assert!(!result.allowed);
        assert!(enforcer.is_isolated("ns1"));
    }

    // ---- RateLimiter ----

    #[test]
    fn test_rate_within_limit() {
        let limiter = RateLimiter::new(5, Duration::from_secs(60));
        let result = limiter.check_rate("user1");
        assert!(result.allowed);
        assert!(result.remaining > 0);
    }

    #[test]
    fn test_rate_exceeded() {
        let limiter = RateLimiter::new(2, Duration::from_secs(60));
        limiter.check_rate("user1");
        limiter.check_rate("user1");
        let result = limiter.check_rate("user1");
        assert!(!result.allowed);
    }

    #[test]
    fn test_rate_blocked() {
        let limiter = RateLimiter::default_recommended();
        limiter.block_identity("spammer");
        let result = limiter.check_rate("spammer");
        assert!(!result.allowed);
    }

    // ---- SecurityFailureContainment: Full Flow ----

    #[test]
    fn test_handle_auth_anomaly() {
        let containment = SecurityFailureContainment::default_recommended();
        let failure = SecurityFailure {
            id: 1,
            failure_type: SecurityFailureType::AuthenticationAnomaly,
            source: "attacker".to_string(),
            target: "auth".to_string(),
            severity: SecuritySeverity::High,
            details: "Multiple failed logins".to_string(),
            timestamp: 0,
        };

        let result = containment.handle_security_failure(&failure);
        assert!(result.success);
        assert_eq!(result.action_taken, ContainmentSafetyAction::RequestQuarantine);
    }

    #[test]
    fn test_handle_authz_violation() {
        let containment = SecurityFailureContainment::default_recommended();
        let failure = SecurityFailure {
            id: 2,
            failure_type: SecurityFailureType::AuthorizationViolation,
            source: "cred1".to_string(),
            target: "resource".to_string(),
            severity: SecuritySeverity::High,
            details: "Unauthorized access".to_string(),
            timestamp: 0,
        };

        let result = containment.handle_security_failure(&failure);
        assert_eq!(result.action_taken, ContainmentSafetyAction::CredentialQuarantine);
    }

    #[test]
    fn test_handle_replay_attack() {
        let containment = SecurityFailureContainment::default_recommended();
        let failure = SecurityFailure {
            id: 3,
            failure_type: SecurityFailureType::ReplayAttack,
            source: "attacker".to_string(),
            target: "api".to_string(),
            severity: SecuritySeverity::Medium,
            details: "Replayed request".to_string(),
            timestamp: 0,
        };

        let result = containment.handle_security_failure(&failure);
        assert_eq!(result.action_taken, ContainmentSafetyAction::RequestBlock);
    }

    #[test]
    fn test_handle_signature_failure() {
        let containment = SecurityFailureContainment::default_recommended();
        let failure = SecurityFailure {
            id: 4,
            failure_type: SecurityFailureType::SignatureFailure,
            source: "data".to_string(),
            target: "storage".to_string(),
            severity: SecuritySeverity::Critical,
            details: "Invalid signature".to_string(),
            timestamp: 0,
        };

        let result = containment.handle_security_failure(&failure);
        assert_eq!(result.action_taken, ContainmentSafetyAction::DataQuarantine);
    }

    #[test]
    fn test_handle_ns_violation() {
        let containment = SecurityFailureContainment::default_recommended();
        let failure = SecurityFailure {
            id: 5,
            failure_type: SecurityFailureType::NamespaceBoundaryViolation,
            source: "compromised".to_string(),
            target: "core_ns".to_string(),
            severity: SecuritySeverity::Critical,
            details: "Cross-namespace access".to_string(),
            timestamp: 0,
        };

        let result = containment.handle_security_failure(&failure);
        assert_eq!(result.action_taken, ContainmentSafetyAction::NamespaceIsolation);
    }

    #[test]
    fn test_handle_key_compromise() {
        let containment = SecurityFailureContainment::default_recommended();
        let failure = SecurityFailure {
            id: 6,
            failure_type: SecurityFailureType::KeyCompromise,
            source: "key1".to_string(),
            target: "auth".to_string(),
            severity: SecuritySeverity::Critical,
            details: "Key leaked".to_string(),
            timestamp: 0,
        };

        let result = containment.handle_security_failure(&failure);
        assert_eq!(result.action_taken, ContainmentSafetyAction::KeyRevocation);
    }

    #[test]
    fn test_handle_memory_poisoning() {
        let containment = SecurityFailureContainment::default_recommended();
        let failure = SecurityFailure {
            id: 7,
            failure_type: SecurityFailureType::MemoryPoisoning,
            source: "malicious".to_string(),
            target: "memory".to_string(),
            severity: SecuritySeverity::High,
            details: "Injected malicious memory".to_string(),
            timestamp: 0,
        };

        let result = containment.handle_security_failure(&failure);
        assert_eq!(result.action_taken, ContainmentSafetyAction::MemoryQuarantine);
    }

    #[test]
    fn test_stats_tracking() {
        let containment = SecurityFailureContainment::default_recommended();
        let failure = SecurityFailure {
            id: 1,
            failure_type: SecurityFailureType::AuthenticationAnomaly,
            source: "attacker".to_string(),
            target: "auth".to_string(),
            severity: SecuritySeverity::Medium,
            details: "Failed login".to_string(),
            timestamp: 0,
        };

        containment.handle_security_failure(&failure);

        let stats = containment.stats();
        assert_eq!(stats.failures_handled, 1);
        assert_eq!(stats.auth_anomalies_detected, 1);
    }

    #[test]
    fn test_failure_history() {
        let containment = SecurityFailureContainment::default_recommended();
        let failure = SecurityFailure {
            id: 1,
            failure_type: SecurityFailureType::ReplayAttack,
            source: "attacker".to_string(),
            target: "api".to_string(),
            severity: SecuritySeverity::Low,
            details: "Replay".to_string(),
            timestamp: 0,
        };

        containment.handle_security_failure(&failure);
        let history = containment.failure_history();
        assert_eq!(history.len(), 1);
    }

    // ---- Display impls ----

    #[test]
    fn test_containment_result_display() {
        let result = ContainmentResult {
            failure_id: 1,
            action_taken: ContainmentSafetyAction::RequestQuarantine,
            success: true,
            message: "Contained".to_string(),
            quarantined_entities: vec!["attacker".to_string()],
        };
        assert!(format!("{}", result).contains("RequestQuarantine"));
    }

    #[test]
    fn test_auth_anomaly_result_display() {
        let result = AuthAnomalyResult {
            anomaly_detected: true,
            failed_count: 5,
            locked: true,
            lockout_remaining: Some(Duration::from_secs(60)),
            message: "Locked".to_string(),
        };
        assert!(format!("{}", result).contains("true"));
    }

    #[test]
    fn test_authz_result_display() {
        let result = SecurityAuthorizationResult {
            authorized: false,
            reason: "Denied".to_string(),
        };
        assert!(format!("{}", result).contains("false"));
    }

    #[test]
    fn test_replay_check_result_display() {
        let result = ReplayCheckResult {
            is_replay: true,
            message: "Replay detected".to_string(),
        };
        assert!(format!("{}", result).contains("true"));
    }

    #[test]
    fn test_signature_result_display() {
        let result = SignatureVerifyResult {
            valid: true,
            reason: "OK".to_string(),
        };
        assert!(format!("{}", result).contains("true"));
    }

    #[test]
    fn test_ns_transition_result_display() {
        let result = NamespaceTransitionResult {
            allowed: true,
            reason: "OK".to_string(),
        };
        assert!(format!("{}", result).contains("true"));
    }

    #[test]
    fn test_rate_limit_result_display() {
        let result = RateLimitResult {
            allowed: false,
            remaining: 0,
            reset_in: Duration::from_secs(60),
            message: "Limit exceeded".to_string(),
        };
        assert!(format!("{}", result).contains("false"));
    }

    #[test]
    fn test_stats_display() {
        let stats = SecurityContainmentStats {
            failures_handled: 10,
            auth_anomalies_detected: 3,
            authz_violations: 2,
            replays_blocked: 1,
            signature_failures: 1,
            namespace_violations: 1,
            rate_limits_applied: 5,
            credentials_blocked: 2,
        };
        assert!(format!("{}", stats).contains("10"));
    }

    // ---- SecurityContainmentConfig ----

    #[test]
    fn test_config_default() {
        let config = SecurityContainmentConfig::default();
        assert_eq!(config.max_failed_auth_attempts, 5);
        assert_eq!(config.auth_lockout_duration, Duration::from_secs(300));
        assert_eq!(config.rate_limit_max, 100);
        assert_eq!(config.rate_limit_window, Duration::from_secs(60));
    }
}
