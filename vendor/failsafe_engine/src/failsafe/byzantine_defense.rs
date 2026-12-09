//! Byzantine / Incorrect-Result Defense
//!
//! Detects and handles incorrect but non-failing results through independent
//! validation, consistency checking, provenance verification, and invariant
//! checking. Critical for preventing silent data corruption where results look
//! valid but are actually wrong.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// =============================================================================
// Validation Status
// =============================================================================

/// Status of a validation check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidationStatus {
    /// Result is valid.
    Valid,
    /// Result is invalid.
    Invalid,
    /// Result validity is uncertain.
    Uncertain,
    /// Validation was not performed.
    NotChecked,
}

impl fmt::Display for ValidationStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValidationStatus::Valid => write!(f, "VALID"),
            ValidationStatus::Invalid => write!(f, "INVALID"),
            ValidationStatus::Uncertain => write!(f, "UNCERTAIN"),
            ValidationStatus::NotChecked => write!(f, "NOT_CHECKED"),
        }
    }
}

// =============================================================================
// Confidence Level
// =============================================================================

/// Confidence level in a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ConfidenceLevel {
    /// Very low confidence (< 20%).
    VeryLow,
    /// Low confidence (20-40%).
    Low,
    /// Medium confidence (40-60%).
    Medium,
    /// High confidence (60-80%).
    High,
    /// Very high confidence (> 80%).
    VeryHigh,
}

impl ConfidenceLevel {
    /// Creates from a numeric confidence value.
    pub fn from_value(confidence: f64) -> Self {
        if confidence < 0.2 {
            ConfidenceLevel::VeryLow
        } else if confidence < 0.4 {
            ConfidenceLevel::Low
        } else if confidence < 0.6 {
            ConfidenceLevel::Medium
        } else if confidence < 0.8 {
            ConfidenceLevel::High
        } else {
            ConfidenceLevel::VeryHigh
        }
    }

    /// Returns the minimum confidence threshold for this level.
    pub fn threshold(&self) -> f64 {
        match self {
            ConfidenceLevel::VeryLow => 0.0,
            ConfidenceLevel::Low => 0.2,
            ConfidenceLevel::Medium => 0.4,
            ConfidenceLevel::High => 0.6,
            ConfidenceLevel::VeryHigh => 0.8,
        }
    }
}

impl fmt::Display for ConfidenceLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfidenceLevel::VeryLow => write!(f, "VERY_LOW"),
            ConfidenceLevel::Low => write!(f, "LOW"),
            ConfidenceLevel::Medium => write!(f, "MEDIUM"),
            ConfidenceLevel::High => write!(f, "HIGH"),
            ConfidenceLevel::VeryHigh => write!(f, "VERY_HIGH"),
        }
    }
}

// =============================================================================
// Provenance
// =============================================================================

/// Data lineage and origin information.
#[derive(Debug, Clone)]
pub struct Provenance {
    /// Source component that produced this data.
    pub source: String,
    /// Transformation pipeline applied.
    pub transformations: Vec<String>,
    /// Input data hashes (for reproducibility).
    pub input_hashes: Vec<String>,
    /// When the data was produced.
    pub produced_at: Instant,
    /// Producer's confidence in the result.
    pub producer_confidence: f64,
    /// Chain of custody (who handled the data).
    pub chain_of_custody: Vec<String>,
    /// Whether the data was derived from authoritative sources.
    pub authoritative_source: bool,
}

impl Provenance {
    /// Creates a new provenance record.
    pub fn new(source: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            transformations: Vec::new(),
            input_hashes: Vec::new(),
            produced_at: Instant::now(),
            producer_confidence: 1.0,
            chain_of_custody: Vec::new(),
            authoritative_source: true,
        }
    }

    /// Sets transformations.
    pub fn with_transformations(mut self, transforms: Vec<String>) -> Self {
        self.transformations = transforms;
        self
    }

    /// Sets input hashes.
    pub fn with_input_hashes(mut self, hashes: Vec<String>) -> Self {
        self.input_hashes = hashes;
        self
    }

    /// Sets producer confidence.
    pub fn with_confidence(mut self, confidence: f64) -> Self {
        self.producer_confidence = confidence.clamp(0.0, 1.0);
        self
    }

    /// Sets chain of custody.
    pub fn with_custody(mut self, custody: Vec<String>) -> Self {
        self.chain_of_custody = custody;
        self
    }

    /// Sets authoritative source flag.
    pub fn with_authoritative(mut self, authoritative: bool) -> Self {
        self.authoritative_source = authoritative;
        self
    }
}

// =============================================================================
// Value
// =============================================================================

/// A validated value with metadata.
#[derive(Debug, Clone)]
pub struct Value {
    /// Unique value ID.
    pub id: String,
    /// The actual data payload.
    pub data: Vec<u8>,
    /// Content hash.
    pub hash: String,
    /// Value type label.
    pub value_type: String,
    /// Timestamp.
    pub timestamp: Instant,
}

impl Value {
    /// Creates a new value.
    pub fn new(id: impl Into<String>, data: Vec<u8>, value_type: impl Into<String>) -> Self {
        let hash = format!(
            "{:x}",
            data.iter().fold(0u64, |acc, &b| {
                acc.wrapping_mul(31).wrapping_add(b as u64)
            })
        );
        Self {
            id: id.into(),
            data,
            hash,
            value_type: value_type.into(),
            timestamp: Instant::now(),
        }
    }

    /// Creates with explicit hash.
    pub fn with_hash(
        id: impl Into<String>,
        data: Vec<u8>,
        hash: String,
        value_type: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            data,
            hash,
            value_type: value_type.into(),
            timestamp: Instant::now(),
        }
    }

    /// Returns the data size.
    pub fn size(&self) -> usize {
        self.data.len()
    }
}

// =============================================================================
// Critical Output
// =============================================================================

/// A critical output that requires Byzantine defense validation.
#[derive(Debug, Clone)]
pub struct CriticalOutput {
    /// The result value.
    pub result: Value,
    /// Confidence in the result (0.0 - 1.0).
    pub confidence: f64,
    /// Provenance information.
    pub provenance: Provenance,
    /// Current validation status.
    pub validation_status: ValidationStatus,
    /// When the output was created.
    pub created_at: Instant,
}

impl CriticalOutput {
    /// Creates a new critical output.
    pub fn new(result: Value, confidence: f64, provenance: Provenance) -> Self {
        Self {
            result,
            confidence: confidence.clamp(0.0, 1.0),
            provenance,
            validation_status: ValidationStatus::NotChecked,
            created_at: Instant::now(),
        }
    }

    /// Returns the confidence level.
    pub fn confidence_level(&self) -> ConfidenceLevel {
        ConfidenceLevel::from_value(self.confidence)
    }

    /// Returns the age of this output.
    pub fn age(&self) -> Duration {
        self.created_at.elapsed()
    }
}

// =============================================================================
// Validation Result
// =============================================================================

/// Result of validating a critical output.
#[derive(Debug, Clone)]
pub enum VerificationResult {
    /// Output is valid.
    Valid(Value),
    /// Output validity is uncertain.
    Uncertain {
        reason: String,
        suggested_action: SuggestedAction,
    },
    /// Output is invalid.
    Invalid {
        reason: String,
        suggested_action: SuggestedAction,
    },
}

impl VerificationResult {
    /// Returns true if the result is valid.
    pub fn is_valid(&self) -> bool {
        matches!(self, VerificationResult::Valid(_))
    }

    /// Returns true if the result is uncertain.
    pub fn is_uncertain(&self) -> bool {
        matches!(self, VerificationResult::Uncertain { .. })
    }

    /// Returns true if the result is invalid.
    pub fn is_invalid(&self) -> bool {
        matches!(self, VerificationResult::Invalid { .. })
    }
}

impl fmt::Display for VerificationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VerificationResult::Valid(v) => write!(f, "VALID({})", v.id),
            VerificationResult::Uncertain { reason, .. } => {
                write!(f, "UNCERTAIN: {}", reason)
            }
            VerificationResult::Invalid { reason, .. } => {
                write!(f, "INVALID: {}", reason)
            }
        }
    }
}

// =============================================================================
// Suggested Action
// =============================================================================

/// Suggested action for handling a verification result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuggestedAction {
    /// Accept the result.
    Accept,
    /// Reject the result.
    Reject,
    /// Retry the operation.
    Retry,
    /// Degrade to a fallback.
    Degrade,
    /// Quarantine the result.
    Quarantine,
    /// Flag for human review.
    Review,
}

impl fmt::Display for SuggestedAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SuggestedAction::Accept => write!(f, "ACCEPT"),
            SuggestedAction::Reject => write!(f, "REJECT"),
            SuggestedAction::Retry => write!(f, "RETRY"),
            SuggestedAction::Degrade => write!(f, "DEGRADE"),
            SuggestedAction::Quarantine => write!(f, "QUARANTINE"),
            SuggestedAction::Review => write!(f, "REVIEW"),
        }
    }
}

// =============================================================================
// Validation Result Detail
// =============================================================================

/// Result from a single validator.
#[derive(Debug, Clone)]
pub struct ByzantineValidationResult {
    /// Validator name.
    pub validator_name: String,
    /// Whether the validation passed.
    pub valid: bool,
    /// Confidence in the validation (0.0 - 1.0).
    pub confidence: f64,
    /// Validation message.
    pub message: String,
    /// When the validation was performed.
    pub timestamp: Instant,
}

impl ByzantineValidationResult {
    /// Creates a passing validation.
    pub fn pass(name: impl Into<String>, confidence: f64) -> Self {
        Self {
            validator_name: name.into(),
            valid: true,
            confidence,
            message: "Validation passed".to_string(),
            timestamp: Instant::now(),
        }
    }

    /// Creates a failing validation.
    pub fn fail(name: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            validator_name: name.into(),
            valid: false,
            confidence: 0.0,
            message: message.into(),
            timestamp: Instant::now(),
        }
    }

    /// Returns whether the validation passed.
    pub fn is_valid(&self) -> bool {
        self.valid
    }
}

// =============================================================================
// Validator Trait
// =============================================================================

/// Trait for independent validators.
pub trait Validator: Send + Sync {
    /// Validates a value.
    fn validate(&self, value: &Value) -> ByzantineValidationResult;

    /// Returns the validator name.
    fn name(&self) -> &str;
}

// =============================================================================
// Range Validator
// =============================================================================

/// Validates that a value falls within an expected range.
pub struct RangeValidator {
    /// Validator name.
    name: String,
    /// Minimum expected value (as f64 from bytes).
    min: f64,
    /// Maximum expected value (as f64 from bytes).
    max: f64,
}

impl RangeValidator {
    /// Creates a new range validator.
    pub fn new(name: impl Into<String>, min: f64, max: f64) -> Self {
        Self {
            name: name.into(),
            min,
            max,
        }
    }
}

impl Validator for RangeValidator {
    fn validate(&self, value: &Value) -> ByzantineValidationResult {
        // Try to parse data as f64
        if let Ok(s) = std::str::from_utf8(&value.data) {
            if let Ok(num) = s.trim().parse::<f64>() {
                if num >= self.min && num <= self.max {
                    ByzantineValidationResult::pass(&self.name, 0.9)
                } else {
                    ByzantineValidationResult::fail(
                        &self.name,
                        format!("Value {} not in range [{}, {}]", num, self.min, self.max),
                    )
                }
            } else {
                ByzantineValidationResult::fail(&self.name, "Could not parse value as number")
            }
        } else {
            ByzantineValidationResult::fail(&self.name, "Value is not valid UTF-8")
        }
    }

    fn name(&self) -> &str {
        &self.name
    }
}

// =============================================================================
// Schema Validator
// =============================================================================

/// Validates that a value conforms to an expected schema.
pub struct SchemaValidator {
    /// Validator name.
    name: String,
    /// Expected value type.
    expected_type: String,
    /// Minimum size in bytes.
    min_size: usize,
    /// Maximum size in bytes.
    max_size: usize,
}

impl SchemaValidator {
    /// Creates a new schema validator.
    pub fn new(
        name: impl Into<String>,
        expected_type: impl Into<String>,
        min_size: usize,
        max_size: usize,
    ) -> Self {
        Self {
            name: name.into(),
            expected_type: expected_type.into(),
            min_size,
            max_size,
        }
    }
}

impl Validator for SchemaValidator {
    fn validate(&self, value: &Value) -> ByzantineValidationResult {
        // Check type
        if value.value_type != self.expected_type {
            return ByzantineValidationResult::fail(
                &self.name,
                format!(
                    "Type mismatch: expected '{}', got '{}'",
                    self.expected_type, value.value_type
                ),
            );
        }

        // Check size
        let size = value.data.len();
        if size < self.min_size {
            return ByzantineValidationResult::fail(
                &self.name,
                format!("Size {} below minimum {}", size, self.min_size),
            );
        }
        if size > self.max_size {
            return ByzantineValidationResult::fail(
                &self.name,
                format!("Size {} above maximum {}", size, self.max_size),
            );
        }

        ByzantineValidationResult::pass(&self.name, 0.85)
    }

    fn name(&self) -> &str {
        &self.name
    }
}

// =============================================================================
// Checksum Validator
// =============================================================================

/// Validates data integrity via checksum.
pub struct ChecksumValidator {
    /// Validator name.
    name: String,
}

impl ChecksumValidator {
    /// Creates a new checksum validator.
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}

impl Validator for ChecksumValidator {
    fn validate(&self, value: &Value) -> ByzantineValidationResult {
        // Recompute hash
        let computed_hash = format!(
            "{:x}",
            value.data.iter().fold(0u64, |acc, &b| {
                acc.wrapping_mul(31).wrapping_add(b as u64)
            })
        );

        if computed_hash == value.hash {
            ByzantineValidationResult::pass(&self.name, 0.95)
        } else {
            ByzantineValidationResult::fail(
                &self.name,
                format!(
                    "Checksum mismatch: expected '{}', computed '{}'",
                    value.hash, computed_hash
                ),
            )
        }
    }

    fn name(&self) -> &str {
        &self.name
    }
}

// =============================================================================
// Consistency Checker
// =============================================================================

/// Checks consistency of results against known rules.
pub struct ConsistencyChecker {
    /// Consistency rules: rule_name -> check function (simplified as rule_id).
    rules: Mutex<HashMap<String, ConsistencyRule>>,
    /// Total checks performed.
    checks: AtomicU64,
    /// Total failures.
    failures: AtomicU64,
}

/// A consistency rule.
#[derive(Debug, Clone)]
pub struct ConsistencyRule {
    /// Rule ID.
    pub id: String,
    /// Rule description.
    pub description: String,
    /// Maximum allowed value (for numeric checks).
    pub max_value: Option<f64>,
    /// Minimum allowed value (for numeric checks).
    pub min_value: Option<f64>,
    /// Required prefix (for string checks).
    pub required_prefix: Option<String>,
    /// Forbidden patterns.
    pub forbidden_patterns: Vec<String>,
}

impl ConsistencyChecker {
    /// Creates a new consistency checker.
    pub fn new() -> Self {
        Self {
            rules: Mutex::new(HashMap::new()),
            checks: AtomicU64::new(0),
            failures: AtomicU64::new(0),
        }
    }

    /// Registers a consistency rule.
    pub fn register_rule(&self, rule: ConsistencyRule) {
        self.rules.lock().unwrap().insert(rule.id.clone(), rule);
    }

    /// Checks a value against all consistency rules.
    pub fn check(&self, value: &Value) -> bool {
        self.checks.fetch_add(1, Ordering::Relaxed);

        let rules = self.rules.lock().unwrap();
        if rules.is_empty() {
            return true; // No rules = always consistent
        }

        let data_str = match std::str::from_utf8(&value.data) {
            Ok(s) => s.to_string(),
            Err(_) => return false,
        };

        for rule in rules.values() {
            // Check numeric bounds
            if let Ok(num) = data_str.trim().parse::<f64>() {
                if let Some(min) = rule.min_value {
                    if num < min {
                        self.failures.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                }
                if let Some(max) = rule.max_value {
                    if num > max {
                        self.failures.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                }
            }

            // Check prefix
            if let Some(ref prefix) = rule.required_prefix {
                if !data_str.starts_with(prefix) {
                    self.failures.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
            }

            // Check forbidden patterns
            for pattern in &rule.forbidden_patterns {
                if data_str.contains(pattern) {
                    self.failures.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
            }
        }

        true
    }

    /// Returns total checks.
    pub fn total_checks(&self) -> u64 {
        self.checks.load(Ordering::Relaxed)
    }

    /// Returns total failures.
    pub fn total_failures(&self) -> u64 {
        self.failures.load(Ordering::Relaxed)
    }
}

impl Default for ConsistencyChecker {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Provenance Verifier
// =============================================================================

/// Verifies provenance information of data.
pub struct ProvenanceVerifier {
    /// Trusted sources.
    trusted_sources: Mutex<HashSet<String>>,
    /// Maximum allowed age for provenance.
    max_age: Duration,
    /// Maximum chain of custody length.
    max_custody_length: usize,
    /// Total verifications.
    verifications: AtomicU64,
    /// Total failures.
    failures: AtomicU64,
}

impl ProvenanceVerifier {
    /// Creates a new provenance verifier.
    pub fn new(max_age: Duration, max_custody_length: usize) -> Self {
        Self {
            trusted_sources: Mutex::new(HashSet::new()),
            max_age,
            max_custody_length,
            verifications: AtomicU64::new(0),
            failures: AtomicU64::new(0),
        }
    }

    /// Creates with default settings (5 minutes max age, 10 custody length).
    pub fn default_settings() -> Self {
        Self::new(Duration::from_secs(300), 10)
    }

    /// Registers a trusted source.
    pub fn register_source(&self, source: &str) {
        self.trusted_sources
            .lock()
            .unwrap()
            .insert(source.to_string());
    }

    /// Verifies provenance information.
    pub fn verify(&self, provenance: &Provenance) -> Result<(), String> {
        self.verifications.fetch_add(1, Ordering::Relaxed);

        // Check source is trusted
        {
            let sources = self.trusted_sources.lock().unwrap();
            if !sources.is_empty() && !sources.contains(&provenance.source) {
                self.failures.fetch_add(1, Ordering::Relaxed);
                return Err(format!("Untrusted source: {}", provenance.source));
            }
        }

        // Check age
        let age = provenance.produced_at.elapsed();
        if age > self.max_age {
            self.failures.fetch_add(1, Ordering::Relaxed);
            return Err(format!(
                "Provenance too old: {:?} (max: {:?})",
                age, self.max_age
            ));
        }

        // Check chain of custody length
        if provenance.chain_of_custody.len() > self.max_custody_length {
            self.failures.fetch_add(1, Ordering::Relaxed);
            return Err(format!(
                "Chain of custody too long: {} (max: {})",
                provenance.chain_of_custody.len(),
                self.max_custody_length
            ));
        }

        // Check producer confidence
        if provenance.producer_confidence < 0.5 {
            self.failures.fetch_add(1, Ordering::Relaxed);
            return Err(format!(
                "Producer confidence too low: {}",
                provenance.producer_confidence
            ));
        }

        Ok(())
    }

    /// Returns total verifications.
    pub fn total_verifications(&self) -> u64 {
        self.verifications.load(Ordering::Relaxed)
    }

    /// Returns total failures.
    pub fn total_failures(&self) -> u64 {
        self.failures.load(Ordering::Relaxed)
    }
}

use std::collections::HashSet;

impl Default for ProvenanceVerifier {
    fn default() -> Self {
        Self::default_settings()
    }
}

// =============================================================================
// Invariant Checker
// =============================================================================

/// Checks invariants on critical outputs.
pub struct InvariantChecker {
    /// Registered invariants.
    invariants: Mutex<HashMap<String, Invariant>>,
    /// Total checks.
    checks: AtomicU64,
    /// Total violations.
    violations: AtomicU64,
}

/// An invariant to check.
#[derive(Debug, Clone)]
pub struct Invariant {
    /// Invariant ID.
    pub id: String,
    /// Description.
    pub description: String,
    /// Maximum allowed data size.
    pub max_data_size: Option<usize>,
    /// Required data prefix.
    pub required_prefix: Option<String>,
    /// Maximum confidence threshold.
    pub max_confidence: Option<f64>,
    /// Minimum confidence threshold.
    pub min_confidence: Option<f64>,
}

impl InvariantChecker {
    /// Creates a new invariant checker.
    pub fn new() -> Self {
        Self {
            invariants: Mutex::new(HashMap::new()),
            checks: AtomicU64::new(0),
            violations: AtomicU64::new(0),
        }
    }

    /// Registers an invariant.
    pub fn register(&self, invariant: Invariant) {
        self.invariants
            .lock()
            .unwrap()
            .insert(invariant.id.clone(), invariant);
    }

    /// Checks a value against all invariants.
    pub fn check(&self, value: &Value) -> bool {
        self.checks.fetch_add(1, Ordering::Relaxed);

        let invariants = self.invariants.lock().unwrap();
        if invariants.is_empty() {
            return true;
        }

        for inv in invariants.values() {
            // Check data size
            if let Some(max_size) = inv.max_data_size {
                if value.data.len() > max_size {
                    self.violations.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
            }

            // Check data prefix
            if let Some(ref prefix) = inv.required_prefix {
                if let Ok(s) = std::str::from_utf8(&value.data) {
                    if !s.starts_with(prefix) {
                        self.violations.fetch_add(1, Ordering::Relaxed);
                        return false;
                    }
                }
            }
        }

        true
    }

    /// Checks a critical output against confidence invariants.
    pub fn check_confidence(&self, output: &CriticalOutput) -> bool {
        let invariants = self.invariants.lock().unwrap();

        for inv in invariants.values() {
            if let Some(min) = inv.min_confidence {
                if output.confidence < min {
                    self.violations.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
            }
            if let Some(max) = inv.max_confidence {
                if output.confidence > max {
                    self.violations.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
            }
        }

        true
    }

    /// Returns total checks.
    pub fn total_checks(&self) -> u64 {
        self.checks.load(Ordering::Relaxed)
    }

    /// Returns total violations.
    pub fn total_violations(&self) -> u64 {
        self.violations.load(Ordering::Relaxed)
    }
}

impl Default for InvariantChecker {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Byzantine Defense Stats
// =============================================================================

/// Statistics for the Byzantine defense system.
#[derive(Debug, Clone, Default)]
pub struct ByzantineStats {
    /// Total outputs verified.
    pub total_verified: u64,
    /// Total valid results.
    pub valid_results: u64,
    /// Total uncertain results.
    pub uncertain_results: u64,
    /// Total invalid results.
    pub invalid_results: u64,
    /// Total consistency failures.
    pub consistency_failures: u64,
    /// Total provenance failures.
    pub provenance_failures: u64,
    /// Total invariant violations.
    pub invariant_violations: u64,
}

impl fmt::Display for ByzantineStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ByzantineStats[verified={}, valid={}, uncertain={}, invalid={}, consistency={}, provenance={}, invariants={}]",
            self.total_verified, self.valid_results, self.uncertain_results,
            self.invalid_results, self.consistency_failures,
            self.provenance_failures, self.invariant_violations
        )
    }
}

// =============================================================================
// Byzantine Defense
// =============================================================================

/// Main engine for detecting and handling incorrect results.
pub struct ByzantineDefense {
    /// Independent validators.
    validators: Vec<Box<dyn Validator>>,
    /// Consistency checker.
    consistency_checker: ConsistencyChecker,
    /// Provenance verifier.
    provenance_verifier: ProvenanceVerifier,
    /// Invariant checker.
    invariant_checker: InvariantChecker,
    /// Statistics.
    stats: Mutex<ByzantineStats>,
    /// Minimum confidence threshold for accepting results.
    min_confidence: f64,
}

impl ByzantineDefense {
    /// Creates a new Byzantine defense engine.
    pub fn new() -> Self {
        Self {
            validators: Vec::new(),
            consistency_checker: ConsistencyChecker::new(),
            provenance_verifier: ProvenanceVerifier::default_settings(),
            invariant_checker: InvariantChecker::new(),
            stats: Mutex::new(ByzantineStats::default()),
            min_confidence: 0.5,
        }
    }

    /// Creates with custom minimum confidence.
    pub fn with_min_confidence(min_confidence: f64) -> Self {
        Self {
            validators: Vec::new(),
            consistency_checker: ConsistencyChecker::new(),
            provenance_verifier: ProvenanceVerifier::default_settings(),
            invariant_checker: InvariantChecker::new(),
            stats: Mutex::new(ByzantineStats::default()),
            min_confidence: min_confidence.clamp(0.0, 1.0),
        }
    }

    /// Adds a validator.
    pub fn add_validator(&mut self, validator: Box<dyn Validator>) {
        self.validators.push(validator);
    }

    /// Returns the consistency checker.
    pub fn consistency_checker(&self) -> &ConsistencyChecker {
        &self.consistency_checker
    }

    /// Returns the provenance verifier.
    pub fn provenance_verifier(&self) -> &ProvenanceVerifier {
        &self.provenance_verifier
    }

    /// Returns the invariant checker.
    pub fn invariant_checker(&self) -> &InvariantChecker {
        &self.invariant_checker
    }

    /// Verifies a critical output through all defense layers.
    pub fn verify_critical_output(&self, output: &CriticalOutput) -> VerificationResult {
        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_verified += 1;
        }

        let mut validation_results = Vec::new();
        let mut errors = Vec::new();

        // 1. Independent validation
        for validator in &self.validators {
            let result = validator.validate(&output.result);
            validation_results.push(result);
        }

        // Check if all validators passed
        let validator_pass_count = validation_results.iter().filter(|r| r.is_valid()).count();
        let all_validators_pass = validation_results.iter().all(|r| r.is_valid());

        if !all_validators_pass {
            let failed_validators: Vec<&str> = validation_results
                .iter()
                .filter(|r| !r.is_valid())
                .map(|r| r.validator_name.as_str())
                .collect();
            errors.push(format!(
                "{}/{} validators failed: {:?}",
                validation_results.len() - validator_pass_count,
                validation_results.len(),
                failed_validators
            ));
        }

        // 2. Consistency check
        let consistency_ok = self.consistency_checker.check(&output.result);
        if !consistency_ok {
            errors.push("Consistency check failed".to_string());
            if let Ok(mut stats) = self.stats.lock() {
                stats.consistency_failures += 1;
            }
        }

        // 3. Provenance check
        let provenance_ok = self.provenance_verifier.verify(&output.provenance).is_ok();
        if !provenance_ok {
            errors.push("Provenance verification failed".to_string());
            if let Ok(mut stats) = self.stats.lock() {
                stats.provenance_failures += 1;
            }
        }

        // 4. Invariant check
        let invariant_ok = self.invariant_checker.check(&output.result);
        if !invariant_ok {
            errors.push("Invariant check failed".to_string());
            if let Ok(mut stats) = self.stats.lock() {
                stats.invariant_violations += 1;
            }
        }

        // 5. Confidence check
        let confidence_ok = output.confidence >= self.min_confidence;
        if !confidence_ok {
            errors.push(format!(
                "Confidence {} below minimum {}",
                output.confidence, self.min_confidence
            ));
        }

        // Determine result
        let all_ok =
            all_validators_pass && consistency_ok && provenance_ok && invariant_ok && confidence_ok;

        if all_ok {
            if let Ok(mut stats) = self.stats.lock() {
                stats.valid_results += 1;
            }
            VerificationResult::Valid(output.result.clone())
        } else if errors.is_empty() {
            // Shouldn't happen, but handle gracefully
            if let Ok(mut stats) = self.stats.lock() {
                stats.uncertain_results += 1;
            }
            VerificationResult::Uncertain {
                reason: "Unknown validation failure".to_string(),
                suggested_action: SuggestedAction::Retry,
            }
        } else {
            // Determine severity
            let has_validator_failure = !all_validators_pass;
            let has_integrity_failure = !consistency_ok || !invariant_ok;

            if has_integrity_failure {
                // Integrity issues are more serious
                if let Ok(mut stats) = self.stats.lock() {
                    stats.invalid_results += 1;
                }
                VerificationResult::Invalid {
                    reason: errors.join("; "),
                    suggested_action: SuggestedAction::Reject,
                }
            } else {
                // Validator or confidence issues are uncertain
                if let Ok(mut stats) = self.stats.lock() {
                    stats.uncertain_results += 1;
                }
                VerificationResult::Uncertain {
                    reason: errors.join("; "),
                    suggested_action: if has_validator_failure {
                        SuggestedAction::Retry
                    } else {
                        SuggestedAction::Degrade
                    },
                }
            }
        }
    }

    /// Verifies and returns only valid results.
    pub fn verify_or_reject(&self, output: &CriticalOutput) -> Result<Value, VerificationResult> {
        match self.verify_critical_output(output) {
            VerificationResult::Valid(v) => Ok(v),
            other => Err(other),
        }
    }

    /// Returns statistics.
    pub fn stats(&self) -> ByzantineStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Resets all state.
    pub fn reset(&self) {
        if let Ok(mut stats) = self.stats.lock() {
            *stats = ByzantineStats::default();
        }
    }
}

impl Default for ByzantineDefense {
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

    // --- ConfidenceLevel Tests ---

    #[test]
    fn test_confidence_level_ordering() {
        assert!(ConfidenceLevel::VeryLow < ConfidenceLevel::Low);
        assert!(ConfidenceLevel::Low < ConfidenceLevel::Medium);
        assert!(ConfidenceLevel::Medium < ConfidenceLevel::High);
        assert!(ConfidenceLevel::High < ConfidenceLevel::VeryHigh);
    }

    #[test]
    fn test_confidence_level_from_value() {
        assert_eq!(ConfidenceLevel::from_value(0.1), ConfidenceLevel::VeryLow);
        assert_eq!(ConfidenceLevel::from_value(0.3), ConfidenceLevel::Low);
        assert_eq!(ConfidenceLevel::from_value(0.5), ConfidenceLevel::Medium);
        assert_eq!(ConfidenceLevel::from_value(0.7), ConfidenceLevel::High);
        assert_eq!(ConfidenceLevel::from_value(0.9), ConfidenceLevel::VeryHigh);
    }

    #[test]
    fn test_confidence_level_display() {
        assert_eq!(format!("{}", ConfidenceLevel::VeryLow), "VERY_LOW");
        assert_eq!(format!("{}", ConfidenceLevel::VeryHigh), "VERY_HIGH");
    }

    // --- ValidationStatus Tests ---

    #[test]
    fn test_validation_status_display() {
        assert_eq!(format!("{}", ValidationStatus::Valid), "VALID");
        assert_eq!(format!("{}", ValidationStatus::Invalid), "INVALID");
        assert_eq!(format!("{}", ValidationStatus::Uncertain), "UNCERTAIN");
        assert_eq!(format!("{}", ValidationStatus::NotChecked), "NOT_CHECKED");
    }

    // --- Value Tests ---

    #[test]
    fn test_value_basic() {
        let v = Value::new("v1", vec![1, 2, 3], "bytes");
        assert_eq!(v.id, "v1");
        assert_eq!(v.size(), 3);
        assert!(!v.hash.is_empty());
    }

    #[test]
    fn test_value_with_hash() {
        let v = Value::with_hash("v1", vec![1, 2, 3], "custom_hash".to_string(), "bytes");
        assert_eq!(v.hash, "custom_hash");
    }

    // --- Provenance Tests ---

    #[test]
    fn test_provenance_basic() {
        let p = Provenance::new("source1");
        assert_eq!(p.source, "source1");
        assert!(p.producer_confidence > 0.9);
    }

    #[test]
    fn test_provenance_builder() {
        let p = Provenance::new("source1")
            .with_transformations(vec!["t1".to_string()])
            .with_input_hashes(vec!["h1".to_string()])
            .with_confidence(0.8)
            .with_custody(vec!["c1".to_string()])
            .with_authoritative(false);

        assert_eq!(p.transformations.len(), 1);
        assert_eq!(p.producer_confidence, 0.8);
        assert!(!p.authoritative_source);
    }

    // --- CriticalOutput Tests ---

    #[test]
    fn test_critical_output_basic() {
        let value = Value::new("v1", vec![1, 2, 3], "bytes");
        let provenance = Provenance::new("source1");
        let output = CriticalOutput::new(value, 0.8, provenance);

        assert_eq!(output.confidence, 0.8);
        assert_eq!(output.confidence_level(), ConfidenceLevel::VeryHigh);
        assert_eq!(output.validation_status, ValidationStatus::NotChecked);
    }

    #[test]
    fn test_critical_output_age() {
        let value = Value::new("v1", vec![1], "bytes");
        let provenance = Provenance::new("s");
        let output = CriticalOutput::new(value, 0.5, provenance);

        thread::sleep(Duration::from_millis(10));
        assert!(output.age() >= Duration::from_millis(10));
    }

    // --- VerificationResult Tests ---

    #[test]
    fn test_verification_result_valid() {
        let v = Value::new("v1", vec![], "t");
        let result = VerificationResult::Valid(v);
        assert!(result.is_valid());
        assert!(!result.is_uncertain());
        assert!(!result.is_invalid());
    }

    #[test]
    fn test_verification_result_uncertain() {
        let result = VerificationResult::Uncertain {
            reason: "test".to_string(),
            suggested_action: SuggestedAction::Retry,
        };
        assert!(!result.is_valid());
        assert!(result.is_uncertain());
    }

    #[test]
    fn test_verification_result_invalid() {
        let result = VerificationResult::Invalid {
            reason: "test".to_string(),
            suggested_action: SuggestedAction::Reject,
        };
        assert!(!result.is_valid());
        assert!(result.is_invalid());
    }

    #[test]
    fn test_verification_result_display() {
        let v = Value::new("v1", vec![], "t");
        let result = VerificationResult::Valid(v);
        assert!(format!("{}", result).contains("VALID"));

        let result = VerificationResult::Uncertain {
            reason: "because".to_string(),
            suggested_action: SuggestedAction::Retry,
        };
        assert!(format!("{}", result).contains("UNCERTAIN"));
    }

    // --- SuggestedAction Tests ---

    #[test]
    fn test_suggested_action_display() {
        assert_eq!(format!("{}", SuggestedAction::Accept), "ACCEPT");
        assert_eq!(format!("{}", SuggestedAction::Reject), "REJECT");
        assert_eq!(format!("{}", SuggestedAction::Quarantine), "QUARANTINE");
    }

    // --- ValidationResult Tests ---

    #[test]
    fn test_validation_result_pass() {
        let r = ByzantineValidationResult::pass("validator1", 0.9);
        assert!(r.is_valid());
        assert_eq!(r.confidence, 0.9);
    }

    #[test]
    fn test_validation_result_fail() {
        let r = ByzantineValidationResult::fail("validator1", "bad data");
        assert!(!r.is_valid());
        assert!(r.message.contains("bad data"));
    }

    // --- RangeValidator Tests ---

    #[test]
    fn test_range_validator_pass() {
        let v = RangeValidator::new("range", 0.0, 100.0);
        let value = Value::new("v1", b"50.0".to_vec(), "number");
        let result = v.validate(&value);
        assert!(result.is_valid());
    }

    #[test]
    fn test_range_validator_fail() {
        let v = RangeValidator::new("range", 0.0, 100.0);
        let value = Value::new("v1", b"150.0".to_vec(), "number");
        let result = v.validate(&value);
        assert!(!result.is_valid());
    }

    #[test]
    fn test_range_validator_non_numeric() {
        let v = RangeValidator::new("range", 0.0, 100.0);
        let value = Value::new("v1", b"not a number".to_vec(), "text");
        let result = v.validate(&value);
        assert!(!result.is_valid());
    }

    // --- SchemaValidator Tests ---

    #[test]
    fn test_schema_validator_pass() {
        let v = SchemaValidator::new("schema", "text", 1, 100);
        let value = Value::new("v1", b"hello".to_vec(), "text");
        let result = v.validate(&value);
        assert!(result.is_valid());
    }

    #[test]
    fn test_schema_validator_wrong_type() {
        let v = SchemaValidator::new("schema", "number", 1, 100);
        let value = Value::new("v1", b"hello".to_vec(), "text");
        let result = v.validate(&value);
        assert!(!result.is_valid());
    }

    #[test]
    fn test_schema_validator_too_small() {
        let v = SchemaValidator::new("schema", "text", 10, 100);
        let value = Value::new("v1", b"hi".to_vec(), "text");
        let result = v.validate(&value);
        assert!(!result.is_valid());
    }

    #[test]
    fn test_schema_validator_too_large() {
        let v = SchemaValidator::new("schema", "text", 1, 5);
        let value = Value::new("v1", b"hello world".to_vec(), "text");
        let result = v.validate(&value);
        assert!(!result.is_valid());
    }

    // --- ChecksumValidator Tests ---

    #[test]
    fn test_checksum_validator_pass() {
        let v = ChecksumValidator::new("checksum");
        let value = Value::new("v1", vec![1, 2, 3], "bytes");
        // Re-create with same data to get matching hash
        let value2 = Value::new("v1", vec![1, 2, 3], "bytes");
        let result = v.validate(&value2);
        assert!(result.is_valid());
    }

    #[test]
    fn test_checksum_validator_fail() {
        let v = ChecksumValidator::new("checksum");
        let mut value = Value::new("v1", vec![1, 2, 3], "bytes");
        value.hash = "wrong_hash".to_string();
        let result = v.validate(&value);
        assert!(!result.is_valid());
    }

    // --- ConsistencyChecker Tests ---

    #[test]
    fn test_consistency_checker_no_rules() {
        let cc = ConsistencyChecker::new();
        let value = Value::new("v1", b"anything".to_vec(), "text");
        assert!(cc.check(&value));
    }

    #[test]
    fn test_consistency_checker_pass() {
        let cc = ConsistencyChecker::new();
        cc.register_rule(ConsistencyRule {
            id: "r1".to_string(),
            description: "test".to_string(),
            max_value: Some(100.0),
            min_value: Some(0.0),
            required_prefix: None,
            forbidden_patterns: vec![],
        });

        let value = Value::new("v1", b"50.0".to_vec(), "number");
        assert!(cc.check(&value));
    }

    #[test]
    fn test_consistency_checker_fail_min() {
        let cc = ConsistencyChecker::new();
        cc.register_rule(ConsistencyRule {
            id: "r1".to_string(),
            description: "test".to_string(),
            max_value: Some(100.0),
            min_value: Some(10.0),
            required_prefix: None,
            forbidden_patterns: vec![],
        });

        let value = Value::new("v1", b"5.0".to_vec(), "number");
        assert!(!cc.check(&value));
    }

    #[test]
    fn test_consistency_checker_fail_max() {
        let cc = ConsistencyChecker::new();
        cc.register_rule(ConsistencyRule {
            id: "r1".to_string(),
            description: "test".to_string(),
            max_value: Some(100.0),
            min_value: Some(0.0),
            required_prefix: None,
            forbidden_patterns: vec![],
        });

        let value = Value::new("v1", b"150.0".to_vec(), "number");
        assert!(!cc.check(&value));
    }

    #[test]
    fn test_consistency_checker_fail_forbidden() {
        let cc = ConsistencyChecker::new();
        cc.register_rule(ConsistencyRule {
            id: "r1".to_string(),
            description: "test".to_string(),
            max_value: None,
            min_value: None,
            required_prefix: None,
            forbidden_patterns: vec!["bad".to_string()],
        });

        let value = Value::new("v1", b"this is bad data".to_vec(), "text");
        assert!(!cc.check(&value));
    }

    #[test]
    fn test_consistency_checker_fail_prefix() {
        let cc = ConsistencyChecker::new();
        cc.register_rule(ConsistencyRule {
            id: "r1".to_string(),
            description: "test".to_string(),
            max_value: None,
            min_value: None,
            required_prefix: Some("OK:".to_string()),
            forbidden_patterns: vec![],
        });

        let value = Value::new("v1", b"ERROR: something".to_vec(), "text");
        assert!(!cc.check(&value));
    }

    #[test]
    fn test_consistency_checker_stats() {
        let cc = ConsistencyChecker::new();
        let value = Value::new("v1", b"test".to_vec(), "text");
        let _ = cc.check(&value);
        assert_eq!(cc.total_checks(), 1);
    }

    // --- ProvenanceVerifier Tests ---

    #[test]
    fn test_provenance_verifier_pass() {
        let pv = ProvenanceVerifier::default_settings();
        pv.register_source("trusted_source");

        let provenance = Provenance::new("trusted_source");
        assert!(pv.verify(&provenance).is_ok());
    }

    #[test]
    fn test_provenance_verifier_untrusted() {
        let pv = ProvenanceVerifier::default_settings();
        pv.register_source("trusted_source");

        let provenance = Provenance::new("unknown_source");
        assert!(pv.verify(&provenance).is_err());
    }

    #[test]
    fn test_provenance_verifier_no_trusted_sources() {
        let pv = ProvenanceVerifier::default_settings();
        // No sources registered = all sources trusted

        let provenance = Provenance::new("any_source");
        assert!(pv.verify(&provenance).is_ok());
    }

    #[test]
    fn test_provenance_verifier_low_confidence() {
        let pv = ProvenanceVerifier::default_settings();
        pv.register_source("source1");

        let provenance = Provenance::new("source1").with_confidence(0.3);
        assert!(pv.verify(&provenance).is_err());
    }

    #[test]
    fn test_provenance_verifier_custody_too_long() {
        let pv = ProvenanceVerifier::new(Duration::from_secs(300), 2);

        let custody: Vec<String> = (0..5).map(|i| format!("c{}", i)).collect();
        let provenance = Provenance::new("source1").with_custody(custody);
        assert!(pv.verify(&provenance).is_err());
    }

    #[test]
    fn test_provenance_verifier_stats() {
        let pv = ProvenanceVerifier::default_settings();
        pv.register_source("source1");
        let _ = pv.verify(&Provenance::new("source1"));
        assert_eq!(pv.total_verifications(), 1);
    }

    // --- InvariantChecker Tests ---

    #[test]
    fn test_invariant_checker_no_invariants() {
        let ic = InvariantChecker::new();
        let value = Value::new("v1", vec![1, 2, 3], "bytes");
        assert!(ic.check(&value));
    }

    #[test]
    fn test_invariant_checker_pass() {
        let ic = InvariantChecker::new();
        ic.register(Invariant {
            id: "i1".to_string(),
            description: "max size 100".to_string(),
            max_data_size: Some(100),
            required_prefix: None,
            max_confidence: None,
            min_confidence: None,
        });

        let value = Value::new("v1", vec![1, 2, 3], "bytes");
        assert!(ic.check(&value));
    }

    #[test]
    fn test_invariant_checker_fail_size() {
        let ic = InvariantChecker::new();
        ic.register(Invariant {
            id: "i1".to_string(),
            description: "max size 2".to_string(),
            max_data_size: Some(2),
            required_prefix: None,
            max_confidence: None,
            min_confidence: None,
        });

        let value = Value::new("v1", vec![1, 2, 3], "bytes");
        assert!(!ic.check(&value));
    }

    #[test]
    fn test_invariant_checker_fail_prefix() {
        let ic = InvariantChecker::new();
        ic.register(Invariant {
            id: "i1".to_string(),
            description: "must start with OK".to_string(),
            max_data_size: None,
            required_prefix: Some("OK".to_string()),
            max_confidence: None,
            min_confidence: None,
        });

        let value = Value::new("v1", b"ERROR: fail".to_vec(), "text");
        assert!(!ic.check(&value));
    }

    #[test]
    fn test_invariant_checker_confidence_check() {
        let ic = InvariantChecker::new();
        ic.register(Invariant {
            id: "i1".to_string(),
            description: "min confidence 0.8".to_string(),
            max_data_size: None,
            required_prefix: None,
            max_confidence: None,
            min_confidence: Some(0.8),
        });

        let value = Value::new("v1", vec![], "t");
        let provenance = Provenance::new("s");
        let output = CriticalOutput::new(value, 0.5, provenance);
        assert!(!ic.check_confidence(&output));
    }

    #[test]
    fn test_invariant_checker_stats() {
        let ic = InvariantChecker::new();
        let value = Value::new("v1", vec![], "t");
        let _ = ic.check(&value);
        assert_eq!(ic.total_checks(), 1);
    }

    // --- ByzantineDefense Integration Tests ---

    #[test]
    fn test_defense_valid_output() {
        let mut defense = ByzantineDefense::new();
        defense.add_validator(Box::new(ChecksumValidator::new("checksum")));

        let value = Value::new("v1", b"valid data".to_vec(), "text");
        let provenance = Provenance::new("trusted_source");
        let output = CriticalOutput::new(value, 0.9, provenance);

        let result = defense.verify_critical_output(&output);
        assert!(result.is_valid());
    }

    #[test]
    fn test_defense_checksum_mismatch() {
        let mut defense = ByzantineDefense::new();
        defense.add_validator(Box::new(ChecksumValidator::new("checksum")));

        let mut value = Value::new("v1", b"valid data".to_vec(), "text");
        value.hash = "wrong_hash".to_string();
        let provenance = Provenance::new("trusted_source");
        let output = CriticalOutput::new(value, 0.9, provenance);

        let result = defense.verify_critical_output(&output);
        assert!(!result.is_valid());
    }

    #[test]
    fn test_defense_low_confidence() {
        let defense = ByzantineDefense::with_min_confidence(0.8);

        let value = Value::new("v1", b"data".to_vec(), "text");
        let provenance = Provenance::new("source");
        let output = CriticalOutput::new(value, 0.3, provenance);

        let result = defense.verify_critical_output(&output);
        assert!(result.is_uncertain());
    }

    #[test]
    fn test_defense_provenance_failure() {
        let mut defense = ByzantineDefense::new();
        defense.provenance_verifier.register_source("trusted");

        let value = Value::new("v1", b"data".to_vec(), "text");
        let provenance = Provenance::new("untrusted");
        let output = CriticalOutput::new(value, 0.9, provenance);

        let result = defense.verify_critical_output(&output);
        assert!(result.is_uncertain());
    }

    #[test]
    fn test_defense_invariant_failure() {
        let mut defense = ByzantineDefense::new();
        defense.invariant_checker.register(Invariant {
            id: "i1".to_string(),
            description: "max size 5".to_string(),
            max_data_size: Some(5),
            required_prefix: None,
            max_confidence: None,
            min_confidence: None,
        });

        let value = Value::new("v1", b"very long data that exceeds limit".to_vec(), "text");
        let provenance = Provenance::new("source");
        let output = CriticalOutput::new(value, 0.9, provenance);

        let result = defense.verify_critical_output(&output);
        assert!(result.is_invalid());
    }

    #[test]
    fn test_defense_consistency_failure() {
        let mut defense = ByzantineDefense::new();
        defense.consistency_checker.register_rule(ConsistencyRule {
            id: "r1".to_string(),
            description: "max 100".to_string(),
            max_value: Some(100.0),
            min_value: None,
            required_prefix: None,
            forbidden_patterns: vec![],
        });

        let value = Value::new("v1", b"200.0".to_vec(), "number");
        let provenance = Provenance::new("source");
        let output = CriticalOutput::new(value, 0.9, provenance);

        let result = defense.verify_critical_output(&output);
        assert!(result.is_invalid());
    }

    #[test]
    fn test_defense_verify_or_reject() {
        let mut defense = ByzantineDefense::new();
        defense.add_validator(Box::new(ChecksumValidator::new("checksum")));

        let value = Value::new("v1", b"valid".to_vec(), "text");
        let provenance = Provenance::new("source");
        let output = CriticalOutput::new(value, 0.9, provenance);

        let result = defense.verify_or_reject(&output);
        assert!(result.is_ok());
    }

    #[test]
    fn test_defense_verify_or_reject_rejects() {
        let mut defense = ByzantineDefense::new();
        defense.add_validator(Box::new(ChecksumValidator::new("checksum")));

        let mut value = Value::new("v1", b"valid".to_vec(), "text");
        value.hash = "wrong".to_string();
        let provenance = Provenance::new("source");
        let output = CriticalOutput::new(value, 0.9, provenance);

        let result = defense.verify_or_reject(&output);
        assert!(result.is_err());
    }

    #[test]
    fn test_defense_stats() {
        let mut defense = ByzantineDefense::new();
        defense.add_validator(Box::new(ChecksumValidator::new("checksum")));

        let value = Value::new("v1", b"data".to_vec(), "text");
        let provenance = Provenance::new("source");
        let output = CriticalOutput::new(value, 0.9, provenance);

        let _ = defense.verify_critical_output(&output);

        let stats = defense.stats();
        assert_eq!(stats.total_verified, 1);
        assert_eq!(stats.valid_results, 1);
    }

    #[test]
    fn test_defense_reset() {
        let mut defense = ByzantineDefense::new();
        defense.add_validator(Box::new(ChecksumValidator::new("checksum")));

        let value = Value::new("v1", b"data".to_vec(), "text");
        let provenance = Provenance::new("source");
        let output = CriticalOutput::new(value, 0.9, provenance);

        let _ = defense.verify_critical_output(&output);

        defense.reset();
        let stats = defense.stats();
        assert_eq!(stats.total_verified, 0);
    }

    #[test]
    fn test_defense_default() {
        let defense = ByzantineDefense::default();
        assert_eq!(defense.validators.len(), 0);
    }

    // --- Cross-thread tests ---

    #[test]
    fn test_concurrent_verification() {
        let defense = Arc::new(ByzantineDefense::new());

        let mut handles = vec![];
        for i in 0..4 {
            let d = defense.clone();
            handles.push(thread::spawn(move || {
                let value = Value::new(format!("v{}", i), vec![i as u8], "bytes");
                let provenance = Provenance::new("source");
                let output = CriticalOutput::new(value, 0.9, provenance);
                let result = d.verify_critical_output(&output);
                assert!(result.is_valid());
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        let stats = defense.stats();
        assert_eq!(stats.total_verified, 4);
    }

    // --- Display tests ---

    #[test]
    fn test_byzantine_stats_display() {
        let stats = ByzantineStats::default();
        let display = format!("{}", stats);
        assert!(display.contains("verified=0"));
    }
}
