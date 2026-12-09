//! Data Integrity Defense
//!
//! Ensures all data operations maintain integrity through checksum verification,
//! signature verification, schema validation, policy enforcement, and pre/post-commit checks.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

// =============================================================================
// Integrity Error
// =============================================================================

/// Errors from integrity operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntegrityError {
    /// Checksum mismatch.
    ChecksumMismatch { expected: String, actual: String },
    /// Signature verification failed.
    SignatureInvalid { reason: String },
    /// Schema validation failed.
    SchemaViolation { field: String, message: String },
    /// Policy violation.
    PolicyViolation { rule: String, detail: String },
    /// Input validation failed.
    InputInvalid { field: String, message: String },
    /// Pre-commit check failed.
    PreCommitFailed { reason: String },
    /// Post-commit verification failed.
    PostCommitFailed { reason: String },
    /// Mutation rejected.
    Rejected { reason: String },
}

impl fmt::Display for IntegrityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IntegrityError::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "Checksum mismatch: expected={}, actual={}",
                    expected, actual
                )
            }
            IntegrityError::SignatureInvalid { reason } => {
                write!(f, "Signature invalid: {}", reason)
            }
            IntegrityError::SchemaViolation { field, message } => {
                write!(f, "Schema violation on '{}': {}", field, message)
            }
            IntegrityError::PolicyViolation { rule, detail } => {
                write!(f, "Policy violation '{}': {}", rule, detail)
            }
            IntegrityError::InputInvalid { field, message } => {
                write!(f, "Invalid input '{}': {}", field, message)
            }
            IntegrityError::PreCommitFailed { reason } => {
                write!(f, "Pre-commit check failed: {}", reason)
            }
            IntegrityError::PostCommitFailed { reason } => {
                write!(f, "Post-commit verification failed: {}", reason)
            }
            IntegrityError::Rejected { reason } => {
                write!(f, "Rejected: {}", reason)
            }
        }
    }
}

impl std::error::Error for IntegrityError {}

// =============================================================================
// Hash Algorithm
// =============================================================================

/// Supported hash algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HashAlgorithm {
    /// Simple CRC32.
    CRC32,
    /// FNV-1a (fast, non-cryptographic).
    FNV1a,
    /// Simple hash for testing.
    Simple,
}

impl fmt::Display for HashAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HashAlgorithm::CRC32 => write!(f, "CRC32"),
            HashAlgorithm::FNV1a => write!(f, "FNV1a"),
            HashAlgorithm::Simple => write!(f, "SIMPLE"),
        }
    }
}

// =============================================================================
// Checksum
// =============================================================================

/// A checksum value with algorithm metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checksum {
    /// Hash algorithm used.
    pub algorithm: HashAlgorithm,
    /// Hex-encoded hash value.
    pub value: String,
    /// When the checksum was computed.
    pub computed_at: Instant,
}

impl Checksum {
    /// Creates a new checksum.
    pub fn new(algorithm: HashAlgorithm, value: String) -> Self {
        Self {
            algorithm,
            value,
            computed_at: Instant::now(),
        }
    }
}

impl fmt::Display for Checksum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}",
            self.algorithm,
            &self.value[..8.min(self.value.len())]
        )
    }
}

// =============================================================================
// Checksum Verifier
// =============================================================================

/// Verifies data integrity through checksums.
pub struct ChecksumVerifier {
    /// Default algorithm.
    default_algorithm: HashAlgorithm,
    /// Total verifications performed.
    verifications: AtomicU64,
    /// Total mismatches detected.
    mismatches: AtomicU64,
}

impl ChecksumVerifier {
    /// Creates a new checksum verifier.
    pub fn new(algorithm: HashAlgorithm) -> Self {
        Self {
            default_algorithm: algorithm,
            verifications: AtomicU64::new(0),
            mismatches: AtomicU64::new(0),
        }
    }

    /// Creates with CRC32 algorithm.
    pub fn crc32() -> Self {
        Self::new(HashAlgorithm::CRC32)
    }

    /// Creates with FNV-1a algorithm.
    pub fn fnv1a() -> Self {
        Self::new(HashAlgorithm::FNV1a)
    }

    /// Computes a checksum for data.
    pub fn compute(&self, data: &[u8]) -> Checksum {
        let value = self.hash_data(data, self.default_algorithm);
        Checksum::new(self.default_algorithm, value)
    }

    /// Computes a checksum with a specific algorithm.
    pub fn compute_with(&self, data: &[u8], algorithm: HashAlgorithm) -> Checksum {
        let value = self.hash_data(data, algorithm);
        Checksum::new(algorithm, value)
    }

    /// Verifies data matches the expected checksum.
    pub fn verify(&self, data: &[u8], expected: &Checksum) -> Result<(), IntegrityError> {
        self.verifications.fetch_add(1, Ordering::Relaxed);

        let actual = self.hash_data(data, expected.algorithm);

        if actual == expected.value {
            Ok(())
        } else {
            self.mismatches.fetch_add(1, Ordering::Relaxed);
            Err(IntegrityError::ChecksumMismatch {
                expected: expected.value.clone(),
                actual,
            })
        }
    }

    /// Verifies two data chunks match the same checksum.
    pub fn verify_match(&self, data_a: &[u8], data_b: &[u8]) -> bool {
        let hash_a = self.hash_data(data_a, self.default_algorithm);
        let hash_b = self.hash_data(data_b, self.default_algorithm);
        hash_a == hash_b
    }

    /// Simple hash implementation (FNV-1a style).
    fn hash_data(&self, data: &[u8], algorithm: HashAlgorithm) -> String {
        match algorithm {
            HashAlgorithm::CRC32 => {
                let mut hash: u32 = 0xFFFFFFFF;
                for &byte in data {
                    hash ^= byte as u32;
                    for _ in 0..8 {
                        if hash & 1 != 0 {
                            hash = (hash >> 1) ^ 0xEDB88320;
                        } else {
                            hash >>= 1;
                        }
                    }
                }
                format!("{:08x}", hash ^ 0xFFFFFFFF)
            }
            HashAlgorithm::FNV1a => {
                let mut hash: u64 = 0xcbf29ce484222325;
                for &byte in data {
                    hash ^= byte as u64;
                    hash = hash.wrapping_mul(0x100000001b3);
                }
                format!("{:016x}", hash)
            }
            HashAlgorithm::Simple => {
                let mut hash: u64 = 0;
                for (i, &byte) in data.iter().enumerate() {
                    hash = hash.wrapping_add(byte as u64 * (i as u64 + 1));
                }
                hash = hash.wrapping_mul(0x9E3779B97F4A7C15);
                format!("{:016x}", hash)
            }
        }
    }

    /// Returns total verifications.
    pub fn total_verifications(&self) -> u64 {
        self.verifications.load(Ordering::Relaxed)
    }

    /// Returns total mismatches.
    pub fn total_mismatches(&self) -> u64 {
        self.mismatches.load(Ordering::Relaxed)
    }
}

impl Default for ChecksumVerifier {
    fn default() -> Self {
        Self::fnv1a()
    }
}

// =============================================================================
// Signature
// =============================================================================

/// A digital signature for data integrity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    /// Signer identity.
    pub signer: String,
    /// Signature algorithm.
    pub algorithm: String,
    /// Signature value (hex-encoded).
    pub value: String,
    /// When the signature was created.
    pub created_at: Instant,
}

impl fmt::Display for Signature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Sig({} by {})",
            &self.value[..8.min(self.value.len())],
            self.signer
        )
    }
}

// =============================================================================
// Signature Verifier
// =============================================================================

/// Verifies digital signatures on data.
pub struct SignatureVerifier {
    /// Trusted signers: signer_id -> public_key (simplified as secret).
    trusted_signers: Mutex<HashMap<String, String>>,
    /// HMAC secret for HMAC-based signatures.
    hmac_secret: Mutex<Option<String>>,
    /// Total verifications.
    verifications: AtomicU64,
    /// Total failures.
    failures: AtomicU64,
}

impl SignatureVerifier {
    /// Creates a new signature verifier.
    pub fn new() -> Self {
        Self {
            trusted_signers: Mutex::new(HashMap::new()),
            hmac_secret: Mutex::new(None),
            verifications: AtomicU64::new(0),
            failures: AtomicU64::new(0),
        }
    }

    /// Creates with an HMAC secret.
    pub fn with_hmac(secret: String) -> Self {
        Self {
            trusted_signers: Mutex::new(HashMap::new()),
            hmac_secret: Mutex::new(Some(secret)),
            verifications: AtomicU64::new(0),
            failures: AtomicU64::new(0),
        }
    }

    /// Registers a trusted signer.
    pub fn register_signer(&self, signer_id: &str, public_key: &str) {
        self.trusted_signers
            .lock()
            .unwrap()
            .insert(signer_id.to_string(), public_key.to_string());
    }

    /// Signs data with HMAC.
    pub fn sign_hmac(&self, data: &[u8]) -> Result<Signature, IntegrityError> {
        let secret = self.hmac_secret.lock().unwrap();
        let secret = secret
            .as_ref()
            .ok_or_else(|| IntegrityError::SignatureInvalid {
                reason: "No HMAC secret configured".to_string(),
            })?;

        let mac = self.hmac_compute(secret.as_bytes(), data);
        Ok(Signature {
            signer: "hmac".to_string(),
            algorithm: "HMAC-SHA256".to_string(),
            value: mac,
            created_at: Instant::now(),
        })
    }

    /// Verifies a signature on data.
    pub fn verify(&self, data: &[u8], signature: &Signature) -> Result<(), IntegrityError> {
        self.verifications.fetch_add(1, Ordering::Relaxed);

        match signature.algorithm.as_str() {
            "HMAC-SHA256" => {
                let secret = self.hmac_secret.lock().unwrap();
                let secret = secret
                    .as_ref()
                    .ok_or_else(|| IntegrityError::SignatureInvalid {
                        reason: "No HMAC secret configured".to_string(),
                    })?;

                let expected = self.hmac_compute(secret.as_bytes(), data);
                if signature.value == expected {
                    Ok(())
                } else {
                    self.failures.fetch_add(1, Ordering::Relaxed);
                    Err(IntegrityError::SignatureInvalid {
                        reason: "HMAC mismatch".to_string(),
                    })
                }
            }
            algo if algo.starts_with("SIMPLE:") => {
                // Simple signature: signer_id:hash
                let signer_id = &algo[7..]; // after "SIMPLE:"
                let signers = self.trusted_signers.lock().unwrap();
                if let Some(key) = signers.get(signer_id) {
                    let expected = format!("{:x}", self.simple_sign(data, key));
                    if signature.value == expected {
                        Ok(())
                    } else {
                        self.failures.fetch_add(1, Ordering::Relaxed);
                        Err(IntegrityError::SignatureInvalid {
                            reason: "Signature mismatch".to_string(),
                        })
                    }
                } else {
                    self.failures.fetch_add(1, Ordering::Relaxed);
                    Err(IntegrityError::SignatureInvalid {
                        reason: format!("Unknown signer: {}", signer_id),
                    })
                }
            }
            _ => {
                self.failures.fetch_add(1, Ordering::Relaxed);
                Err(IntegrityError::SignatureInvalid {
                    reason: format!("Unknown algorithm: {}", signature.algorithm),
                })
            }
        }
    }

    /// Signs data with a registered signer.
    pub fn sign(&self, data: &[u8], signer_id: &str) -> Result<Signature, IntegrityError> {
        let signers = self.trusted_signers.lock().unwrap();
        let key = signers
            .get(signer_id)
            .ok_or_else(|| IntegrityError::SignatureInvalid {
                reason: format!("Unknown signer: {}", signer_id),
            })?;

        let sig_value = format!("{:x}", self.simple_sign(data, key));
        Ok(Signature {
            signer: signer_id.to_string(),
            algorithm: format!("SIMPLE:{}", signer_id),
            value: sig_value,
            created_at: Instant::now(),
        })
    }

    /// Returns true if a signer is trusted.
    pub fn is_trusted(&self, signer_id: &str) -> bool {
        self.trusted_signers.lock().unwrap().contains_key(signer_id)
    }

    /// HMAC computation (simplified).
    fn hmac_compute(&self, key: &[u8], data: &[u8]) -> String {
        let mut result: u64 = 0x6A09E667F3BCC908;
        for &k in key {
            result = result.wrapping_mul(31).wrapping_add(k as u64);
        }
        for &d in data {
            result = result.wrapping_mul(31).wrapping_add(d as u64);
        }
        format!("{:016x}", result)
    }

    /// Simple signature computation.
    fn simple_sign(&self, data: &[u8], key: &str) -> u64 {
        let mut hash: u64 = 0x517cc1b727220a95;
        for &b in key.as_bytes() {
            hash = hash.wrapping_mul(31).wrapping_add(b as u64);
        }
        for &d in data {
            hash = hash.wrapping_mul(31).wrapping_add(d as u64);
        }
        hash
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

impl Default for SignatureVerifier {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Schema Definition
// =============================================================================

/// A schema definition for data validation.
#[derive(Debug, Clone)]
pub struct SchemaDefinition {
    /// Schema name.
    pub name: String,
    /// Required fields: field_name -> expected_type.
    pub required_fields: HashMap<String, FieldType>,
    /// Optional fields: field_name -> expected_type.
    pub optional_fields: HashMap<String, FieldType>,
    /// Maximum allowed size in bytes.
    pub max_size_bytes: u64,
    /// Schema version.
    pub version: u32,
}

/// Expected field types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldType {
    String,
    Integer,
    Float,
    Boolean,
    Bytes,
    Array,
    Map,
}

impl fmt::Display for FieldType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FieldType::String => write!(f, "String"),
            FieldType::Integer => write!(f, "Integer"),
            FieldType::Float => write!(f, "Float"),
            FieldType::Boolean => write!(f, "Boolean"),
            FieldType::Bytes => write!(f, "Bytes"),
            FieldType::Array => write!(f, "Array"),
            FieldType::Map => write!(f, "Map"),
        }
    }
}

// =============================================================================
// Schema Verifier
// =============================================================================

/// Verifies data against schema definitions.
pub struct SchemaVerifier {
    /// Registered schemas: schema_name -> definition.
    schemas: Mutex<HashMap<String, SchemaDefinition>>,
    /// Total verifications.
    verifications: AtomicU64,
    /// Total failures.
    failures: AtomicU64,
}

impl SchemaVerifier {
    /// Creates a new schema verifier.
    pub fn new() -> Self {
        Self {
            schemas: Mutex::new(HashMap::new()),
            verifications: AtomicU64::new(0),
            failures: AtomicU64::new(0),
        }
    }

    /// Registers a schema.
    pub fn register(&self, schema: SchemaDefinition) {
        self.schemas
            .lock()
            .unwrap()
            .insert(schema.name.clone(), schema);
    }

    /// Validates data against a schema.
    pub fn validate(&self, data: &DataRecord, schema_name: &str) -> Result<(), IntegrityError> {
        self.verifications.fetch_add(1, Ordering::Relaxed);

        let schemas = self.schemas.lock().unwrap();
        let schema = schemas
            .get(schema_name)
            .ok_or_else(|| IntegrityError::SchemaViolation {
                field: schema_name.to_string(),
                message: "Schema not found".to_string(),
            })?;

        // Check size
        if data.size_bytes() > schema.max_size_bytes {
            self.failures.fetch_add(1, Ordering::Relaxed);
            return Err(IntegrityError::SchemaViolation {
                field: "_size".to_string(),
                message: format!(
                    "Data size {} exceeds max {}",
                    data.size_bytes(),
                    schema.max_size_bytes
                ),
            });
        }

        // Check required fields
        for (field_name, expected_type) in &schema.required_fields {
            match data.fields.get(field_name) {
                Some(field_value) => {
                    if !field_value.matches_type(*expected_type) {
                        self.failures.fetch_add(1, Ordering::Relaxed);
                        return Err(IntegrityError::SchemaViolation {
                            field: field_name.clone(),
                            message: format!(
                                "Expected type {}, got {}",
                                expected_type,
                                field_value.type_name()
                            ),
                        });
                    }
                }
                None => {
                    self.failures.fetch_add(1, Ordering::Relaxed);
                    return Err(IntegrityError::SchemaViolation {
                        field: field_name.clone(),
                        message: "Required field missing".to_string(),
                    });
                }
            }
        }

        // Check optional fields (if present, must match type)
        for (field_name, expected_type) in &schema.optional_fields {
            if let Some(field_value) = data.fields.get(field_name) {
                if !field_value.matches_type(*expected_type) {
                    self.failures.fetch_add(1, Ordering::Relaxed);
                    return Err(IntegrityError::SchemaViolation {
                        field: field_name.clone(),
                        message: format!(
                            "Expected type {}, got {}",
                            expected_type,
                            field_value.type_name()
                        ),
                    });
                }
            }
        }

        // Check for unknown fields
        let all_known: HashMap<&str, &FieldType> = schema
            .required_fields
            .iter()
            .chain(schema.optional_fields.iter())
            .map(|(k, v)| (k.as_str(), v))
            .collect();

        for field_name in data.fields.keys() {
            if !all_known.contains_key(field_name.as_str()) {
                self.failures.fetch_add(1, Ordering::Relaxed);
                return Err(IntegrityError::SchemaViolation {
                    field: field_name.clone(),
                    message: "Unknown field".to_string(),
                });
            }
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

impl Default for SchemaVerifier {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Data Record
// =============================================================================

/// A data record with typed fields.
#[derive(Debug, Clone)]
pub struct DataRecord {
    /// Record ID.
    pub id: String,
    /// Field values.
    pub fields: HashMap<String, FieldValue>,
}

impl DataRecord {
    /// Creates a new data record.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            fields: HashMap::new(),
        }
    }

    /// Sets a string field.
    pub fn set_string(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.fields
            .insert(key.into(), FieldValue::String(value.into()));
    }

    /// Sets an integer field.
    pub fn set_int(&mut self, key: impl Into<String>, value: i64) {
        self.fields.insert(key.into(), FieldValue::Integer(value));
    }

    /// Sets a float field.
    pub fn set_float(&mut self, key: impl Into<String>, value: f64) {
        self.fields.insert(key.into(), FieldValue::Float(value));
    }

    /// Sets a boolean field.
    pub fn set_bool(&mut self, key: impl Into<String>, value: bool) {
        self.fields.insert(key.into(), FieldValue::Boolean(value));
    }

    /// Sets a bytes field.
    pub fn set_bytes(&mut self, key: impl Into<String>, value: Vec<u8>) {
        self.fields.insert(key.into(), FieldValue::Bytes(value));
    }

    /// Serializes to bytes for hashing.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut sorted_fields: Vec<_> = self.fields.iter().collect();
        sorted_fields.sort_by_key(|(k, _)| (*k).clone());
        for (key, value) in sorted_fields {
            bytes.extend_from_slice(key.as_bytes());
            bytes.push(b'=');
            match value {
                FieldValue::String(s) => bytes.extend_from_slice(s.as_bytes()),
                FieldValue::Integer(i) => bytes.extend_from_slice(i.to_string().as_bytes()),
                FieldValue::Float(f) => bytes.extend_from_slice(f.to_string().as_bytes()),
                FieldValue::Boolean(b) => bytes.extend_from_slice(b.to_string().as_bytes()),
                FieldValue::Bytes(b) => bytes.extend_from_slice(b),
                FieldValue::Array(a) => {
                    bytes.extend_from_slice(format!("[{} items]", a.len()).as_bytes());
                }
                FieldValue::Map(m) => {
                    bytes.extend_from_slice(format!("[{} entries]", m.len()).as_bytes());
                }
            }
            bytes.push(b'\n');
        }
        bytes
    }

    /// Returns estimated size in bytes.
    pub fn size_bytes(&self) -> u64 {
        self.to_bytes().len() as u64
    }
}

// =============================================================================
// Field Value
// =============================================================================

/// A typed field value.
#[derive(Debug, Clone, PartialEq)]
pub enum FieldValue {
    String(String),
    Integer(i64),
    Float(f64),
    Boolean(bool),
    Bytes(Vec<u8>),
    Array(Vec<FieldValue>),
    Map(HashMap<String, FieldValue>),
}

impl FieldValue {
    /// Returns the type name.
    pub fn type_name(&self) -> &'static str {
        match self {
            FieldValue::String(_) => "String",
            FieldValue::Integer(_) => "Integer",
            FieldValue::Float(_) => "Float",
            FieldValue::Boolean(_) => "Boolean",
            FieldValue::Bytes(_) => "Bytes",
            FieldValue::Array(_) => "Array",
            FieldValue::Map(_) => "Map",
        }
    }

    /// Returns true if this value matches the expected type.
    pub fn matches_type(&self, expected: FieldType) -> bool {
        match (self, expected) {
            (FieldValue::String(_), FieldType::String) => true,
            (FieldValue::Integer(_), FieldType::Integer) => true,
            (FieldValue::Float(_), FieldType::Float) => true,
            (FieldValue::Boolean(_), FieldType::Boolean) => true,
            (FieldValue::Bytes(_), FieldType::Bytes) => true,
            (FieldValue::Array(_), FieldType::Array) => true,
            (FieldValue::Map(_), FieldType::Map) => true,
            _ => false,
        }
    }
}

// =============================================================================
// Mutation Policy
// =============================================================================

/// A policy rule for mutation validation.
#[derive(Debug, Clone)]
pub struct MutationPolicy {
    /// Policy ID.
    pub id: String,
    /// Policy description.
    pub description: String,
    /// Required fields that must be present.
    pub required_fields: Vec<String>,
    /// Forbidden field values.
    pub forbidden_values: HashMap<String, Vec<String>>,
    /// Maximum mutation size.
    pub max_size_bytes: u64,
    /// Whether this policy requires a signature.
    pub requires_signature: bool,
    /// Allowed mutators (empty = all allowed).
    pub allowed_mutators: Vec<String>,
}

impl MutationPolicy {
    /// Creates a new mutation policy.
    pub fn new(id: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            required_fields: Vec::new(),
            forbidden_values: HashMap::new(),
            max_size_bytes: u64::MAX,
            requires_signature: false,
            allowed_mutators: Vec::new(),
        }
    }

    /// Sets required fields.
    pub fn with_required_fields(mut self, fields: Vec<String>) -> Self {
        self.required_fields = fields;
        self
    }

    /// Sets forbidden values.
    pub fn with_forbidden(mut self, field: &str, values: Vec<String>) -> Self {
        self.forbidden_values.insert(field.to_string(), values);
        self
    }

    /// Sets max size.
    pub fn with_max_size(mut self, max_bytes: u64) -> Self {
        self.max_size_bytes = max_bytes;
        self
    }

    /// Sets signature requirement.
    pub fn requires_signature(mut self, required: bool) -> Self {
        self.requires_signature = required;
        self
    }

    /// Sets allowed mutators.
    pub fn with_allowed_mutators(mut self, mutators: Vec<String>) -> Self {
        self.allowed_mutators = mutators;
        self
    }
}

// =============================================================================
// Policy Verifier
// =============================================================================

/// Verifies mutations against policies.
pub struct PolicyVerifier {
    /// Registered policies: policy_id -> policy.
    policies: Mutex<HashMap<String, MutationPolicy>>,
    /// Total verifications.
    verifications: AtomicU64,
    /// Total violations.
    violations: AtomicU64,
}

impl PolicyVerifier {
    /// Creates a new policy verifier.
    pub fn new() -> Self {
        Self {
            policies: Mutex::new(HashMap::new()),
            verifications: AtomicU64::new(0),
            violations: AtomicU64::new(0),
        }
    }

    /// Registers a policy.
    pub fn register(&self, policy: MutationPolicy) {
        self.policies
            .lock()
            .unwrap()
            .insert(policy.id.clone(), policy);
    }

    /// Verifies a mutation against a specific policy.
    pub fn verify(
        &self,
        data: &DataRecord,
        policy_id: &str,
        mutator: &str,
    ) -> Result<(), IntegrityError> {
        self.verifications.fetch_add(1, Ordering::Relaxed);

        let policies = self.policies.lock().unwrap();
        let policy = policies
            .get(policy_id)
            .ok_or_else(|| IntegrityError::PolicyViolation {
                rule: policy_id.to_string(),
                detail: "Policy not found".to_string(),
            })?;

        // Check allowed mutators
        if !policy.allowed_mutators.is_empty()
            && !policy.allowed_mutators.contains(&mutator.to_string())
        {
            self.violations.fetch_add(1, Ordering::Relaxed);
            return Err(IntegrityError::PolicyViolation {
                rule: policy_id.to_string(),
                detail: format!("Mutator '{}' not allowed", mutator),
            });
        }

        // Check size
        if data.size_bytes() > policy.max_size_bytes {
            self.violations.fetch_add(1, Ordering::Relaxed);
            return Err(IntegrityError::PolicyViolation {
                rule: policy_id.to_string(),
                detail: format!(
                    "Data size {} exceeds max {}",
                    data.size_bytes(),
                    policy.max_size_bytes
                ),
            });
        }

        // Check required fields
        for field in &policy.required_fields {
            if !data.fields.contains_key(field) {
                self.violations.fetch_add(1, Ordering::Relaxed);
                return Err(IntegrityError::PolicyViolation {
                    rule: policy_id.to_string(),
                    detail: format!("Required field '{}' missing", field),
                });
            }
        }

        // Check forbidden values
        for (field, forbidden) in &policy.forbidden_values {
            if let Some(value) = data.fields.get(field) {
                let value_str = match value {
                    FieldValue::String(s) => s.clone(),
                    FieldValue::Integer(i) => i.to_string(),
                    FieldValue::Float(f) => f.to_string(),
                    FieldValue::Boolean(b) => b.to_string(),
                    _ => continue,
                };
                if forbidden.contains(&value_str) {
                    self.violations.fetch_add(1, Ordering::Relaxed);
                    return Err(IntegrityError::PolicyViolation {
                        rule: policy_id.to_string(),
                        detail: format!("Value '{}' is forbidden for field '{}'", value_str, field),
                    });
                }
            }
        }

        Ok(())
    }

    /// Checks if a policy requires a signature.
    pub fn requires_signature(&self, policy_id: &str) -> bool {
        self.policies
            .lock()
            .unwrap()
            .get(policy_id)
            .map_or(false, |p| p.requires_signature)
    }

    /// Returns total verifications.
    pub fn total_verifications(&self) -> u64 {
        self.verifications.load(Ordering::Relaxed)
    }

    /// Returns total violations.
    pub fn total_violations(&self) -> u64 {
        self.violations.load(Ordering::Relaxed)
    }
}

impl Default for PolicyVerifier {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Mutation Record
// =============================================================================

/// A mutation record for integrity tracking.
#[derive(Debug, Clone)]
pub struct MutationRecord {
    /// Unique mutation ID.
    pub id: String,
    /// Data being mutated.
    pub data: DataRecord,
    /// Checksum of the data.
    pub checksum: Option<Checksum>,
    /// Signature on the mutation.
    pub signature: Option<Signature>,
    /// Schema name for validation.
    pub schema_name: Option<String>,
    /// Policy ID for validation.
    pub policy_id: Option<String>,
    /// Mutator identity.
    pub mutator: String,
    /// When the mutation was created.
    pub created_at: Instant,
    /// Whether the mutation has been committed.
    pub committed: bool,
    /// Pre-commit checksum (for post-commit verification).
    pub pre_commit_checksum: Option<String>,
}

impl MutationRecord {
    /// Creates a new mutation record.
    pub fn new(id: impl Into<String>, data: DataRecord, mutator: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            data,
            checksum: None,
            signature: None,
            schema_name: None,
            policy_id: None,
            mutator: mutator.into(),
            created_at: Instant::now(),
            committed: false,
            pre_commit_checksum: None,
        }
    }

    /// Sets the checksum.
    pub fn with_checksum(mut self, checksum: Checksum) -> Self {
        self.checksum = Some(checksum);
        self
    }

    /// Sets the signature.
    pub fn with_signature(mut self, signature: Signature) -> Self {
        self.signature = Some(signature);
        self
    }

    /// Sets the schema name.
    pub fn with_schema(mut self, name: impl Into<String>) -> Self {
        self.schema_name = Some(name.into());
        self
    }

    /// Sets the policy ID.
    pub fn with_policy(mut self, id: impl Into<String>) -> Self {
        self.policy_id = Some(id.into());
        self
    }

    /// Returns whether this mutation requires a signature.
    pub fn requires_signature(&self) -> bool {
        self.signature.is_some()
    }

    /// Marks the mutation as committed.
    pub fn mark_committed(&mut self) {
        self.committed = true;
    }
}

// =============================================================================
// Integrity Check Result
// =============================================================================

/// Result of an integrity check.
#[derive(Debug, Clone)]
pub struct IntegrityCheckResult {
    /// Whether the check passed.
    pub passed: bool,
    /// Checksum valid.
    pub checksum_valid: bool,
    /// Signature valid.
    pub signature_valid: bool,
    /// Schema valid.
    pub schema_valid: bool,
    /// Policy valid.
    pub policy_valid: bool,
    /// Any error messages.
    pub errors: Vec<String>,
}

impl fmt::Display for IntegrityCheckResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "IntegrityCheck[passed={}, checksum={}, sig={}, schema={}, policy={}, errors={}]",
            self.passed,
            self.checksum_valid,
            self.signature_valid,
            self.schema_valid,
            self.policy_valid,
            self.errors.len()
        )
    }
}

// =============================================================================
// Integrity Checker
// =============================================================================

/// Performs pre-commit and post-commit integrity checks.
pub struct MutationIntegrityChecker {
    /// Checksum verifier.
    checksum_verifier: ChecksumVerifier,
    /// Pre-commit checks performed.
    pre_commit_checks: AtomicU64,
    /// Post-commit checks performed.
    post_commit_checks: AtomicU64,
    /// Failed checks.
    failed_checks: AtomicU64,
}

impl MutationIntegrityChecker {
    /// Creates a new integrity checker.
    pub fn new() -> Self {
        Self {
            checksum_verifier: ChecksumVerifier::fnv1a(),
            pre_commit_checks: AtomicU64::new(0),
            post_commit_checks: AtomicU64::new(0),
            failed_checks: AtomicU64::new(0),
        }
    }

    /// Performs a pre-commit check on a mutation.
    pub fn pre_commit_check(&self, mutation: &MutationRecord) -> Result<(), IntegrityError> {
        self.pre_commit_checks.fetch_add(1, Ordering::Relaxed);

        // Verify checksum if provided
        if let Some(ref checksum) = mutation.checksum {
            let data_bytes = mutation.data.to_bytes();
            self.checksum_verifier.verify(&data_bytes, checksum)?;
        }

        Ok(())
    }

    /// Performs a post-commit verification on a mutation.
    pub fn post_commit_verify(&self, mutation: &MutationRecord) -> Result<(), IntegrityError> {
        self.post_commit_checks.fetch_add(1, Ordering::Relaxed);

        if !mutation.committed {
            self.failed_checks.fetch_add(1, Ordering::Relaxed);
            return Err(IntegrityError::PostCommitFailed {
                reason: "Mutation not marked as committed".to_string(),
            });
        }

        // Verify checksum is still valid after commit
        if let Some(ref checksum) = mutation.checksum {
            let data_bytes = mutation.data.to_bytes();
            if self
                .checksum_verifier
                .verify(&data_bytes, checksum)
                .is_err()
            {
                self.failed_checks.fetch_add(1, Ordering::Relaxed);
                return Err(IntegrityError::PostCommitFailed {
                    reason: "Data changed after commit".to_string(),
                });
            }
        }

        Ok(())
    }

    /// Returns total pre-commit checks.
    pub fn total_pre_commit_checks(&self) -> u64 {
        self.pre_commit_checks.load(Ordering::Relaxed)
    }

    /// Returns total post-commit checks.
    pub fn total_post_commit_checks(&self) -> u64 {
        self.post_commit_checks.load(Ordering::Relaxed)
    }

    /// Returns total failed checks.
    pub fn total_failed_checks(&self) -> u64 {
        self.failed_checks.load(Ordering::Relaxed)
    }
}

impl Default for MutationIntegrityChecker {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Integrity Defense Stats
// =============================================================================

/// Statistics for the integrity defense system.
#[derive(Debug, Clone, Default)]
pub struct IntegrityStats {
    /// Total mutations validated.
    pub mutations_validated: u64,
    /// Total mutations rejected.
    pub mutations_rejected: u64,
    /// Total checksum mismatches.
    pub checksum_mismatches: u64,
    /// Total signature failures.
    pub signature_failures: u64,
    /// Total schema violations.
    pub schema_violations: u64,
    /// Total policy violations.
    pub policy_violations: u64,
}

impl fmt::Display for IntegrityStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "IntegrityStats[validated={}, rejected={}, checksum={}, sig={}, schema={}, policy={}]",
            self.mutations_validated,
            self.mutations_rejected,
            self.checksum_mismatches,
            self.signature_failures,
            self.schema_violations,
            self.policy_violations
        )
    }
}

// =============================================================================
// Integrity Defense
// =============================================================================

/// Main engine for ensuring data operation integrity.
pub struct IntegrityDefense {
    /// Checksum verifier.
    checksum_verifier: ChecksumVerifier,
    /// Signature verifier.
    signature_verifier: SignatureVerifier,
    /// Schema verifier.
    schema_verifier: SchemaVerifier,
    /// Policy verifier.
    policy_verifier: PolicyVerifier,
    /// Integrity checker (pre/post-commit).
    integrity_checker: MutationIntegrityChecker,
    /// Statistics.
    stats: Mutex<IntegrityStats>,
}

impl IntegrityDefense {
    /// Creates a new integrity defense system.
    pub fn new() -> Self {
        Self {
            checksum_verifier: ChecksumVerifier::fnv1a(),
            signature_verifier: SignatureVerifier::new(),
            schema_verifier: SchemaVerifier::new(),
            policy_verifier: PolicyVerifier::new(),
            integrity_checker: MutationIntegrityChecker::new(),
            stats: Mutex::new(IntegrityStats::default()),
        }
    }

    /// Creates with HMAC-based signatures.
    pub fn with_hmac(hmac_secret: String) -> Self {
        Self {
            checksum_verifier: ChecksumVerifier::fnv1a(),
            signature_verifier: SignatureVerifier::with_hmac(hmac_secret),
            schema_verifier: SchemaVerifier::new(),
            policy_verifier: PolicyVerifier::new(),
            integrity_checker: MutationIntegrityChecker::new(),
            stats: Mutex::new(IntegrityStats::default()),
        }
    }

    /// Validates a critical mutation through the full integrity pipeline.
    pub fn validate_critical_mutation(
        &self,
        mutation: &mut MutationRecord,
    ) -> Result<(), IntegrityError> {
        // 1. Input validation
        self.validate_input(mutation)?;

        // 2. Checksum verification
        self.verify_checksum(mutation)?;

        // 3. Signature verification
        self.verify_signature(mutation)?;

        // 4. Schema verification
        self.verify_schema(mutation)?;

        // 5. Policy verification
        self.verify_policy(mutation)?;

        // 6. Pre-commit check
        self.integrity_checker.pre_commit_check(mutation)?;

        // 7. Commit
        mutation.mark_committed();

        // 8. Post-commit verification
        self.integrity_checker.post_commit_verify(mutation)?;

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.mutations_validated += 1;
        }

        Ok(())
    }

    /// Validates input fields.
    fn validate_input(&self, mutation: &MutationRecord) -> Result<(), IntegrityError> {
        if mutation.id.is_empty() {
            return Err(IntegrityError::InputInvalid {
                field: "id".to_string(),
                message: "Mutation ID cannot be empty".to_string(),
            });
        }

        if mutation.mutator.is_empty() {
            return Err(IntegrityError::InputInvalid {
                field: "mutator".to_string(),
                message: "Mutator cannot be empty".to_string(),
            });
        }

        Ok(())
    }

    /// Verifies checksum.
    fn verify_checksum(&self, mutation: &MutationRecord) -> Result<(), IntegrityError> {
        if let Some(ref checksum) = mutation.checksum {
            let data_bytes = mutation.data.to_bytes();
            self.checksum_verifier
                .verify(&data_bytes, checksum)
                .map_err(|e| {
                    if let Ok(mut stats) = self.stats.lock() {
                        stats.checksum_mismatches += 1;
                    }
                    e
                })?;
        }
        Ok(())
    }

    /// Verifies signature.
    fn verify_signature(&self, mutation: &MutationRecord) -> Result<(), IntegrityError> {
        if let Some(ref signature) = mutation.signature {
            let data_bytes = mutation.data.to_bytes();
            self.signature_verifier
                .verify(&data_bytes, signature)
                .map_err(|e| {
                    if let Ok(mut stats) = self.stats.lock() {
                        stats.signature_failures += 1;
                    }
                    e
                })?;
        }
        Ok(())
    }

    /// Verifies schema.
    fn verify_schema(&self, mutation: &MutationRecord) -> Result<(), IntegrityError> {
        if let Some(ref schema_name) = mutation.schema_name {
            self.schema_verifier
                .validate(&mutation.data, schema_name)
                .map_err(|e| {
                    if let Ok(mut stats) = self.stats.lock() {
                        stats.schema_violations += 1;
                    }
                    e
                })?;
        }
        Ok(())
    }

    /// Verifies policy.
    fn verify_policy(&self, mutation: &MutationRecord) -> Result<(), IntegrityError> {
        if let Some(ref policy_id) = mutation.policy_id {
            self.policy_verifier
                .verify(&mutation.data, policy_id, &mutation.mutator)
                .map_err(|e| {
                    if let Ok(mut stats) = self.stats.lock() {
                        stats.policy_violations += 1;
                    }
                    e
                })?;
        }
        Ok(())
    }

    /// Returns the checksum verifier.
    pub fn checksum_verifier(&self) -> &ChecksumVerifier {
        &self.checksum_verifier
    }

    /// Returns the signature verifier.
    pub fn signature_verifier(&self) -> &SignatureVerifier {
        &self.signature_verifier
    }

    /// Returns the schema verifier.
    pub fn schema_verifier(&self) -> &SchemaVerifier {
        &self.schema_verifier
    }

    /// Returns the policy verifier.
    pub fn policy_verifier(&self) -> &PolicyVerifier {
        &self.policy_verifier
    }

    /// Returns the integrity checker.
    pub fn integrity_checker(&self) -> &MutationIntegrityChecker {
        &self.integrity_checker
    }

    /// Returns statistics.
    pub fn stats(&self) -> IntegrityStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Resets all state.
    pub fn reset(&self) {
        if let Ok(mut stats) = self.stats.lock() {
            *stats = IntegrityStats::default();
        }
    }
}

impl Default for IntegrityDefense {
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

    // --- ChecksumVerifier Tests ---

    #[test]
    fn test_checksum_basic() {
        let cv = ChecksumVerifier::fnv1a();
        let data = b"hello world";
        let checksum = cv.compute(data);
        assert!(cv.verify(data, &checksum).is_ok());
    }

    #[test]
    fn test_checksum_mismatch() {
        let cv = ChecksumVerifier::fnv1a();
        let data = b"hello world";
        let checksum = cv.compute(data);
        let corrupted = b"hello worlx";
        assert!(cv.verify(corrupted, &checksum).is_err());
    }

    #[test]
    fn test_checksum_different_algorithms() {
        let data = b"test data";
        let cv_crc = ChecksumVerifier::crc32();
        let cv_fnv = ChecksumVerifier::fnv1a();
        let cv_simple = ChecksumVerifier::new(HashAlgorithm::Simple);

        let c1 = cv_crc.compute(data);
        let c2 = cv_fnv.compute(data);
        let c3 = cv_simple.compute(data);

        // All should verify correctly
        assert!(cv_crc.verify(data, &c1).is_ok());
        assert!(cv_fnv.verify(data, &c2).is_ok());
        assert!(cv_simple.verify(data, &c3).is_ok());

        // Checksums should be different
        assert_ne!(c1.value, c2.value);
    }

    #[test]
    fn test_checksum_verify_match() {
        let cv = ChecksumVerifier::fnv1a();
        assert!(cv.verify_match(b"same", b"same"));
        assert!(!cv.verify_match(b"same", b"different"));
    }

    #[test]
    fn test_checksum_stats() {
        let cv = ChecksumVerifier::fnv1a();
        let data = b"test";
        let checksum = cv.compute(data);
        let _ = cv.verify(data, &checksum);
        let _ = cv.verify(b"different", &checksum);

        assert_eq!(cv.total_verifications(), 2);
        assert_eq!(cv.total_mismatches(), 1);
    }

    // --- SignatureVerifier Tests ---

    #[test]
    fn test_signature_hmac() {
        let sv = SignatureVerifier::with_hmac("secret".to_string());
        let data = b"important data";

        let sig = sv.sign_hmac(data).unwrap();
        assert!(sv.verify(data, &sig).is_ok());
    }

    #[test]
    fn test_signature_hmac_wrong_data() {
        let sv = SignatureVerifier::with_hmac("secret".to_string());
        let data = b"important data";
        let sig = sv.sign_hmac(data).unwrap();

        let tampered = b"tampered data";
        assert!(sv.verify(tampered, &sig).is_err());
    }

    #[test]
    fn test_signature_trusted_signer() {
        let sv = SignatureVerifier::new();
        sv.register_signer("alice", "key123");

        let data = b"signed data";
        let sig = sv.sign(data, "alice").unwrap();
        assert!(sv.verify(data, &sig).is_ok());
        assert!(sv.is_trusted("alice"));
        assert!(!sv.is_trusted("bob"));
    }

    #[test]
    fn test_signature_unknown_signer() {
        let sv = SignatureVerifier::new();
        let result = sv.sign(b"data", "unknown");
        assert!(result.is_err());
    }

    #[test]
    fn test_signature_hmac_no_secret() {
        let sv = SignatureVerifier::new();
        let result = sv.sign_hmac(b"data");
        assert!(result.is_err());
    }

    #[test]
    fn test_signature_stats() {
        let sv = SignatureVerifier::with_hmac("secret".to_string());
        let data = b"test";
        let sig = sv.sign_hmac(data).unwrap();
        let _ = sv.verify(data, &sig);
        let _ = sv.verify(b"wrong", &sig);

        assert_eq!(sv.total_verifications(), 2);
        assert_eq!(sv.total_failures(), 1);
    }

    // --- SchemaVerifier Tests ---

    #[test]
    fn test_schema_valid() {
        let sv = SchemaVerifier::new();
        sv.register(SchemaDefinition {
            name: "user".to_string(),
            required_fields: vec![("name".to_string(), FieldType::String)]
                .into_iter()
                .collect(),
            optional_fields: HashMap::new(),
            max_size_bytes: 1024,
            version: 1,
        });

        let mut record = DataRecord::new("u1");
        record.set_string("name", "Alice");

        assert!(sv.validate(&record, "user").is_ok());
    }

    #[test]
    fn test_schema_missing_required() {
        let sv = SchemaVerifier::new();
        sv.register(SchemaDefinition {
            name: "user".to_string(),
            required_fields: vec![("name".to_string(), FieldType::String)]
                .into_iter()
                .collect(),
            optional_fields: HashMap::new(),
            max_size_bytes: 1024,
            version: 1,
        });

        let record = DataRecord::new("u1");
        assert!(sv.validate(&record, "user").is_err());
    }

    #[test]
    fn test_schema_wrong_type() {
        let sv = SchemaVerifier::new();
        sv.register(SchemaDefinition {
            name: "user".to_string(),
            required_fields: vec![("age".to_string(), FieldType::Integer)]
                .into_iter()
                .collect(),
            optional_fields: HashMap::new(),
            max_size_bytes: 1024,
            version: 1,
        });

        let mut record = DataRecord::new("u1");
        record.set_string("age", "not a number");

        assert!(sv.validate(&record, "user").is_err());
    }

    #[test]
    fn test_schema_not_found() {
        let sv = SchemaVerifier::new();
        let record = DataRecord::new("u1");
        assert!(sv.validate(&record, "nonexistent").is_err());
    }

    #[test]
    fn test_schema_unknown_field() {
        let sv = SchemaVerifier::new();
        sv.register(SchemaDefinition {
            name: "user".to_string(),
            required_fields: HashMap::new(),
            optional_fields: HashMap::new(),
            max_size_bytes: 1024,
            version: 1,
        });

        let mut record = DataRecord::new("u1");
        record.set_string("unknown_field", "value");

        assert!(sv.validate(&record, "user").is_err());
    }

    #[test]
    fn test_schema_stats() {
        let sv = SchemaVerifier::new();
        sv.register(SchemaDefinition {
            name: "test".to_string(),
            required_fields: HashMap::new(),
            optional_fields: HashMap::new(),
            max_size_bytes: 1024,
            version: 1,
        });
        let record = DataRecord::new("r1");
        let _ = sv.validate(&record, "test");
        assert_eq!(sv.total_verifications(), 1);
    }

    // --- PolicyVerifier Tests ---

    #[test]
    fn test_policy_valid() {
        let pv = PolicyVerifier::new();
        pv.register(
            MutationPolicy::new("p1", "test policy").with_required_fields(vec!["name".to_string()]),
        );

        let mut record = DataRecord::new("r1");
        record.set_string("name", "Alice");

        assert!(pv.verify(&record, "p1", "alice").is_ok());
    }

    #[test]
    fn test_policy_missing_field() {
        let pv = PolicyVerifier::new();
        pv.register(
            MutationPolicy::new("p1", "test policy").with_required_fields(vec!["name".to_string()]),
        );

        let record = DataRecord::new("r1");
        assert!(pv.verify(&record, "p1", "alice").is_err());
    }

    #[test]
    fn test_policy_forbidden_value() {
        let pv = PolicyVerifier::new();
        pv.register(
            MutationPolicy::new("p1", "test policy")
                .with_forbidden("status", vec!["deleted".to_string()]),
        );

        let mut record = DataRecord::new("r1");
        record.set_string("status", "deleted");

        assert!(pv.verify(&record, "p1", "alice").is_err());
    }

    #[test]
    fn test_policy_unauthorized_mutator() {
        let pv = PolicyVerifier::new();
        pv.register(
            MutationPolicy::new("p1", "test policy")
                .with_allowed_mutators(vec!["admin".to_string()]),
        );

        let mut record = DataRecord::new("r1");
        record.set_string("name", "Alice");

        assert!(pv.verify(&record, "p1", "bob").is_err());
    }

    #[test]
    fn test_policy_not_found() {
        let pv = PolicyVerifier::new();
        let record = DataRecord::new("r1");
        assert!(pv.verify(&record, "nonexistent", "alice").is_err());
    }

    #[test]
    fn test_policy_stats() {
        let pv = PolicyVerifier::new();
        pv.register(MutationPolicy::new("p1", "test"));
        let record = DataRecord::new("r1");
        let _ = pv.verify(&record, "p1", "alice");
        assert_eq!(pv.total_verifications(), 1);
    }

    // --- DataRecord Tests ---

    #[test]
    fn test_data_record_basic() {
        let mut record = DataRecord::new("r1");
        record.set_string("name", "Alice");
        record.set_int("age", 30);
        record.set_bool("active", true);

        assert_eq!(record.fields.len(), 3);
        assert!(record.size_bytes() > 0);
    }

    #[test]
    fn test_data_record_to_bytes() {
        let mut record = DataRecord::new("r1");
        record.set_string("key", "value");
        let bytes = record.to_bytes();
        assert!(!bytes.is_empty());
    }

    // --- FieldValue Tests ---

    #[test]
    fn test_field_value_type_name() {
        assert_eq!(FieldValue::String("s".to_string()).type_name(), "String");
        assert_eq!(FieldValue::Integer(42).type_name(), "Integer");
        assert_eq!(FieldValue::Float(3.14).type_name(), "Float");
        assert_eq!(FieldValue::Boolean(true).type_name(), "Boolean");
    }

    #[test]
    fn test_field_value_matches_type() {
        assert!(FieldValue::String("s".to_string()).matches_type(FieldType::String));
        assert!(!FieldValue::String("s".to_string()).matches_type(FieldType::Integer));
        assert!(FieldValue::Integer(42).matches_type(FieldType::Integer));
    }

    // --- MutationRecord Tests ---

    #[test]
    fn test_mutation_record_basic() {
        let mut data = DataRecord::new("d1");
        data.set_string("name", "test");

        let mut mutation = MutationRecord::new("m1", data, "alice");
        assert!(!mutation.committed);

        mutation.mark_committed();
        assert!(mutation.committed);
    }

    #[test]
    fn test_mutation_record_builder() {
        let data = DataRecord::new("d1");
        let checksum = ChecksumVerifier::fnv1a().compute(b"test");

        let mutation = MutationRecord::new("m1", data, "alice")
            .with_checksum(checksum)
            .with_schema("user")
            .with_policy("p1");

        assert!(mutation.checksum.is_some());
        assert_eq!(mutation.schema_name, Some("user".to_string()));
        assert_eq!(mutation.policy_id, Some("p1".to_string()));
    }

    // --- IntegrityChecker Tests ---

    #[test]
    fn test_integrity_checker_pre_commit() {
        let ic = MutationIntegrityChecker::new();
        let data = DataRecord::new("d1");
        let mutation = MutationRecord::new("m1", data, "alice");

        assert!(ic.pre_commit_check(&mutation).is_ok());
        assert_eq!(ic.total_pre_commit_checks(), 1);
    }

    #[test]
    fn test_integrity_checker_post_commit() {
        let ic = MutationIntegrityChecker::new();
        let data = DataRecord::new("d1");
        let mut mutation = MutationRecord::new("m1", data, "alice");
        mutation.mark_committed();

        assert!(ic.post_commit_verify(&mutation).is_ok());
        assert_eq!(ic.total_post_commit_checks(), 1);
    }

    #[test]
    fn test_integrity_checker_post_commit_not_committed() {
        let ic = MutationIntegrityChecker::new();
        let data = DataRecord::new("d1");
        let mutation = MutationRecord::new("m1", data, "alice");

        assert!(ic.post_commit_verify(&mutation).is_err());
        assert_eq!(ic.total_failed_checks(), 1);
    }

    // --- IntegrityDefense Integration Tests ---

    #[test]
    fn test_defense_valid_mutation() {
        let defense = IntegrityDefense::new();
        let mut data = DataRecord::new("d1");
        data.set_string("name", "test");

        let mut mutation = MutationRecord::new("m1", data, "alice");
        assert!(defense.validate_critical_mutation(&mut mutation).is_ok());
        assert!(mutation.committed);

        let stats = defense.stats();
        assert_eq!(stats.mutations_validated, 1);
    }

    #[test]
    fn test_defense_with_checksum() {
        let defense = IntegrityDefense::new();
        let mut data = DataRecord::new("d1");
        data.set_string("name", "test");

        let checksum = defense.checksum_verifier().compute(&data.to_bytes());

        let mut mutation = MutationRecord::new("m1", data, "alice").with_checksum(checksum);

        assert!(defense.validate_critical_mutation(&mut mutation).is_ok());
    }

    #[test]
    fn test_defense_checksum_mismatch() {
        let defense = IntegrityDefense::new();
        let mut data = DataRecord::new("d1");
        data.set_string("name", "test");

        // Create wrong checksum
        let bad_checksum = Checksum::new(HashAlgorithm::FNV1a, "0000000000000000".to_string());

        let mut mutation = MutationRecord::new("m1", data, "alice").with_checksum(bad_checksum);

        assert!(defense.validate_critical_mutation(&mut mutation).is_err());
        let stats = defense.stats();
        assert_eq!(stats.checksum_mismatches, 1);
    }

    #[test]
    fn test_defense_with_signature() {
        let defense = IntegrityDefense::with_hmac("secret".to_string());
        defense.signature_verifier().register_signer("alice", "key");

        let mut data = DataRecord::new("d1");
        data.set_string("name", "test");

        let sig = defense
            .signature_verifier()
            .sign_hmac(&data.to_bytes())
            .unwrap();

        let mut mutation = MutationRecord::new("m1", data, "alice").with_signature(sig);

        assert!(defense.validate_critical_mutation(&mut mutation).is_ok());
    }

    #[test]
    fn test_defense_signature_invalid() {
        let defense = IntegrityDefense::with_hmac("secret".to_string());

        let mut data = DataRecord::new("d1");
        data.set_string("name", "test");

        // Sign with wrong secret
        let wrong_sv = SignatureVerifier::with_hmac("wrong".to_string());
        let sig = wrong_sv.sign_hmac(&data.to_bytes()).unwrap();

        let mut mutation = MutationRecord::new("m1", data, "alice").with_signature(sig);

        assert!(defense.validate_critical_mutation(&mut mutation).is_err());
        let stats = defense.stats();
        assert_eq!(stats.signature_failures, 1);
    }

    #[test]
    fn test_defense_with_schema() {
        let defense = IntegrityDefense::new();
        defense.schema_verifier().register(SchemaDefinition {
            name: "user".to_string(),
            required_fields: vec![("name".to_string(), FieldType::String)]
                .into_iter()
                .collect(),
            optional_fields: HashMap::new(),
            max_size_bytes: 1024,
            version: 1,
        });

        let mut data = DataRecord::new("d1");
        data.set_string("name", "Alice");

        let mut mutation = MutationRecord::new("m1", data, "alice").with_schema("user");

        assert!(defense.validate_critical_mutation(&mut mutation).is_ok());
    }

    #[test]
    fn test_defense_schema_violation() {
        let defense = IntegrityDefense::new();
        defense.schema_verifier().register(SchemaDefinition {
            name: "user".to_string(),
            required_fields: vec![("email".to_string(), FieldType::String)]
                .into_iter()
                .collect(),
            optional_fields: HashMap::new(),
            max_size_bytes: 1024,
            version: 1,
        });

        let mut data = DataRecord::new("d1");
        data.set_string("name", "Alice"); // missing required "email"

        let mut mutation = MutationRecord::new("m1", data, "alice").with_schema("user");

        assert!(defense.validate_critical_mutation(&mut mutation).is_err());
        let stats = defense.stats();
        assert_eq!(stats.schema_violations, 1);
    }

    #[test]
    fn test_defense_with_policy() {
        let defense = IntegrityDefense::new();
        defense.policy_verifier().register(
            MutationPolicy::new("p1", "test").with_required_fields(vec!["name".to_string()]),
        );

        let mut data = DataRecord::new("d1");
        data.set_string("name", "Alice");

        let mut mutation = MutationRecord::new("m1", data, "alice").with_policy("p1");

        assert!(defense.validate_critical_mutation(&mut mutation).is_ok());
    }

    #[test]
    fn test_defense_policy_violation() {
        let defense = IntegrityDefense::new();
        defense.policy_verifier().register(
            MutationPolicy::new("p1", "test").with_forbidden("status", vec!["deleted".to_string()]),
        );

        let mut data = DataRecord::new("d1");
        data.set_string("status", "deleted");

        let mut mutation = MutationRecord::new("m1", data, "alice").with_policy("p1");

        assert!(defense.validate_critical_mutation(&mut mutation).is_err());
        let stats = defense.stats();
        assert_eq!(stats.policy_violations, 1);
    }

    #[test]
    fn test_defense_empty_id() {
        let defense = IntegrityDefense::new();
        let data = DataRecord::new("d1");
        let mut mutation = MutationRecord::new("", data, "alice");

        assert!(defense.validate_critical_mutation(&mut mutation).is_err());
    }

    #[test]
    fn test_defense_empty_mutator() {
        let defense = IntegrityDefense::new();
        let data = DataRecord::new("d1");
        let mut mutation = MutationRecord::new("m1", data, "");

        assert!(defense.validate_critical_mutation(&mut mutation).is_err());
    }

    #[test]
    fn test_defense_full_pipeline() {
        let defense = IntegrityDefense::with_hmac("secret".to_string());
        defense.signature_verifier().register_signer("alice", "key");
        defense.schema_verifier().register(SchemaDefinition {
            name: "user".to_string(),
            required_fields: vec![
                ("name".to_string(), FieldType::String),
                ("email".to_string(), FieldType::String),
            ]
            .into_iter()
            .collect(),
            optional_fields: HashMap::new(),
            max_size_bytes: 1024,
            version: 1,
        });
        defense.policy_verifier().register(
            MutationPolicy::new("p1", "test")
                .with_required_fields(vec!["name".to_string(), "email".to_string()]),
        );

        let mut data = DataRecord::new("d1");
        data.set_string("name", "Alice");
        data.set_string("email", "alice@example.com");

        let checksum = defense.checksum_verifier().compute(&data.to_bytes());
        let sig = defense
            .signature_verifier()
            .sign_hmac(&data.to_bytes())
            .unwrap();

        let mut mutation = MutationRecord::new("m1", data, "alice")
            .with_checksum(checksum)
            .with_signature(sig)
            .with_schema("user")
            .with_policy("p1");

        assert!(defense.validate_critical_mutation(&mut mutation).is_ok());
        assert!(mutation.committed);

        let stats = defense.stats();
        assert_eq!(stats.mutations_validated, 1);
        assert_eq!(stats.mutations_rejected, 0);
    }

    #[test]
    fn test_defense_stats() {
        let defense = IntegrityDefense::new();
        let mut data = DataRecord::new("d1");
        data.set_string("name", "test");

        let mut mutation = MutationRecord::new("m1", data, "alice");
        let _ = defense.validate_critical_mutation(&mut mutation);

        let stats = defense.stats();
        assert_eq!(stats.mutations_validated, 1);
    }

    #[test]
    fn test_defense_reset() {
        let defense = IntegrityDefense::new();
        let mut data = DataRecord::new("d1");
        data.set_string("name", "test");

        let mut mutation = MutationRecord::new("m1", data, "alice");
        let _ = defense.validate_critical_mutation(&mut mutation);

        defense.reset();
        let stats = defense.stats();
        assert_eq!(stats.mutations_validated, 0);
    }

    #[test]
    fn test_defense_default() {
        let defense = IntegrityDefense::default();
        let mut data = DataRecord::new("d1");
        data.set_string("name", "test");

        let mut mutation = MutationRecord::new("m1", data, "alice");
        assert!(defense.validate_critical_mutation(&mut mutation).is_ok());
    }

    // --- Display tests ---

    #[test]
    fn test_checksum_display() {
        let c = Checksum::new(HashAlgorithm::FNV1a, "0123456789abcdef".to_string());
        let display = format!("{}", c);
        assert!(display.contains("FNV1a"));
    }

    #[test]
    fn test_signature_display() {
        let sig = Signature {
            signer: "alice".to_string(),
            algorithm: "HMAC".to_string(),
            value: "0123456789abcdef".to_string(),
            created_at: Instant::now(),
        };
        let display = format!("{}", sig);
        assert!(display.contains("alice"));
    }

    #[test]
    fn test_integrity_check_result_display() {
        let result = IntegrityCheckResult {
            passed: true,
            checksum_valid: true,
            signature_valid: true,
            schema_valid: true,
            policy_valid: true,
            errors: vec![],
        };
        let display = format!("{}", result);
        assert!(display.contains("passed=true"));
    }

    #[test]
    fn test_integrity_stats_display() {
        let stats = IntegrityStats::default();
        let display = format!("{}", stats);
        assert!(display.contains("validated=0"));
    }

    #[test]
    fn test_integrity_error_display() {
        let err = IntegrityError::ChecksumMismatch {
            expected: "abc".to_string(),
            actual: "def".to_string(),
        };
        assert!(format!("{}", err).contains("abc"));
    }

    #[test]
    fn test_mutation_policy_builder() {
        let policy = MutationPolicy::new("p1", "test")
            .with_required_fields(vec!["a".to_string()])
            .with_forbidden("b", vec!["x".to_string()])
            .with_max_size(1024)
            .requires_signature(true)
            .with_allowed_mutators(vec!["admin".to_string()]);

        assert_eq!(policy.id, "p1");
        assert!(policy.requires_signature);
        assert_eq!(policy.max_size_bytes, 1024);
    }
}
