//! Public interfaces for every Proxicord engine (blueprint §9 / §10, §25.3 R1).
//!
//! Components communicate only through these traits; implementations live in
//! `crate::engines`. This keeps ownership unambiguous and dependencies acyclic
//! (blueprint §25).

use crate::core::types::*;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Configuration Engine (blueprint §24.2)
// ---------------------------------------------------------------------------

pub trait ConfigEngine {
    type Config;
    type Error;

    fn load(&mut self, path: Option<&str>) -> Result<Self::Config, Self::Error>;
    fn get(&self, key: &str) -> Option<String>;
    fn set(&mut self, key: &str, value: String) -> Result<(), Self::Error>;
    fn reload(&mut self) -> Result<(), Self::Error>;
}

// ---------------------------------------------------------------------------
// Observability Engine (blueprint §29.2)
// ---------------------------------------------------------------------------

pub trait Observability {
    type Error;

    fn record_metric(&self, name: &str, value: f64) -> Result<(), Self::Error>;
    fn record_event(&self, name: &str, detail: &str) -> Result<(), Self::Error>;
    fn start_trace(&self, query_id: u64) -> Trace;
    fn finish_trace(&self, trace: Trace) -> Result<(), Self::Error>;
    fn snapshot(&self) -> MetricsSnapshot;
}

/// A lightweight trace handle (blueprint §29.2).
#[derive(Debug, Clone)]
pub struct Trace {
    pub query_id: u64,
    pub started_at: std::time::Instant,
    pub stages_us: Vec<(String, u64)>,
}

/// Immutable metrics snapshot.
#[derive(Debug, Clone, Default)]
pub struct MetricsSnapshot {
    pub counters: Vec<(String, u64)>,
    pub gauges: Vec<(String, f64)>,
    pub histogram: Vec<(String, Vec<u64>, u64)>, // (name, buckets, count)
    pub events: Vec<(String, String, String)>,
}

// ---------------------------------------------------------------------------
// Memory Engine (blueprint §19.2)
// ---------------------------------------------------------------------------

pub trait MemoryManager {
    type Error;

    fn allocate(&mut self, bytes: usize) -> Result<Vec<u8>, Self::Error>;
    fn stats(&self) -> MemoryStats;
}

/// Memory accounting snapshot.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryStats {
    pub allocated_bytes: u64,
    pub cache_entries: u64,
    pub cache_bytes: u64,
    pub evictions: u64,
    pub hits: u64,
    pub misses: u64,
}

// ---------------------------------------------------------------------------
// Quantization Engine (blueprint §16.1, §16.3)
// ---------------------------------------------------------------------------

pub trait DynamicQuantizer {
    type Error;

    /// Per-dimension importance analysis of a training set.
    fn analyze_dimensions(&mut self, vectors: &[f32], dim: usize, n: usize) -> DimensionAnalysis;
    /// Allocate bits per subquantizer given an analysis, a total code-bytes
    /// budget, and the vector count `n`.
    fn allocate_bits(
        &self,
        analysis: &DimensionAnalysis,
        code_bytes_budget: usize,
        n: usize,
    ) -> Vec<usize>;
    /// Train codebooks for the given bit allocation.
    fn train_codebooks(
        &mut self,
        residuals: &[f32],
        dim: usize,
        n: usize,
        bits: &[usize],
    ) -> Result<(), Self::Error>;
    /// Encode one vector (residual already subtracted) into a code.
    fn encode(&self, residual: &[f32], out: &mut [u8]) -> Result<(), Self::Error>;
    /// Reconstruct an approximate vector from a code.
    fn decode(&self, code: &[u8]) -> Result<Vec<f32>, Self::Error>;
}

/// Result of dimension importance analysis (blueprint §16.3).
#[derive(Debug, Clone)]
pub struct DimensionAnalysis {
    pub dim: usize,
    /// Variance per dimension.
    pub variance: Vec<f32>,
    /// Suggested bits per dimension (unused when group-based).
    pub bits_per_dim: Vec<u8>,
}

// ---------------------------------------------------------------------------
// Index Manager (blueprint §9.2.2)
// ---------------------------------------------------------------------------

pub trait IndexManager {
    type Error;

    fn build(&mut self, dataset: &VectorSet) -> Result<BuildResult, Self::Error>;
    fn certify(&self) -> Result<CertificationResult, Self::Error>;
    fn publish(&mut self) -> Result<(), Self::Error>;
    fn get_active(&self) -> Option<&dyn SearchableIndex>;
    fn get_shadow(&self) -> Option<&ShadowBuffer>;
    fn merge_shadow(&mut self) -> Result<(), Self::Error>;
}

/// A read-only, concurrent-searchable index.
pub trait SearchableIndex: Send + Sync {
    fn dim(&self) -> usize;
    fn num_vectors(&self) -> usize;
    fn nlist(&self) -> usize;
    fn index_bytes(&self) -> usize;
    /// True when the stored codes are residual-encoded (per-list LUT scoring).
    fn residual_encoded(&self) -> bool;
    /// Storage size of the compressed rerank store in bytes.
    fn rerank_store_bytes(&self) -> usize;
}

/// Result of an index build.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildResult {
    pub version: IndexVersion,
    pub n: usize,
    pub dim: usize,
    pub nlist: usize,
    pub build_ms: f64,
    pub index_bytes: usize,
    pub empty_lists: usize,
}

/// Result of a certification run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertificationResult {
    pub passed: bool,
    pub recall10: f64,
    pub index_bytes: usize,
    pub max_index_bytes: usize,
    pub deterministic: bool,
    pub reasons: Vec<String>,
}

/// Shadow buffer holding active updates (blueprint §13.1 stage 4).
#[derive(Debug, Clone, Default)]
pub struct ShadowBuffer {
    pub added: Vec<f32>,
    pub dim: usize,
    pub added_ids: Vec<u32>,
    pub next_id: u32,
}

impl ShadowBuffer {
    pub fn len(&self) -> usize {
        self.added_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.added_ids.is_empty()
    }

    pub fn push(&mut self, vector: Vec<f32>, id: u32) {
        debug_assert!(self.dim == 0 || vector.len() == self.dim);
        if self.dim == 0 {
            self.dim = vector.len();
        }
        self.added.extend_from_slice(&vector);
        self.added_ids.push(id);
        if id >= self.next_id {
            self.next_id = id.saturating_add(1);
        }
    }
}

// ---------------------------------------------------------------------------
// Retrieval Engine (blueprint §9.2.3)
// ---------------------------------------------------------------------------

pub trait RetrievalEngine {
    type Error;

    fn search(
        &self,
        query: &[f32],
        k: usize,
        budget: &PathBudget,
    ) -> Result<(CandidateSet, SearchStats), Self::Error>;
    fn exact_search(&self, query: &[f32], k: usize) -> Result<Vec<Candidate>, Self::Error>;
}

// ---------------------------------------------------------------------------
// Routing Engine (blueprint §9.2.1 / §18)
// ---------------------------------------------------------------------------

pub trait QueryRouter {
    type Error;

    fn analyze(&self, query: &[f32]) -> Result<Analysis, Self::Error>;
    fn select_path(&self, analysis: Analysis) -> ExecutionPath;
    fn enforce_policy(&self, path: ExecutionPath) -> Result<ExecutionPath, Self::Error>;
}

// ---------------------------------------------------------------------------
// Storage Engine (blueprint §14.2)
// ---------------------------------------------------------------------------

pub trait Storage {
    type Error;

    fn save_index(&mut self, index: &dyn IndexSerializable) -> Result<(), Self::Error>;
    fn load_index(&mut self) -> Result<Box<dyn IndexSerializable>, Self::Error>;
    fn save_shadow(&mut self, shadow: &ShadowBuffer) -> Result<(), Self::Error>;
    fn load_shadow(&mut self) -> Result<ShadowBuffer, Self::Error>;
}

/// Marker for indices the storage engine can persist.
pub trait IndexSerializable: SearchableIndex {
    fn save_bytes(&self) -> Result<Vec<u8>, String>;
    fn load_bytes(bytes: &[u8]) -> Result<Self, String>
    where
        Self: Sized;
}

// ---------------------------------------------------------------------------
// Pipeline (blueprint §17.2 / §17.3)
// ---------------------------------------------------------------------------

pub trait Pipeline {
    fn execute(&self, query: &[f32], budget: &PathBudget) -> Result<CandidateSet, PipelineError>;
    fn stages(&self) -> Vec<String>;
}

pub trait Stage {
    fn process(&self, candidates: CandidateSet) -> CandidateSet;
    fn name(&self) -> &'static str;
}

#[derive(Debug)]
pub enum PipelineError {
    EmptyCandidates,
    StageFailed(String),
    Timeout,
}

impl std::fmt::Display for PipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PipelineError::EmptyCandidates => write!(f, "pipeline produced no candidates"),
            PipelineError::StageFailed(s) => write!(f, "stage failed: {s}"),
            PipelineError::Timeout => write!(f, "pipeline exceeded time budget"),
        }
    }
}

impl std::error::Error for PipelineError {}

// ---------------------------------------------------------------------------
// Safety Guard (blueprint §22.2)
// ---------------------------------------------------------------------------

pub trait SafetyGuard {
    type Error;

    fn evaluate(&self, query: &[f32]) -> SafetyAssessment;
    fn should_fallback(&self, query: &[f32]) -> bool;
}

// ---------------------------------------------------------------------------
// Scheduler + Worker (blueprint §15.3 / §15.4 / §21.3)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QueryId(pub u64);

#[derive(Debug, Clone)]
pub enum SchedulerError {
    QueueFull,
    NotFound(QueryId),
    WorkerFailed(String),
    Shutdown,
}

impl std::fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SchedulerError::QueueFull => write!(f, "scheduler queue full"),
            SchedulerError::NotFound(id) => write!(f, "query {id:?} not found"),
            SchedulerError::WorkerFailed(s) => write!(f, "worker failed: {s}"),
            SchedulerError::Shutdown => write!(f, "scheduler is shutting down"),
        }
    }
}

impl std::error::Error for SchedulerError {}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SchedulerStats {
    pub submitted: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failed: u64,
    pub queue_depth: usize,
    pub active_workers: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerStatus {
    Idle,
    Busy,
    Stopped,
}

// ---------------------------------------------------------------------------
// Hardware detection (blueprint §28.2)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimdLevel {
    Avx512,
    Avx2,
    Avx,
    Sse42,
    Neon,
    Scalar,
}

impl SimdLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            SimdLevel::Avx512 => "avx512",
            SimdLevel::Avx2 => "avx2",
            SimdLevel::Avx => "avx",
            SimdLevel::Sse42 => "sse42",
            SimdLevel::Neon => "neon",
            SimdLevel::Scalar => "scalar",
        }
    }
}

pub trait HardwareDetector {
    fn detect_simd(&self) -> SimdLevel;
    fn detect_cores(&self) -> usize;
    fn detect_memory_mb(&self) -> u64;
}
