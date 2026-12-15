//! Public API facade (blueprint §8.1 `api/`).
//!
//! `ProxicordEngine` wires every engine together into one composable surface:
//! build -> certify -> publish, search (predictive routing), exact fallback,
//! shadow updates, storage, validation, benchmarking, and observability.

use crate::core::interfaces::BuildResult;
use crate::core::interfaces::{IndexManager, MetricsSnapshot, Observability};
use crate::core::types::{ExecutionPath, IndexVersion, Query, SearchResult, VectorSet};
use crate::engines::benchmark::GateRunner;
use crate::engines::config::L2Config;
use crate::engines::execution::ExecutionEngine;
use crate::engines::index::IndexManagerImpl;
use crate::engines::memory::MemoryEngine;
use crate::engines::observability::ObservabilityEngine;
use crate::engines::retrieval::RetrievalEngine;
use crate::engines::routing::RoutingEngine;
use crate::engines::storage::StorageEngine;
use crate::engines::validation::ValidationEngine;
use crate::runtime::scheduler::Scheduler;
use crate::runtime::{BackendKind, Runtime};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

pub struct ProxicordEngine {
    pub config: L2Config,
    pub observability: ObservabilityEngine,
    pub memory: MemoryEngine,
    pub routing: RoutingEngine,
    pub retrieval: RetrievalEngine,
    pub execution: ExecutionEngine,
    pub validation: ValidationEngine,
    pub storage: StorageEngine,
    pub scheduler: Scheduler,
    /// Universal compute runtime: automatic hardware discovery, backend
    /// registration, calibration lookup, and the cached execution plan.
    /// Initialized automatically by `new` — no backend configuration is
    /// required (or expected) from the API caller.
    pub runtime: Runtime,
    /// Index state (active index + shadow + hard-purge tombstones). Behind an
    /// `RwLock` so concurrent searches share the read path while orchestration
    /// writes (build / add / merge / delete / load) take the write path. This
    /// also lets the BMP interface serve write operations through `&self`.
    index_mgr: RwLock<IndexManagerImpl>,
    /// Logical namespace this engine instance serves ("default" unless
    /// created with [`ProxicordEngine::with_namespace`]). Namespace isolation
    /// is enforced at the BMP interface (`namespace_id`) and at the storage
    /// layer (per-namespace default index paths).
    namespace: String,
    next_query_id: AtomicU64,
    pub version: IndexVersion,
}

impl ProxicordEngine {
    pub fn new(config: L2Config) -> Self {
        // Retrieval mode (audit contract; RA-001): the process mode
        // (`L2_MODE` / `init_mode`) is the preset BASE for every engine built
        // in this process — engine-wide, not a profiler-only preset. The mode
        // applies FIRST (it is the base; the hardware auto-tune below and any
        // caller-set budgets stay overrides on top of it). Floor-raising
        // only, and Production applies nothing, so the default path is
        // byte-identical. Library consumers resolve LENIENTLY (warning +
        // Production on an unknown name — a bad env var must not panic a
        // host process; process drivers validate strictly at startup).
        let mut config = config;
        let mode = crate::pipeline::policies::apply_process_mode(&mut config);
        if mode != crate::pipeline::policies::RetrievalMode::Production {
            println!("[engine] retrieval mode: {}", mode.as_str());
        }
        // Hardware-aware auto-tuning: adjust nprobe/rerank for detected CPU tier.
        // Only applies when config values are at defaults (not user-overridden).
        if config.paths.balanced_nprobe == 144 && config.paths.balanced_rerank == 1200 {
            let caps = crate::runtime::hardware::HardwareDiscovery::detect();
            let (tuned_nprobe, tuned_rerank) =
                crate::runtime::planner::hardware_tuned_params(&caps);
            if tuned_nprobe != 144 || tuned_rerank != 1200 {
                config.paths.balanced_nprobe = tuned_nprobe;
                config.paths.balanced_rerank = tuned_rerank;
                // Also update safety path proportionally
                config.paths.safety_nprobe = (tuned_nprobe as f64 * 3.5) as usize;
                config.paths.safety_rerank = (tuned_rerank as f64 * 1.7) as usize;
            }
        }
        let retrieval = RetrievalEngine::new(config.pipeline.clone());
        let execution = ExecutionEngine::new(retrieval.clone(), config.clone());
        let scheduler =
            Scheduler::new(config.runtime.workers.max(1), config.runtime.queue_capacity);
        let engine = Self {
            observability: ObservabilityEngine::new(),
            memory: MemoryEngine::new(256 * 1024 * 1024),
            routing: RoutingEngine::new(config.routing.clone()),
            retrieval,
            execution,
            validation: ValidationEngine,
            storage: StorageEngine::new(config.storage.clone()),
            scheduler,
            runtime: Runtime::auto(&config),
            index_mgr: RwLock::new(IndexManagerImpl::new(config.clone())),
            namespace: "default".to_string(),
            next_query_id: AtomicU64::new(1),
            config,
            // Index-schema version. 2.1 = the write path: hard-purge
            // tombstones (checksummed `<index>.tomb` sidecar) + namespace-
            // aware storage paths. The on-disk index FORMAT_VERSION itself is
            // unchanged — 2.0-era index files still load as-is (missing
            // sidecar = no deletions).
            version: IndexVersion::new(2, 1, 0),
        };
        // One Decision event per engine construction: the real planner output
        // (backend + reason), never a UI-written explanation.
        crate::events::emit(crate::events::Event::Decision {
            subject: "backend".into(),
            selected: engine.runtime.plan.backend.as_str().to_string(),
            reason: Some(format!(
                "{}: {}",
                engine.runtime.plan.reason.as_str(),
                engine.runtime.plan.note
            )),
        });
        engine
    }

    /// Create an engine serving the given logical namespace. Each namespace
    /// is a fully isolated engine instance (separate index, shadow, tombstones)
    /// with its own default storage path (`<index_path>.<namespace>`), so
    /// personal / work / project scopes never collide on disk or in results.
    pub fn with_namespace(config: L2Config, namespace: impl Into<String>) -> Self {
        let mut engine = Self::new(config);
        engine.namespace = namespace.into();
        engine
    }

    /// The namespace this engine instance serves.
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// Diagnostic constructor: force a specific execution backend (CPU,
    /// CUDA, Intel, AMD, hybrid) for benchmarking / testing / reproducibility.
    /// Normal production code should use `new` — the runtime auto-selects.
    /// A non-CPU override that is unavailable or fails transparently falls
    /// back to the golden CPU path per query.
    pub fn with_backend(config: L2Config, backend: BackendKind) -> Self {
        let mut engine = Self::new(config);
        engine.runtime = Runtime::with_backend(&engine.config, backend);
        engine
    }

    /// The universal runtime (capabilities, backend registry, plan).
    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// Build an engine around an ALREADY-BUILT index (used by the correctness
    /// campaign: build once, then run every backend against the identical
    /// index). The engine's own build path is untouched.
    pub fn from_index(engine: Self, index: crate::engines::index::IvfIndex) -> Self {
        engine
            .index_mgr
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .replace_active(index);
        engine
    }

    // ------------------------------------------------------------------
    // Index lifecycle
    // ------------------------------------------------------------------

    /// Build and publish an index with caller-supplied stable public IDs.
    pub fn build_with_ids(
        &mut self,
        vectors: Vec<f32>,
        ids: &[u32],
        dim: usize,
    ) -> Result<BuildResult, String> {
        let _op = crate::events::OperationGuard::begin(
            crate::events::OperationId::Build,
            Some(format!(
                "{} vectors x {} dims",
                vectors.len() / dim.max(1),
                dim
            )),
        );
        let mut mgr = self.index_mgr.write().unwrap_or_else(|e| e.into_inner());
        let rerank_precision = self.config.quant_rerank_precision();
        let index = crate::engines::index::IvfIndex::build_with_ids(
            &vectors,
            dim,
            ids,
            &self.config,
            rerank_precision,
        )
        .map_err(|e| e.to_string())?;
        let n = index.n;
        let result = BuildResult {
            version: crate::core::types::IndexVersion::new(2, 1, mgr.version()),
            n,
            dim: index.dim,
            nlist: index.nlist,
            build_ms: index.build_ms(),
            index_bytes: index.ann_index_bytes(),
            empty_lists: index
                .list_offsets()
                .windows(2)
                .filter(|w| w[0] == w[1])
                .count(),
        };
        mgr.replace_active(index);
        drop(mgr);
        self.observability.incr("index_builds", 1);
        self.observability
            .gauge("index_bytes", result.index_bytes as f64);
        emit_build_metrics(&result);
        _op.succeed();
        Ok(result)
    }

    /// Train and publish an index over row-major `vectors` (`n * dim` f32s).
    pub fn build(&mut self, vectors: Vec<f32>, dim: usize) -> Result<BuildResult, String> {
        // Validate before constructing a VectorSet: VectorSet assumes the buffer
        // is divisible by dim, so an unvalidated build would trip its debug
        // invariant (and silently mis-shape the index in release).
        if dim == 0 {
            return Err("dim must be positive".to_string());
        }
        if vectors.is_empty() {
            return Err("empty dataset".to_string());
        }
        if !vectors.len().is_multiple_of(dim) {
            return Err(format!(
                "vector buffer length {} is not divisible by dim {dim}",
                vectors.len()
            ));
        }
        if vectors.iter().any(|v| !v.is_finite()) {
            return Err("vector batch contains non-finite values".to_string());
        }
        if vectors.len() / dim > u32::MAX as usize {
            return Err("vector count exceeds u32 row-ID capacity".to_string());
        }
        let n = vectors.len() / dim;
        let _op = crate::events::OperationGuard::begin(
            crate::events::OperationId::Build,
            Some(format!("{n} vectors x {dim} dims")),
        );
        let dataset = VectorSet::new(vectors, dim);
        let result = self
            .index_mgr
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .build(&dataset)
            .map_err(|e| e.to_string())?;
        self.observability.incr("index_builds", 1);
        self.observability
            .gauge("index_bytes", result.index_bytes as f64);
        emit_build_metrics(&result);
        _op.succeed();
        Ok(result)
    }

    pub fn has_index(&self) -> bool {
        self.index_mgr
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .active()
            .is_some()
    }

    pub fn index_info(&self) -> Option<IndexInfo> {
        let mgr = self.index_mgr.read().unwrap_or_else(|e| e.into_inner());
        mgr.active().map(|i| IndexInfo {
            n: i.n,
            dim: i.dim,
            ann_bytes: i.ann_index_bytes(),
            rerank_bytes: i.rerank_store_bytes(),
        })
    }

    /// Deep-clone the active index (correctness-campaign path: build once,
    /// share the identical index across backend engines).
    pub fn clone_index(&self) -> Option<crate::engines::index::IvfIndex> {
        self.index_mgr
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .active()
            .cloned()
    }

    /// Row `id` of the exact rerank store (query-vector helper).
    pub fn row_f32(&self, id: u32) -> Option<Vec<f32>> {
        let mgr = self.index_mgr.read().unwrap_or_else(|e| e.into_inner());
        mgr.active().and_then(|i| i.row_f32_for_id(id))
    }

    // ------------------------------------------------------------------
    // Search
    // ------------------------------------------------------------------

    /// Search with predictive routing (blueprint §18).
    pub fn search(&self, vector: &[f32], k: usize) -> Result<SearchResult, String> {
        self.search_inner(vector, k, None)
    }

    /// Search on a specific path.
    pub fn search_path(
        &self,
        vector: &[f32],
        k: usize,
        path: ExecutionPath,
    ) -> Result<SearchResult, String> {
        self.search_inner(vector, k, Some(path))
    }

    /// Exhaustive search (safety path, recall 1.000 by construction).
    /// Hard-purged ids are never returned.
    pub fn exact_search(&self, vector: &[f32], k: usize) -> Result<SearchResult, String> {
        let mgr = self.index_mgr.read().unwrap_or_else(|e| e.into_inner());
        let index = mgr.active().ok_or("no index built")?;
        // L2-003: this entry point scores `query[d]` for d in 0..dim with no
        // lane-level gate of its own — reject a mismatched query here.
        if vector.len() != index.dim {
            return Err(format!(
                "query dim {} != index dim {}",
                vector.len(),
                index.dim
            ));
        }
        // L2-004: same non-finite contract as `search` (exact scoring orders
        // NaN distances arbitrarily — that is a misleading result, not a
        // result).
        if vector.iter().any(|v| !v.is_finite()) {
            return Err("query contains non-finite values (NaN/Inf)".to_string());
        }
        let deleted = mgr.tombstones();
        // Filter hard-purged ids BEFORE top-k selection so k live vectors are
        // returned.
        let mut hits: Vec<(u32, f32)> = index
            .exact_search_all(vector)
            .into_iter()
            .filter(|(id, _)| !deleted.contains(id))
            .collect();
        hits.truncate(k);
        let mut stats = crate::core::types::SearchStats {
            path: "safety".to_string(),
            candidates_scored: index.n,
            scanned_vectors: index.n,
            fallback_used: true,
            ..Default::default()
        };
        stats.stage_times_us.push(("exact".to_string(), 0));
        Ok(SearchResult {
            query_id: 0,
            hits: hits
                .into_iter()
                .map(|(id, distance)| crate::core::types::Candidate { id, distance })
                .collect(),
            stats,
        })
    }

    fn search_inner(
        &self,
        vector: &[f32],
        k: usize,
        path_override: Option<ExecutionPath>,
    ) -> Result<SearchResult, String> {
        let mgr = self.index_mgr.read().unwrap_or_else(|e| e.into_inner());
        let index = mgr.active().ok_or("no index built: run build first")?;
        // L2-003/L2-004 (2026-10-16 audit): the API boundary owns the input
        // contract for BOTH dispatch lanes (CPU golden path and GPU backends).
        // Before these gates: a short query panicked in release (slice OOB in
        // fill_adc_lut on the GPU-first dispatch, before the CPU lane's own
        // dim check could run), and lane semantics diverged for k=0 (CPU 0
        // hits vs GPU `k.max(1)` 1 hit) and non-finite values (CPU safety
        // fallback returned NaN-distance hits; GPU returned 0 hits).
        if vector.len() != index.dim {
            return Err(format!(
                "query dim {} != index dim {}",
                vector.len(),
                index.dim
            ));
        }
        if vector.iter().any(|v| !v.is_finite()) {
            return Err("query contains non-finite values (NaN/Inf)".to_string());
        }
        if k == 0 {
            // Lane-independent contract: k=0 is a valid request with an empty
            // answer, not an error and never a single surprise hit.
            return Ok(SearchResult {
                query_id: self.next_query_id.fetch_add(1, Ordering::Relaxed),
                hits: Vec::new(),
                stats: crate::core::types::SearchStats {
                    path: "empty_k0".to_string(),
                    ..Default::default()
                },
            });
        }
        let trace = self
            .observability
            .start_trace(self.next_query_id.load(Ordering::Relaxed));
        let query = Query::new(trace.query_id, vector.to_vec(), k);
        // Universal runtime dispatch: one enum match on the cached plan. The
        // CPU arm is byte-for-byte the pre-runtime golden path (same
        // `ExecutionEngine::execute`); non-CPU arms delegate to the backend
        // and transparently fall back to CPU when it fails or is unavailable.
        let plan = self.runtime.plan.clone();
        let cpu_work = || {
            self.execution
                .execute(index, &self.routing, &query, path_override)
        };
        let result = match plan.backend {
            BackendKind::Cpu => cpu_work(),
            kind => match self.runtime.backend(kind) {
                Some(b) if b.status().available => {
                    // Real-acceleration hook: the backend executes the query
                    // on its own kernels. `Ok(None)` means "not accelerated
                    // for this configuration" — run the golden CPU path
                    // transparently (no event, it is a normal decision).
                    let ctx = crate::runtime::backend::GpuSearchContext {
                        index,
                        query: vector,
                        k,
                        query_id: query.id,
                        config: &self.config,
                        path_override,
                    };
                    match b.accelerated_search(&ctx) {
                        Ok(Some(r)) => Ok(r),
                        Ok(None) => cpu_work(),
                        Err(e) => {
                            self.observability.record_event(
                                "runtime.fallback",
                                &format!("{kind} backend failed: {e}"),
                            );
                            cpu_work()
                        }
                    }
                }
                _ => {
                    let reason = match self.runtime.backend(kind) {
                        Some(b) => b
                            .status()
                            .reason
                            .clone()
                            .unwrap_or_else(|| "no reason given".into()),
                        None => "backend not registered on this machine".into(),
                    };
                    self.observability.record_event(
                        "runtime.fallback",
                        &format!("{kind} backend unavailable: {reason}"),
                    );
                    cpu_work()
                }
            },
        };
        let result = result?;
        self.observability.finish_trace(trace).ok();
        // Hard-purged ids never surface in results.
        let mut result = result;
        let deleted = mgr.tombstones();
        if !deleted.is_empty() {
            result.hits.retain(|h| !deleted.contains(&h.id));
        }
        Ok(result)
    }

    // ------------------------------------------------------------------
    // Updates (shadow buffer, blueprint §13.1 stage 4)
    // ------------------------------------------------------------------

    pub fn add_vectors(&self, vectors: &[f32], dim: usize) -> Result<(), String> {
        self.index_mgr
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .add_vectors(vectors, dim)
            .map_err(|e| e.to_string())
    }

    /// Add vectors with EXPLICIT shadow ids — the caller controls id space so
    /// external key maps (vector_id → memory) always align with index rows.
    /// Required for correct multi-vector (chunked) documents.
    pub fn add_vectors_with_ids(
        &self,
        vectors: &[f32],
        ids: &[u32],
        dim: usize,
    ) -> Result<(), String> {
        let _op = crate::events::OperationGuard::begin(
            crate::events::OperationId::Add,
            Some(format!("{} vector(s)", ids.len())),
        );
        if ids.len() != vectors.len() / dim.max(1) {
            return Err(format!(
                "add_vectors_with_ids: {} ids do not match {} vectors of dim {}",
                ids.len(),
                vectors.len() / dim.max(1),
                dim
            ));
        }
        let mut mgr = self.index_mgr.write().unwrap_or_else(|e| e.into_inner());
        mgr.add_vectors_with_ids(vectors, ids, dim)
            .map_err(|e| e.to_string())?;
        // F-CL-3 (2026-11-19): the emit below MUST NOT run under the write
        // guard. `self.shadow_len()` re-acquires the same non-reentrant
        // `index_mgr` RwLock as a reader, so evaluating it while `mgr` is
        // alive self-deadlocked every successful with-ids add (and wedged all
        // readers behind the held write guard). Capture the honest post-add
        // count FROM the manager while the guard is held, drop the guard, and
        // only then emit — the same guard-before-emit discipline
        // `remove_vectors`/`merge_shadow`/`load_index` already follow.
        let shadow = mgr.get_shadow().map(|s| s.len()).unwrap_or(0);
        drop(mgr);
        crate::events::emit(crate::events::Event::Metric {
            name: "shadow_vectors".into(),
            value: shadow as f64,
            unit: crate::events::Unit::Vectors,
            kind: crate::events::MetricKind::Measured,
        });
        _op.succeed();
        Ok(())
    }

    /// Hard-purge vectors by id (right-to-be-forgotten / BMP DELETE_NODE).
    /// Deleted ids never resurface in search or exact search; tombstones are
    /// persisted with `save_index` (sidecar `<path>.tomb`) and honored on load.
    pub fn remove_vectors(&self, ids: &[u32]) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        let _op = crate::events::OperationGuard::begin(
            crate::events::OperationId::Delete,
            Some(format!("{} id(s) requested", ids.len())),
        );
        let actual;
        {
            let mut mgr = self.index_mgr.write().unwrap_or_else(|e| e.into_inner());
            let before = mgr.tombstones().len();
            mgr.remove_vectors(ids);
            // Honest count: only ids not already tombstoned were removed now.
            actual = mgr.tombstones().len() - before;
        }
        self.observability.incr("vector_deletes", actual as u64);
        crate::events::emit(crate::events::Event::Metric {
            name: "vectors_removed".into(),
            value: actual as f64,
            unit: crate::events::Unit::Vectors,
            kind: crate::events::MetricKind::Measured,
        });
        _op.succeed();
        Ok(())
    }

    pub fn merge_shadow(&self) -> Result<(), String> {
        let _op = crate::events::OperationGuard::begin(
            crate::events::OperationId::Merge,
            Some(format!("{} vector(s) in shadow", self.shadow_len())),
        );
        self.index_mgr
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .merge_shadow()
            .map_err(|e| e.to_string())?;
        let n = self.index_info().map(|i| i.n).unwrap_or(0);
        crate::events::emit(crate::events::Event::Metric {
            name: "index_vectors".into(),
            value: n as f64,
            unit: crate::events::Unit::Vectors,
            kind: crate::events::MetricKind::Measured,
        });
        _op.succeed();
        Ok(())
    }

    pub fn shadow_len(&self) -> usize {
        self.index_mgr
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get_shadow()
            .map(|s| s.len())
            .unwrap_or(0)
    }

    /// Default storage path for this engine: explicit paths are used as-is;
    /// the configured `index_path` is suffixed with the namespace so separate
    /// scopes never collide on disk.
    fn ns_index_path(&self, path: Option<&str>) -> String {
        match path {
            Some(p) => p.to_string(),
            None => {
                let base = &self.config.storage.index_path;
                if self.namespace == "default" {
                    base.clone()
                } else {
                    format!("{base}.{}", self.namespace)
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Storage
    // ------------------------------------------------------------------

    pub fn save_index(&self, path: Option<&str>) -> Result<(), String> {
        let mgr = self.index_mgr.read().unwrap_or_else(|e| e.into_inner());
        let index = mgr.active().ok_or("no index built")?;
        let path = self.ns_index_path(path);
        let _op = crate::events::OperationGuard::begin(
            crate::events::OperationId::Save,
            Some(path.clone()),
        );
        if index.rerank().is_file_backed() {
            self.storage
                .save_index_file_backed(index, &path)
                .map_err(|e| e.to_string())?;
        } else {
            self.storage
                .save_index(index, &path)
                .map_err(|e| e.to_string())?;
        }
        // Persist hard-purge tombstones (sidecar written only when non-empty).
        let deleted = mgr.tombstones();
        if !deleted.is_empty() {
            self.storage
                .save_tombstones(deleted, &format!("{path}.tomb"))
                .map_err(|e| e.to_string())?;
        }
        crate::events::emit(crate::events::Event::ArtifactWritten { path });
        _op.succeed();
        Ok(())
    }

    pub fn load_index(&mut self, path: Option<&str>) -> Result<(), String> {
        let path = self.ns_index_path(path);
        let _op = crate::events::OperationGuard::begin(
            crate::events::OperationId::Load,
            Some(path.clone()),
        );
        let index = self.storage.load_index(&path).map_err(|e| e.to_string())?;
        let deleted = self
            .storage
            .load_tombstones(&format!("{path}.tomb"))
            .map_err(|e| e.to_string())?;
        let mut mgr = self.index_mgr.write().unwrap_or_else(|e| e.into_inner());
        mgr.replace_active(index);
        mgr.set_tombstones(deleted);
        let info = mgr.active().map(|i| (i.n, i.dim));
        drop(mgr);
        if let Some((n, dim)) = info {
            crate::events::emit(crate::events::Event::Metric {
                name: "index_vectors".into(),
                value: n as f64,
                unit: crate::events::Unit::Vectors,
                kind: crate::events::MetricKind::Measured,
            });
            crate::events::emit(crate::events::Event::Log {
                level: crate::events::LogLevel::Info,
                message: format!("[proxicord] loaded {n} vectors x {dim} dims from {path}"),
            });
        }
        _op.succeed();
        Ok(())
    }

    // ------------------------------------------------------------------
    // Validation + benchmarking
    // ------------------------------------------------------------------

    pub fn gate_runner(&self) -> GateRunner {
        GateRunner::new(self.config.clone(), self.config.bench.workers)
    }

    pub fn metrics(&self) -> MetricsSnapshot {
        self.observability.snapshot()
    }

    /// One-line hardware + config + runtime summary.
    pub fn info(&self) -> String {
        use crate::core::interfaces::HardwareDetector;
        let hw = crate::utils::simd::NativeHardware;
        format!(
            "proxicord v{}.{}.{} | ns={} | simd={} cores={} | nlist={} quant={:?} subdim={} budget={}MB | workers={} | rss={:.0}MB | {}",
            self.version.major,
            self.version.minor,
            self.version.patch,
            self.namespace,
            hw.detect_simd().as_str(),
            hw.detect_cores(),
            self.config.index.nlist,
            self.config.quant.plan,
            self.config.quant.subdim,
            self.config.index.index_memory_budget_mb,
            self.config.runtime.workers,
            crate::utils::simd::resident_memory_mb(),
            self.runtime.info(),
        )
    }
}

/// Active index footprint (n, dim, ann bytes, rerank bytes). Read-locked
/// internally so it is safe under concurrent search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexInfo {
    pub n: usize,
    pub dim: usize,
    pub ann_bytes: usize,
    pub rerank_bytes: usize,
}

/// Arc-based handle used by the batch/serve paths.
pub type SharedEngine = Arc<ProxicordEngine>;

/// Emit the final build numbers as typed Metric events (Measured build time,
/// Derived size from the measured byte count).
fn emit_build_metrics(result: &BuildResult) {
    crate::events::emit(crate::events::Event::Metric {
        name: "build_ms".into(),
        value: result.build_ms,
        unit: crate::events::Unit::Milliseconds,
        kind: crate::events::MetricKind::Measured,
    });
    crate::events::emit(crate::events::Event::Metric {
        name: "index_mb".into(),
        value: result.index_bytes as f64 / (1024.0 * 1024.0),
        unit: crate::events::Unit::Megabytes,
        kind: crate::events::MetricKind::Derived,
    });
    crate::events::emit(crate::events::Event::Metric {
        name: "index_vectors".into(),
        value: result.n as f64,
        unit: crate::events::Unit::Vectors,
        kind: crate::events::MetricKind::Measured,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<f32> {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut out = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % clusters) as f32;
            for d in 0..dim {
                out[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 0.5;
            }
        }
        out
    }

    fn engine() -> ProxicordEngine {
        let mut cfg = L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 2000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        ProxicordEngine::new(cfg)
    }

    #[test]
    fn full_lifecycle() {
        let mut e = engine();
        let dim = 32;
        let n = 4000;
        let vectors = synthetic(n, dim, 8, 1);
        let result = e.build(vectors, dim).unwrap();
        assert_eq!(result.n, n);
        // The query's own vector must be its nearest neighbor.
        let q = e.row_f32(123).unwrap();
        let r = e.search(&q, 10).unwrap();
        assert_eq!(r.hits[0].id, 123);
        // Save/load roundtrip.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idx.bin");
        e.save_index(Some(path.to_str().unwrap())).unwrap();
        let mut e2 = engine();
        e2.load_index(Some(path.to_str().unwrap())).unwrap();
        let r2 = e2.search(&q, 10).unwrap();
        assert_eq!(r.hits, r2.hits);
        // Metrics recorded.
        assert!(e
            .metrics()
            .counters
            .iter()
            .any(|(n, _)| n == "queries_total"));
    }

    // ------------------------------------------------------------------
    // Universal compute runtime: automatic initialization + fallback
    // ------------------------------------------------------------------

    #[test]
    fn runtime_auto_init_requires_no_backend_config() {
        // The whole point of the universal layer: `ProxicordEngine::new` must
        // auto-discover hardware and select a backend with zero caller
        // configuration, and search must work end-to-end.
        let mut e = engine();
        let dim = 32;
        let n = 3000;
        let vectors = synthetic(n, dim, 6, 5);
        e.build(vectors, dim).unwrap();
        // Auto-selection picks the best VERIFIED backend: CPU on machines
        // without an accelerator, the verified OpenCL backend when the driver
        // exposes a working compute device. Either way no caller configuration
        // was required and search must work end-to-end.
        let plan = e.runtime().plan.backend;
        assert!(
            plan == crate::runtime::BackendKind::Cpu || plan == crate::runtime::BackendKind::Opencl,
            "unexpected auto plan: {plan}"
        );
        let q = e.row_f32(7).unwrap();
        let r = e.search(&q, 5).unwrap();
        assert_eq!(r.hits[0].id, 7);
    }

    #[test]
    fn runtime_cpu_results_match_golden_path() {
        // with_backend(Cpu) must be bit-identical to the automatic plan (both
        // execute the same `ExecutionEngine` path — the runtime adds a single
        // enum dispatch, never algorithmic change).
        let mut auto = engine();
        let mut forced = ProxicordEngine::with_backend(
            engine().config.clone(),
            crate::runtime::BackendKind::Cpu,
        );
        let dim = 32;
        let n = 3000;
        let vectors = synthetic(n, dim, 6, 6);
        auto.build(vectors.clone(), dim).unwrap();
        forced.build(vectors, dim).unwrap();
        for i in [0usize, 17, 999, 2345] {
            let q = auto.row_f32(i as u32).unwrap();
            let a = auto.search(&q, 10).unwrap();
            let b = forced.search(&q, 10).unwrap();
            assert_eq!(
                a.hits, b.hits,
                "auto and forced-CPU must produce identical hits"
            );
            // scanned_vectors may differ when auto selects brute-force for small
            // datasets while forced CPU uses IVF-PQ - the key invariant is identical results.
        }
    }

    #[test]
    fn runtime_unavailable_backend_falls_back_to_cpu_transparently() {
        // A diagnostic override to a backend that is not available on this
        // machine (no CUDA kernels compiled) must NOT break the API call: the
        // runtime falls back to the golden CPU path and returns identical
        // results to the automatic plan.
        let mut auto = engine();
        let mut forced = ProxicordEngine::with_backend(
            engine().config.clone(),
            crate::runtime::BackendKind::Cuda,
        );
        let dim = 32;
        let n = 3000;
        let vectors = synthetic(n, dim, 6, 7);
        auto.build(vectors.clone(), dim).unwrap();
        forced.build(vectors, dim).unwrap();
        // The plan honors the override (diagnostic), but execution must land
        // on CPU.
        assert_eq!(
            forced.runtime().plan.backend,
            crate::runtime::BackendKind::Cuda
        );
        let q = auto.row_f32(123).unwrap();
        let a = auto.search(&q, 10).unwrap();
        let b = forced.search(&q, 10).unwrap();
        assert_eq!(a.hits, b.hits, "fallback must return the golden CPU result");
        // The fallback is observable (recorded event) but not an error.
        assert!(forced
            .metrics()
            .events
            .iter()
            .any(|(n, _, _)| n == "runtime.fallback"));
    }

    #[test]
    fn shadow_add_and_merge() {
        let mut e = engine();
        let dim = 32;
        let vectors = synthetic(2000, dim, 4, 2);
        e.build(vectors, dim).unwrap();
        let additions = synthetic(50, dim, 4, 9);
        e.add_vectors(&additions, dim).unwrap();
        assert_eq!(e.shadow_len(), 50);
        e.merge_shadow().unwrap();
        assert_eq!(e.shadow_len(), 0);
        assert_eq!(e.index_info().unwrap().n, 2050);
        // New vectors are findable.
        let q = additions[..dim].to_vec();
        let r = e.search(&q, 5).unwrap();
        assert!(r.hits.iter().any(|h| h.id >= 2000));
    }

    // ------------------------------------------------------------------
    // Hard-purge (delete) + namespace isolation
    // ------------------------------------------------------------------

    #[test]
    fn remove_vectors_hides_deleted_from_search_and_exact() {
        let mut e = engine();
        let dim = 32;
        let n = 4000;
        let vectors = synthetic(n, dim, 8, 3);
        e.build(vectors, dim).unwrap();
        e.remove_vectors(&[123]).unwrap();
        let q = e.row_f32(123).unwrap();
        let r = e.search(&q, 10).unwrap();
        assert!(
            !r.hits.iter().any(|h| h.id == 123),
            "deleted id must not surface in search"
        );
        let x = e.exact_search(&q, 10).unwrap();
        assert!(
            !x.hits.iter().any(|h| h.id == 123),
            "deleted id must not surface in exact search"
        );
        // k is still honored with live vectors only.
        assert_eq!(x.hits.len(), 10);
        // Deleting a non-existent id is a no-op.
        e.remove_vectors(&[9_999_999]).unwrap();
        assert_eq!(e.exact_search(&q, 5).unwrap().hits.len(), 5);
    }

    #[test]
    fn tombstones_persist_across_save_load() {
        let mut e = engine();
        let dim = 32;
        let vectors = synthetic(4000, dim, 8, 4);
        e.build(vectors, dim).unwrap();
        e.remove_vectors(&[77, 99]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idx.bin");
        e.save_index(Some(path.to_str().unwrap())).unwrap();
        let mut e2 = engine();
        e2.load_index(Some(path.to_str().unwrap())).unwrap();
        let q = e2.row_f32(77).unwrap();
        let r = e2.search(&q, 10).unwrap();
        assert!(
            !r.hits.iter().any(|h| h.id == 77),
            "tombstone must survive save/load (search)"
        );
        let x = e2.exact_search(&q, 10).unwrap();
        assert!(
            !x.hits.iter().any(|h| h.id == 77),
            "tombstone must survive save/load (exact)"
        );
        // A non-deleted id still loads and searches normally.
        let q2 = e2.row_f32(5).unwrap();
        assert_eq!(e2.exact_search(&q2, 5).unwrap().hits[0].id, 5);
    }

    #[test]
    fn shadow_remove_prevents_merge() {
        let mut e = engine();
        let dim = 32;
        let vectors = synthetic(2000, dim, 4, 6);
        e.build(vectors, dim).unwrap();
        let additions = synthetic(50, dim, 4, 8);
        e.add_vectors(&additions, dim).unwrap();
        // Shadow vectors get ids 2000..2050; purge the first 5 before merge.
        e.remove_vectors(&[2000, 2001, 2002, 2003, 2004]).unwrap();
        e.merge_shadow().unwrap();
        // All 50 merge (positional store stays aligned); the 5 purged ids are
        // hidden by tombstones at query time.
        assert_eq!(e.index_info().unwrap().n, 2050);
        // The purged vector's own vector must not be findable (even exactly).
        let q = additions[..dim].to_vec();
        let x = e.exact_search(&q, 10).unwrap();
        assert!(
            !x.hits.iter().any(|h| h.id == 2000),
            "purged shadow vector must never surface"
        );
        // A surviving added vector (id 2005) is its own exact top-1.
        let q2 = additions[5 * dim..6 * dim].to_vec();
        let x2 = e.exact_search(&q2, 5).unwrap();
        assert_eq!(x2.hits[0].id, 2005);
    }

    #[test]
    fn namespace_isolation_and_builtin_naming() {
        let dim = 32;
        let cfg = |ns: &str| {
            let mut c = L2Config::default();
            c.index.nlist = 128;
            c.index.train_sample = 2000;
            c.index.kmeans_iters = 6;
            c.index.pq_iters = 6;
            ProxicordEngine::with_namespace(c, ns)
        };
        let mut personal = cfg("personal");
        let mut work = cfg("work");
        personal.build(synthetic(2000, dim, 4, 11), dim).unwrap();
        work.build(synthetic(2000, dim, 4, 12), dim).unwrap();
        assert_eq!(personal.namespace(), "personal");
        assert_eq!(work.namespace(), "work");
        // Each namespace's results come from its own index only.
        let qp = personal.row_f32(10).unwrap();
        let rp = personal.search(&qp, 5).unwrap();
        assert!(rp.hits.iter().all(|h| h.id < 2000));
        let qw = work.row_f32(10).unwrap();
        let rw = work.search(&qw, 5).unwrap();
        assert!(rw.hits.iter().all(|h| h.id < 2000));
        // Default save paths are namespace-scoped: `<index_path>.<ns>`.
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("mem").to_string_lossy().to_string();
        let mut cfg2 = L2Config::default();
        cfg2.index.nlist = 128;
        cfg2.index.train_sample = 2000;
        cfg2.index.kmeans_iters = 6;
        cfg2.index.pq_iters = 6;
        cfg2.storage.index_path = base;
        let mut p2 = ProxicordEngine::with_namespace(cfg2.clone(), "personal");
        p2.build(synthetic(1000, dim, 4, 13), dim).unwrap();
        p2.save_index(None).unwrap();
        assert!(dir.path().join("mem.personal").exists());
        let mut w2 = ProxicordEngine::with_namespace(cfg2, "work");
        w2.build(synthetic(1000, dim, 4, 14), dim).unwrap();
        w2.save_index(None).unwrap();
        assert!(dir.path().join("mem.work").exists());
        assert!(!dir.path().join("mem").exists());
    }
}
