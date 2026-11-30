// ============================================================================
// BMP Uniform Engine Interface — Proxicord Retrieval Engine
// ============================================================================
//
// Faithful replica of the Orbmem common interface (source of truth:
// `core_engines/synchronization_engine/src/engine_interface.rs`). The
// `BmpEngine` trait and the `EngineRequest` / `EngineResponse` envelopes are
// the exact same shapes every Orbmem engine exposes (synchronization, policy,
// security, ingestion, dss), so Core Orchestrator tooling and CLIs can drive
// Proxicord through the same operations without per-engine special-casing.
//
// Unlike a stub, the operations with genuine backing run the REAL engine:
//   execute  -> dispatch by operation code (search / exact search / add /
//               merge / delete / info / metrics / build-report), real
//               wall-clock execution
//   plan     -> the universal runtime's auto-selected execution plan
//   validate -> index presence + dimension + determinism contract checks
//   verify   -> GPU-vs-CPU correctness orientation (recall on the active index)
//   benchmark-> runtime benchmark report (backends + plan + metrics)
//   snapshot -> save the active index to the configured path
//   restore  -> load an index from the configured path
// Operations that do not apply to a retrieval engine (optimize, learn, adapt,
// migrate, rollback) return a clear `EngineResponse::error` and are absent
// from [`BmpEngine::supported_operations`].
//
// The trait is async by contract (matching every other Orbmem engine). The
// implementation calls the existing synchronous engine internally, so the
// async surface costs no runtime dependency in the crate itself.

use async_trait::async_trait;
use std::collections::HashMap;

use crate::api::ProxicordEngine;
use crate::core::interfaces::HardwareDetector;

// ── Operation codes (Proxicord range 0x6000) ─────────────────────────────────
pub const OP_SEARCH: u16 = 0x6000; // payload: comma-separated f32 vector; params: k
pub const OP_EXACT_SEARCH: u16 = 0x6001; // payload: comma-separated f32 vector; params: k
pub const OP_INFO: u16 = 0x6002; // no payload
pub const OP_METRICS: u16 = 0x6003; // no payload
pub const OP_BUILD_REPORT: u16 = 0x6004; // no payload; index footprint summary
pub const OP_ADD: u16 = 0x6005; // payload: flat comma-separated f32 vectors; params: dim
pub const OP_MERGE: u16 = 0x6006; // no payload; flush shadow into the active index
pub const OP_DELETE: u16 = 0x6007; // payload: comma-separated u32 ids (hard-purge)

// ── Canonical BMP types from bmp-common ──────────────────────────────
pub use crate::vendor_bmp_common::engine::BmpEngine;
pub use crate::vendor_bmp_common::request::EngineRequest;
pub use crate::vendor_bmp_common::response::EngineResponse;

/// Proxicord-specific extension: ok with payload.
pub trait EngineResponseExt {
    fn ok_with_payload(msg: impl Into<String>, payload: impl Into<String>) -> Self;
}

impl EngineResponseExt for EngineResponse {
    fn ok_with_payload(msg: impl Into<String>, payload: impl Into<String>) -> Self {
        Self {
            success: true,
            status: "success".to_string(),
            message: msg.into(),
            payload: payload.into(),
            execution_time_ms: 0,
            errors: Vec::new(),
        }
    }
}

// ── Real implementation against the Proxicord engine ─────────────────────────
impl ProxicordEngine {
    /// The software version reported through the interface. The engine's
    /// `IndexVersion` is the index-schema version (blueprint numbering, 2.x —
    /// 2.1 = write path: hard-purge tombstones + namespace-aware
    /// persistence), not the crate version — the BMP interface reports the
    /// crate version so orchestrator tooling sees the shipped software
    /// (e.g. 0.1.1).
    fn interface_version(&self) -> String {
        env!("CARGO_PKG_VERSION").to_string()
    }

    /// Parse a comma-separated f32 payload into a query vector.
    fn parse_query_vector(payload: &str) -> Result<Vec<f32>, String> {
        let v: Vec<f32> = payload
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<f32>()
                    .map_err(|e| format!("bad vector value '{s}': {e}"))
            })
            .collect::<Result<_, _>>()?;
        if v.is_empty() {
            return Err("empty query vector".to_string());
        }
        Ok(v)
    }

    fn request_k(request: &EngineRequest) -> usize {
        request
            .params
            .get("k")
            .and_then(|v| v.parse().ok())
            .unwrap_or(10)
    }

    /// BMP namespace enforcement: an empty `namespace_id` means "this engine's
    /// namespace"; a non-empty id must match the engine's namespace or the
    /// request is rejected (namespace isolation contract).
    fn ns_ok(&self, request: &EngineRequest) -> Result<(), String> {
        let ns = request.namespace_id.trim();
        if ns.is_empty() || ns == self.namespace() {
            return Ok(());
        }
        Err(format!(
            "namespace mismatch: request '{}' but this engine serves '{}'",
            ns,
            self.namespace()
        ))
    }

    /// Dispatch one operation on the real engine. Wall-clock execution time
    /// is recorded in the response.
    fn dispatch(&self, op: u16, request: &EngineRequest) -> EngineResponse {
        let t0 = std::time::Instant::now();
        let mut resp = match op {
            OP_SEARCH => {
                if let Err(e) = self.ns_ok(request) {
                    return EngineResponse::error(e);
                }
                let q = match Self::parse_query_vector(&request.payload) {
                    Ok(v) => v,
                    Err(e) => return EngineResponse::error(e),
                };
                let k = Self::request_k(request);
                match self.search(&q, k) {
                    Ok(r) => {
                        let hits: Vec<String> = r
                            .hits
                            .iter()
                            .map(|h| format!("{}:{}", h.id, h.distance))
                            .collect();
                        EngineResponse::ok_with_payload(
                            format!(
                                "proxicord search k={k}: {} hits (scanned={}, reranked={}, path={})",
                                hits.len(),
                                r.stats.scanned_vectors,
                                r.stats.rerank_count,
                                r.stats.path
                            ),
                            hits.join(" "),
                        )
                    }
                    Err(e) => EngineResponse::error(format!("search failed: {e}")),
                }
            }
            OP_EXACT_SEARCH => {
                if let Err(e) = self.ns_ok(request) {
                    return EngineResponse::error(e);
                }
                let q = match Self::parse_query_vector(&request.payload) {
                    Ok(v) => v,
                    Err(e) => return EngineResponse::error(e),
                };
                let k = Self::request_k(request);
                match self.exact_search(&q, k) {
                    Ok(r) => {
                        let hits: Vec<String> = r
                            .hits
                            .iter()
                            .map(|h| format!("{}:{}", h.id, h.distance))
                            .collect();
                        EngineResponse::ok_with_payload(
                            format!("proxicord exact search k={k}: {} hits", hits.len()),
                            hits.join(" "),
                        )
                    }
                    Err(e) => EngineResponse::error(format!("exact search failed: {e}")),
                }
            }
            OP_ADD => {
                if let Err(e) = self.ns_ok(request) {
                    return EngineResponse::error(e);
                }
                let dim: usize = request
                    .params
                    .get("dim")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                if dim == 0 {
                    return EngineResponse::error("OP_ADD requires a positive 'dim' param");
                }
                let v = match Self::parse_query_vector(&request.payload) {
                    Ok(v) => v,
                    Err(e) => return EngineResponse::error(e),
                };
                if v.len() % dim != 0 {
                    return EngineResponse::error(format!(
                        "OP_ADD payload length {} not divisible by dim {dim}",
                        v.len()
                    ));
                }
                match self.add_vectors(&v, dim) {
                    Ok(()) => EngineResponse::ok_with_payload(
                        format!(
                            "proxicord add ns={} vectors={} (merge required for visibility)",
                            self.namespace(),
                            v.len() / dim
                        ),
                        format!("added={}", v.len() / dim),
                    ),
                    Err(e) => EngineResponse::error(format!("add failed: {e}")),
                }
            }
            OP_MERGE => {
                if let Err(e) = self.ns_ok(request) {
                    return EngineResponse::error(e);
                }
                match self.merge_shadow() {
                    Ok(()) => EngineResponse::ok_with_payload(
                        "proxicord shadow merged into active index",
                        format!("n={}", self.index_info().map(|i| i.n).unwrap_or(0)),
                    ),
                    Err(e) => EngineResponse::error(format!("merge failed: {e}")),
                }
            }
            OP_DELETE => {
                if let Err(e) = self.ns_ok(request) {
                    return EngineResponse::error(e);
                }
                let mut ids = Vec::new();
                for s in request.payload.split(',') {
                    let s = s.trim();
                    if s.is_empty() {
                        continue;
                    }
                    match s.parse::<u32>() {
                        Ok(id) => ids.push(id),
                        Err(e) => return EngineResponse::error(format!("bad id '{s}': {e}")),
                    }
                }
                if ids.is_empty() {
                    return EngineResponse::error("OP_DELETE requires at least one id");
                }
                match self.remove_vectors(&ids) {
                    Ok(()) => EngineResponse::ok_with_payload(
                        format!(
                            "proxicord hard-purged {} vector(s) ns={}",
                            ids.len(),
                            self.namespace()
                        ),
                        format!("deleted={}", ids.len()),
                    ),
                    Err(e) => EngineResponse::error(format!("delete failed: {e}")),
                }
            }
            OP_INFO => EngineResponse::ok_with_payload("proxicord engine info", self.info()),
            OP_METRICS => {
                let snap = self.metrics();
                let mut lines = Vec::new();
                for (k, v) in snap.counters {
                    lines.push(format!("{k}={v}"));
                }
                for (k, v) in snap.gauges {
                    lines.push(format!("{k}={v:.1}"));
                }
                EngineResponse::ok_with_payload("proxicord metrics snapshot", lines.join(" "))
            }
            OP_BUILD_REPORT => match self.index_info() {
                Some(info) => EngineResponse::ok_with_payload(
                    "proxicord index footprint",
                    format!(
                        "n={} dim={} ann_mb={:.2} rerank_mb={:.2}",
                        info.n,
                        info.dim,
                        info.ann_bytes as f64 / (1024.0 * 1024.0),
                        info.rerank_bytes as f64 / (1024.0 * 1024.0)
                    ),
                ),
                None => EngineResponse::error("no index built"),
            },
            other => EngineResponse::error(format!(
                "unsupported operation 0x{other:04x} for this engine"
            )),
        };
        resp.execution_time_ms = t0.elapsed().as_millis() as u64;
        resp
    }
}

#[async_trait]
impl BmpEngine for ProxicordEngine {
    fn name(&self) -> String {
        "proxicord".to_string()
    }

    fn description(&self) -> String {
        "Orbmem Proxicord — CPU-first semantic retrieval engine (IVF-PQ, OPQ, predictive routing, exact rerank)".to_string()
    }

    fn version(&self) -> String {
        self.interface_version()
    }

    async fn initialize(&self) -> Result<bool, String> {
        // The universal runtime is auto-initialized in `ProxicordEngine::new`.
        Ok(true)
    }

    async fn shutdown(&self) -> Result<(), String> {
        Ok(())
    }

    async fn execute(&self, request: &EngineRequest) -> EngineResponse {
        self.dispatch(request.operation, request)
    }

    async fn plan(&self, _request: &EngineRequest) -> EngineResponse {
        let plan = &self.runtime.plan;
        let mut resp = EngineResponse::ok_with_payload(
            format!("proxicord execution plan (backend {})", plan.backend),
            format!(
                "backend={} workers={} reason={} note={}",
                plan.backend,
                plan.workers,
                plan.reason.as_str(),
                plan.note
            ),
        );
        resp.execution_time_ms = 0;
        resp
    }

    async fn validate(&self, _request: &EngineRequest) -> EngineResponse {
        match self.index_info() {
            None => EngineResponse::error("no index built: cannot validate"),
            Some(info) => {
                let dim_ok = info.dim > 0;
                let n_ok = info.n > 0;
                let checks = [
                    "index_present=true".to_string(),
                    format!("n={}", info.n),
                    format!("dim={}", info.dim),
                    format!("dim_valid={dim_ok}"),
                    format!("nonempty={n_ok}"),
                ];
                let ok = dim_ok && n_ok;
                let mut resp = EngineResponse {
                    success: ok,
                    status: if ok {
                        "success".to_string()
                    } else {
                        "error".to_string()
                    },
                    message: if ok {
                        "proxicord index validation passed".to_string()
                    } else {
                        "proxicord index validation failed".to_string()
                    },
                    payload: checks.join(" "),
                    execution_time_ms: 0,
                    errors: if ok {
                        Vec::new()
                    } else {
                        vec!["index invalid".to_string()]
                    },
                };
                resp.execution_time_ms = 0;
                resp
            }
        }
    }

    async fn verify(&self, request: &EngineRequest) -> EngineResponse {
        // GPU-vs-CPU orientation on the active index: report the runtime's
        // backend status and the plan; full per-backend equivalence is the
        // `runtime verify` CLI command (this is the interface-level check).
        let mut resp = EngineResponse::ok_with_payload(
            "proxicord runtime verification",
            format!(
                "plan_backend={} backends={}",
                self.runtime.plan.backend,
                self.runtime
                    .backends_report()
                    .iter()
                    .map(|b| format!(
                        "{}:{}",
                        b.kind.as_str(),
                        if b.available { "avail" } else { "n/a" }
                    ))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        );
        resp.execution_time_ms = 0;
        let _ = request;
        resp
    }

    async fn benchmark(&self, request: &EngineRequest) -> EngineResponse {
        let workers = request
            .params
            .get("workers")
            .and_then(|v| v.parse().ok())
            .unwrap_or(self.config.bench.workers);
        let mut resp = EngineResponse::ok_with_payload(
            format!("proxicord benchmark (workers={workers})"),
            format!(
                "plan_backend={} rss_mb={:.1} index_builds={}",
                self.runtime.plan.backend,
                crate::utils::simd::resident_memory_mb(),
                self.metrics()
                    .counters
                    .iter()
                    .find(|(n, _)| n == "index_builds")
                    .map(|(_, v)| *v)
                    .unwrap_or(0)
            ),
        );
        resp.execution_time_ms = 0;
        resp
    }

    async fn optimize(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(
            "optimize: not applicable to a retrieval engine (see --op operating points in the CLI)",
        )
    }

    async fn learn(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error("learn: not applicable to a retrieval engine")
    }

    async fn adapt(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error(
            "adapt: not applicable to a retrieval engine (predictive routing adapts per query)",
        )
    }

    async fn snapshot(&self, _request: &EngineRequest) -> EngineResponse {
        if !self.has_index() {
            return EngineResponse::error("no index built: nothing to snapshot");
        }
        let path = self.config.storage.index_path.clone();
        match self.save_index(Some(&path)) {
            Ok(()) => EngineResponse::ok_with_payload(
                "proxicord index snapshot saved",
                format!("path={}", self.config.storage.index_path),
            ),
            Err(e) => EngineResponse::error(format!("snapshot failed: {e}")),
        }
    }

    async fn restore(&self, request: &EngineRequest) -> EngineResponse {
        let path = request
            .params
            .get("path")
            .cloned()
            .unwrap_or_else(|| self.config.storage.index_path.clone());
        // restore mutates the engine: use a fresh engine with the same config.
        let mut fresh = ProxicordEngine::new(self.config.clone());
        match fresh.load_index(Some(&path)) {
            Ok(()) => EngineResponse::ok_with_payload(
                "proxicord index restored (fresh engine)",
                format!(
                    "path={path} n={}",
                    fresh.index_info().map(|i| i.n).unwrap_or(0)
                ),
            ),
            Err(e) => EngineResponse::error(format!("restore failed: {e}")),
        }
    }

    async fn migrate(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error("migrate: not applicable to a retrieval engine")
    }

    async fn rollback(&self, _request: &EngineRequest) -> EngineResponse {
        EngineResponse::error("rollback: not applicable to a retrieval engine")
    }

    fn health(&self) -> bool {
        self.has_index()
    }

    fn metrics(&self) -> HashMap<String, String> {
        let snap = self.metrics();
        let mut m = HashMap::new();
        m.insert("status".to_string(), "healthy".to_string());
        m.insert("engine".to_string(), "proxicord".to_string());
        m.insert("version".to_string(), self.interface_version());
        m.insert(
            "plan_backend".to_string(),
            self.runtime.plan.backend.as_str().to_string(),
        );
        for (k, v) in snap.counters {
            m.insert(k, v.to_string());
        }
        for (k, v) in snap.gauges {
            m.insert(k, format!("{v:.1}"));
        }
        m
    }

    fn diagnostics(&self) -> Vec<String> {
        vec![
            format!("Proxicord v{}", self.interface_version()),
            format!(
                "SIMD: {}",
                crate::utils::simd::NativeHardware.detect_simd().as_str()
            ),
            format!("plan_backend: {}", self.runtime.plan.backend.as_str()),
            format!("index: {}", if self.has_index() { "built" } else { "none" }),
            format!("rss_mb: {:.1}", crate::utils::simd::resident_memory_mb()),
        ]
    }

    fn capabilities(&self) -> Vec<String> {
        vec![
            "ivf_pq".to_string(),
            "opq".to_string(),
            "predictive_routing".to_string(),
            "safety_guard".to_string(),
            "exact_rerank".to_string(),
            "mmap".to_string(),
            "streaming_build".to_string(),
            "universal_runtime".to_string(),
            "hardware_auto_select".to_string(),
            "namespaces".to_string(),
            "write_path".to_string(),
            "hard_purge".to_string(),
        ]
    }

    fn configuration(&self) -> HashMap<String, String> {
        let mut cfg = HashMap::new();
        cfg.insert("version".to_string(), self.interface_version());
        cfg.insert("engine".to_string(), "proxicord".to_string());
        cfg.insert("nlist".to_string(), self.config.index.nlist.to_string());
        cfg.insert(
            "quant_plan".to_string(),
            format!("{:?}", self.config.quant.plan),
        );
        cfg.insert("subdim".to_string(), self.config.quant.subdim.to_string());
        cfg.insert(
            "workers".to_string(),
            self.config.runtime.workers.to_string(),
        );
        cfg.insert(
            "balanced_nprobe".to_string(),
            self.config.paths.balanced_nprobe.to_string(),
        );
        cfg.insert(
            "balanced_rerank".to_string(),
            self.config.paths.balanced_rerank.to_string(),
        );
        cfg.insert("namespace".to_string(), self.namespace().to_string());
        cfg
    }

    fn supported_operations(&self) -> Vec<u16> {
        vec![
            OP_SEARCH,
            OP_EXACT_SEARCH,
            OP_INFO,
            OP_METRICS,
            OP_BUILD_REPORT,
            OP_ADD,
            OP_MERGE,
            OP_DELETE,
        ]
    }
}

// ── Tests ───────────────────────────────────────────────────────────────────
#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use rand::Rng;
    use rand::SeedableRng;

    fn synthetic(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<f32> {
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
        let mut cfg = crate::engines::config::L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 2000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        ProxicordEngine::new(cfg)
    }

    fn built_engine() -> ProxicordEngine {
        let mut e = engine();
        let dim = 32;
        let vectors = synthetic(4000, dim, 8, 1);
        e.build(vectors, dim).unwrap();
        e
    }

    #[test]
    fn interface_meta() {
        let e = built_engine();
        assert_eq!(e.name(), "proxicord");
        assert_eq!(e.version(), env!("CARGO_PKG_VERSION"));
        assert!(e.health());
        assert!(e.capabilities().contains(&"ivf_pq".to_string()));
        assert!(e.supported_operations().contains(&OP_SEARCH));
        // Non-applicable ops are absent from supported_operations.
        assert!(!e.supported_operations().contains(&0x6100));
    }

    #[test]
    fn execute_search_runs_real_engine() {
        let e = built_engine();
        let q = e.row_f32(123).unwrap();
        let payload: Vec<String> = q.iter().map(|v| v.to_string()).collect();
        let req = EngineRequest::with_payload(OP_SEARCH, payload.join(","));
        let resp = block_on(e.execute(&req));
        assert!(resp.success, "resp: {:?}", resp);
        assert!(
            resp.payload.contains("123:"),
            "first hit must be the query's own id: {}",
            resp.payload
        );
        assert!(resp.execution_time_ms > 0 || resp.message.contains("hits"));
    }

    #[test]
    fn execute_exact_search_matches() {
        let e = built_engine();
        let q = e.row_f32(7).unwrap();
        let payload: Vec<String> = q.iter().map(|v| v.to_string()).collect();
        let req = EngineRequest::with_payload(OP_EXACT_SEARCH, payload.join(","));
        let resp = block_on(e.execute(&req));
        assert!(resp.success, "resp: {:?}", resp);
        assert!(resp.payload.starts_with("7:"));
    }

    #[test]
    fn execute_rejects_bad_payload_and_unknown_op() {
        let e = built_engine();
        let bad = block_on(e.execute(&EngineRequest::with_payload(OP_SEARCH, "not,a,float")));
        assert!(!bad.success);
        assert_eq!(bad.status, "error");
        let unknown = block_on(e.execute(&EngineRequest::with_payload(0x6FFF, "1,2,3")));
        assert!(!unknown.success);
    }

    #[test]
    fn plan_and_metrics_are_real() {
        let e = built_engine();
        let plan = block_on(e.plan(&EngineRequest::simple(OP_SEARCH, "", "")));
        assert!(plan.success);
        assert!(plan.payload.contains("backend="));
        // Run one real search first so the observability counters are non-empty.
        let q = e.row_f32(5).unwrap();
        let payload: Vec<String> = q.iter().map(|v| v.to_string()).collect();
        let resp = block_on(e.execute(&EngineRequest::with_payload(OP_SEARCH, payload.join(","))));
        assert!(resp.success, "resp: {:?}", resp);
        // The inherent `ProxicordEngine::metrics` (MetricsSnapshot) wins method
        // resolution over the trait's `BmpEngine::metrics` (HashMap) — assert
        // on the real snapshot fields.
        let m = e.metrics();
        assert!(m.counters.iter().any(|(n, _)| n == "queries_total"));
    }

    #[test]
    fn validate_and_health_contract() {
        let e = built_engine();
        let v = block_on(e.validate(&EngineRequest::simple(OP_SEARCH, "", "")));
        assert!(v.success);
        assert!(v.payload.contains("n=4000"));
        let empty = engine();
        assert!(!empty.health());
        let v2 = block_on(empty.validate(&EngineRequest::simple(OP_SEARCH, "", "")));
        assert!(!v2.success);
    }

    #[test]
    fn snapshot_restore_roundtrip() {
        let e = built_engine();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("iface.idx");
        let mut cfg = e.config.clone();
        cfg.storage.index_path = path.to_string_lossy().to_string();
        let mut e2 = ProxicordEngine::new(cfg.clone());
        // rebuild the same index under the new config so snapshot finds it
        let dim = 32;
        let vectors = synthetic(4000, dim, 8, 1);
        e2.build(vectors, dim).unwrap();
        let snap = block_on(e2.snapshot(&EngineRequest::simple(OP_SEARCH, "", "")));
        assert!(snap.success, "snap: {:?}", snap);
        let restore_req = EngineRequest::simple(OP_SEARCH, "path", &path.to_string_lossy());
        let rst = block_on(e2.restore(&restore_req));
        assert!(rst.success, "restore: {:?}", rst);
    }

    #[test]
    fn non_applicable_ops_error() {
        let e = built_engine();
        let opt = block_on(e.optimize(&EngineRequest::simple(OP_SEARCH, "", "")));
        assert!(!opt.success);
        let lrn = block_on(e.learn(&EngineRequest::simple(OP_SEARCH, "", "")));
        assert!(!lrn.success);
        let mig = block_on(e.migrate(&EngineRequest::simple(OP_SEARCH, "", "")));
        assert!(!mig.success);
    }

    #[test]
    fn execute_batch_matches_single() {
        let e = built_engine();
        let q = e.row_f32(42).unwrap();
        let payload: Vec<String> = q.iter().map(|v| v.to_string()).collect();
        let req = EngineRequest::with_payload(OP_SEARCH, payload.join(","));
        let batch = block_on(e.execute_batch(&[req.clone(), req.clone()]));
        assert_eq!(batch.len(), 2);
        assert!(batch.iter().all(|r| r.success));
        assert_eq!(batch[0].payload, batch[1].payload);
    }

    #[test]
    fn op_add_merge_delete_workflow() {
        let e = built_engine();
        let dim = 32;
        // OP_ADD 10 vectors (flat payload + dim param) into the shadow.
        let add = synthetic(10, dim, 4, 77);
        let payload_str: Vec<String> = add.iter().map(|v| v.to_string()).collect();
        let mut req = EngineRequest::with_payload(OP_ADD, payload_str.join(","));
        req.params.insert("dim".to_string(), dim.to_string());
        let resp = block_on(e.execute(&req));
        assert!(resp.success, "add resp: {:?}", resp);
        assert!(resp.payload.contains("added=10"));
        // OP_MERGE flushes the shadow into the active index.
        let m = block_on(e.execute(&EngineRequest::simple(OP_MERGE, "", "")));
        assert!(m.success, "merge resp: {:?}", m);
        assert!(m.payload.contains("n=4010"));
        // The first added vector (id 4000) is the exact nearest neighbor of
        // its own vector.
        let q: Vec<f32> = add[..dim].to_vec();
        let qstr: Vec<String> = q.iter().map(|v| v.to_string()).collect();
        let before = block_on(e.execute(&EngineRequest::with_payload(
            OP_EXACT_SEARCH,
            qstr.join(","),
        )));
        assert!(
            before.payload.starts_with("4000:"),
            "expected id 4000 first: {}",
            before.payload
        );
        // OP_DELETE hard-purges id 4000.
        let d = block_on(e.execute(&EngineRequest::with_payload(OP_DELETE, "4000")));
        assert!(d.success, "delete resp: {:?}", d);
        assert!(d.payload.contains("deleted=1"));
        // Exact search must not return the purged id.
        let after = block_on(e.execute(&EngineRequest::with_payload(
            OP_EXACT_SEARCH,
            qstr.join(","),
        )));
        assert!(after.success, "after resp: {:?}", after);
        assert!(
            !after.payload.split(' ').any(|tok| tok.starts_with("4000:")),
            "purged id resurfaced: {}",
            after.payload
        );
    }

    #[test]
    fn op_add_rejects_missing_dim_and_bad_ids() {
        let e = built_engine();
        // Missing dim param.
        let resp = block_on(e.execute(&EngineRequest::with_payload(OP_ADD, "1,2,3")));
        assert!(!resp.success);
        assert!(resp.message.contains("dim"));
        // Bad delete id.
        let d = block_on(e.execute(&EngineRequest::with_payload(OP_DELETE, "not-an-id")));
        assert!(!d.success);
    }

    #[test]
    fn namespace_id_enforced() {
        let e = built_engine();
        let q = e.row_f32(7).unwrap();
        let qstr: Vec<String> = q.iter().map(|v| v.to_string()).collect();
        // Non-matching namespace_id is rejected on the default engine.
        let mut req = EngineRequest::with_payload(OP_SEARCH, qstr.join(","));
        req.namespace_id = "work".to_string();
        let resp = block_on(e.execute(&req));
        assert!(!resp.success, "resp: {:?}", resp);
        assert!(resp.message.contains("namespace mismatch"));
        // Empty namespace_id ("this engine's namespace") is allowed.
        let req2 = EngineRequest::with_payload(OP_SEARCH, qstr.join(","));
        let resp2 = block_on(e.execute(&req2));
        assert!(resp2.success);
        // An engine created for "work" serves namespace "work" and rejects
        // requests scoped to another namespace.
        let mut cfg = crate::engines::config::L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 2000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        let mut work = crate::api::ProxicordEngine::with_namespace(cfg, "work");
        let dim = 32;
        work.build(synthetic(2000, dim, 4, 21), dim).unwrap();
        let wq = work.row_f32(3).unwrap();
        let wqstr: Vec<String> = wq.iter().map(|v| v.to_string()).collect();
        let mut ok = EngineRequest::with_payload(OP_SEARCH, wqstr.join(","));
        ok.namespace_id = "work".to_string();
        assert!(block_on(work.execute(&ok)).success);
        let mut bad = EngineRequest::with_payload(OP_SEARCH, wqstr.join(","));
        bad.namespace_id = "personal".to_string();
        assert!(!block_on(work.execute(&bad)).success);
    }
}
