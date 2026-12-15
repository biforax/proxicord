//! The type-state index lifecycle (P1 of the Provably Safe System plan).
//!
//! # The law
//!
//! `Index<Verified>` is the ONLY type with a query path, enforced by the
//! compiler (see `tests/compile_fail/`: `Index<Uncalibrated>::query` and
//! `Index<Calibrated>::query` do not compile). A query therefore cannot
//! reach a customer except through the full lifecycle:
//!
//! ```text
//! Index::<Uncalibrated>::build()      the shape-safe build (P0 geometry)
//!        .calibrate()   -> Index<Calibrated>   (P2: the fitted operating point)
//!        .verify()      -> Index<Verified>     (P3: header + re-measured floor)
//!        .query()                              (the ONLY query)
//! ```
//!
//! Each transition is a state change the compiler tracks: `calibrate` and
//! `verify` CONSUME the previous state, so an index cannot skip a stage and
//! cannot regress to an earlier one.
//!
//! # Phase status
//!
//! - P1: the state machine, the real build transition, the query surface on
//!   `Verified`, compile-fail enforcement (tests/compile_fail/).
//! - P2 (landed): `calibrate` is the REAL calibration engine
//!   ([`crate::calibration`]) — Wilson-gated stratified sweep, stage-1 cost
//!   model, stage-2 Pareto-min, hard `Infeasible` with diagnosis.
//! - P3 (pending): `verify` — the CalibrationHeader + the 12-check load
//!   path; until it lands `verify` refuses loudly with
//!   `VerifyError::NotImplemented` (a stub MUST be a loud error, never a
//!   silently-passing no-op).
//! - The engine facade (`ProxicordEngine`) wires its own lifecycle through
//!   this machine as the transitions become real (P3); until then the
//!   facade's internal paths are unchanged and the machine is additive.
//!
//! # Safety
//!
//! Pure orchestration only — this module is `#![forbid(unsafe_code)]`
//! (scoped). The SIMD kernels it routes to keep their own documented
//! `unsafe` with safety comments; the lifecycle layer never touches them.

#![forbid(unsafe_code)]

use crate::core::types::{ExecutionPath, SearchStats};
use crate::engines::config::{L2Config, RerankPrecision};
use crate::engines::index::{IndexError, IvfIndex};
use crate::engines::retrieval::{RetrievalEngine, RetrievalError};
use std::marker::PhantomData;

// ---------------------------------------------------------------------------
// Lifecycle state markers
// ---------------------------------------------------------------------------

/// Built, no calibration evidence. Has NO query path (compile-fail enforced).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Uncalibrated;

/// The operating point has been fitted by the calibration engine (P2) and is
/// Wilson-gated on the measured sample. Still NO query path: a calibrated
/// but unverified index may disagree with the header on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Calibrated;

/// Header integrity + re-measured recall floor both hold (P3). The ONLY
/// state with a query path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Verified;

/// Human-readable state name (reports, refusal messages).
pub trait LifecycleState {
    const NAME: &'static str;
}
impl LifecycleState for Uncalibrated {
    const NAME: &'static str = "Uncalibrated";
}
impl LifecycleState for Calibrated {
    const NAME: &'static str = "Calibrated";
}
impl LifecycleState for Verified {
    const NAME: &'static str = "Verified";
}

// ---------------------------------------------------------------------------
// Transition errors
// ---------------------------------------------------------------------------

pub use crate::calibration::CalibError;

/// Why a verification transition refused to produce `Index<Verified>`.
///
/// Every refusal names the failed check (the P3 12-check load path gives
/// each check a stable id; P4 pins one refusal test per check).
#[derive(Debug, Clone, PartialEq)]
pub enum VerifyError {
    /// A named check refused. `check` is the stable check id (P3), `detail`
    /// the measured-vs-expected evidence.
    Failed { check: &'static str, detail: String },
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VerifyError::Failed { check, detail } => {
                write!(f, "verification refused at check '{check}': {detail}")
            }
        }
    }
}
impl std::error::Error for VerifyError {}

// ---------------------------------------------------------------------------
// The type-state index
// ---------------------------------------------------------------------------

/// An IVF-PQ index tracked through its safety lifecycle.
///
/// `S` is one of [`Uncalibrated`], [`Calibrated`], [`Verified`]. The query
/// surface exists only on [`Index<Verified>`](Index) — enforced by the
/// compiler, proven by `tests/compile_fail/`.
pub struct Index<S> {
    inner: IvfIndex,
    /// The config the index was built (and will be calibrated/verified and
    /// queried) with. `calibrate` rewrites the search knobs in place; the
    /// frozen result is what `Verified::query` executes and what the P3
    /// header records.
    config: L2Config,
    retrieval: RetrievalEngine,
    /// Accumulated lifecycle evidence (the calibration report; the P3
    /// header joins it at verify).
    evidence: LifecycleEvidence,
    _state: PhantomData<S>,
}

/// Evidence accumulated across the lifecycle transitions.
#[derive(Debug, Clone, Default)]
pub struct LifecycleEvidence {
    /// Set by a successful `calibrate` (P2).
    pub calibration: Option<crate::calibration::CalibrationReport>,
}

impl<S: LifecycleState> Index<S> {
    /// The state name of this index ("Uncalibrated" / "Calibrated" /
    /// "Verified").
    pub fn state(&self) -> &'static str {
        S::NAME
    }

    /// Vector count.
    pub fn n(&self) -> usize {
        self.inner.n
    }

    /// Dimensionality.
    pub fn dim(&self) -> usize {
        self.inner.dim
    }

    /// The config this index was built (and will be searched) with.
    pub fn config(&self) -> &L2Config {
        &self.config
    }

    /// Read-only access to the underlying index for introspection only
    /// (byte accounting, memory breakdown). Intentionally exposes NO search
    /// method: the type-state remains the only query route.
    pub fn inner(&self) -> &IvfIndex {
        &self.inner
    }

    /// Resident bytes (introspection; same accounting as the facade).
    pub fn resident_bytes(&self) -> usize {
        self.inner.resident_bytes()
    }
}

impl<S: LifecycleState> std::fmt::Debug for Index<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Index")
            .field("state", &S::NAME)
            .field("n", &self.inner.n)
            .field("dim", &self.inner.dim)
            .finish()
    }
}

// -- State: Uncalibrated ----------------------------------------------------

impl Index<Uncalibrated> {
    /// Build an index through the P0-safe config path. The config's PQ
    /// geometry must already be shape-valid (the caller used
    /// [`L2Config::from_shape`] or set an explicitly valid geometry); the
    /// build itself degrades nlist for tiny corpora and rejects `d == 0`
    /// with an error, never a panic.
    pub fn build(
        vectors: &[f32],
        dim: usize,
        config: &L2Config,
        rerank_precision: RerankPrecision,
    ) -> Result<Self, IndexError> {
        let inner = IvfIndex::build(vectors, dim, config, rerank_precision)?;
        Ok(Self {
            inner,
            config: config.clone(),
            retrieval: RetrievalEngine::new(config.pipeline.clone()),
            evidence: LifecycleEvidence::default(),
            _state: PhantomData,
        })
    }

    /// The one-call P0 path: derive the config from the corpus shape
    /// (`L2Config::from_shape_with_ram`) and build. No dimensionality can
    /// panic here — the geometry primitive is total (src/geometry.rs).
    pub fn build_from_shape(
        vectors: &[f32],
        dim: usize,
        available_ram_mb: f64,
        rerank_precision: RerankPrecision,
    ) -> Result<Self, IndexError> {
        let n = if dim == 0 { 0 } else { vectors.len() / dim };
        let config = L2Config::from_shape_with_ram(n, dim, available_ram_mb);
        Self::build(vectors, dim, &config, rerank_precision)
    }

    /// Transition: fit the operating point (the plan's calibration engine:
    /// Wilson-gated stratified sweep, stage-1 cost model, stage-2 Pareto-min,
    /// hard `Infeasible`). Consumes the uncalibrated index and returns the
    /// calibrated one carrying the full [`crate::calibration::CalibrationReport`].
    ///
    /// Refuses hard — `CalibError::TooFewVectors` on a thin sample,
    /// `CalibError::Infeasible` (with diagnosis + suggestion) when no grid
    /// point can certify the floor. Never a silent default.
    pub fn calibrate(
        self,
        spec: &crate::calibration::CalibrationSpec,
    ) -> Result<Index<Calibrated>, CalibError> {
        let mut config = self.config.clone();
        let report = crate::calibration::run_calibration(&self.inner, &mut config, spec)?;
        Ok(Index {
            inner: self.inner,
            config,
            retrieval: self.retrieval,
            evidence: LifecycleEvidence {
                calibration: Some(report),
            },
            _state: PhantomData,
        })
    }
}

// -- State: Calibrated ------------------------------------------------------

impl Index<Calibrated> {
    /// Transition: prove this calibrated index against its persisted
    /// [`crate::header::CalibrationHeader`] — the 12-check verification of
    /// src/load.rs, re-measuring the recall floor on THIS machine
    /// (checks 11-12). Consumes the calibrated index.
    ///
    /// `index_bytes` are the EXACT artifact bytes the header's index_hash
    /// seals (pass the bytes the header was built over; for the on-disk
    /// path use [`crate::load::load_verified`], which reads them itself).
    /// `required_floor` is the caller's contract — the binding floor is the
    /// stricter of the header's and this one.
    pub fn verify(
        self,
        header: &crate::header::CalibrationHeader,
        index_bytes: &[u8],
        required_floor: f64,
    ) -> Result<Index<Verified>, VerifyError> {
        let outcome = crate::load::verify_static(header, index_bytes, &self.inner)?;
        let outcome = crate::load::re_measure(
            &self.inner,
            header,
            required_floor,
            crate::calibration::CalibrationSpec::default().pool_cap,
            outcome,
        )?;
        let _ = outcome; // the caller can print it via load::load_verified
        Ok(Index {
            inner: self.inner,
            config: self.config,
            retrieval: self.retrieval,
            evidence: self.evidence,
            _state: PhantomData,
        })
    }

    /// The calibrated operating point (the config `calibrate` wrote).
    pub fn operating_point(&self) -> &L2Config {
        &self.config
    }

    /// The calibration report (set by `calibrate`; the P3 header seals it).
    pub fn calibration(&self) -> Option<&crate::calibration::CalibrationReport> {
        self.evidence.calibration.as_ref()
    }
}

// -- State: Verified --------------------------------------------------------

/// One query answer: row ids + squared-L2 distances, ascending by distance.
pub type QueryAnswer = Vec<(u32, f32)>;

impl Index<Verified> {
    /// The sanctioned in-crate producer of `Index<Verified>` from the load
    /// path (src/load.rs): the 12 checks have ALREADY run — this constructor
    /// exists so the load path can hand over the loaded index without
    /// re-running the state machine from `build`. NOT a public escape hatch:
    /// `pub(crate)` and reached only through `load::load_verified`.
    #[allow(clippy::new_ret_no_self)]
    pub(crate) fn from_verified_load(
        inner: IvfIndex,
        config: L2Config,
        report: crate::calibration::CalibrationReport,
    ) -> Index<Verified> {
        let retrieval = RetrievalEngine::new(config.pipeline.clone());
        Index {
            inner,
            config,
            retrieval,
            evidence: LifecycleEvidence {
                calibration: Some(report),
            },
            _state: PhantomData,
        }
    }

    /// The ONLY query path in the type-state lifecycle. Runs the full
    /// guarded multi-stage pipeline at the calibrated, verified operating
    /// point (the balanced path budget frozen by calibration).
    ///
    /// Errors mirror the retrieval engine's refusals (dimension mismatch,
    /// empty index) — a query never silently degrades to a different
    /// operating point than the one that was verified.
    pub fn query(&self, vector: &[f32], k: usize) -> Result<QueryAnswer, RetrievalError> {
        self.query_with_stats(vector, k).map(|(hits, _)| hits)
    }

    /// [`Self::query`] plus the pipeline's work accounting (path, probes,
    /// scored vectors) — the observability variant.
    pub fn query_with_stats(
        &self,
        vector: &[f32],
        k: usize,
    ) -> Result<(QueryAnswer, SearchStats), RetrievalError> {
        let budget = self.config.path_budget(ExecutionPath::Balanced);
        self.retrieval
            .search(&self.inner, vector, k, &budget, ExecutionPath::Balanced)
    }

    /// Batch query: one fused pass per query set where the pipeline supports
    /// it, per-query otherwise. Order matches `queries`.
    pub fn query_batch(
        &self,
        queries: &[Vec<f32>],
        k: usize,
    ) -> Result<Vec<QueryAnswer>, RetrievalError> {
        let budget = self.config.path_budget(ExecutionPath::Balanced);
        let mut out = Vec::with_capacity(queries.len());
        for q in queries {
            let (hits, _) =
                self.retrieval
                    .search(&self.inner, q, k, &budget, ExecutionPath::Balanced)?;
            out.push(hits);
        }
        Ok(out)
    }

    /// The verified config (the frozen calibrated operating point).
    pub fn verified_config(&self) -> &L2Config {
        &self.config
    }

    /// Drift check (P4): re-measure the operating point against exact GT
    /// RIGHT NOW and report whether the floor still holds. This is the
    /// runtime counterpart of the load path's re-measure: a verified index
    /// whose measurements have drifted (data shift, hardware change, a code
    /// change between builds) reports [`HealthStatus::Degraded`] — the
    /// honest answer to "can I still trust this floor?", never a silent
    /// serve. NOT a state transition: the operator decides on re-calibration.
    pub fn health_check(&self, floor: f64) -> HealthStatus {
        let spec = crate::calibration::CalibrationSpec::default();
        let protocol =
            match crate::calibration::build_protocol(&self.inner, 128, spec.k, spec.pool_cap) {
                Ok(p) => p,
                Err(e) => {
                    return HealthStatus::Unmeasurable {
                        detail: e.to_string(),
                    }
                }
            };
        let point = crate::calibration::GridPoint {
            nprobe: self.config.paths.balanced_nprobe,
            rerank: self.config.paths.balanced_rerank,
        };
        let budget = self.config.path_budget(ExecutionPath::Balanced);
        let m = crate::calibration::measure_point(
            &protocol,
            &self.inner,
            &self.retrieval,
            budget.candidate_top,
            budget.max_scored_vectors,
            point,
            spec.k,
            0.0,
        );
        let lb = crate::calibration::WilsonInterval::at_95(m.successes, m.trials).lower;
        if lb >= floor {
            HealthStatus::Healthy {
                recall_lb: lb,
                measured_at_point: point,
            }
        } else {
            HealthStatus::Degraded {
                recall_lb: lb,
                floor,
                measured_at_point: point,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Drift / health reporting (P4)
// ---------------------------------------------------------------------------

/// The drift verdict of [`Index::health_check`](Index::health_check).
// Not Copy: `Unmeasurable` carries a String, so Copy is impossible.
#[derive(Debug, Clone, PartialEq)]
pub enum HealthStatus {
    /// The re-measured Wilson lower bound still meets the floor.
    Healthy {
        recall_lb: f64,
        measured_at_point: crate::calibration::GridPoint,
    },
    /// The re-measured bound has fallen below the floor — re-calibrate.
    Degraded {
        recall_lb: f64,
        floor: f64,
        measured_at_point: crate::calibration::GridPoint,
    },
    /// The measurement could not run at all (empty index, protocol error).
    /// Also honest: "cannot measure" is never reported as "measured fine".
    Unmeasurable { detail: String },
}

impl std::fmt::Display for HealthStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HealthStatus::Healthy {
                recall_lb,
                measured_at_point,
            } => write!(
                f,
                "Healthy (re-measured Wilson lb {:.4} >= floor at nprobe {} rerank {})",
                recall_lb, measured_at_point.nprobe, measured_at_point.rerank
            ),
            HealthStatus::Degraded {
                recall_lb,
                floor,
                measured_at_point,
            } => write!(
                f,
                "Degraded (re-measured Wilson lb {:.4} < floor {:.4} at nprobe {} rerank {} — re-calibrate)",
                recall_lb, floor, measured_at_point.nprobe, measured_at_point.rerank
            ),
            HealthStatus::Unmeasurable { detail } => write!(f, "Unmeasurable: {detail}"),
        }
    }
}

// ---------------------------------------------------------------------------
// P1 tests: the state machine mechanics (the compile-fail proof lives in
// tests/compile_fail/ + tests/compile_fail.rs via trybuild)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config(d: usize) -> L2Config {
        // 256 vectors, tiny lists — deterministic geometry from the shape.
        L2Config::from_shape(256, d)
    }

    fn corpus(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        let mut v = Vec::with_capacity(n * d);
        for _ in 0..n * d {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            v.push(((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5);
        }
        v
    }

    #[test]
    fn build_reaches_uncalibrated_and_reports_the_state() {
        let d = 16;
        let cfg = tiny_config(d);
        let idx = Index::build(&corpus(256, d, 7), d, &cfg, RerankPrecision::F32)
            .expect("tiny build must succeed");
        assert_eq!(idx.state(), "Uncalibrated");
        assert_eq!(idx.n(), 256);
        assert_eq!(idx.dim(), d);
        assert!(idx.resident_bytes() > 0);
    }

    #[test]
    fn calibrate_refuses_a_thin_sample_with_the_wilson_gate() {
        let d = 16;
        let cfg = tiny_config(d);
        let idx = Index::build(&corpus(256, d, 7), d, &cfg, RerankPrecision::F32).unwrap();
        // floor 0.99 needs 381 queries; a 256-row corpus cannot provide them.
        let spec = crate::calibration::CalibrationSpec::default();
        let err = idx.calibrate(&spec).expect_err("thin sample must refuse");
        assert!(matches!(err, CalibError::TooFewVectors { .. }), "{err}");
    }

    #[test]
    fn calibrate_succeeds_on_an_attainable_floor_and_carries_the_report() {
        let d = 16;
        let n = 4000;
        let cfg = L2Config::from_shape(n, d);
        let idx = Index::build(&corpus(n, d, 13), d, &cfg, RerankPrecision::F32).expect("build");
        let spec = crate::calibration::CalibrationSpec {
            floor: 0.90,
            k: 10,
            max_queries: 60,
            ..crate::calibration::CalibrationSpec::default()
        };
        let cal = idx.calibrate(&spec).expect("attainable floor");
        assert_eq!(cal.state(), "Calibrated");
        let report = cal.calibration().expect("calibration evidence present");
        assert!(report.recall_lb >= 0.90);
        assert!(cal.operating_point().paths.balanced_nprobe >= 1);
    }

    #[test]
    fn build_from_shape_matches_the_manual_path() {
        let d = 96;
        let n = 256;
        let corpus = corpus(n, d, 9);
        let manual = Index::build(
            &corpus,
            d,
            &L2Config::from_shape(n, d),
            RerankPrecision::F32,
        )
        .expect("manual shape build");
        let oneshot =
            Index::build_from_shape(&corpus, d, 0.0, RerankPrecision::F32).expect("one-shot build");
        assert_eq!(manual.n(), oneshot.n());
        assert_eq!(manual.config().quant.subdim, oneshot.config().quant.subdim);
        assert_eq!(manual.config().index.nlist, oneshot.config().index.nlist);
        assert_eq!(
            manual.inner().to_bytes().len(),
            oneshot.inner().to_bytes().len()
        );
    }
}
