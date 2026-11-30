//! # Proxicord 2.0
//!
//! CPU-first semantic retrieval engine (blueprint v2.0). The crate mirrors the
//! blueprint's module map (§8.1):
//!
//! ```text
//! proxicord/
//! ├── core/        core types + all engine interfaces
//! ├── engines/     index, retrieval, routing, quantization, memory, storage,
//! │                execution, validation, benchmark, config, observability
//! ├── runtime/     scheduler + worker pool + UNIVERSAL COMPUTE RUNTIME
//! │                (hardware discovery, backend registry, calibration,
//! │                 automatic execution planner, CPU fallback)
//! ├── pipeline/    multi-stage retrieval pipeline (binary -> PQ -> refine -> rerank)
//! ├── utils/       SIMD detection, math kernels, byte IO, CPU topology
//! ├── api/         ProxicordEngine facade (auto-initializes the runtime)
//! ├── cli/         command-line interface (+ `hardware` diagnostics)
//! └── tests/       integration gates
//! ```
//!
//! Design tenets honored (blueprint §2): hardware-agnostic SIMD dispatch,
//! quality-first guarded retrieval (fail open), adaptive predictive routing,
//! memory-minimal representations (DPQ codes, compressed rerank store).

// Clippy policy: index-based hot loops in the kernels are intentional.
#![allow(clippy::needless_range_loop)]

pub mod api;
pub mod calibration;
pub mod cli;
pub mod core;
pub mod distributed;
pub use crate::cli::embed;
pub mod engine_interface;
pub mod engines;
pub mod events;
pub mod ffi;
pub mod geometry;
pub mod header;
pub mod index_state;
pub mod load;
pub mod pipeline;
pub mod render;
pub mod report;
pub mod runtime;
pub mod utils;
pub mod vendor_acceleration_engine;
pub mod vendor_bmp_common;
pub mod vendor_failsafe_engine;

pub mod prelude {
    pub use crate::api::ProxicordEngine;
    pub use crate::cli::embed::Embedder;
    // BMP uniform engine interface (Orbmem common interface replica): the
    // same `BmpEngine` trait + `EngineRequest`/`EngineResponse` envelopes
    // every Orbmem engine exposes, so orchestrator tooling can drive Proxicord
    // through the same operations as any other engine.
    pub use crate::core::interfaces::{
        ConfigEngine, DynamicQuantizer, HardwareDetector, IndexManager, MemoryManager,
        Observability, QueryRouter, RetrievalEngine, SafetyGuard, Storage,
    };
    pub use crate::core::types::{
        Analysis, Candidate, CandidateSet, ExecutionPath, PathBudget, Priority, Query, RiskLevel,
        SearchResult, VectorSet,
    };
    pub use crate::engine_interface::{
        BmpEngine, EngineRequest, EngineResponse, OP_BUILD_REPORT, OP_EXACT_SEARCH, OP_INFO,
        OP_METRICS, OP_SEARCH,
    };
    pub use crate::engines::config::{L2Config, QuantPlan, RerankPrecision};
    // Universal compute runtime: automatic hardware discovery + backend
    // selection. Normal API use never names a backend — `ProxicordEngine::new`
    // auto-initializes the runtime; explicit selection is diagnostic only.
    pub use crate::runtime::{BackendKind, HardwareCapabilities, Runtime};
}

/// Fail-Safe integration: error detection, containment, and notification
pub mod failsafe_hooks {
    use crate::vendor_failsafe_engine::failsafe::{NotificationEngine, NotificationSeverity};

    /// Initialize failsafe notification engine (call on startup)
    pub fn init() -> Option<NotificationEngine> {
        // Install global panic hook (catches all panics -> email)
        {
            use crate::vendor_failsafe_engine::failsafe::panic_hook;
            panic_hook::install_hook(NotificationEngine::new());
        }

        match std::env::var("RESEND_API_KEY") {
            Ok(key) => Some(NotificationEngine::with_email(
                &key,
                "failsafe@biforax.com",
                "Biforax FailSafe",
            )),
            Err(_) => None,
        }
    }

    /// Report an error to failsafe (auto-sends email if configured)
    pub fn report_error(engine: &NotificationEngine, error_type: &str, message: &str) {
        engine.send_error(error_type, message, NotificationSeverity::Critical);
    }

    /// Report a warning to failsafe
    pub fn report_warning(engine: &NotificationEngine, error_type: &str, message: &str) {
        engine.send_error(error_type, message, NotificationSeverity::Warning);
    }

    /// Report failsafe activation
    pub fn report_activation(engine: &NotificationEngine, component: &str, reason: &str) {
        engine.send_failsafe_activated(NotificationSeverity::Critical, component, reason);
    }
}
