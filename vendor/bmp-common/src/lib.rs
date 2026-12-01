//! # BMP Common — Canonical Engine Contract
//!
//! This crate is the **single source of truth** for all BMP (Biforax Memory Protocol)
//! engine interoperability types. Every orchestratable engine must import these definitions.
//!
//! ## Architecture
//!
//! ```text
//! bmp-common
//! ├── engine.rs      — BmpEngine trait (the canonical interface)
//! ├── request.rs     — EngineRequest envelope
//! ├── response.rs    — EngineResponse envelope
//! ├── operation.rs   — Operation registry (collision-free)
//! ├── identity.rs    — EngineId, capabilities, versioning
//! ├── lifecycle.rs   — Canonical lifecycle states
//! ├── error.rs       — Structured error model
//! ├── health.rs      — HealthState, HealthReport
//! └── security.rs    — SecurityContext, TenantContext
//! ```
//!
//! ## Invariants
//!
//! 1. **ONE canonical BmpEngine trait** — defined here, nowhere else.
//! 2. **ONE canonical EngineRequest** — defined here, nowhere else.
//! 3. **ONE canonical EngineResponse** — defined here, nowhere else.
//! 4. **Zero operation-ID collisions** — enforced by the OperationRegistry.
//! 5. **Every engine has a canonical EngineId** — globally unique.
//! 6. **Every operation has exactly one owner** — enforced at registration.
//!
//! ## Migration
//!
//! Engines that previously defined their own local `BmpEngine`, `EngineRequest`,
//! or `EngineResponse` types MUST migrate to importing from this crate.
//! The synchronization engine's previous "canonical" source becomes a re-export.

pub mod engine;
pub mod sync_engine;
pub mod engine_lifecycle;
pub mod error;
pub mod health;
pub mod identity;
pub mod lifecycle;
pub mod lifecycle_manager;
pub mod observability;
pub mod operation;
pub mod request;
pub mod response;
pub mod safety_plane;
pub mod security;
pub mod tenant_isolation;

pub mod contract_engine;
#[cfg(test)]
pub mod contract_tests;
#[cfg(test)]
pub mod engine_contract_tests;

// Re-export the most commonly used types at crate root
pub use engine::BmpEngine;
pub use sync_engine::SyncBmpEngine;
pub use contract_engine::ContractEngine;
pub use engine_lifecycle::{LifecycleAwareEngine, lifecycle_wrap};
pub use error::BmpError;
pub use health::HealthReport;
pub use identity::{EngineCapabilities, EngineId, EngineIdentity, EngineVersion};
pub use lifecycle::{LifecycleState, LifecycleEvent, is_valid_transition};
pub use lifecycle_manager::{LifecycleManager, SharedLifecycleManager, new_shared_lifecycle};
pub use operation::{OperationId, OperationMeta, OperationRegistry, OperationRegistryBuilder};
pub use request::EngineRequest;
pub use response::EngineResponse;
pub use security::{SecurityContext, TenantContext};
