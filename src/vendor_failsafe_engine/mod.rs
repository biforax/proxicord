//! BIFORAX Fail-Safe Engine
//!
//! A production-grade, self-protecting, failure-containment system for rhoX v5.1+.
//!
//! # Safety Invariant
//!
//! No detected, inferred, unknown, compound, or recovery-time failure may cause an
//! uncontrolled safety-boundary crossing, unauthorized permanent mutation, silent
//! critical corruption, or unbounded propagation of failure.
//!
//! # Architecture
//!
//! The engine is organized into the following modules:
//!
//! - `failsafe::charter` — Core safety states and invariants
//! - `failsafe::state_machine` — Formal state machine for safety transitions
//! - `failsafe::invariants` — Invariant enforcement engine
//! - `failsafe::recovery` — Recovery policies and procedures
//! - `failsafe::failure_taxonomy` — Failure classification taxonomy
//!
//! # Quick Start
//!
//! ```rust
//! use biforax_failsafe_engine::failsafe::{
//!     SafetyStateMachine, TransitionEvent, SafetyState,
//!     InvariantRegistry, SystemState,
//! };
//!
//! // Create a state machine
//! let mut sm = SafetyStateMachine::new();
//! assert_eq!(sm.current_state(), SafetyState::Normal);
//!
//! // Create invariant registry
//! let registry = InvariantRegistry::standard();
//! let state = SystemState::default();
//! assert!(registry.all_pass(&state));
//! ```

pub mod failsafe;
