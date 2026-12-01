#![allow(dead_code)]
//! Engines (blueprint §8.1 `engines/`). Each engine has a single owner and a
//! clear interface (blueprint §4.8 / §25.4).

pub mod adaptive_op;
pub mod benchmark;
pub mod config;
pub mod execution;
pub mod index;
pub mod memory;
pub mod observability;
pub mod opq;
pub mod quantization;
pub mod retrieval;
pub mod routing;
pub mod storage;
pub mod validation;
