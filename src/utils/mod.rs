//! Utilities (blueprint §8.1 `utils/`): SIMD detection, math kernels, byte IO,
//! and machine/toolchain fingerprinting for reproducible artifacts.

pub mod app_home;
pub mod byteio;
pub mod cpu;
pub mod fingerprint;
pub mod math;
pub mod mmap;
pub mod monitor;
pub mod simd;
pub mod units;
