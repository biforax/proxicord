#![allow(unsafe_code)]
#![allow(dead_code)]

//! Native SIMD kernel implementations.
//!
//! This module provides hand-tuned, ISA-specific implementations of the
//! most performance-critical operations in the acceleration engine:
//!
//! - **Distance kernels** (`distance`): L2, dot product, cosine similarity
//!   with AVX2/FMA/AVX-512 implementations
//! - **Top-k selection** (`topk`): SIMD-accelerated partial sorting
//! - **Quantized operations** (`quantized`): INT8/INT4 dequantization and
//!   fused distance computation
//! - **Memory operations** (`memory`): aligned copy, transpose, prefetch
//!
//! # Architecture
//!
//! ```text
//! KernelDispatcher (dispatch.rs)
//!     ↓
//! resolves best ISA level at startup
//!     ↓
//! function pointer cached
//!     ↓
//! hot loop: zero overhead dispatch
//!     ↓
//! distance.rs / topk.rs / quantized.rs / memory.rs
//! ```
//!
//! # Safety
//!
//! All SIMD implementations use `unsafe` internally but expose safe
//! public APIs. The `unsafe` blocks are confined to:
//!
//! 1. `std::arch` intrinsic calls (guaranteed sound by the platform)
//! 2. Pointer arithmetic with bounds validated at the ABI boundary
//! 3. Feature detection via `is_x86_feature_detected!` (OS-aware)
//!
//! The `#![deny(unsafe_code)]` in `lib.rs` does not apply here because
//! this module is designed for low-level kernel work. All public APIs
//! are safe wrappers.

pub mod abi;
pub mod dispatch;
pub mod distance;
pub mod memory;
pub mod quantized;
pub mod topk;

// Re-export the safe public API
pub use dispatch::{Isacaps, KernelDispatcher, KernelLevel};
pub use distance::{
    cosine_similarity, dot_product, dot_product_batch, dot_product_safe,
    l2_distance, l2_distance_batch, l2_distance_batch_safe,
    l2_distance_batch_parallel, l2_distance_batch_parallel_safe,
    l2_distance_batch_parallel_threads, l2_distance_safe,
    cosine_similarity_f64, cosine_similarity_f64_safe,
    dot_product_f64, dot_product_f64_safe,
    weighted_dot_f64, weighted_dot_f64_safe,
};
pub use memory::{copy_f32, transpose_f32, zero_f32};
pub use quantized::{
    dequantize_int4_to_f32, dequantize_int8_to_f32, dot_product_int8,
    extract_nibble, l2_distance_int8_fused,
};
pub use topk::{argmin, top_k, top_k_fast, TopKEntry};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatcher_initializes() {
        let dispatcher = KernelDispatcher::new();
        let isa = dispatcher.isa();
        assert!(isa.sse2, "SSE2 should be available on x86_64");
        println!("Best SIMD level: {}", isa.best_simd_level());
        println!("F32 SIMD width: {}", isa.f32_simd_width());
    }

    #[test]
    fn distance_roundtrip() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let b: Vec<f32> = vec![5.0, 6.0, 7.0, 8.0];
        let d = l2_distance_safe(&a, &b).unwrap();
        // (1-5)^2 + (2-6)^2 + (3-7)^2 + (4-8)^2 = 64
        assert!((d - 64.0).abs() < 0.001);
    }

    #[test]
    fn topk_and_distance_together() {
        // Simulate a mini vector search: query against 5 database vectors
        let query: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0];
        let db: Vec<f32> = vec![
            0.9, 0.1, 0.0, 0.0, // close
            0.0, 1.0, 0.0, 0.0, // orthogonal
            0.8, 0.2, 0.1, 0.0, // very close
            0.1, 0.0, 0.0, 0.9, // far
            0.85, 0.15, 0.05, 0.0, // close
        ];
        let n = 5;
        let dim = 4;
        let mut distances = vec![0.0f32; n];
        unsafe {
            l2_distance_batch(query.as_ptr(), db.as_ptr(), dim, n, distances.as_mut_ptr());
        }

        // Find top-2 nearest
        let top2 = top_k(&distances, 2);
        // The closest should be the first or third vector
        assert!(top2[0].index == 0 || top2[0].index == 2 || top2[0].index == 4);
    }
}
