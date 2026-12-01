//! Checklist runner — category 2: Dimensionality & SIMD / Hardware Boundary
//! Cases (items 36-60 of the 310-item adversarial checklist).
//!
//! One file per test under tests/checklist/; this target includes them via
//! `#[path]`. Shared fixtures live in tests/checklist/px_common.rs. The
//! runner runs green, or red only where a documented FINDING was recorded
//! in tests/checklist/MANIFEST.md. Note: dims 1/2/3/7/63/64/65 are already
//! pinned in tests/stress_suite.rs at the self-retrieval level — the item
//! files here EXTEND those with brute-force parity and f64 distance-value
//! fidelity rather than duplicating them.

#![allow(unused)]

#[path = "checklist/px_common.rs"]
mod px_common;

#[path = "checklist/test_036_dim_1_vectors.rs"]
mod test_036_dim_1_vectors;

#[path = "checklist/test_037_dim_2_vectors.rs"]
mod test_037_dim_2_vectors;

#[path = "checklist/test_038_dim_3_vectors.rs"]
mod test_038_dim_3_vectors;

#[path = "checklist/test_039_dim_7_vectors.rs"]
mod test_039_dim_7_vectors;

#[path = "checklist/test_040_dim_8_vectors.rs"]
mod test_040_dim_8_vectors;

#[path = "checklist/test_041_dim_15_vectors.rs"]
mod test_041_dim_15_vectors;

#[path = "checklist/test_042_dim_16_vectors.rs"]
mod test_042_dim_16_vectors;

#[path = "checklist/test_043_dim_17_vectors.rs"]
mod test_043_dim_17_vectors;

#[path = "checklist/test_044_dim_31_vectors.rs"]
mod test_044_dim_31_vectors;

#[path = "checklist/test_045_dim_63_vectors.rs"]
mod test_045_dim_63_vectors;

#[path = "checklist/test_046_dim_64_vectors.rs"]
mod test_046_dim_64_vectors;

#[path = "checklist/test_047_dim_96_vectors.rs"]
mod test_047_dim_96_vectors;

#[path = "checklist/test_048_dim_128_vectors.rs"]
mod test_048_dim_128_vectors;

#[path = "checklist/test_049_dim_129_vectors.rs"]
mod test_049_dim_129_vectors;

#[path = "checklist/test_050_dim_384_vectors.rs"]
mod test_050_dim_384_vectors;

#[path = "checklist/test_051_dim_768_vectors.rs"]
mod test_051_dim_768_vectors;

#[path = "checklist/test_052_dim_1024_vectors.rs"]
mod test_052_dim_1024_vectors;

#[path = "checklist/test_053_dim_1536_vectors.rs"]
mod test_053_dim_1536_vectors;

#[path = "checklist/test_054_dim_3072_vectors.rs"]
mod test_054_dim_3072_vectors;

#[path = "checklist/test_055_dim_4096_vectors.rs"]
mod test_055_dim_4096_vectors;

#[path = "checklist/test_056_prime_dimensions.rs"]
mod test_056_prime_dimensions;

#[path = "checklist/test_057_unaligned_buffer_query.rs"]
mod test_057_unaligned_buffer_query;

#[path = "checklist/test_058_dim_mismatch_insert_short.rs"]
mod test_058_dim_mismatch_insert_short;

#[path = "checklist/test_059_dim_mismatch_insert_long.rs"]
mod test_059_dim_mismatch_insert_long;

#[path = "checklist/test_060_dim_mismatch_query.rs"]
mod test_060_dim_mismatch_query;
