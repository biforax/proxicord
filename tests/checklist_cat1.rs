//! Checklist runner — category 1: Mathematical & Distance Metric Correctness
//! (items 1-35 of the 310-item adversarial checklist).
//!
//! One file per test under tests/checklist/; this target includes them via
//! `#[path]` so the whole 310-item checklist compiles as a handful of
//! integration targets instead of 310. Shared fixtures live in
//! tests/checklist/px_common.rs (compiled once, re-exported to every item
//! module). The runner runs green, or red only where a documented FINDING
//! was recorded in tests/checklist/MANIFEST.md.

#![allow(unused)]

#[path = "checklist/px_common.rs"]
mod px_common;

#[path = "checklist/test_001_l2_exact_zero.rs"]
mod test_001_l2_exact_zero;

#[path = "checklist/test_002_cosine_self_similarity.rs"]
mod test_002_cosine_self_similarity;

#[path = "checklist/test_003_inner_product_identity.rs"]
mod test_003_inner_product_identity;

#[path = "checklist/test_004_triangle_inequality.rs"]
mod test_004_triangle_inequality;

#[path = "checklist/test_005_symmetry_check.rs"]
mod test_005_symmetry_check;

#[path = "checklist/test_006_orthogonal_vectors_cosine.rs"]
mod test_006_orthogonal_vectors_cosine;

#[path = "checklist/test_007_opposite_vectors_cosine.rs"]
mod test_007_opposite_vectors_cosine;

#[path = "checklist/test_008_magnitude_invariance_cosine.rs"]
mod test_008_magnitude_invariance_cosine;

#[path = "checklist/test_009_magnitude_sensitivity_l2_ip.rs"]
mod test_009_magnitude_sensitivity_l2_ip;

#[path = "checklist/test_010_zero_vector_query_l2.rs"]
mod test_010_zero_vector_query_l2;

#[path = "checklist/test_011_zero_vector_query_cosine.rs"]
mod test_011_zero_vector_query_cosine;

#[path = "checklist/test_012_zero_vector_in_index.rs"]
mod test_012_zero_vector_in_index;

#[path = "checklist/test_013_all_negative_vectors.rs"]
mod test_013_all_negative_vectors;

#[path = "checklist/test_014_alternating_sign_vectors.rs"]
mod test_014_alternating_sign_vectors;

#[path = "checklist/test_015_subnormal_floats.rs"]
mod test_015_subnormal_floats;

#[path = "checklist/test_016_large_magnitude_floats.rs"]
mod test_016_large_magnitude_floats;

#[path = "checklist/test_017_tiny_magnitude_floats.rs"]
mod test_017_tiny_magnitude_floats;

#[path = "checklist/test_018_nan_injection_query.rs"]
mod test_018_nan_injection_query;

#[path = "checklist/test_019_inf_injection_query.rs"]
mod test_019_inf_injection_query;

#[path = "checklist/test_020_nan_injection_insert.rs"]
mod test_020_nan_injection_insert;

#[path = "checklist/test_021_inf_injection_insert.rs"]
mod test_021_inf_injection_insert;

#[path = "checklist/test_022_tie_breaking_determinism.rs"]
mod test_022_tie_breaking_determinism;

#[path = "checklist/test_023_equidistant_hypersphere.rs"]
mod test_023_equidistant_hypersphere;

#[path = "checklist/test_024_single_dimension_dominance.rs"]
mod test_024_single_dimension_dominance;

#[path = "checklist/test_025_brute_force_parity_100.rs"]
mod test_025_brute_force_parity_100;

#[path = "checklist/test_026_brute_force_parity_1000.rs"]
mod test_026_brute_force_parity_1000;

#[path = "checklist/test_027_quantization_error_bound.rs"]
mod test_027_quantization_error_bound;

#[path = "checklist/test_028_reranking_accuracy.rs"]
mod test_028_reranking_accuracy;

#[path = "checklist/test_029_negative_inner_product.rs"]
mod test_029_negative_inner_product;

#[path = "checklist/test_030_unit_norm_verification.rs"]
mod test_030_unit_norm_verification;

#[path = "checklist/test_031_precision_drift_accumulators.rs"]
mod test_031_precision_drift_accumulators;

#[path = "checklist/test_032_binary_metric_parity.rs"]
mod test_032_binary_metric_parity;

#[path = "checklist/test_033_collinear_points_ordering.rs"]
mod test_033_collinear_points_ordering;

#[path = "checklist/test_034_negative_zero_handling.rs"]
mod test_034_negative_zero_handling;

#[path = "checklist/test_035_max_float_boundary.rs"]
mod test_035_max_float_boundary;
