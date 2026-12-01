//! Checklist runner — category 4: Query Parameters & Search Mechanics
//! (items 96-125 of the 310-item adversarial checklist).
//!
//! One file per test under tests/checklist/; this target includes them via
//! `#[path]` so the whole 310-item checklist compiles as a handful of
//! integration targets instead of 310. Shared fixtures: the house
//! `px_common.rs` (A1's LCG corpora / exact budgets / f64 references) plus
//! this range's `cx34.rs` (engine-level helpers). The runner runs green, or
//! red only where a documented FINDING was recorded in
//! tests/checklist/MANIFEST.md.

#![allow(unused)]

#[path = "checklist/px_common.rs"]
mod px_common;

#[path = "checklist/cx34.rs"]
mod cx34;

#[path = "checklist/test_096_k_zero_query.rs"]
mod test_096_k_zero_query;

#[path = "checklist/test_097_k_one_query.rs"]
mod test_097_k_one_query;

#[path = "checklist/test_098_k_ten_query.rs"]
mod test_098_k_ten_query;

#[path = "checklist/test_099_k_hundred_query.rs"]
mod test_099_k_hundred_query;

#[path = "checklist/test_100_k_thousand_query.rs"]
mod test_100_k_thousand_query;

#[path = "checklist/test_101_k_extreme_heap.rs"]
mod test_101_k_extreme_heap;

#[path = "checklist/test_102_k_exceeds_n.rs"]
mod test_102_k_exceeds_n;

#[path = "checklist/test_103_nprobe_minimum_beam.rs"]
mod test_103_nprobe_minimum_beam;

#[path = "checklist/test_104_nprobe_below_k.rs"]
mod test_104_nprobe_below_k;

#[path = "checklist/test_105_nprobe_full_scan_recall.rs"]
mod test_105_nprobe_full_scan_recall;

#[path = "checklist/test_106_monotonic_recall_vs_nprobe.rs"]
mod test_106_monotonic_recall_vs_nprobe;

#[path = "checklist/test_107_monotonic_latency_vs_nprobe.rs"]
mod test_107_monotonic_latency_vs_nprobe;

#[path = "checklist/test_108_result_ordering.rs"]
mod test_108_result_ordering;

#[path = "checklist/test_109_result_uniqueness.rs"]
mod test_109_result_uniqueness;

#[path = "checklist/test_110_batch_size_one.rs"]
mod test_110_batch_size_one;

#[path = "checklist/test_111_batch_size_sixteen.rs"]
mod test_111_batch_size_sixteen;

#[path = "checklist/test_112_batch_size_256_parity.rs"]
mod test_112_batch_size_256_parity;

#[path = "checklist/test_113_batch_empty.rs"]
mod test_113_batch_empty;

#[path = "checklist/test_114_radius_zero_exact_match.rs"]
mod test_114_radius_zero_exact_match;

#[path = "checklist/test_115_radius_inf_bounded.rs"]
mod test_115_radius_inf_bounded;

#[path = "checklist/test_116_empty_match.rs"]
mod test_116_empty_match;

#[path = "checklist/test_117_time_cap_patience.rs"]
mod test_117_time_cap_patience;

#[path = "checklist/test_118_sequential_queries_no_leak.rs"]
mod test_118_sequential_queries_no_leak;

#[path = "checklist/test_119_counter_wrap_stability.rs"]
mod test_119_counter_wrap_stability;

#[path = "checklist/test_120_threshold_cutoff_fidelity.rs"]
mod test_120_threshold_cutoff_fidelity;

#[path = "checklist/test_121_include_vectors_row_f32.rs"]
mod test_121_include_vectors_row_f32;

#[path = "checklist/test_122_include_payload_absent.rs"]
mod test_122_include_payload_absent;

#[path = "checklist/test_123_preallocated_out_buffer.rs"]
mod test_123_preallocated_out_buffer;

#[path = "checklist/test_124_self_query_rank_one.rs"]
mod test_124_self_query_rank_one;

#[path = "checklist/test_125_adversarial_hubness_query.rs"]
mod test_125_adversarial_hubness_query;
