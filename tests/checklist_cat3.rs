//! Checklist runner — category 3: Index Lifecycle, Graph Topology & Edge
//! States (items 61-95 of the 310-item adversarial checklist).
//!
//! One file per test under tests/checklist/; this target includes them via
//! `#[path]` so the whole 310-item checklist compiles as a handful of
//! integration targets instead of 310. Shared fixtures: the house
//! `px_common.rs` (A1's LCG corpora / exact budgets / f64 references) plus
//! this range's `cx34.rs` (engine-level helpers). The runner runs green, or
//! red only where a documented FINDING was recorded in
//! tests/checklist/MANIFEST.md (item 63 pins F-CL-1 red).

#![allow(unused)]

#[path = "checklist/px_common.rs"]
mod px_common;

#[path = "checklist/cx34.rs"]
mod cx34;

#[path = "checklist/test_061_query_empty_index.rs"]
mod test_061_query_empty_index;

#[path = "checklist/test_062_delete_on_empty_index.rs"]
mod test_062_delete_on_empty_index;

#[path = "checklist/test_063_single_element_index.rs"]
mod test_063_single_element_index;

#[path = "checklist/test_064_n_smaller_than_k.rs"]
mod test_064_n_smaller_than_k;

#[path = "checklist/test_065_n_equals_k.rs"]
mod test_065_n_equals_k;

#[path = "checklist/test_066_n_equals_nlist_boundary.rs"]
mod test_066_n_equals_nlist_boundary;

#[path = "checklist/test_067_bulk_vs_streaming_build.rs"]
mod test_067_bulk_vs_streaming_build;

#[path = "checklist/test_068_duplicate_vectors_unique_ids.rs"]
mod test_068_duplicate_vectors_unique_ids;

#[path = "checklist/test_069_duplicate_id_upsert_surface.rs"]
mod test_069_duplicate_id_upsert_surface;

#[path = "checklist/test_070_duplicate_id_strict_reject.rs"]
mod test_070_duplicate_id_strict_reject;

#[path = "checklist/test_071_monotonic_sequential_ids.rs"]
mod test_071_monotonic_sequential_ids;

#[path = "checklist/test_072_reverse_sequential_ids.rs"]
mod test_072_reverse_sequential_ids;

#[path = "checklist/test_073_sparse_huge_ids.rs"]
mod test_073_sparse_huge_ids;

#[path = "checklist/test_074_id_zero_handling.rs"]
mod test_074_id_zero_handling;

#[path = "checklist/test_075_negative_ids_unrepresentable.rs"]
mod test_075_negative_ids_unrepresentable;

#[path = "checklist/test_076_delete_all_one_by_one.rs"]
mod test_076_delete_all_one_by_one;

#[path = "checklist/test_077_repopulate_after_full_deletion.rs"]
mod test_077_repopulate_after_full_deletion;

#[path = "checklist/test_078_purge_hub_list.rs"]
mod test_078_purge_hub_list;

#[path = "checklist/test_079_delete_fifty_percent.rs"]
mod test_079_delete_fifty_percent;

#[path = "checklist/test_080_delete_ninety_percent.rs"]
mod test_080_delete_ninety_percent;

#[path = "checklist/test_081_delete_ninety_nine_percent.rs"]
mod test_081_delete_ninety_nine_percent;

#[path = "checklist/test_082_repeated_delete_same_id.rs"]
mod test_082_repeated_delete_same_id;

#[path = "checklist/test_083_query_deleted_vector.rs"]
mod test_083_query_deleted_vector;

#[path = "checklist/test_084_update_far_jump_surface.rs"]
mod test_084_update_far_jump_surface;

#[path = "checklist/test_085_update_micro_shift_surface.rs"]
mod test_085_update_micro_shift_surface;

#[path = "checklist/test_086_rebuild_compaction.rs"]
mod test_086_rebuild_compaction;

#[path = "checklist/test_087_flat_vs_deep_structure.rs"]
mod test_087_flat_vs_deep_structure;

#[path = "checklist/test_088_disconnected_islands.rs"]
mod test_088_disconnected_islands;

#[path = "checklist/test_089_star_hub_collapse.rs"]
mod test_089_star_hub_collapse;

#[path = "checklist/test_090_collinear_chain.rs"]
mod test_090_collinear_chain;

#[path = "checklist/test_091_grid_lattice.rs"]
mod test_091_grid_lattice;

#[path = "checklist/test_092_clustered_skew.rs"]
mod test_092_clustered_skew;

#[path = "checklist/test_093_uniform_random_noise.rs"]
mod test_093_uniform_random_noise;

#[path = "checklist/test_094_low_intrinsic_dimension.rs"]
mod test_094_low_intrinsic_dimension;

#[path = "checklist/test_095_rebuild_id_stability.rs"]
mod test_095_rebuild_id_stability;
