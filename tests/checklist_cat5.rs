//! 310-item adversarial checklist — Category 5 runner.
//!
//! Items 126-150: Metadata Filtering & Hybrid Search.
//!
//! ENGINE REALITY (honest adaptation): proxicord is a build-once IVF-PQ8 +
//! OPQ + F16 engine with NO metadata filtering / hybrid-search surface — the
//! hybrid lane was measured DEAD and removed. Most rows in this category are
//! therefore N/A; each N/A file carries an EXECUTABLE absence pin
//! (`common::assert_no_metadata_surface`) so the numbering stays alive without
//! faking behavior tests. The rows that DO map to existing surfaces (126, 127,
//! 150) are adapted and pinned for real.
//!
//! One file per item under tests/checklist/, `MANIFEST.md` carries the status
//! of every row. Run: `cargo test --test checklist_cat5`.

#[path = "checklist/common.rs"]
mod common;

#[path = "checklist/test_126_full_selectivity_matches_unfiltered.rs"]
mod test_126;
#[path = "checklist/test_127_zero_selectivity_terminates.rs"]
mod test_127;
#[path = "checklist/test_128_needle_in_haystack_selectivity.rs"]
mod test_128;
#[path = "checklist/test_129_one_percent_selectivity_prefilter.rs"]
mod test_129;
#[path = "checklist/test_130_checkerboard_fifty_percent.rs"]
mod test_130;
#[path = "checklist/test_131_single_id_whitelist_filter.rs"]
mod test_131;
#[path = "checklist/test_132_single_id_blacklist_filter.rs"]
mod test_132;
#[path = "checklist/test_133_compound_and_filter.rs"]
mod test_133;
#[path = "checklist/test_134_compound_or_filter.rs"]
mod test_134;
#[path = "checklist/test_135_nested_not_negation.rs"]
mod test_135;
#[path = "checklist/test_136_numeric_range_filter_bounds.rs"]
mod test_136;
#[path = "checklist/test_137_fp_filter_edge_values.rs"]
mod test_137;
#[path = "checklist/test_138_string_case_sensitivity.rs"]
mod test_138;
#[path = "checklist/test_139_array_tag_membership.rs"]
mod test_139;
#[path = "checklist/test_140_empty_in_list.rs"]
mod test_140;
#[path = "checklist/test_141_missing_field_null_metadata.rs"]
mod test_141;
#[path = "checklist/test_142_metadata_update_visibility.rs"]
mod test_142;
#[path = "checklist/test_143_delete_with_metadata.rs"]
mod test_143;
#[path = "checklist/test_144_high_cardinality_metadata.rs"]
mod test_144;
#[path = "checklist/test_145_low_cardinality_boolean_flag.rs"]
mod test_145;
#[path = "checklist/test_146_filtered_k_exceeds_matches.rs"]
mod test_146;
#[path = "checklist/test_147_dynamic_filter_concurrent_inserts.rs"]
mod test_147;
#[path = "checklist/test_148_filter_expression_tree_depth.rs"]
mod test_148;
#[path = "checklist/test_149_unicode_metadata_strings.rs"]
mod test_149;
#[path = "checklist/test_150_brute_force_fallback_trigger.rs"]
mod test_150;
