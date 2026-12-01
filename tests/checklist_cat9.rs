//! 310-item adversarial checklist — Category 9 runner.
//!
//! Items 246-280: Adversarial Data, Distribution Shift & Scale Stress.
//!
//! ENGINE REALITY (honest adaptation): the adversarial-data rows map WELL
//! (needles, floods, bimodal outliers, coordinate regimes, ordering
//! stability, distribution shift via the two-stage shadow build); the
//! HNSW-graph-specific rows (273-279) are N/A with executable absence
//! pins PLUS the honest IVF invariant adaptations (nearest-list
//! assignment audit, list-size bounds, full reachability, work-stat
//! ceilings); 280 pins the nprobe-sweep recall monotonicity. Exact-budget
//! rows require n <= 2000 (the whole corpus on the rerank axis); the
//! 20k/4000-scale rows ride the engine lanes. Shared fixtures:
//! `px_common.rs` + `common.rs` + `cx689.rs`. One file per item.
//!
//! Run: `cargo test --test checklist_cat9`.

#![allow(unused)]

#[path = "checklist/px_common.rs"]
mod px_common;

#[path = "checklist/common.rs"]
mod common;

#[path = "checklist/cx689.rs"]
mod cx689;

#[path = "checklist/test_246_anti_hub_orthogonal_queries.rs"]
mod test_246;
#[path = "checklist/test_247_train_clustered_query_uniform.rs"]
mod test_247;
#[path = "checklist/test_248_sequential_drift_two_stage.rs"]
mod test_248;
#[path = "checklist/test_249_near_duplicate_flood.rs"]
mod test_249;
#[path = "checklist/test_250_outlier_needle_rank1.rs"]
mod test_250;
#[path = "checklist/test_251_reverse_outlier_needle.rs"]
mod test_251;
#[path = "checklist/test_252_text_embedding_dim_hermetic.rs"]
mod test_252;
#[path = "checklist/test_253_mixed_norms_l2.rs"]
mod test_253;
#[path = "checklist/test_254_bimodal_quantization_collapse.rs"]
mod test_254;
#[path = "checklist/test_255_all_identical_20k.rs"]
mod test_255;
#[path = "checklist/test_256_one_hot_dense.rs"]
mod test_256;
#[path = "checklist/test_257_checkerboard_patterns.rs"]
mod test_257;
#[path = "checklist/test_258_scale_up_bounded_proxy.rs"]
mod test_258;
#[path = "checklist/test_259_micro_dataset_exact.rs"]
mod test_259;
#[path = "checklist/test_260_high_k_stress.rs"]
mod test_260;
#[path = "checklist/test_261_sorted_vs_shuffled_order.rs"]
mod test_261;
#[path = "checklist/test_262_cluster_by_cluster_order.rs"]
mod test_262;
#[path = "checklist/test_263_interleaved_order.rs"]
mod test_263;
#[path = "checklist/test_264_zipfian_query_skew.rs"]
mod test_264;
#[path = "checklist/test_265_uniform_cold_traffic.rs"]
mod test_265;
#[path = "checklist/test_266_identical_query_burst.rs"]
mod test_266;
#[path = "checklist/test_267_negative_coordinate_corpus.rs"]
mod test_267;
#[path = "checklist/test_268_tiny_coordinate_corpus.rs"]
mod test_268;
#[path = "checklist/test_269_huge_coordinate_corpus.rs"]
mod test_269;
#[path = "checklist/test_270_multimodal_block_mix.rs"]
mod test_270;
#[path = "checklist/test_271_almost_parallel_vectors.rs"]
mod test_271;
#[path = "checklist/test_272_nearly_identical_ordering.rs"]
mod test_272;
#[path = "checklist/test_273_no_alpha_assignment_audit.rs"]
mod test_273;
#[path = "checklist/test_274_list_size_bounds.rs"]
mod test_274;
#[path = "checklist/test_275_no_edges_assignment_determinism.rs"]
mod test_275;
#[path = "checklist/test_276_full_reachability.rs"]
mod test_276;
#[path = "checklist/test_277_no_orphans_after_purge.rs"]
mod test_277;
#[path = "checklist/test_278_cells_lists_work_audit.rs"]
mod test_278;
#[path = "checklist/test_279_distance_evals_audit.rs"]
mod test_279;
#[path = "checklist/test_280_recall_monotonicity_no_dips.rs"]
mod test_280;
