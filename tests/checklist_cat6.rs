//! 310-item adversarial checklist — Category 6 runner.
//!
//! Items 151-185: Concurrency, Thread Safety & Lock Contention.
//!
//! ENGINE REALITY (honest adaptation): proxicord is a build-once IVF-PQ8 +
//! OPQ + F16 engine with a READ-AFTER-BUILD concurrency model — the read
//! side is the real concurrency surface; the mutable surface on a shared
//! engine is the shadow write path (add_vectors / merge_shadow /
//! remove_vectors) plus serialize (save_index). Rows are adapted onto
//! exactly that surface (readers + writers + savers + loaders + churn);
//! the HNSW-specific / WAL / NUMA / TSan rows are N/A with executable
//! absence pins. Every lane-contract row runs on the FORCED-CPU backend
//! (`build_engine_cpu`) — the auto plan may select the GPU/OpenCL lane on
//! this host, and the concurrency contract pinned here is the CPU
//! ExecutionEngine contract. Shared fixtures: `px_common.rs` + `common.rs`
//! + this range's `cx689.rs`. One file per item under tests/checklist/;
//! `MANIFEST.md` carries every row's status.
//!
//! Run: `cargo test --test checklist_cat6`.

#![allow(unused)]

#[path = "checklist/px_common.rs"]
mod px_common;

#[path = "checklist/common.rs"]
mod common;

#[path = "checklist/cx689.rs"]
mod cx689;

#[path = "checklist/test_151_read_only_saturation.rs"]
mod test_151;
#[path = "checklist/test_152_writer_plus_readers.rs"]
mod test_152;
#[path = "checklist/test_153_multi_writer_multi_reader.rs"]
mod test_153;
#[path = "checklist/test_154_readers_plus_deleters.rs"]
mod test_154;
#[path = "checklist/test_155_concurrent_hot_id_claim_storm.rs"]
mod test_155;
#[path = "checklist/test_156_insert_delete_same_id.rs"]
mod test_156;
#[path = "checklist/test_157_compaction_absent.rs"]
mod test_157;
#[path = "checklist/test_158_compaction_writes_absent.rs"]
mod test_158;
#[path = "checklist/test_159_save_during_writes_and_loads.rs"]
mod test_159;
#[path = "checklist/test_160_save_readers_unblocked.rs"]
mod test_160;
#[path = "checklist/test_161_thread_churn_500.rs"]
mod test_161;
#[path = "checklist/test_162_numa_surface_absent.rs"]
mod test_162;
#[path = "checklist/test_163_oversubscription_64_threads.rs"]
mod test_163;
#[path = "checklist/test_164_reader_starvation_write_flood.rs"]
mod test_164;
#[path = "checklist/test_165_writer_starvation_read_flood.rs"]
mod test_165;
#[path = "checklist/test_166_no_lockfree_mixed_storm.rs"]
mod test_166;
#[path = "checklist/test_167_tsan_absent_mixed_workload.rs"]
mod test_167;
#[path = "checklist/test_168_arc_reclamation_churn.rs"]
mod test_168;
#[path = "checklist/test_169_batch_parallelism_contention.rs"]
mod test_169;
#[path = "checklist/test_170_drop_arc_in_flight.rs"]
mod test_170;
#[path = "checklist/test_171_four_indexes_32_threads.rs"]
mod test_171;
#[path = "checklist/test_172_metrics_overhead_parity.rs"]
mod test_172;
#[path = "checklist/test_173_multi_index_cross_no_deadlock.rs"]
mod test_173;
#[path = "checklist/test_174_panic_safety_bad_query_amid_readers.rs"]
mod test_174;
#[path = "checklist/test_175_async_surface_absent.rs"]
mod test_175;
#[path = "checklist/test_176_simd_clobber_bit_exact.rs"]
mod test_176;
#[path = "checklist/test_177_cancel_is_build_side_only.rs"]
mod test_177;
#[path = "checklist/test_178_burst_spike_first_100.rs"]
mod test_178;
#[path = "checklist/test_179_read_write_waves.rs"]
mod test_179;
#[path = "checklist/test_180_row_lookup_vs_delete.rs"]
mod test_180;
#[path = "checklist/test_181_concurrent_stats.rs"]
mod test_181;
#[path = "checklist/test_182_engine_instance_churn.rs"]
mod test_182;
#[path = "checklist/test_183_wal_group_commit_absent.rs"]
mod test_183;
#[path = "checklist/test_184_allocator_absent_contention_report.rs"]
mod test_184;
#[path = "checklist/test_185_file_backed_shared_artifact.rs"]
mod test_185;
