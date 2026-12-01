//! 310-item adversarial checklist — Category 8 runner.
//!
//! Items 216-245: Memory Safety, Sanitizer & Resource Stress.
//!
//! ENGINE REALITY (honest adaptation): the sanitizer harness rows
//! (ASan/UBSan/LSan/TSan) are N/A on the MSVC Windows toolchain (no
//! sanitizer runtime) with SEMANTIC adaptations pinned through the
//! engine's own layout verifier, overflow refusals and the RSS ledger;
//! the environment-controlled rows (hugepages/cgroup/swap) are N/A with
//! executable absence pins; the REAL rows (peak-RSS build gate, allocation
//! audit through a child-process counting allocator, OOM fail-closed
//! paths, K-cap, ISA lane parity via hermetic child legs, prefetch-lane
//! parity, FFI boundary, metrics cap) run for real. Shared fixtures:
//! `px_common.rs` + `common.rs` + `cx689.rs`. One file per item.
//!
//! NOTE: this binary carries a COUNTING global allocator (item 221's
//! file) — it only observes; behavior is unchanged.
//!
//! Run: `cargo test --test checklist_cat8`.

#![allow(unused)]

#[path = "checklist/px_common.rs"]
mod px_common;

#[path = "checklist/common.rs"]
mod common;

#[path = "checklist/cx689.rs"]
mod cx689;

#[path = "checklist/test_216_asan_absent_layout_verified.rs"]
mod test_216;
#[path = "checklist/test_217_ubsan_absent_overflow_refusals.rs"]
mod test_217;
#[path = "checklist/test_218_no_leak_churn_cycles.rs"]
mod test_218;
#[path = "checklist/test_219_fragmentation_churn_rss_bounded.rs"]
mod test_219;
#[path = "checklist/test_220_peak_rss_during_build.rs"]
mod test_220;
#[path = "checklist/test_221_query_memory_allocation_audit.rs"]
mod test_221;
#[path = "checklist/test_222_oom_paths_fail_closed.rs"]
mod test_222;
#[path = "checklist/test_223_search_on_512kib_stack.rs"]
mod test_223;
#[path = "checklist/test_224_hugepages_absent.rs"]
mod test_224;
#[path = "checklist/test_225_cgroup_absent.rs"]
mod test_225;
#[path = "checklist/test_226_swap_pressure_absent.rs"]
mod test_226;
#[path = "checklist/test_227_boundary_allocations.rs"]
mod test_227;
#[path = "checklist/test_228_capacity_overflow_refused.rs"]
mod test_228;
#[path = "checklist/test_229_huge_k_capped_to_live_set.rs"]
mod test_229;
#[path = "checklist/test_230_scalar_vs_batched_kernel_bit_identical.rs"]
mod test_230;
#[path = "checklist/test_231_isa_parity_digest_identical.rs"]
mod test_231;
#[path = "checklist/test_232_cold_icache_correctness.rs"]
mod test_232;
#[path = "checklist/test_233_prefetch_lane_parity.rs"]
mod test_233;
#[path = "checklist/test_234_alignment_audit.rs"]
mod test_234;
#[path = "checklist/test_235_slowest_query_breakdown.rs"]
mod test_235;
#[path = "checklist/test_236_no_gc_drop_burst_bounded.rs"]
mod test_236;
#[path = "checklist/test_237_ffi_boundary_parity_and_overhead.rs"]
mod test_237;
#[path = "checklist/test_238_gil_absent.rs"]
mod test_238;
#[path = "checklist/test_239_borrowed_input_contract.rs"]
mod test_239;
#[path = "checklist/test_240_query_bounds_exact.rs"]
mod test_240;
#[path = "checklist/test_241_stored_last_row_bounds.rs"]
mod test_241;
#[path = "checklist/test_242_destructor_order_clean.rs"]
mod test_242;
#[path = "checklist/test_243_reinit_100_cycles_same_path.rs"]
mod test_243;
#[path = "checklist/test_244_metrics_cap_bounded.rs"]
mod test_244;
#[path = "checklist/test_245_signals_absent_cancel_pinned.rs"]
mod test_245;
