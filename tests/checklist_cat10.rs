//! 310-item adversarial checklist — Category 10 runner.
//!
//! Items 281-310: API, Configuration, Validation & Fuzzing.
//!
//! ENGINE REALITY (honest adaptation): the API is a Rust facade
//! (`ProxicordEngine`) + the async BMP uniform interface
//! (`EngineRequest`/`EngineResponse`, `execute_batch` = sequential dispatch,
//! per-item errors isolated in `EngineResponse::error`). Config is
//! `L2Config` (serde JSON); ids are u32 (row-ID space); there is no filter
//! parser to fuzz (row 300 — the JSON config parser IS fuzzed, row 289).
//! Networked payloads (289/290) are adapted to the BMP string-payload
//! surface with BOUNDED deterministic inputs. Fuzz rows (298/299/310) are
//! BOUNDED deterministic loops inside the test (5,000 mutated queries /
//! 3,000 mutated artifacts / 1,000 randomized search-config steps), not
//! libFuzzer, to respect the suite budget.
//!
//! One file per item under tests/checklist/, `MANIFEST.md` carries the status
//! of every row. Run: `cargo test --test checklist_cat10`.

#[path = "checklist/common.rs"]
mod common;

#[path = "checklist/test_281_zero_config_refusals.rs"]
mod test_281;
#[path = "checklist/test_282_negative_config_refusals.rs"]
mod test_282;
#[path = "checklist/test_283_extreme_m_parameters.rs"]
mod test_283;
#[path = "checklist/test_284_unknown_mode_name_refusal.rs"]
mod test_284;
#[path = "checklist/test_285_null_inputs_unrepresentable.rs"]
mod test_285;
#[path = "checklist/test_286_batch_length_mismatch.rs"]
mod test_286;
#[path = "checklist/test_287_empty_batch_noop.rs"]
mod test_287;
#[path = "checklist/test_288_duplicate_ids_in_batch.rs"]
mod test_288;
#[path = "checklist/test_289_json_config_fuzz_bounded.rs"]
mod test_289;
#[path = "checklist/test_290_oversized_payload_bounded.rs"]
mod test_290;
#[path = "checklist/test_291_json_nan_tokens_refused.rs"]
mod test_291;
#[path = "checklist/test_292_float_roundtrip_bit_exact.rs"]
mod test_292;
#[path = "checklist/test_293_f64_to_f32_overflow_caught.rs"]
mod test_293;
#[path = "checklist/test_294_deterministic_seed_byte_identical.rs"]
mod test_294;
#[path = "checklist/test_295_seed_variance_bounded.rs"]
mod test_295;
#[path = "checklist/test_296_stats_accuracy.rs"]
mod test_296;
#[path = "checklist/test_297_verified_readonly_state.rs"]
mod test_297;
#[path = "checklist/test_298_fuzz_query_api_bounded.rs"]
mod test_298;
#[path = "checklist/test_299_fuzz_file_loader_bounded.rs"]
mod test_299;
#[path = "checklist/test_300_filter_parser_fuzz_absent.rs"]
mod test_300;
#[path = "checklist/test_301_concurrent_config_inspection.rs"]
mod test_301;
#[path = "checklist/test_302_error_clarity_audit.rs"]
mod test_302;
#[path = "checklist/test_303_invalid_query_in_batch_isolated.rs"]
mod test_303;
#[path = "checklist/test_304_u32_max_id_roundtrip.rs"]
mod test_304;
#[path = "checklist/test_305_zero_dim_refusal.rs"]
mod test_305;
#[path = "checklist/test_306_huge_dim_preflight.rs"]
mod test_306;
#[path = "checklist/test_307_variable_k_batch.rs"]
mod test_307;
#[path = "checklist/test_308_cancel_mid_build.rs"]
mod test_308;
#[path = "checklist/test_309_double_close_unrepresentable.rs"]
mod test_309;
#[path = "checklist/test_310_differential_vs_bruteforce.rs"]
mod test_310;
