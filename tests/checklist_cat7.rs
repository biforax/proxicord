//! 310-item adversarial checklist — Category 7 runner.
//!
//! Items 186-215: Persistence, Serialization & Crash Recovery.
//!
//! ENGINE REALITY (honest adaptation): the artifact format has
//! magic ("L2SPX001") / version (5) / FNV-1a-64 checksums
//! (`src/engines/storage.rs`), the atomic tmp-then-rename writer, the
//! checksummed `<path>.tomb` and `<path>.calib` sidecars, and the 12-check
//! verified load path (`src/load.rs`). There is NO WAL (rows 200-204) and no
//! compaction (row 214); disk-full simulation is unsafe on the shared host
//! (row 198 — the protected property is pinned through the atomic writer's
//! cleanup law instead). Every refusal this category pins is a NAMED refusal
//! on the real load path.
//!
//! One file per item under tests/checklist/, `MANIFEST.md` carries the status
//! of every row. Run: `cargo test --test checklist_cat7`.

#[path = "checklist/common.rs"]
mod common;

#[path = "checklist/test_186_save_reload_bit_exact_parity.rs"]
mod test_186;
#[path = "checklist/test_187_empty_index_save_reload.rs"]
mod test_187;
#[path = "checklist/test_188_tombstone_save_reload.rs"]
mod test_188;
#[path = "checklist/test_189_zero_byte_file_load.rs"]
mod test_189;
#[path = "checklist/test_190_truncated_index_load.rs"]
mod test_190;
#[path = "checklist/test_191_corrupted_magic_header.rs"]
mod test_191;
#[path = "checklist/test_192_bitflip_midfile_checksum.rs"]
mod test_192;
#[path = "checklist/test_193_forged_geometry_bounds_checks.rs"]
mod test_193;
#[path = "checklist/test_194_version_mismatch_refusal.rs"]
mod test_194;
#[path = "checklist/test_195_directory_path_load_save.rs"]
mod test_195;
#[path = "checklist/test_196_missing_file_load.rs"]
mod test_196;
#[path = "checklist/test_197_readonly_target_save.rs"]
mod test_197;
#[path = "checklist/test_198_enospc_atomic_writer_law.rs"]
mod test_198;
#[path = "checklist/test_199_atomic_overwrite.rs"]
mod test_199;
#[path = "checklist/test_200_wal_replay_absent.rs"]
mod test_200;
#[path = "checklist/test_201_wal_torn_tail_absent.rs"]
mod test_201;
#[path = "checklist/test_202_wal_corrupt_checksum_absent.rs"]
mod test_202;
#[path = "checklist/test_203_wal_empty_replay_absent.rs"]
mod test_203;
#[path = "checklist/test_204_wal_post_recovery_absent.rs"]
mod test_204;
#[path = "checklist/test_205_mmap_prewarm_lane.rs"]
mod test_205;
#[path = "checklist/test_206_four_gb_boundary.rs"]
mod test_206;
#[path = "checklist/test_207_relative_path_symlink.rs"]
mod test_207;
#[path = "checklist/test_208_unicode_path_save_load.rs"]
mod test_208;
#[path = "checklist/test_209_ten_round_trips_no_drift.rs"]
mod test_209;
#[path = "checklist/test_210_endian_header_gate.rs"]
mod test_210;
#[path = "checklist/test_211_export_rows_exact_parity.rs"]
mod test_211;
#[path = "checklist/test_212_open_save_load_no_handle_leak.rs"]
mod test_212;
#[path = "checklist/test_213_fsync_toggle_absent.rs"]
mod test_213;
#[path = "checklist/test_214_snapshot_during_compaction_absent.rs"]
mod test_214;
#[path = "checklist/test_215_corrupted_sidecars_refuse.rs"]
mod test_215;
