# 310-Item Adversarial Checklist — MANIFEST

One row per checklist item. `tests/checklist/` holds ONE FILE PER TEST; each
range of items is compiled through a runner target (`tests/checklist_cat1.rs`,
`tests/checklist_cat2.rs`, ...) that includes the item files via `#[path]`
(`#![allow(unused)]`, shared fixtures per range in `px_common.rs` / `common.rs`).

Author agents: append your range's rows below — do not rewrite other ranges.
Statuses: `IMPLEMENTED` (native mapping), `ADAPTED (how)` (mapped onto what the
engine actually exposes), `N/A (reason)` (cannot map — never a fake pass).
A red test is kept red and documented as a FINDING with its exact repro.

Results snapshot (owner-agent ranges 1-60): `cargo test --test checklist_cat1`
→ 59 passed / 0 failed; `cargo test --test checklist_cat2` → 56 passed /
0 failed; combined runtime < 1 s (bounded budget honored).

## Category 1 — Mathematical & Distance Metric Correctness (items 1-35)

| # | File | Status |
|---|------|--------|
| 1 | test_001_l2_exact_zero.rs | IMPLEMENTED — self-distance exactly 0.0 pinned on rerank store, pipeline, and `exact_search` (F32 store) |
| 2 | test_002_cosine_self_similarity.rs | ADAPTED — cosine not first-class; unit-norm corpus + L2 equivalence (`cos = 1 - d2/2`); self cos-sim = 1.0 derived |
| 3 | test_003_inner_product_identity.rs | ADAPTED — IP derived through the L2 expansion `ip = (\|v\|²+\|w\|²-d2)/2`; all-ones identity `ip = sum(v)` verified for every row |
| 4 | test_004_triangle_inequality.rs | IMPLEMENTED — 1000 triplets, `sqrt(d2)` triangle inequality + 1e-3 epsilon |
| 5 | test_005_symmetry_check.rs | ADAPTED — L2 symmetry bit-identical (native); cosine half covered via the unit-vector equivalence |
| 6 | test_006_orthogonal_vectors_cosine.rs | ADAPTED — orthonormal basis: d2 = 2.0 ⟺ cosine distance 1.0; full-basis battery |
| 7 | test_007_opposite_vectors_cosine.rs | ADAPTED — unit v vs -v: d2 = 4.0 ⟺ cos -1.0 / cosine distance 2.0; pinned at dims 8 and 17 |
| 8 | test_008_magnitude_invariance_cosine.rs | ADAPTED — unit corpus: L2 ranking == cosine ranking at query scale 1/1000/0.001 (orthonormal corpus: exact set equality; random corpus: self stays rank 1). f32 near-tie resolution loss at s=1000 is pinned as f32 cancellation, NOT invariance |
| 9 | test_009_magnitude_sensitivity_l2_ip.rs | ADAPTED — L2 scale-sensitivity exact (999² = 998001); IP derived from L2 equals the direct dot product 1000; ranking shift pinned |
| 10 | test_010_zero_vector_query_l2.rs | IMPLEMENTED — zero query returns min-norm rows in norm order, distances == \|w\|², no NaN |
| 11 | test_011_zero_vector_query_cosine.rs | ADAPTED — 0/0 has no analog in L2 (`d2(0,w) = \|w\|²` finite); full-corpus answer, zero NaN/Inf, f64 brute parity pinned |
| 12 | test_012_zero_vector_in_index.rs | IMPLEMENTED — zero row in corpus; 100 seeded queries all match external brute force; zero-row distance == \|\|q\|\|² |
| 13 | test_013_all_negative_vectors.rs | IMPLEMENTED — [-100,-1] corpus; self-retrieval + f64 parity |
| 14 | test_014_alternating_sign_vectors.rs | IMPLEMENTED — d2(+1,-1 vs -1,+1) == 4d exactly at dims 8/16/17 (lane-mix discriminator); amplitude family battery |
| 15 | test_015_subnormal_floats.rs | ADAPTED — 1e-40 subnormal corpus: build OK, self-dist exactly 0, sub-vs-sub distances ≤ 1e-30 (underflow/FTZ both legal), sub-vs-normal == d·1.0, ordering pinned |
| 16 | test_016_large_magnitude_floats.rs | ADAPTED — 1e18 scale at d=8 keeps all intermediates < f32::MAX: every distance finite + algebraically exact; NaN = FINDING |
| 17 | test_017_tiny_magnitude_floats.rs | ADAPTED — 1e-20 scale: 1e-40 squares may underflow (legal); the 100x decade gap must produce a real distance and dominate the ordering |
| 18 | test_018_nan_injection_query.rs | IMPLEMENTED — `RetrievalError::NonFiniteQuery` ("non-finite") on direct API + ExecutionEngine funnel, first/mid/last coords; index uncorrupted after |
| 19 | test_019_inf_injection_query.rs | IMPLEMENTED — ±Inf refused by name on both funnels; 8-query poison burst leaves self-retrieval exact |
| 20 | test_020_nan_injection_insert.rs | IMPLEMENTED — build refuses NaN batch by name ("vector batch contains non-finite values"); NaN in first/mid/last row + minimal-corpus refusal |
| 21 | test_021_inf_injection_insert.rs | IMPLEMENTED — ±Inf and mixed batches refused by name |
| 22 | test_022_tie_breaking_determinism.rs | IMPLEMENTED — 50 identical rows: exact surface ties by ascending id (documented (dist, id) sort); pipeline deterministic repeat-to-repeat and across rebuilds |
| 23 | test_023_equidistant_hypersphere.rs | IMPLEMENTED — 64 unit-sphere rows from origin: all returned at d2 ~ 1.0 (near-ties by f32 norm rounding — sub-ulp differences are REAL distances, id-order pinned only on exact ties in item 22); deterministic repeats |
| 24 | test_024_single_dimension_dominance.rs | IMPLEMENTED — dominant-axis d2 == \|x1-x2\|² exactly (2500); equal-norm rows tie from the origin (norm-only) and split exactly off-axis |
| 25 | test_025_brute_force_parity_100.rs | IMPLEMENTED — n=100 k=100: pipeline == exact_search id set; recall ≥ 0.99 vs external f64 brute |
| 26 | test_026_brute_force_parity_1000.rs | IMPLEMENTED — n=1000 k=100: exact-budget pipeline reproduces the exact scan's top-100 10/10; recall ≥ 0.99 vs f64 |
| 27 | test_027_quantization_error_bound.rs | ADAPTED — PQ codes are internal; correlation measured as recall of the exact top-10 inside a PQ-ordered pool (pool 30 ≥ 0.8, pool 100 ≥ 0.95, full-pool control = 1.0) with probe coverage taken out (every list probed) |
| 28 | test_028_reranking_accuracy.rs | IMPLEMENTED — hard boundary queries: exact-budget top-1 == exact-scan top-1; rerank distances == exact f32 distances (f64-referenced) |
| 29 | test_029_negative_inner_product.rs | ADAPTED — all-negative corpus × all-positive query: every derived IP negative, engine ranking == f64 d2 ground truth, derived IP == direct dot product |
| 30 | test_030_unit_norm_verification.rs | ADAPTED — no internal normalization exists (L2-native, stores what it is given); normalized corpus == external cosine ground truth 10/10; unnormalized corpus == L2 ground truth |
| 31 | test_031_precision_drift_accumulators.rs | IMPLEMENTED — d=1536: engine distance within 5e-4 relative of BOTH the f64 reference and the naive f32 sequential accumulator; neighbor order == f64 order |
| 32 | test_032_binary_metric_parity.rs | ADAPTED — no Hamming/Jaccard metric; the exact identity d2 == popcount(XOR) on {0,1} vectors verified over every pair of a 32×64 binary corpus (integer-valued distances) |
| 33 | test_033_collinear_points_ordering.rs | IMPLEMENTED — ray 1v..32v from origin: ranks in exact k order, d2 == k²\|v\|², STRICTLY monotonic; from v: (k-1)²\|v\|² |
| 34 | test_034_negative_zero_handling.rs | IMPLEMENTED — -0.0 corpus produces bit-identical distances to the +0.0 twin; (+0)/(-0) rows are exact duplicates at 0.0 in one index; squared distances never -0.0 |
| 35 | test_035_max_float_boundary.rs | ADAPTED — near FLT_MAX: no panic, self-dist exactly 0.0, cross distances forced +Inf (never NaN — NaN = FINDING); OBSERVED: Inf-scoring rows are dropped from the exact-budget answer (pinned: n-1 hits, MAX row absent-or-last) |

## Category 2 — Dimensionality & SIMD / Hardware Boundary Cases (items 36-60)

Shared probe (`px_common.rs::dim_boundary_probe`): build → lists ≥ 1 →
self-retrieval ×3 → exact-budget pipeline == exact scan top-10 → f64
distance-value fidelity. Dims 1/2/3/7/63/64/65 are already pinned in
tests/stress_suite.rs at the SELF-RETRIEVAL level only — items 36-39/45/46
EXTEND with parity + value fidelity (no duplicated assertions).

| # | File | Status |
|---|------|--------|
| 36 | test_036_dim_1_vectors.rs | IMPLEMENTED (extends stress_suite) — full probe + exact scalar contract d2 == (x-y)² to the last ulp |
| 37 | test_037_dim_2_vectors.rs | IMPLEMENTED (extends) — full probe + 6×6 planar grid Pythagoras battery |
| 38 | test_038_dim_3_vectors.rs | IMPLEMENTED (extends) — full probe + 4³ lattice Pythagoras battery |
| 39 | test_039_dim_7_vectors.rs | IMPLEMENTED (extends) — full probe + all-pairs f64 fidelity (SSE tail) |
| 40 | test_040_dim_8_vectors.rs | IMPLEMENTED — AVX2 width: full probe + all-pairs fidelity + k=n answer contract |
| 41 | test_041_dim_15_vectors.rs | IMPLEMENTED — AVX-512 minus one: full probe + all-pairs fidelity |
| 42 | test_042_dim_16_vectors.rs | IMPLEMENTED — AVX-512 width: full probe + all-pairs fidelity |
| 43 | test_043_dim_17_vectors.rs | IMPLEMENTED — spill lane: full probe + tail-only d2 == 9.0 / wide d2 == 32.0 value pins |
| 44 | test_044_dim_31_vectors.rs | IMPLEMENTED — unrolled-loop tail: full probe + tail-only d2 == 16.0 |
| 45 | test_045_dim_63_vectors.rs | IMPLEMENTED (extends) — cache-line minus 4 B: full probe + 63rd-lane d2 == 25.0 |
| 46 | test_046_dim_64_vectors.rs | IMPLEMENTED (extends) — 256-byte width: full probe + all-pairs fidelity |
| 47 | test_047_dim_96_vectors.rs | IMPLEMENTED — DEEP1M dim: full probe + pipeline distance fidelity |
| 48 | test_048_dim_128_vectors.rs | IMPLEMENTED — SIFT1M dim: full probe + pipeline distance fidelity |
| 49 | test_049_dim_129_vectors.rs | IMPLEMENTED — SIFT1M+1: full probe + 129th-lane d2 == 36.0 |
| 50 | test_050_dim_384_vectors.rs | IMPLEMENTED — MiniLM dim (n=64 bounded build): full probe + self-dist 0.0 + fidelity |
| 51 | test_051_dim_768_vectors.rs | IMPLEMENTED — BERT/mpnet dim: full probe + self-dist 0.0 |
| 52 | test_052_dim_1024_vectors.rs | IMPLEMENTED — BGE-large dim: full probe + fidelity |
| 53 | test_053_dim_1536_vectors.rs | IMPLEMENTED — ada-002 dim: full probe + self-dist 0.0 |
| 54 | test_054_dim_3072_vectors.rs | IMPLEMENTED — text-embedding-3-large dim (n=64): full probe + fidelity |
| 55 | test_055_dim_4096_vectors.rs | IMPLEMENTED (extends stress_suite's F-PX-1 bounded-build pin) — LLM hidden-state dim: full probe + self-dist 0.0 |
| 56 | test_056_prime_dimensions.rs | IMPLEMENTED — primes 137/509/1021: full probe per prime + geometry pin (prime dim resolves to ONE full-width subquantizer: `quant.subdim == d`, m == 1) + last-lane d2 == 49.0 at each width |
| 57 | test_057_unaligned_buffer_query.rs | ADAPTED — safe Rust cannot express byte-level (+1) misalignment; FLOAT-offset windows (4..28-byte address shifts) with PERIODIC query patterns keep window content identical while the address genuinely shifts (pipeline answers identical + exact scan bit-identical); plus the stored-row surface: odd-dim rows load at every alignment class (d=17 → 68 B stride) with f64-exact values |
| 58 | test_058_dim_mismatch_insert_short.rs | IMPLEMENTED — n·(D-1) buffer refused by name ("not divisible"), no over-read, clean-counterpart control; dims 8/64/129 |
| 59 | test_059_dim_mismatch_insert_long.rs | IMPLEMENTED — n·(D+1) refused by name; dims 7/63/1536; single extra float refused |
| 60 | test_060_dim_mismatch_query.rs | IMPLEMENTED — D±1 queries refused by name on direct API (`InvalidDimension`) and execution funnel; batch: mismatched items refused PER-ITEM while healthy items answer |

## FINDINGS (red tests / engine defects discovered by this range)

### F-CL-1 — n=1 corpus with the shape-derived config PANICS (out-of-range: lifecycle items 63/305 territory) — CLOSED 2026-11-19
- Repro (2 lines, deterministic):
  ```rust
  let cfg = proxicord::engines::config::L2Config::from_shape(1, 8);
  proxicord::engines::index::IvfIndex::build(&vec![1.5f32; 8], 8, &cfg,
      proxicord::engines::config::RerankPrecision::F32);
  // thread panicked at src\utils\math.rs:181: assertion failed: n >= nlist
  ```
- Cause: `IvfIndex::build`'s nlist auto-scale clamps at a MINIMUM of 2
  (`sqrt(n).ceil().max(2.0)`), but n=1 cannot support two lists — the
  k-means helper's `assert!(n >= nlist)` then fires. A panic is never
  fail-closed; the build should refuse by name (or clamp nlist to 1).
- Discovered while scaffolding item 20's clean-corpus control (2026-11-18).
  NOT pinned as a red test here (outside items 1-60's contract — item 20's
  own assertions are green); handed to the breaker / lifecycle author with
  the repro above. test_020 documents the finding inline and uses n=2 as
  its minimal clean control.

### Pinned observed behaviors (not findings — recorded so the breaker does not re-litigate them)
- Inf-scoring rows (forced FLT_MAX overflow) are DROPPED from the
  exact-budget answer (item 35): sane fail-safe, pinned as n-1 hits.
- Fully-tied pipeline answers are deterministic but NOT id-ordered (item
  23); id-order is pinned only on the exact surface's exact ties (item 22).
- Prime dims resolve to one full-width PQ8 subquantizer (m=1, item 56) —
  the shape-derived geometry choice, not a bug.
- f32 near-tie resolution loss at query scale 1000 (item 8) is plain f32
  cancellation, documented and not pinned as cosine invariance.

---
*Ranges 61-310: appended by their author agents below.*

## Category 5 — Metadata Filtering & Hybrid Search (items 126-150)

Author-agent range (2026-11-18). Engine reality: proxicord has NO metadata
filtering / hybrid-search surface (the hybrid lane was measured DEAD and
removed) — the N/A block below is honest; every N/A file carries an
EXECUTABLE absence pin (`common::assert_no_metadata_surface`: the BMP op set,
capabilities, and serialized L2Config keys name no metadata/hybrid/attribute/
payload surface), so the numbering is alive without fake passes. Shared
fixtures: `tests/checklist/common.rs`; runner `tests/checklist_cat5.rs`.

| # | File | Status |
|---|------|--------|
| 126 | test_126_full_selectivity_matches_unfiltered.rs | ADAPTED — the engine's single unfiltered lane IS the 100%-selectivity case: top-10 == exact-scan hit set (recall 1.0) + per-id distance fidelity over 25 queries, bounded latency |
| 127 | test_127_zero_selectivity_terminates.rs | ADAPTED — all-rejected analogs on real surfaces: k=0 (`path == "empty_k0"`, empty answer) + a fully hard-purged index returns 0 hits for k=1/5/10 in both search lanes, fast termination |
| 128 | test_128_needle_in_haystack_selectivity.rs | N/A — no filter surface: no selectivity knob, no filtered candidate set to score (executable absence pin) |
| 129 | test_129_one_percent_selectivity_prefilter.rs | N/A — no pre-/post-filter crossover point exists (absence pin) |
| 130 | test_130_checkerboard_fifty_percent.rs | N/A — no filtered-out nodes / partition routing (absence pin) |
| 131 | test_131_single_id_whitelist_filter.rs | N/A — no id == X filter compile (absence pin) |
| 132 | test_132_single_id_blacklist_filter.rs | N/A — no id != X filter compile; the real id-ban surface (hard-purge tombstones) is pinned under item 188 (absence pin) |
| 133 | test_133_compound_and_filter.rs | N/A — no filter compiler, no AND (absence pin) |
| 134 | test_134_compound_or_filter.rs | N/A — no filter compiler, no OR (absence pin) |
| 135 | test_135_nested_not_negation.rs | N/A — no NOT / De Morgan surface (absence pin) |
| 136 | test_136_numeric_range_filter_bounds.rs | N/A — no metadata attributes, no range operators (absence pin) |
| 137 | test_137_fp_filter_edge_values.rs | N/A — no metadata values at all; the non-finite QUERY refusal is pinned under items 291/293/303 (absence pin) |
| 138 | test_138_string_case_sensitivity.rs | N/A — no string attributes (absence pin) |
| 139 | test_139_array_tag_membership.rs | N/A — no tag/IN surface (absence pin) |
| 140 | test_140_empty_in_list.rs | N/A — no IN operator; the real 0-result behaviors are pinned under item 127 (absence pin) |
| 141 | test_141_missing_field_null_metadata.rs | N/A — no fields to be missing (absence pin) |
| 142 | test_142_metadata_update_visibility.rs | N/A — no attributes to update in place (absence pin) |
| 143 | test_143_delete_with_metadata.rs | N/A — no metadata scans; the real delete contract (purged ids never resurface) is pinned under 188/127 (absence pin) |
| 144 | test_144_high_cardinality_metadata.rs | N/A — no attribute store / filter bitmap to measure (absence pin) |
| 145 | test_145_low_cardinality_boolean_flag.rs | N/A — no boolean attribute split (absence pin) |
| 146 | test_146_filtered_k_exceeds_matches.rs | N/A — no matching-count concept outside the whole index (absence pin) |
| 147 | test_147_dynamic_filter_concurrent_inserts.rs | N/A — no active filter for inserts to join; the plain concurrent write/read story is Category 6 territory (absence pin) |
| 148 | test_148_filter_expression_tree_depth.rs | N/A — no expression tree / parser stack; the JSON config reader's nesting guard is fuzzed under item 289 (absence pin) |
| 149 | test_149_unicode_metadata_strings.rs | N/A — no metadata strings; the real Unicode-path handling is pinned under items 207/208 (absence pin) |
| 150 | test_150_brute_force_fallback_trigger.rs | ADAPTED — the LaneGuard brute-force lane pinned for real on the FORCED-CPU backend (the lane contract is a CPU ExecutionEngine contract; on a GPU host the auto plan dispatches to the GPU lane whose stats.path differs): n=800 rides `stats.path == "bruteforce_small"` and matches the reference exact scan; n=1200 rides the pipeline lane, not brute force |

## Category 7 — Persistence, Serialization & Crash Recovery (items 186-215)

Author-agent range (2026-11-18). Real surfaces: the magic/version/FNV-1a
artifact envelope (`src/engines/storage.rs`), the atomic tmp-then-rename
writer, the checksummed `.tomb` and `.calib` sidecars, and the 12-check
verified load path (`src/load.rs`). No WAL (200-204), no compaction (214),
no fsync knob (213); ENOSPC simulation unsafe on the shared host (198).
Runner `tests/checklist_cat7.rs`.

| # | File | Status |
|---|------|--------|
| 186 | test_186_save_reload_bit_exact_parity.rs | ADAPTED (small corpus) — SIFT1M → 1200x16d: save → fresh-engine load → identical hits (ids AND distances, F32 store); two builds BYTE-IDENTICAL (build_ms slot stored ZEROED — determinism law); loaded index reports build_ms 0.0 |
| 187 | test_187_empty_index_save_reload.rs | ADAPTED — N=0 refused at BUILD (`IndexError::EmptyDataset`) and save refuses "no index built" leaving no file; then build→save→reload→shadow-add→merge→query works |
| 188 | test_188_tombstone_save_reload.rs | IMPLEMENTED — delete 30% → save (`.tomb` sidecar exists; a clean save writes none) → reload → purged ids never resurface in search or exact search; self-query on a purged row returns a live id |
| 189 | test_189_zero_byte_file_load.rs | IMPLEMENTED — 0-byte and 1/8/19-byte files → named "bad magic" refusal; engine intact afterwards |
| 190 | test_190_truncated_index_load.rs | IMPLEMENTED — cuts at 10%/50%/99% all refused; the 99% (1-byte tail) cut is caught by the NAMED checksum error |
| 191 | test_191_corrupted_magic_header.rs | IMPLEMENTED — magic flip → "bad magic"; version-field flip → named unsupported-version; checksum-window flip → checksum mismatch |
| 192 | test_192_bitflip_midfile_checksum.rs | IMPLEMENTED — single-bit flips at 25/50/75% → checksum mismatch every time, before any parse |
| 193 | test_193_forged_geometry_bounds_checks.rs | ADAPTED — IVF lists, not graph adjacency: (1) mid-payload flip → envelope checksum; (2) checksum-REPAIRED forgeries → the parser's named bounds checks (dim/subdim/m inconsistency, subdim=0 div-by-zero hardening, 2^60 length bomb) |
| 194 | test_194_version_mismatch_refusal.rs | IMPLEMENTED — versions 6/2/0xFFFFFFFF → "unsupported format version: N" (the gate accepts exactly {5,4,3}) |
| 195 | test_195_directory_path_load_save.rs | IMPLEMENTED — directory as load path → "storage io: ..."; save over a directory → clean failure, tmp residue removed, sibling artifact intact |
| 196 | test_196_missing_file_load.rs | IMPLEMENTED — missing path → "storage io: ..." wrapped OS error; engine untouched |
| 197 | test_197_readonly_target_save.rs | ADAPTED — chmod 0444 on a dir is a no-op on Windows: pinned on the READ-ONLY FILE (Windows rename refuses it; unix branch uses a read-only dir) → clean error, original artifact byte-identical, no tmp residue |
| 198 | test_198_enospc_atomic_writer_law.rs | ADAPTED (ENOSPC sim N/A — unsafe on shared host) — the protected property pinned through the real `write_atomic`: tmp consumed on success; on finalize failure the tmp sibling is REMOVED and the old artifact untouched |
| 199 | test_199_atomic_overwrite.rs | IMPLEMENTED — save B over A → the file is exactly B (never torn), loads with n=900, no .tmp residue |
| 200 | test_200_wal_replay_absent.rs | N/A — no WAL surface (capabilities/config scan); build-once artifact format has no committed-but-unflushed tail (absence pin) |
| 201 | test_201_wal_torn_tail_absent.rs | N/A — no WAL framing to tear (absence pin) |
| 202 | test_202_wal_corrupt_checksum_absent.rs | N/A — no per-record CRC to corrupt; artifact-level checksums pinned under 190-193/215 (absence pin) |
| 203 | test_203_wal_empty_replay_absent.rs | N/A — no WAL file at startup (absence pin) |
| 204 | test_204_wal_post_recovery_absent.rs | N/A — no crash recovery; the reload-then-insert story is pinned under item 187 (absence pin) |
| 205 | test_205_mmap_prewarm_lane.rs | ADAPTED — the real prewarm lane: `save_index_file_backed` → mmap `.rerank` sidecar → cold load (0 resident bytes) → `prewarm_f16` touches real bytes → results BIT-IDENTICAL before/after; cold-vs-warm latencies REPORTED not asserted (host-noise honest) |
| 206 | test_206_four_gb_boundary.rs | ADAPTED (>4GB fixture N/A — budget) — structural pin: forged n = 2^60 with a repaired checksum REFUSES (u64 format + count capping) — no 32-bit offset truncation path exists |
| 207 | test_207_relative_path_symlink.rs | ADAPTED — relative save/load + `../` resolution pinned; symlink leg best-effort (Windows privilege) with an explicit skip record |
| 208 | test_208_unicode_path_save_load.rs | IMPLEMENTED — spaces + emoji + non-ASCII dir/file: save → load → search parity lossless |
| 209 | test_209_ten_round_trips_no_drift.rs | ADAPTED — 10x load → +100 shadow-add/merge → save: monotonic growth, fresh rows retrievable; the 11th round-trip is BYTE-IDENTICAL (no serialization drift/bloat) |
| 210 | test_210_endian_header_gate.rs | ADAPTED — big-endian version field (0x05000000 read LE) → named unsupported-version refusal, never misparsed |
| 211 | test_211_export_rows_exact_parity.rs | ADAPTED — `row_f32` IS the raw-vector export: full-corpus export bit-exact (incl. a subnormal row) + a test-side flat scan over the export reproduces engine search ids+distances |
| 212 | test_212_open_save_load_no_handle_leak.rs | ADAPTED (best-effort) — lsof absent on Windows: kernel32 `GetProcessHandleCount` declared directly (windows-sys 0.52 lacks it) — 500 save/load cycles, handle growth < 300 (generous noise bound; parallel tests share the process) |
| 213 | test_213_fsync_toggle_absent.rs | N/A — no fsync knob / WAL; build-once atomic artifact (absence pin) |
| 214 | test_214_snapshot_during_compaction_absent.rs | N/A — no compaction/vacuum pass exists; snapshot-under-active-writes is item 159's territory (absence pin) |
| 215 | test_215_corrupted_sidecars_refuse.rs | IMPLEMENTED — corrupted `.tomb` magic → the WHOLE load refuses ("bad tombstone magic") while the index file stays intact; corrupted `.calib` → `load_verified` refuses at check `magic` by name |

## Category 10 — API, Configuration, Validation & Fuzzing (items 281-310)

Author-agent range (2026-11-18). Real surfaces: the Rust facade +
`ProxicordEngine`, the async BMP interface (`execute_batch` = sequential
dispatch, per-item error isolation), serde-JSON `L2Config`, u32 id space.
Fuzz rows are BOUNDED deterministic loops inside the tests (no libFuzzer).
Runner `tests/checklist_cat10.rs`.

| # | File | Status |
|---|------|--------|
| 281 | test_281_zero_config_refusals.rs | ADAPTED + FINDING (RED — CLOSED 2026-11-19) — dim=0/subdim=0 refuse cleanly by name; zero iteration counts build+answer. Former FINDING leg (exact repro below): `index.train_sample = 0` PANICKED instead of refusing — now GREEN: the build refuses train_sample=0 by name (fail-closed) |
| 282 | test_282_negative_config_refusals.rs | ADAPTED — usize fields make negatives unrepresentable in Rust; the serde boundary refuses negative nlist/subdim/balanced_nprobe config JSON with "invalid type" |
| 283 | test_283_extreme_m_parameters.rs | ADAPTED — nlist=1 chain, nlist=1024 (auto-capped to n/4), subdim=dim (m=1), subdim=1 (m=dim ≤ 64): all extremes BUILD and ANSWER; kernel cap MAX_M=64 asserted |
| 284 | test_284_unknown_mode_name_refusal.rs | ADAPTED — single-metric engine: the enum-name surface is `RetrievalMode`; unknown `L2_MODE` names refused with a descriptive error by `RetrievalMode::parse`; the constructor's lenient Production fallback never panics (global-lock guarded) |
| 285 | test_285_null_inputs_unrepresentable.rs | ADAPTED — Rust types cannot be null; the representable degenerates pinned: empty query slice, empty build buffer, empty path string — all refused by name, no panic |
| 286 | test_286_batch_length_mismatch.rs | IMPLEMENTED — 100 vectors/99 ids (and inverse) refused by name; NO index published, shadow untouched; the honest batch lands afterwards |
| 287 | test_287_empty_batch_noop.rs | IMPLEMENTED — empty shadow add = no-op; empty BMP batch = empty responses; empty OP_ADD payload refused ("empty query vector"); order preserved on a real batch |
| 288 | test_288_duplicate_ids_in_batch.rs | IMPLEMENTED + FINDING (RED, F-CL-3 — CLOSED 2026-11-19) — explicit error (not last-wins) at build ("vector IDs must be unique") and shadow level ("duplicate or deleted vector ID 7"), validated BEFORE mutation (shadow stays empty) — all refusal legs GREEN; the HONEST with-ids batch leg (bounded 10 s detector) is GREEN since the closure: the emit runs after the write-guard drop. A second test pins the reader-continues contract: a concurrent reader completes searches DURING a successful with-ids add on a shared engine (bounded, ledger-overlapped) |
| 289 | test_289_json_config_fuzz_bounded.rs | ADAPTED (bounded) — 2,000 deterministic mutated config JSONs (truncations, byte corruption, NaN/Infinity/1e400/u64-overflow tokens, 200-deep nesting vs serde_json's recursion guard, garbage): parse or refuse, NEVER panic |
| 290 | test_290_oversized_payload_bounded.rs | ADAPTED (bounded) — 500MB out of budget: a ~0.6 MB (2,500-vector) BMP payload ACCEPTED into the shadow; a mis-sized payload refused "not divisible by dim" BEFORE mutation |
| 291 | test_291_json_nan_tokens_refused.rs | IMPLEMENTED — serde_json refuses bare NaN/Infinity tokens at parse; the BMP payload DOES parse "NaN"/"inf" as f32 and the engine refuses the poisoned query by name ("non-finite") |
| 292 | test_292_float_roundtrip_bit_exact.rs | IMPLEMENTED + FINDING (RED, F-CL-3 — CLOSED 2026-11-19) — row_f32 bit-exact over the whole corpus, a subnormal row bit-exact through the auto-id add + merge, and f32 Display (the BMP text payload) round-trips every corpus float bit-exactly — all GREEN; the with-ids SUCCESS path leg (bounded 10 s detector) is GREEN since the closure |
| 293 | test_293_f64_to_f32_overflow_caught.rs | IMPLEMENTED — "1e100" overflows f64→f32 to +Inf; refused by name at the query, BMP query, insert-batch, and BMP OP_ADD entries; shadow untouched |
| 294 | test_294_deterministic_seed_byte_identical.rs | IMPLEMENTED — two builds, same seed + input order: identical footprint, BYTE-IDENTICAL artifacts, identical search answers |
| 295 | test_295_seed_variance_bounded.rs | ADAPTED (F-BK-4 re-pin, 2026-11-19) — 5 seeds over one corpus, recall@10 measured on the REAL ANN lane (RetrievalEngine::search at the shipped balanced budget, item-106's uniform discriminating distribution — the original index.exact_search measurement was seed-INDEPENDENT and tautological): every seed ≥ 0.60, max-min spread ≤ 0.15, AND the spread asserted genuinely non-zero (a seed-insensitive measurement re-reds). Measured: [0.813, 0.727, 0.780, 0.737, 0.797], spread 0.087 |
| 296 | test_296_stats_accuracy.rs | ADAPTED — stats contract: queries_total / vector_deletes / index_builds EXACT; shadow_len + n track adds/merges; purged ids never count in results; double-purge does not inflate counters |
| 297 | test_297_verified_readonly_state.rs | ADAPTED — read-only mode = the `Index<Verified>` type-state (mutation entries compile-time absent — trybuild gate): full 12-check load passes, queries serve at the certified point, the loaded artifact carries the stored ZERO build_ms, a second load reproduces the verdict |
| 298 | test_298_fuzz_query_api_bounded.rs | ADAPTED (bounded) — 5,000 deterministic mutated queries (garbage dims, NaN/±Inf/huge/subnormal injections, k 0..10,000) + 500 exact-lane calls: valid results (≤ k, sorted, unique ids, finite distances, real ids) or named refusals, never a panic |
| 299 | test_299_fuzz_file_loader_bounded.rs | ADAPTED (bounded) — 3,000 deterministic mutants: bit flips, truncations, forged n=2^60 / dim-inconsistency / subdim=0 with REPAIRED checksums, value-level corruption — refuse or parse into a shape-consistent index that answers; never panic/OOM |
| 300 | test_300_filter_parser_fuzz_absent.rs | N/A — no filter parser exists to fuzz (the engine's JSON parser IS fuzzed under 289) (absence pin) |
| 301 | test_301_concurrent_config_inspection.rs | ADAPTED — configuration()/index_info()/info()/metrics() read concurrently with an active search load on a shared handle: no torn reads (nlist/n asserted consistent), no deadlock |
| 302 | test_302_error_clarity_audit.rs | IMPLEMENTED — 13 refusal families triggered with message-shape asserts: dim mismatch, non-finite query, no index built (search+save), empty dataset, dim 0, non-finite insert, ragged buffer, duplicate id, shadow dim mismatch, bad magic, missing artifact, id-count mismatch |
| 303 | test_303_invalid_query_in_batch_isolated.rs | IMPLEMENTED (RECENTLY CLOSED — NonFiniteQuery) — 32-item BMP batch with NaN at #17: refused BY NAME ("non-finite") while items #1-16 and #18-32 succeed untouched (per-item error isolation) |
| 304 | test_304_u32_max_id_roundtrip.rs | ADAPTED — id space is u32 (2^53+1 unrepresentable, type-enforced): id = u32::MAX round-trips bit-exactly through build_with_ids → row_f32 → exact search; oversized DELETE ids refused by the BMP payload parser |
| 305 | test_305_zero_dim_refusal.rs | IMPLEMENTED — D=0 refused by name at IvfIndex::build, build_with_ids, engine.build (no index published); dim-0 query → "query dim 0 != index dim 16" |
| 306 | test_306_huge_dim_preflight.rs | ADAPTED (bounded) — no 1M-dim build: the planning memory preflight refuses the 4 TB corpus BY NAME against the real RAM probe; `Subdim::for_dim(1M)` resolves panic-free with m ≤ 64 and exact tiling; auto_scale_params labels the plan not-fitting-RAM |
| 307 | test_307_variable_k_batch.rs | ADAPTED — variable k IS per-request on the BMP batch: k=1/5/50/800 each return exactly k hits; k=1's top hit equals k=50's top hit |
| 308 | test_308_cancel_mid_build.rs | IMPLEMENTED — a pre-requested CancellationToken stops the build at the first safe point with the NAMED `IndexError::Cancelled`; token restore verified via the guard + a full build succeeds after; build_lock held so parallel tests never see the process-global flag |
| 309 | test_309_double_close_unrepresentable.rs | ADAPTED — Rust ownership makes double-free unrepresentable; the close-equivalents pinned: double load (idempotent), double OP_DELETE of one id (success, honest deleted=1/deleted=0 accounting), consistent search surface, clean drop |
| 310 | test_310_differential_vs_bruteforce.rs | IMPLEMENTED (bounded) — 1,000 randomized deterministic insert-free search-config steps vs exact parity on the n=800 brute-force lane, FORCED-CPU backend (the lane is a CPU ExecutionEngine contract; the GPU lane is a different surface): Phase 1 (500 steps, strict id-set + distance parity); Phase 2 (500 steps with hard-purge waves: prefix parity, purged ids never surface, exact returns min(k, live)) |

### FINDINGS (author range 126-150 / 186-215 / 281-310)

**F-CL-2 — `index.train_sample = 0` PANICS instead of a clean config
refusal (item 281) — CLOSED 2026-11-19 (was pinned RED).**
- Repro (deterministic):
  ```rust
  let mut cfg = /* any buildable L2Config */;
  cfg.index.train_sample = 0;
  proxicord::engines::index::IvfIndex::build(&data /* any finite corpus */,
      16, &cfg, proxicord::engines::config::RerankPrecision::F32);
  // debug: assertion failed: n >= nlist (src\utils\math.rs, kmeans)
  // release: rng.gen_range(0..0) in the k-means++ init
  ```
- Cause: `IvfIndex::build` computes
  `train_sample = config.index.train_sample.min(n)` with no zero-guard, so
  `sample_indices(n, 0, ..)` yields an empty training sample and
  `crate::utils::math::kmeans` panics on it. A panic is never fail-closed;
  the build should refuse by name (or clamp train_sample to ≥ nlist).
- Pinned red (never weakened) in
  `test_281_zero_config_refusals.rs::item_281_finding_train_sample_zero_must_refuse_cleanly`
  — the leg turns green the moment the engine refuses (or degenerates
  safely) instead of panicking.

**F-CL-3 — `add_vectors_with_ids` with a VALID batch SELF-DEADLOCKS the
engine (items 288 + 292) — CLOSED 2026-11-19 (was pinned RED via bounded
detectors).**
- Repro (deterministic, hangs forever):
  ```rust
  let mut e = /* any built engine (e.g. build_engine(400, 16, ..)) */;
  e.add_vectors_with_ids(&two_fresh_vectors, &[400, 401], 16); // never returns
  ```
- Cause: `src/api/mod.rs::ProxicordEngine::add_vectors_with_ids` evaluates
  `self.shadow_len()` (an `index_mgr.read()`) as the emit argument WHILE the
  `mgr` write guard is still alive — std's RwLock is non-reentrant (Windows
  SRWLOCK: shared-acquire under exclusive on the same thread blocks
  forever). Every SUCCESSFUL with-ids add hangs; every REFUSAL path returns
  before the emit and is safe (pinned green in test_288). The write path's
  other emitters (`merge_shadow`, `remove_vectors`) scope their write guard
  before emitting and are safe.
- Impact: the entire explicit-id write path (`add_vectors_with_ids`, the
  multi-vector chunked-document surface) is unusable — the shadow is
  mutated, then the caller hangs forever holding the write lock, wedging
  every other reader/writer on the engine.
- Pinned red, BOUNDED (10 s timeout detectors on throwaway engines, so the
  suite never wedges) in `test_288_duplicate_ids_in_batch.rs` and
  `test_292_float_roundtrip_bit_exact.rs`; both legs turn green the moment
  the emit is moved outside the write-guard scope.

Results snapshot (author range): `cargo test --no-fail-fast --test
checklist_cat5 --test checklist_cat7 --test checklist_cat10` → cat5
25 passed / 0 failed (0.7 s); cat7 30 passed / 0 failed (2.7 s); cat10
28 passed / 3 failed — the 3 reds are exactly the FINDING legs above
(F-CL-2 in test_281, F-CL-3 in test_288/test_292, each bounded) — total
≈ 16 s, well inside the 4-minute budget.

### Pinned observed behaviors (not findings — recorded so the breaker does not re-litigate them)
- The 100%–0% selectivity rows (126/127) ride the engine's real lane
  contracts: k=0 is a VALID request (`path == "empty_k0"`), and a fully
  hard-purged index answers empty immediately in both lanes.
- Item 186: the artifact's build_ms slot is stored ZEROED by the
  determinism law — a loaded index reports build_ms 0.0 by design (no
  wall-clock in hashed evidence).
- Item 295's variance bound is adapted (every seed ANN-lane recall@10 ≥ 0.60,
  spread ≤ 0.15 — the checklist's 0.2% figure was measured on the owner's
  engine); measured values are printed at run time for the breaker. F-BK-4
  (2026-11-19): the measurement moved from index.exact_search (seed-
  independent, tautological) to the real ANN lane at the balanced budget.
- Item 212's handle-growth bound (< 300 over 500 cycles) is generous by
  design: parallel test threads share the process handle count.
- Item 303's per-item batch isolation is the RECENTLY CLOSED NonFiniteQuery
  contract — pinned through `execute_batch` as the item asks.

## Category 3 — Index Lifecycle, Graph Topology & Edge States (items 61-95)

Author-agent range (2026-11-19). Engine reality: build-once IVF-PQ — no graph,
no upsert, no compaction. The REAL mutation surface is the hard-purge
tombstones + shadow buffer + full rebuild; ids are an explicit u32 space
(`build_with_ids`). Runner `tests/checklist_cat3.rs`; shared fixtures
`px_common.rs` (house corpora/budgets) + this range's `cx34.rs` (engine-level
helpers).

| # | File | Status |
|---|------|--------|
| 61 | test_061_query_empty_index.rs | ADAPTED — N=0 is unreachable by construction: flat AND streaming builds REFUSE by name (`IndexError::EmptyDataset`); every search surface refuses "no index built" and k=0 does not bypass the gate |
| 62 | test_062_delete_on_empty_index.rs | ADAPTED — purge on a not-built engine is accepted (tombstone pre-registration, counted) and leaves no poisoned state (a later build serves normally); out-of-domain purge on a built index leaves the rows untouched |
| 63 | test_063_single_element_index.rs | ADAPTED + FINDING (RED, F-CL-1 — CLOSED 2026-11-19) — green leg: explicit nlist=1 builds and serves K=1/K=10 = exactly 1 result (min(k,n)) on both surfaces; former RED leg (the shape-derived config PANICS on a clean n=1 corpus) now GREEN: the auto-scale is clamped to n (n=1 -> nlist=1, closure shape B) |
| 64 | test_064_n_smaller_than_k.rs | IMPLEMENTED — N=5 K=50: exactly 5 = the whole id domain, no padding, on exact scan + pipeline + facade; f64 distance fidelity |
| 65 | test_065_n_equals_k.rs | IMPLEMENTED — N=10 K=10 returns every element, distance-faithful, over multiple queries |
| 66 | test_066_n_equals_nlist_boundary.rs | ADAPTED — no graph M/layer promotion (absence stated); the list-geometry boundary: nlist requests > n/2 cap at max(2, n/4) (16→4, 8→2, 32→8) and the capped index answers fully |
| 67 | test_067_bulk_vs_streaming_build.rs | ADAPTED — bulk build vs `build_streaming_chunked` (the incremental path that EXISTS): bit-identical answers + equal footprints across chunk sizes 64/512; latencies reported, not asserted |
| 68 | test_068_duplicate_vectors_unique_ids.rs | IMPLEMENTED (extends stress_suite's identical-corpus pin) — 500 identical rows: K=500 returns ALL at exactly 0.0, ties by ascending id; bounded build |
| 69 | test_069_duplicate_id_upsert_surface.rs | ADAPTED — no upsert: the delete leg HOLDS (purged id 42 never resurfaces, both lanes); the re-insert leg REFUSES by name ("duplicate or deleted vector ID 42"); the new vector lands under a fresh append-only id |
| 70 | test_070_duplicate_id_strict_reject.rs | IMPLEMENTED (extends 288) — strict reject on ALL THREE id surfaces (build_with_ids "unique", set_vector_ids "duplicate vector ID 5", shadow in-batch) + recovery through the auto-id surface (the with-ids SUCCESS path is owned and pinned by item 288; F-CL-3 CLOSED 2026-11-19) |
| 71 | test_071_monotonic_sequential_ids.rs | IMPLEMENTED — identity ids 0..N-1: no translation tables stored, public_id/row_for_id exact, search answers == f64 truth, facade agrees |
| 72 | test_072_reverse_sequential_ids.rs | IMPLEMENTED — reversed id vector: every row/id maps exactly, search answers in the reversed id space == f64 truth; reversed vs identity builds answer the same rows (insertion order irrelevant; exact-tie sets compared) |
| 73 | test_073_sparse_huge_ids.rs | ADAPTED — u32 id space (2^62/UINT64_MAX-1 unrepresentable, type-enforced): sparse ids incl. u32::MAX-1 build+search correctly; n stays 5 (HashMap id map — no dense max_id array) |
| 74 | test_074_id_zero_handling.rs | IMPLEMENTED + FINDING (RED, F-CL-5 — CLOSED 2026-11-19) — id 0 is first-class on the direct + facade EXACT surfaces (rank 1, purge honored, re-insert refused by name); former RED leg (the accelerated (OpenCL) lane reports ROW indices instead of public ids) now GREEN: the GPU result assembly maps rows through public_id; a THIRD leg pins the full purge x GPU contract (purged ids never resurface, live rows fill k, ids match the exact lane set-for-set; machine-scoped to OpenCL-present hosts) |
| 75 | test_075_negative_ids_unrepresentable.rs | ADAPTED — negatives unrepresentable (u32 everywhere, compile-time); the type boundary pinned through the u32 extremes (0 and u32::MAX build/search; extreme purges accepted without collateral) |
| 76 | test_076_delete_all_one_by_one.rs | ADAPTED — 200 one-by-one purges: mid-flood answers stay live-only, the delete counter tracks every purge, 100% purge → EMPTY on both lanes (tombstone flood to 100%) |
| 77 | test_077_repopulate_after_full_deletion.rs | ADAPTED — old ids permanently refused after a full purge; re-population via auto-assigned fresh ids + merge: full self-retrieval on the new rows, no old id resurfaces; n counts old(tombstoned)+new physical rows, live count == n |
| 78 | test_078_purge_hub_list.rs | ADAPTED — the hub analog = the largest IVF list: purging ALL its members leaves navigation clean (no purged id resurfaces; exact lane fills K with live rows; top-1 == the live f64 truth) |
| 79 | test_079_delete_fifty_percent.rs | ADAPTED — 50% seeded-LCG purge: recall@10 vs the LIVE f64 truth == 1.0 (≥ 98% required), no purged id in any answer, exact lane fills K with live rows, latency bounded |
| 80 | test_080_delete_ninety_percent.rs | ADAPTED — 90% tombstone flood: filter-before-top-k still fills K=10 with LIVE results, prompt termination (tombstones are a query-time filter — nothing to stall) |
| 81 | test_081_delete_ninety_nine_percent.rs | ADAPTED — 99% flood on the pipeline lane (n=2000): terminates quickly, only live ids in the answer, the live self row still reachable |
| 82 | test_082_repeated_delete_same_id.rs | IMPLEMENTED (extends 309) — 10 purges of id 42: idempotent, the counter says exactly 1 (honest accounting), distinct ids count individually, the rest of the index intact |
| 83 | test_083_query_deleted_vector.rs | IMPLEMENTED (extends 188) — self-query of a purged row: X absent from both lanes at every k, the exact lane fills K with live rows, post-purge rank 1 is a live f64 top-3 neighbor |
| 84 | test_084_update_far_jump_surface.rs | ADAPTED — no update: far jump = purge + fresh-id insert + merge; found near B (rank 1, d≈0), the old id gone from every lane, A's answers stay local |
| 85 | test_085_update_micro_shift_surface.rs | ADAPTED — micro shift via purge + fresh id: the UPDATED geometry is live (the returned distance equals the analytic d·eps²), the old id stays purged |
| 86 | test_086_rebuild_compaction.rs | ADAPTED — no compaction pass (absence stated); the documented equivalent = full rebuild from live rows: n halves, index+rerank bytes shrink, purged ids resolve to None, recall intact on the same public ids |
| 87 | test_087_flat_vs_deep_structure.rs | ADAPTED — no HNSW layers/mL (absence stated); the structure sweep nlist=1 (single flat list) vs 64 (deeply partitioned): both exact under the full budget |
| 88 | test_088_disconnected_islands.rs | ADAPTED — two islands (gap 1e4; the checklist's 1e10 is unrepresentable at f32 — ulp 1024): reachability BY CONSTRUCTION (list offsets sum == n), self-retrieval + exact recall on both islands, no cross-island contamination, minimum-beam lands on its own island at nprobe=2 (the 1-probe case is F-CL-4) |
| 89 | test_089_star_hub_collapse.rs | ADAPTED — center + 999 equidistant rim: the hub query pulls the whole star (K=N) without stalling (bounded wall clock), every rim point at d2≈1.0, rim self-retrieval |
| 90 | test_090_collinear_chain.rs | ADAPTED — 1000 points on a line in 16D: distances follow the analytic (t_i-t_q)² law, strict ascent at the chain ends (mid-chain symmetric ties disclosed), recall@10 exact at the ends / ≥ 0.9 mid-chain (tie boundary) |
| 91 | test_091_grid_lattice.rs | ADAPTED — 12³ lattice: self-retrieval unique everywhere, the origin ring pinned exactly (d2=100, ids 1/12/144), the axis distance law exact, recall@10 ≥ 0.9 (tie-rich lattice) |
| 92 | test_092_clustered_skew.rs | IMPLEMENTED — 99/1 skew: dense recall@10 == 1.0, ALL 20 outliers self-retrieve at rank 1 with fellow-outlier neighbors; the nprobe=1 outlier behavior reported (F-CL-4 territory) |
| 93 | test_093_uniform_random_noise.rs | ADAPTED — uniform 128D (hardest case): exact-budget recall == 1.0 + f64 fidelity, bounded build; the recall/nprobe curve measured+reported, only non-decreasing asserted (superset argument) |
| 94 | test_094_low_intrinsic_dimension.rs | ADAPTED — 10D→128D via an exact orthonormal frame (Gram-Schmidt over seeded LCG): the isometry survives the engine's f32 distances, answers match the 10D f64 truth set-for-set, self-retrieval rank 1 |
| 95 | test_095_rebuild_id_stability.rs | ADAPTED — after the rebuild-compaction EVERY live id reconstructs its bit-exact vector, purged ids resolve to None, self-retrieval keeps the same public id on both lanes |

## Category 4 — Query Parameters & Search Mechanics (items 96-125)

Author-agent range (2026-11-19). The query-parameter surface maps well:
`PathBudget` (nprobe / rerank_top / time_budget_us) is the efSearch/patience
analog, `execute_batch` is the batch lane, `exact_search_all` is the
enumeration a radius/threshold filter consumes. Runner
`tests/checklist_cat4.rs`.

| # | File | Status |
|---|------|--------|
| 96 | test_096_k_zero_query.rs | IMPLEMENTED (extends stress_suite's direct-API pin) — k=0 is a VALID empty request on every surface: facade ("empty_k0"), facade exact, direct retrieval, `IvfIndex::exact_search`, the batch lane (per-item, healthy items untouched), post-purge |
| 97 | test_097_k_one_query.rs | IMPLEMENTED — K=1 == the exact/f64 baseline top-1 on 25 sampled queries (pipeline + facade), distance faithful |
| 98 | test_098_k_ten_query.rs | IMPLEMENTED — K=10 recall@10 == 1.0 vs f64 on 25 queries, well-formed, distance-faithful; the facade lane agrees |
| 99 | test_099_k_hundred_query.rs | IMPLEMENTED — K=100 recall@100 == 1.0 vs f64, sorted+unique end to end, deep-rank distance fidelity |
| 100 | test_100_k_thousand_query.rs | ADAPTED — exact budget: K=1000 fills exactly 1000 sorted unique (the deep answer's top-100 still exact); the production rerank budget honestly caps the answer (reported, well-formed, never garbage) |
| 101 | test_101_k_extreme_heap.rs | ADAPTED — K=10000: the answer caps at N (800 facade / 1200 exact-budget pipeline) sorted unique within a hard time bound — the K-sized allocation risk is structurally absent (keep = min(k, n)) |
| 102 | test_102_k_exceeds_n.rs | IMPLEMENTED — K=500 on N=120: exactly 120 = the whole corpus, ordering == the f64 full ranking, facade agrees |
| 103 | test_103_nprobe_minimum_beam.rs | ADAPTED + FINDING (RED, F-CL-4 — CLOSED 2026-11-19) — green: nprobe=1 completes cleanly, cells_searched == 1, nprobe=0 clamps to 1, recall reported; former RED leg (the 1-path beam probed a fixed list 0 at nprobe=1) now GREEN: probe_order_into selects the argmin unconditionally (n >= 1) |
| 104 | test_104_nprobe_below_k.rs | ADAPTED — nprobe=2 K=50: graceful pool-bounded answers (≤ K, sorted, unique, in-domain), self rank 1, cells == 2; the answer-size range reported |
| 105 | test_105_nprobe_full_scan_recall.rs | IMPLEMENTED — full probe (nprobe = nlist, rerank = n): recall@10 == 1.0 AND set equality with the engine's exact scan over 20 queries |
| 106 | test_106_monotonic_recall_vs_nprobe.rs | IMPLEMENTED — nprobe sweep [16, 64, 128, 192, 256] on a 256-list uniform corpus (the discriminating distribution; clustered corpora saturate): recall@100 non-decreasing, measured values printed |
| 107 | test_107_monotonic_latency_vs_nprobe.rs | ADAPTED — n=8000: avg latency grows with nprobe (endpoints pinned, no step cliff > 10x, hard per-query bound); strict per-step monotonicity NOT asserted (sub-ms host jitter — disclosed) |
| 108 | test_108_result_ordering.rs | IMPLEMENTED — ascending distances on every surface (exact scan / pipeline / facade / facade exact) × K ∈ {1, 5, 10, 100} × 15 queries, every list checked pairwise |
| 109 | test_109_result_uniqueness.rs | IMPLEMENTED — zero duplicate ids on the same surface×K grid + the 16-query batch lane |
| 110 | test_110_batch_size_one.rs | IMPLEMENTED — batch-1 == single execute 1-for-1 (ids exact, distances ≤ 1e-4) on the n=1200 fused lane; the latency baseline reported |
| 111 | test_111_batch_size_sixteen.rs | IMPLEMENTED — batch-16: order preserved (query_id echo), per-item 1-for-1 parity vs the singles |
| 112 | test_112_batch_size_256_parity.rs | IMPLEMENTED — batch-256: 1-for-1 id + distance parity vs 256 singles, input order, bounded wall clock |
| 113 | test_113_batch_empty.rs | IMPLEMENTED — empty batch → empty response immediately; a real batch right after answers normally |
| 114 | test_114_radius_zero_exact_match.rs | ADAPTED — no radius surface (absence stated); radius=0 on the exhaustive enumeration (`exact_search_all`): exactly ONE hit at exactly 0.0 (the self row), reproducing the exact-match-only contract |
| 115 | test_115_radius_inf_bounded.rs | ADAPTED — radius=Inf = the unfiltered enumeration: the whole corpus once, sorted, all distances finite (incl. a 1e6-scale query), bounded time |
| 116 | test_116_empty_match.rs | ADAPTED — 0-qualifying = a sub-nearest caller-side cutoff over the enumeration → EMPTY (the query is perturbed off-grid so the nearest distance is > 0); the boundary radius includes exactly the nearest row; plus the engine's own empty answer (fully purged → empty, both lanes) |
| 117 | test_117_time_cap_patience.rs | ADAPTED — the real patience knob is per-request: `budget.time_budget_us` — a 1us budget FAILS OPEN (answers immediately, `budget_exhausted`, no garbage), a generous cap preserves the full answer bit-for-bit, unlimited reports false; the `L2_QUERY_TIME_CAP_US` lane resolves to 0 (no cap) when unset |
| 118 | test_118_sequential_queries_no_leak.rs | ADAPTED — the reused state is the thread-local SEARCH_SCRATCH (visited bitsets N/A): 1000 sequential pipeline queries — the bookend answer BIT-IDENTICAL first-vs-last, well-formed throughout, fresh-engine parity |
| 119 | test_119_counter_wrap_stability.rs | ADAPTED — no u16 generation counter exists (absence stated); 65,536 sequential queries (the uint16 wrap count) on one thread: zero degradation, the bookend answer identical, the post-wrap pipeline answer == the exact scan |
| 120 | test_120_threshold_cutoff_fidelity.rs | ADAPTED — no threshold parameter; the caller-side cutoff over the exact distances selects the f64 top-10 within ONE boundary row (f32-vs-f64 rounding disclosed: inside the top-12, contains the top-9); a sub-nearest T → empty; T=Inf → the whole finite corpus |
| 121 | test_121_include_vectors_row_f32.rs | ADAPTED (extends 292) — no include_vectors flag; every returned hit's `row_f32` reconstructs the inserted vector BIT-EXACTLY (F32 store), including a merged shadow row |
| 122 | test_122_include_payload_absent.rs | N/A — no payload/metadata surface at all: the serialized L2Config, the capability list, and the Candidate type carry no metadata field (executable absence pin) |
| 123 | test_123_preallocated_out_buffer.rs | ADAPTED — no FFI pointer surface (safe Rust); the caller-owned buffer surface is `dist_batch_prefetched` (an exact-length buffer filled == the per-id dist bit-exactly, an empty ids+buffer call is a no-op) + `dist_partial_batch` (F32 partial == full; F16 partial ≤ full) |
| 124 | test_124_self_query_rank_one.rs | IMPLEMENTED — EVERY row of n=1200 queried under the exact budget: self rank-1 rate 1.0 (≥ 0.999 required), printed |
| 125 | test_125_adversarial_hubness_query.rs | ADAPTED — hubs = the engine's cluster centroids + the global mean: well-formed answers, recall@10 ≥ 0.6 (the adversarial floor, measured+printed), the latency tail bounded (max ≤ 10x p50 + hard bound), deterministic repeats |

### FINDINGS (author range 61-95 / 96-125)

**F-CL-4 — `probe_order_into` at nprobe=1 ALWAYS probes list 0 (the minimum
beam ignores the routing metric) — CLOSED 2026-11-19.**
- Repro (deterministic, 3 lines):
  ```rust
  let dists = index.coarse_distances(&query);
  // dists = [1.6e9 (centroid 0, a far side), ..., 0.34 (centroid 4, the nearest), ...]
  proxicord::engines::routing::probe_order(&dists, 1) // -> [(dists[0].to_bits(), 0)]  WRONG
  proxicord::engines::routing::probe_order(&dists, 2) // -> the two nearest, correct
  ```
- Cause: `src/engines/routing.rs::probe_order_into` guards the selection with
  `if n > 1 { out.select_nth_unstable_by(...) }` — at nprobe=1 the selection is
  SKIPPED and the (unsorted) vec is truncated to its FIRST element, which is
  `dists[0]` in centroid order, not the argmin. Every 1-probe search scans a
  FIXED list independent of the query: self-retrieval at nprobe=1 fails for
  every row outside list 0, and the minimum beam's recall/latency is that of
  list 0. nprobe >= 2 is correct.
- Discovered by items 88/103 (2026-11-19) on the two-islands corpus (an
  island-A 1-probe query answered island-B rows). Pinned red in
  `test_103_nprobe_minimum_beam.rs::item_103_finding_nprobe1_must_probe_the_nearest_list`
  (both the pure-function repro and the pipeline consequence via
  `stats.scanned_vectors` == the probed list's size). The leg turns green the
  moment the `n == 1` case selects the argmin like every other case. Item 88's
  minimum-beam leg rides nprobe=2 (documented) so the island routing contract
  stays green.

**F-CL-5 — the accelerated (OpenCL) lane reports ROW INDICES instead of public
ids for non-identity id spaces — CLOSED 2026-11-19.**
- Repro (deterministic on hosts with an available OpenCL device):
  ```rust
  let ids: Vec<u32> = (0..64u32).rev().collect();   // row i -> id 63-i
  e.build_with_ids(vectors, &ids, 16)?;
  let r = e.search(&vectors[63 * 16..64 * 16], 5)?; // row 63's own query
  r.hits[0].id // 63 (the ROW index) — the exact surface returns 0 (correct)
  ```
- Cause: `src/runtime/gpu/opencl_backend.rs`'s result assembly consumes the
  kernel's row ids verbatim (`out_id` -> `Candidate.id`; the rerank pass scores
  the same row indices) and never consults `row_to_id`. With the default
  identity id space (row == id) the defect is invisible. The lane also
  bypasses the <= 1000 brute-force shortcut (the GPU dispatch happens before
  `ExecutionEngine::execute`'s small-dataset path), and a tombstoned row can
  resurface there under its row index (the facade's post-filter compares the
  reported id against the purged PUBLIC ids).
- Discovered by item 74 (2026-11-19). Pinned red in
  `test_074_id_zero_handling.rs::item_074_finding_accelerated_lane_must_report_public_ids`.
  MACHINE NOTE: red only where an OpenCL device claims support (this host);
  on a CPU-only host the lane declines (`Ok(None)` -> golden CPU path) and the
  leg passes — the finding stands either way, scoped to the accelerated lane.
- Item 74's green legs pin the id-0 contract on the surfaces that map
  correctly (direct `IvfIndex`, facade exact search, direct retrieval layer)
  plus the purge / strict-reinsert refusals by name.

### Pinned observed behaviors (not findings — recorded so the breaker does not re-litigate them)
- Item 62: purging out-of-domain ids COUNTS in `vector_deletes` (a tombstone
  insert is a pre-registered deletion, not a row lookup) — pinned as observed.
- Items 69/77: tombstoned ids can NEVER be re-inserted ("duplicate or deleted
  vector ID ...") — the append-only id space is by design; re-population rides
  auto-assigned fresh ids.
- Items 79-81/86: tombstones are a query-time filter — physical rows stay
  until the rebuild; `index_info().n` counts tombstoned rows.
- Item 100: the production rerank budget honestly caps K > N answers (47 hits
  observed for K=1000 on n=1200) — the completeness contract lives on the
  exact budget.
- Item 104: nprobe < K answers are pool-bounded (may under-fill K) — graceful,
  never garbage.
- Items 110-112: `execute_batch` parity vs `execute` is EXACT on ids and
  <= 1e-4 on distances (the fused shared-LUT lane).
- Item 117: a 1us time budget on a 6000-row query returns the fail-open prefix
  with `budget_exhausted == true` (an empty hit list is a legal degraded
  answer).
- Item 74's accelerated-lane leg and item 103's minimum-beam leg are the only
  reds in this range; both are the bounded FINDING legs above.

Results snapshot (author range 61-125): `cargo test --no-fail-fast --test
checklist_cat3 --test checklist_cat4` -> cat3 42 tests: 40 passed / 2 failed
(the F-CL-1 + F-CL-5 red legs); cat4 37 tests: 36 passed / 1 failed (the
F-CL-4 red leg) — combined runtime < 1 s.

## Category 6 — Concurrency, Thread Safety & Lock Contention (items 151-185)

Author-agent range (2026-11-18). Engine reality: build-once IVF-PQ with a
READ-AFTER-BUILD concurrency model — the READ side (search / exact /
row_f32 / info / metrics, all behind the `index_mgr` RwLock read guard) is
the real concurrency surface; the mutable surface on a shared engine is the
shadow write path (`add_vectors` auto-id adds + `merge_shadow` list splices
+ `remove_vectors` hard-purge tombstones) plus serialize (`save_index`, the
atomic writer under the read guard). Rows are adapted onto exactly that
surface; every lane-contract row runs on the FORCED-CPU backend
(`engine_cpu` in `cx689.rs` — the auto plan may select the GPU/OpenCL lane
on this host). All builds ride the cancel-window-retrying wrappers
(`engine_cpu` / `ix_build` / `engine_build`): the process-global
CancellationToken windows (items 177/245) legitimately refuse a build raced
into them — the engine is correct, the harness shares one token. Shared
fixtures: `px_common.rs` + `common.rs` + `cx689.rs`. Runner
`tests/checklist_cat6.rs`.

| # | File | Status |
|---|------|--------|
| 151 | test_151_read_only_saturation.rs | ADAPTED — thread sweep [1,2,4,8,16,32] (64/128 dropped: house thread bound): every saturated read answers IDENTICALLY to the single-thread baseline (no torn reads) + no contention collapse (qps(4) > qps(1)); the full scaling table REPORTED |
| 152 | test_152_writer_plus_readers.rs | ADAPTED — 1 writer (auto-id shadow adds + merges, the honest write lane; the explicit-id lane was F-CL-3-deadlocked, CLOSED 2026-11-19) + 32 readers: zero errors, answers sorted/unique/in-domain as the index grows n -> n+200 |
| 153 | test_153_multi_writer_multi_reader.rs | ADAPTED — 8 concurrent writers + 8 readers on ONE shared engine: no lost adds, no id collisions (a collision would show as a short index; n+320 exact), readers never error |
| 154 | test_154_readers_plus_deleters.rs | ADAPTED — 4 purger threads + 9 reader threads with a shared OBSERVED-PURGE ledger: tombstone coherence pinned against ids already purged (point-in-time law); post-storm exact sweep returns exactly n-160 live ids |
| 155 | test_155_concurrent_hot_id_claim_storm.rs | ADAPTED — no upsert/overwrite surface exists (the duplicate-id refusal is item 288); the real hot-key contention = the shared shadow id-assignment scan: 16 threads claim concurrently, every vector lands UNIQUE (n+96 exact, all retrievable) |
| 156 | test_156_insert_delete_same_id.rs | ADAPTED — insert+merge hammer vs 200x remove_vectors([99]) + readers, wrapped in the bounded detector (throwaway engine): 99 never resurfaces once purged, adds land collision-free, live count exact (n+119) |
| 157 | test_157_compaction_absent.rs | N/A — no compaction/vacuum pass exists (build-once artifact model); executable absence pin (capabilities + config name no compact/vacuum surface) |
| 158 | test_158_compaction_writes_absent.rs | N/A — same absence, separate row (absence pin) |
| 159 | test_159_save_during_writes_and_loads.rs | ADAPTED — saver thread serializes 10 snapshots WHILE a writer merges AND a loader engine loads from disk: every snapshot loads cleanly (atomic writer), every loaded n is a legal point-in-time value (n0 + multiples of 8), loaded engines answer |
| 160 | test_160_save_readers_unblocked.rs | ADAPTED — 10 saves vs 16 reader threads: readers never error, p99 stays bounded (5 s guard) while serialization runs; save wall-times REPORTED |
| 161 | test_161_thread_churn_500.rs | ADAPTED — 500 spawn/drop one-query threads (house-bound half-scale of the 1,000): every churned thread answers identically to the pre-churn baseline; post-churn engine bit-identical |
| 162 | test_162_numa_surface_absent.rs | N/A — conditional row ("if multi-socket") + no thread-pinning surface in the engine (absence pin: config names no numa/affinity/pinning) |
| 163 | test_163_oversubscription_64_threads.rs | ADAPTED (64 threads on the host cores, house thread bound) — no livelock/priority inversion: the oversubscribed wave completes (60 s guard), every answer bit-identical to the sequential baseline; QPS REPORTED |
| 164 | test_164_reader_starvation_write_flood.rs | ADAPTED — 4 write-flood threads (400 adds + merges) vs 8 readers: every reader query completes; post-flood p99 bounded (5 s wedge guard, measured p99s REPORTED); the flood lands exactly (n+400) |
| 165 | test_165_writer_starvation_read_flood.rs | ADAPTED — 16 reader threads saturate the read path; ONE writer must complete add+merge: bounded 10 s guard (Rust std RwLock on Windows SRWLock is not writer-fair — this IS the checklist's question; measured writer latency REPORTED); whole test inside the bounded detector |
| 166 | test_166_no_lockfree_mixed_storm.rs | N/A (no lock-free neighbor lists to race — one std RwLock; ABA/memory-ordering class unrepresentable) + ADAPTED leg: 16-thread mixed add/purge/search storm, ledger-coherent, accounting exact |
| 167 | test_167_tsan_absent_mixed_workload.rs | N/A (toolchain: no TSan runtime on MSVC Windows) + ADAPTED leg: the mixed insert/purge/merge/search workload invariant-wise — zero errors, exact accounting, ledger-coherent purges, bit-identical post-storm determinism |
| 168 | test_168_arc_reclamation_churn.rs | ADAPTED — the reclamation mechanism IS Arc refcounting + deep index clones: 2,000 Arc clones + 500 deep clones across 8 threads while readers traverse; every clone answers bit-identically, drops clean, engine intact |
| 169 | test_169_batch_parallelism_contention.rs | ADAPTED — the batch surface is the BMP execute_batch (sequential dispatch by contract): 16 threads x 256 requests concurrently; no wedge (bounded wall), every batch item == the single-query answer |
| 170 | test_170_drop_arc_in_flight.rs | ADAPTED — Rust lifetime law: queries in flight HOLD Arc clones (all complete correctly while an owner releases); a deep-cloned IvfIndex OUTLIVES the dropped engine and answers identically afterwards |
| 171 | test_171_four_indexes_32_threads.rs | IMPLEMENTED — 4 engines, 32 threads rotating over all 4: every answer equals its engine's own sequential baseline (no cross-index bleed), no deadlock |
| 172 | test_172_metrics_overhead_parity.rs | ADAPTED — no per-thread counters exist (one engine-wide observability store): answers parity engine-facade (metrics on) vs raw RetrievalEngine lane (metrics off) bit-exact + throughput parity within 10x (measured QPS REPORTED); counters verified live |
| 173 | test_173_multi_index_cross_no_deadlock.rs | IMPLEMENTED — the mirrored cross-handle pattern (A reads A / writes B; B reads B / writes A + 4 cross readers): completes inside the bounded detector (throwaway engines); post-storm both engines answer their full-content brute-force reference exactly |
| 174 | test_174_panic_safety_bad_query_amid_readers.rs | IMPLEMENTED — NaN + wrong-dim queries injected on 1 thread amid 31 valid threads on the SAME engine: named refusals (never a panic), valid threads' answers bit-identical to baseline, engine intact afterwards |
| 175 | test_175_async_surface_absent.rs | N/A (no async runtime — the BMP trait is async-trait, the core is synchronous; block_on only) + ADAPTED leg: 8 threads drive the async batch funnel concurrently, per-item answers == single-query answers (absence pin for tokio/async-std) |
| 176 | test_176_simd_clobber_bit_exact.rs | IMPLEMENTED — heavy search (SIMD kernels) vs 4 f32 matmul burner threads: answers collected under the FP load are BIT-EXACT (id order + distance bits) to the quiescent baseline |
| 177 | test_177_cancel_is_build_side_only.rs | N/A (no mid-query cancellation surface — searches are budget-bounded) + ADAPTED leg: the real cancel story (build-side CancellationToken) stops at the safe point with the named Cancelled error while readers on a separate engine serve untouched; the budget-bounded 1-us search still answers sorted |
| 178 | test_178_burst_spike_first_100.rs | ADAPTED — 300 ms idle then a 100-query instant burst on 4 threads: every cold answer bit-identical to the warm baseline; cold p99 bounded (2 s guard); cold/warm latency ratio REPORTED (CPU frequency scaling = host noise) |
| 179 | test_179_read_write_waves.rs | ADAPTED — 50 alternating pure-read / pure-write (add+merge) waves: no gradual degradation (last-wave p50 <= 10x first-wave), answers well-formed throughout, write waves land exactly (n+100) |
| 180 | test_180_row_lookup_vs_delete.rs | ADAPTED — row_f32(42) hammered vs 100x remove_vectors([42]) + query hammer: row_f32 never tears (bytes bit-identical whenever present); queries drop 42 the moment its purge is observable; the store row is RETAINED by design (positional alignment law — documented, not a use-after-free) |
| 181 | test_181_concurrent_stats.rs | IMPLEMENTED — 8 stat-hammer threads (index_info / metrics / info / shadow_len) vs a mutator: no torn reads (n always a legal snapshot value), queries_total monotone, no deadlock across 400 stat calls |
| 182 | test_182_engine_instance_churn.rs | ADAPTED (no client handles exist — the embedding surface is the engine object) — 200 construct/build/search/drop cycles while a live engine serves: live answers bit-identical throughout, churn completes cleanly |
| 183 | test_183_wal_group_commit_absent.rs | N/A — no WAL surface (consistent with items 200-204); executable absence pin; the real durable-write contention story (concurrent save_index) is pinned under 159/160 |
| 184 | test_184_allocator_absent_contention_report.rs | N/A (allocator not swappable — the crate deliberately uses the system allocator; no jemalloc/mimalloc, absence pin) + ADAPTED leg: 32-thread allocation-churn storm p50/p99/QPS measured and REPORTED with a 5 s wedge guard |
| 185 | test_185_file_backed_shared_artifact.rs | ADAPTED (multi-PROCESS spawn out of budget) — the real shared-artifact surface: save_index_file_backed (mmap .rerank sidecar), then 8 INDEPENDENT engines mmap the same artifact concurrently: all load cleanly and answer BIT-IDENTICALLY to each other (same pages), ids == the resident engine |

## Category 8 — Memory Safety, Sanitizer & Resource Stress (items 216-245)

Author-agent range (2026-11-18). The sanitizer harness rows are N/A on the
MSVC Windows toolchain (no ASan/UBSan/LSan/TSan runtime) with SEMANTIC
adaptations through the engine's own verifier, overflow refusals and the RSS
ledger; environment-controlled rows (hugepages/cgroup/swap) are N/A with
executable absence pins. REAL rows: peak-RSS build gate, allocation audit
via a CHILD-PROCESS counting global allocator (the counting shim is compiled
into this binary — observe-only), OOM fail-closed paths, huge-K cap, ISA
lane parity via hermetic child legs (the `L2_CONSUME_SIMD` cache is
process-global read-once — in-process A/B is impossible, so the two legs run
as fresh single-test child processes of this binary), prefetch-lane parity,
C-ABI parity, metrics cap. Runner `tests/checklist_cat8.rs`.

| # | File | Status |
|---|------|--------|
| 216 | test_216_asan_absent_layout_verified.rs | N/A (toolchain: no ASan on MSVC Windows) + SEMANTIC ADAPT: RerankStore::verify_layout (declared vs actual geometry), full-corpus distance sweep (finite, non-negative), byte-accounting laws, whole-store row_f32 bit-exact round trip |
| 217 | test_217_ubsan_absent_overflow_refusals.rs | N/A (toolchain: no UBSan) + SEMANTIC ADAPT: the u32 row-capacity gate refuses n=2^32 by name BEFORE any multiplication; distance algebra (self ~0, cross finite/non-negative) over a whole corpus; additive byte accounting |
| 218 | test_218_no_leak_churn_cycles.rs | N/A (no LSan/Valgrind on host) + SEMANTIC ADAPT: 30 build/populate/query/drop cycles in a HERMETIC CHILD PROCESS (a parallel suite shares one process RSS — the child runs the cycles ALONE) with the per-cycle RSS ledger — growth < 128 MB absolute AND late-cycle drift < 64 MB (a clean single-test process); measured numbers REPORTED |
| 219 | test_219_fragmentation_churn_rss_bounded.rs | ADAPTED (bounded: alternating 1500/600-vector builds x 12 cycles, run in a HERMETIC CHILD PROCESS so the process RSS ledger measures only this churn) — no fragmentation ratchet: final and late-average RSS drift < 128 MB; measured numbers REPORTED |
| 220 | test_220_peak_rss_during_build.rs | ADAPTED (bounded fixture; measured in a HERMETIC CHILD PROCESS with a warmup build keeping the one-time runtime init OUT of the window) — peak-RSS delta around the measured build < 512 MB (no hidden 2x-copy blowup), post-build delta < 128 MB; numbers REPORTED |
| 221 | test_221_query_memory_allocation_audit.rs | ADAPTED (honest instrumentation) — a counting #[global_allocator] compiled into the binary + a CHILD-PROCESS leg (single test, single thread) measure heap-allocation EVENTS over 1000 steady-state queries: bounded ceiling (catches an O(N)-per-query storm); measured per-query figure REPORTED |
| 222 | test_222_oom_paths_fail_closed.rs | ADAPTED (no allocator-shim injection on this toolchain) — the real fail-closed paths: LRU cache DROPS over-capacity inserts (ledger stays 0), eviction storm bounded at cap, huge-but-refusable build (n=2^32) refuses by name pre-allocation, engine healthy after all refusals |
| 223 | test_223_search_on_512kib_stack.rs | ADAPTED (traversal is iterative — no recursive graph/filter descent exists to starve) — a full search battery runs to completion on a RESTRICTED 512 KiB stack thread |
| 224 | test_224_hugepages_absent.rs | N/A (environment-controlled: no THP sysfs on this Windows host, no madvise surface in the engine) — executable absence pin |
| 225 | test_225_cgroup_absent.rs | N/A (environment-controlled: no cgroup mounts on this host; tightening host RAM out of bounds) — executable absence pin |
| 226 | test_226_swap_pressure_absent.rs | N/A (environment-controlled: forcing swap on a shared host is unsafe; no swap surface in the engine) — executable absence pin; the hermetic cold-page lane is item 205 |
| 227 | test_227_boundary_allocations.rs | ADAPTED — the engine's real allocator-ish surfaces: MemoryEngine LRU at boundary sizes (cap-1 accepted / cap accepted+evicts / cap+1 dropped, ledger exact), rerank row tiling exact at dims 8/17/63, track_alloc/track_free exact |
| 228 | test_228_capacity_overflow_refused.rs | IMPLEMENTED — capacity 10^10 x D=1536: the u32 row-id gate refuses by name; the planning preflight refuses the 61 TB raw corpus BY NAME against the REAL RAM probe; the auto-scaler computes the plan as pure f64 math (no overflow) and labels it not-fitting-RAM |
| 229 | test_229_huge_k_capped_to_live_set.rs | IMPLEMENTED — k = INT32_MAX and usize::MAX on a small index: exactly min(k, live) hits, sorted/unique, no OOM (the live set caps before any K-sized allocation); the BMP text-protocol k path caps identically |
| 230 | test_230_scalar_vs_batched_kernel_bit_identical.rs | N/A (strict-aliasing violations unrepresentable in safe Rust) + executable leg: the same stored rows scored by the per-row scalar kernel and the batched prefetched kernel over the same immutable memory are BIT-IDENTICAL across the whole corpus |
| 231 | test_231_isa_parity_digest_identical.rs | ADAPTED (REAL lane toggle, hermetic legs) — L2_CONSUME_SIMD's cache is process-global read-once, so the two legs run as CHILD PROCESSES of this binary (fresh env per leg): default (SIMD consume ON) vs L2_CONSUME_SIMD=0 (scalar) produce BYTE-IDENTICAL id+distance-bit digests over 40 seeded queries |
| 232 | test_232_cold_icache_correctness.rs | ADAPTED (timing honest) — queries interleaved with heavy unrelated f32 code answer BIT-IDENTICALLY to the clean baseline; p50/max deltas REPORTED, never asserted (host noise) |
| 233 | test_233_prefetch_lane_parity.rs | ADAPTED (REAL surface) — RerankStore::dist_batch_prefetched (the software-prefetch kernel) vs dist: bit-identical over the whole corpus in sequential AND far-jump id order; timing delta REPORTED |
| 234 | test_234_alignment_audit.rs | ADAPTED (safe Rust cannot express sub-4-byte alignment) — the misalignment/overrun hunt pinned structurally: row tiling exact, layout verifier passes, full-corpus distance sweep finite at the worst tail-loop dims (8/17/31/63), raw-row round trips bit-exact |
| 235 | test_235_slowest_query_breakdown.rs | ADAPTED (bounded) — 400 queries on a pipeline engine; the SLOWEST query's full engine-side breakdown (path/difficulty/risk/cells/scored/rerank/scanned/predictor overhead/escalated/stage times) is REPORTED; stats self-consistency asserted; single-outlier attribution deliberately not claimed |
| 236 | test_236_no_gc_drop_burst_bounded.rs | N/A (Rust has no GC) — absence pin + the adjacent real question: build+drop teardown pauses during a query burst bounded (2 s guard), measured max pause REPORTED |
| 237 | test_237_ffi_boundary_parity_and_overhead.rs | ADAPTED (REAL C ABI) — proxicord_open/proxicord_search driven from Rust on a saved artifact: identical ids AND distance bits vs the Rust lane at the same shipped operating point; NULL/negative error contract pinned; per-lane latencies REPORTED (no ratio assertion) |
| 238 | test_238_gil_absent.rs | N/A — no Python binding / GIL anywhere in the stack (absence pin); the multi-thread no-serialization story is pinned for real under item 151 |
| 239 | test_239_borrowed_input_contract.rs | ADAPTED (compile-level + behavioral) — the search surface takes the query by BORROW (fn-pointer signature pin); the same borrowed slice re-searched is bit-identical (no hidden mutation); a window into a larger buffer searches identically to the standalone copy |
| 240 | test_240_query_bounds_exact.rs | N/A (PROT_NONE guard pages need unsafe mmap — unsafe-to-force per house rules) + executable bounds pin: the C ABI reads EXACTLY dim floats (adjacent buffer slots untouched after the call) and refuses dim±1 with the named -2; the Rust API dim gate re-pinned |
| 241 | test_241_stored_last_row_bounds.rs | N/A (same guard-page reasoning for stored vectors) + executable bounds pin: the LAST store row scored bit-identically by both kernels, raw bytes round-trip exactly, self-distance ~0; verify_layout as the structural guard |
| 242 | test_242_destructor_order_clean.rs | ADAPTED (no ASan/TSan harness — 216/167 cover the toolchain) — drop-order pinned executably: engine dropped while clone-held queries are mid-flight (all complete correctly), a saver serializes concurrently, and the SURVIVING deep-cloned index answers bit-identically afterwards |
| 243 | test_243_reinit_100_cycles_same_path.rs | ADAPTED — 100 build -> save-to-same-path -> drop -> load-from-same-path cycles: every loaded engine answers bit-identically to the cycle-0 reference (no path-state contamination); a fresh build answers identically too |
| 244 | test_244_metrics_cap_bounded.rs | IMPLEMENTED — 20,001 queries: the latency histogram stays the FIXED 16-bucket shape, the event ring caps at 2048, the counter set is flat, every query observed exactly once |
| 245 | test_245_signals_absent_cancel_pinned.rs | N/A (Windows console: no SIGTERM semantics; delivering CTRL_C to this process would kill the cargo run) + ADAPTED to the real signal-adjacent surface (console ctrl handler + cooperative CancellationToken): a mid-batch cancel request stops the next BUILD at the safe point with the named error, landed batches stay intact, token restore completes everything (absence pin for signal config) |

## Category 9 — Adversarial Data, Distribution Shift & Scale Stress (items 246-280)

Author-agent range (2026-11-18). The adversarial-data rows map WELL onto the
engine; exact-budget rows require n <= 2000 (the whole corpus on the rerank
axis, `exact_budget`); the HNSW-graph rows (273-279) are N/A with executable
absence pins PLUS the honest IVF invariant adaptations (nearest-list
assignment audit via the public `list_ids`/`centroids`, list-size bounds,
full reachability, work-stat ceilings). Runner `tests/checklist_cat9.rs`.

| # | File | Status |
|---|------|--------|
| 246 | test_246_anti_hub_orthogonal_queries.rs | ADAPTED — anti-hub queries constructed LITERALLY: orthonormalized centroid span projected out (d=32, nlist=16 leaves a null space), so every query is orthogonal to every entry-point centroid; full-probe answers == brute force, partial-probe recall >= 0.1 (measured, REPORTED) |
| 247 | test_247_train_clustered_query_uniform.rs | ADAPTED — clustered corpus, uniform OOD queries over the bounding box: full-probe parity exact, partial-probe recall >= 0.05 (measured, REPORTED), latency bounded |
| 248 | test_248_sequential_drift_two_stage.rs | ADAPTED — the honest two-stage build: cluster B (+1000 drift) arrives via shadow add + merge_shadow: B rows self-retrieve rank 1, full-probe parity == brute force for sampled A AND B queries after the merge |
| 249 | test_249_near_duplicate_flood.rs | ADAPTED (bounded: 1500 clones at 1e-6 + 100 far tail rows) — the base query returns 100 sorted unique ~zero-distance hits, tail rows keep their own rank 1 (connectivity intact), top-10 == brute force |
| 250 | test_250_outlier_needle_rank1.rs | ADAPTED (bounded: 1500 in [-1,1] + 1 at [1000]*16) — the needle is rank 1 at ~0 distance on BOTH the exact-budget and shipped balanced lanes; top-10 == brute force |
| 251 | test_251_reverse_outlier_needle.rs | ADAPTED (bounded: 1500 at [1000]*16 + 1 at origin) — the origin needle is rank 1, other hits are finite far rows, parity == brute force, balanced lane keeps rank 1 |
| 252 | test_252_text_embedding_dim_hermetic.rs | N/A (real-data leg: dbpedia-openai-100k is 100k x 1536 — far over the suite's corpus budget) + HERMETIC SYNTHETIC probe at the REAL dimensionality: 1536-d unit-normalized clustered corpus (n=200), self-retrieval, exact-budget == exact scan, f64 distance fidelity |
| 253 | test_253_mixed_norms_l2.rs | ADAPTED — 50% unit-norm / 50% norms 0.1..100 under L2: EVERY row self-retrieves rank 1 (self distance 0 dominates), full-probe parity == f64 brute force, distances f64-referenced |
| 254 | test_254_bimodal_quantization_collapse.rs | ADAPTED — 100 extreme outliers ([1000, 0.001, ...]) vs a small-value body: exact-budget answers == brute force EXACTLY (F32 rerank rescues the collapse), no NaN/Inf; partial-probe body recall measured >= 0.3 and REPORTED |
| 255 | test_255_all_identical_20k.rs | IMPLEMENTED (EXTENDS stress_suite's small identical-corpus probe) — 20,000 exact duplicates: the build COMPLETES (bounded 120 s detector on a throwaway thread), k=100 returns sorted/unique/finite/in-domain hits, base query ~0, deterministic rebuild answers identically |
| 256 | test_256_one_hot_dense.rs | ADAPTED — 240 one-hot rows (dim 64, random positions x amplitudes): self rank 1 + parity, and the one-hot algebra pinned numerically (nearest d2 == min (1-a')^2 over same-position rows) |
| 257 | test_257_checkerboard_patterns.rs | ADAPTED — 512 alternating-phase ±1 rows with random bit flips: self rank 1 (UNIQUE-content rows only — zero-flip rows of one phase are exact duplicates, the item-22 tie law), ideal-pattern distance == 4 x flip-count pinned at the store kernel, parity == brute force |
| 258 | test_258_scale_up_bounded_proxy.rs | N/A at suite budget (2M+ fixtures are hundreds of MB / minutes of build) + the honest bounded proxy: the largest in-budget step (n=4000) pinned for correctness (self-retrieval) with per-query p50/p99/QPS REPORTED; the logarithmic-degradation claim is NOT faked |
| 259 | test_259_micro_dataset_exact.rs | ADAPTED — N in {10, 50, 100, 500}: the engine's <= 1000-row exact lane AND the IVF exact budget both return EXACTLY the brute-force answer at every micro size; per-query latencies REPORTED (the engine IS the brute force here — overhead parity is structural) |
| 260 | test_260_high_k_stress.rs | ADAPTED (no efSearch knob — the (nprobe, rerank_top) budget IS the beam) — k=500: the n=800 exact lane returns exactly the brute top-500; the n=2000 pipeline at the exact budget ditto; the k=500 answer is a subset of the k=800 answer |
| 261 | test_261_sorted_vs_shuffled_order.rs | ADAPTED — the same corpus streamed pre-sorted vs LCG-shuffled (build_streaming_chunked): BOTH builds answer exact-budget == brute force (ids mapped back through the presentation order) and == their own exact scan; partial-probe recalls REPORTED |
| 262 | test_262_cluster_by_cluster_order.rs | ADAPTED — one full cluster at a time through the streaming builder: full-probe parity exact for every sampled query and every cluster self-retrieves; the partial-probe per-cluster recalls are MEASURED AND REPORTED (see pinned observed behaviors below — the anticipated bridge degradation is real and reproducible) |
| 263 | test_263_interleaved_order.rs | ADAPTED — round-robin interleave of the SAME corpus (the presentation order is the identity here): full-probe parity exact, every cluster >= 0.3 partial-probe recall — the differential contrast to item 262 |
| 264 | test_264_zipfian_query_skew.rs | ADAPTED — 80/20 hot/cold traffic (hot pool = the front 1% + 1e-4 noise): sampled answers == brute force at the exact budget, zero errors, p99/p50 ratio < 100x (measured, REPORTED) |
| 265 | test_265_uniform_cold_traffic.rs | ADAPTED — 200 unseen-noise queries (disjoint seed): sampled parity == brute force, wellformedness throughout, p99 < 200 ms, partial-probe recall measured >= 0.1 (REPORTED) |
| 266 | test_266_identical_query_burst.rs | ADAPTED — the SAME query 1000 times back-to-back: every answer BIT-IDENTICAL (id order + distance bits), zero errors, p50/p99 REPORTED with a 200 ms guard |
| 267 | test_267_negative_coordinate_corpus.rs | ADAPTED — corpus centered at [-50, ...]: self rank 1, full-probe parity == f64 brute force, distances f64-referenced, never NaN |
| 268 | test_268_tiny_coordinate_corpus.rs | ADAPTED — ±1e-5 scale (d2 ~ 1e-10): self distances EXACTLY 0.0, rank-1 == f64 truth, top-10 set parity with explicit f64 tie-envelope tolerance at the boundary |
| 269 | test_269_huge_coordinate_corpus.rs | ADAPTED — ±1e5 scale (d2 ~ 1e12): no overflow to Inf/NaN, rank-1 == f64 truth, boundary-tie-tolerant set parity, distance values within a 1e-3 relative f64 envelope |
| 270 | test_270_multimodal_block_mix.rs | ADAPTED — 32-d rows = image block (unit scale) + text block (1000x scale) per cluster: self rank 1 across both regimes, full-probe parity, mixed-scale distances f64-referenced |
| 271 | test_271_almost_parallel_vectors.rs | ADAPTED (cosine is not first-class — the unit-norm L2 equivalence, items 2/8) — unit vectors at 1e-6 rad vs 1e-3 rad separations: the 1e-6-rad row is rank 1, its distance matches the f64 reference (~1e-12 regime), the runner-up is a near-parallel candidate |
| 272 | test_272_nearly_identical_ordering.rs | ADAPTED — rows spaced 1e-7 apart: self distance EXACTLY 0.0, rank-2 is one of the two adjacent rows (the f64 truth is a TIE there — either adjacent row is the honest answer), and the top-10 stays inside the 10-spacing-step neighborhood (no scramble at the f32 precision edge) |
| 273 | test_273_no_alpha_assignment_audit.rs | N/A (no graph pruning heuristic / alpha parameter — proxicord is IVF; absence pin) + IVF invariant: the ASSIGNMENT AUDIT — every row's engine-assigned list (public list_ids) is its nearest centroid within the f32 tie envelope, no unassigned rows |
| 274 | test_274_list_size_bounds.rs | N/A (no graph degree/M parameter) + IVF invariant: with spill=1 every row is assigned EXACTLY once (total == n), no list exceeds n, size distribution REPORTED |
| 275 | test_275_no_edges_assignment_determinism.rs | N/A (no graph edges to audit) + IVF invariant: the assignment relation is a pure function — recomputing the audit twice yields the identical table (absence pin for edge/neighbor surfaces) |
| 276 | test_276_full_reachability.rs | N/A (no graph BFS) + IVF invariant: REACHABILITY through the lists — k = n at the exact budget returns EXACTLY the full id domain, sorted (no unreachable row exists on a pipeline engine) |
| 277 | test_277_no_orphans_after_purge.rs | N/A (no graph orphans) + IVF invariant: after hard-purging 20%, the exact sweep returns EXACTLY the live domain (no orphaned live rows, purged ids never resurface); the pipeline lane agrees |
| 278 | test_278_cells_lists_work_audit.rs | N/A (no graph hops) + IVF invariant: per-query work (cells_searched, lists_used) never spikes 100x over the median across 1000 queries and stays within the nlist ceiling; medians/maxes REPORTED |
| 279 | test_279_distance_evals_audit.rs | N/A (no per-graph distance log) + IVF invariant: per-query work (candidates_scored, scanned_vectors, rerank_count) never spikes 100x over the median, scanned <= n; medians/maxes REPORTED |
| 280 | test_280_recall_monotonicity_no_dips.rs | IMPLEMENTED (bounded) — the nprobe sweep (the IVF efSearch analog) with the whole corpus on the rerank axis: recall@{1,10,100} non-decreasing across the nprobe ladder (mathematically monotone for IVF: the probed pool is a superset at every step), the answer sets nest (@1 ⊆ @10 ⊆ @100), the full recall table REPORTED (the normalized recall@1 <= recall@10 numbers are NOT asserted — recall@k normalizes by k, the count-based nesting is the structural law) |

### FINDINGS (author range 151-185 / 216-245 / 246-280)

None — every row in this range runs GREEN against the healthy engine (105
test fns: 35 + 35 + 35, five of them child-leg bodies plus the six hermetic
child runs they spawn). The known F-CL defects (F-CL-1 n=1 panic, F-CL-2
train_sample=0 panic, F-CL-3 add_vectors_with_ids deadlock) were consciously
AVOIDED as surfaces in this range (auto-id shadow adds instead of
`add_vectors_with_ids`; corpora n >= 10) and are already pinned red by their
owning ranges (281/288/292).

### Pinned observed behaviors (not findings — recorded so the breaker does not re-litigate them)
- Item 262 (MEASURED degradation, the checklist's anticipated effect):
  presenting one full cluster at a time through `build_streaming_chunked`
  degrades PARTIAL-probe recall catastrophically for early-presented
  clusters — cluster 0 measured recall@10 = 0.2 and cluster 1 = 0.0 at the
  shipped balanced budget, while the SAME corpus under interleaved
  presentation (item 263) keeps every cluster >= 0.3, and the FULL-probe
  answer is EXACT for every cluster under both presentations. This is
  presentation-order sensitivity of the calibrated operating point, not a
  correctness defect; no floor is asserted in 262 (a floor would fake-pass a
  real degradation). Repro: `test_262_cluster_by_cluster_order` prints the
  per-cluster recalls at run time.
- Item 180/154: the PIPELINE search lane filters hard-purge tombstones
  AFTER top-k, so a purged self rank-1 shrinks that answer (measured 9 of
  k=10 in item 180); the EXACT lane filters BEFORE top-k and always returns
  k live hits (pinned in (d) of 154 and item 277). Both are the documented
  lane contracts.
- Item 185: the resident (built) F16 store and the mmap-loaded store ride
  different distance-kernel paths — their distances differ in the last ulp
  (ids identical). Every concurrent MAPPING of the same artifact bytes is
  bit-identical to every other mapping (pinned); resident-vs-mapped
  bit-parity is NOT pinned (would be a fake claim).
- Item 220: the FIRST engine constructed in a process carries ~150 MB of
  one-time runtime cost (backend discovery / auto-tune / allocator arenas) —
  the measured build window is warmed up first, so the figure attributes to
  the build, not the process.
- Item 218/219/220: the RSS-based rows run in HERMETIC CHILD PROCESSES of
  the cat8 binary (the 221/231 child-leg pattern) — an in-suite process-RSS
  ledger measures every parallel neighbor, not just the churn under test.
- Item 180 (one un-reproduced observation, disclosed for the breaker): an
  EARLIER revision of the row failed ONCE across ~20 suite runs with
  "purged id 42 surfaced mid-purge" (the full-suite parallel context; the
  current revision passed 22+ consecutive full-suite runs and 8 solo runs
  without reproducing it). The lock discipline says it is impossible (the
  flag is stored after the purge commit; the search's read guard then
  synchronizes with the purge's release), so the row now carries FULL
  diagnostics — when the assert fires it prints the complete hit list, the
  lane path, and an immediate re-search — and stays RED. If the breaker
  reproduces it, that is a real tombstone-visibility defect; if not,
  harness noise. Repro loop: `for i in 1..N: cargo test --no-fail-fast
  --test checklist_cat6 --test checklist_cat8 --test checklist_cat9`.
- Items 166/167: the mixed-storm readers snapshot the OBSERVED-PURGE ledger
  BEFORE each search (a purge landing mid-search cannot affect an answer
  that started before it — the write guard waits for the read guard); the
  earlier snapshot-after-search placement produced false positives and was
  corrected.
- Items 151/163/178/184/232/235/258: wall-clock QPS/latency figures are
  REPORTED, never asserted (host-noise honest, the item-205 house pattern);
  the asserted guards are wedge detectors, not performance gates.

Results snapshot (author range): `cargo test --no-fail-fast --test
checklist_cat6 --test checklist_cat8 --test checklist_cat9` → cat6 35
passed / 0 failed (~1.1 s); cat8 35 passed / 0 failed (~1.7 s; 30 item fns +
5 no-op child-leg fns — the hermetic legs re-exec this binary as fresh
single-test child processes, six runs, each 1 passed); cat9 35 passed /
0 failed (~0.5 s) — total < 5 s, well inside the budget. Verified stable
across 22+ consecutive full-suite runs (the concurrency rows are
ledger-based, not sleep-based, so order sensitivity is pinned not prayed
away).

## REFINEMENT RECORD (2026-11-19) — breaker work-order closure

All engine findings F-CL-1..F-CL-5 and process findings F-BK-2..F-BK-5 are
CLOSED with discriminating closure tests. Original finding text above is
preserved verbatim (traceability); dispositions + fixes:

- **F-CL-3 (P1) CLOSED** — `src/api/mod.rs::add_vectors_with_ids` no longer
  evaluates `self.shadow_len()` under its own `index_mgr` WRITE guard (the
  non-reentrant SRWLOCK self-deadlock). The post-add shadow count is captured
  FROM the manager while the guard is held and the emit runs after
  `drop(mgr)` — the same guard-before-emit discipline
  `remove_vectors`/`merge_shadow`/`load_index` already follow. No reentrant
  locking added. Closure legs: `item_288_duplicate_ids_in_batch` (bounded
  10 s detector, positive completion) + `item_292_float_roundtrip_bit_exact`
  (same) + NEW `item_288_reader_continues_during_with_ids_add` (a concurrent
  reader completes searches DURING a successful with-ids add on a SHARED
  engine; ledger-overlapped, bounded 30 s detectors).
- **F-BK-1 + F-CL-5 (one fix) CLOSED** — `src/runtime/gpu/opencl_backend.rs`
  result assembly (both `accelerated_search` and `search_batch`) now maps the
  kernel's ROW indices through `index.public_id()` before reporting, so the
  reported ids AND the facade's purged-id tombstone filter operate in the
  public id space (mirroring `pipeline/stages.rs`). Rerank scoring still runs
  on row indices (the store is row-addressed) — distances unchanged, only
  labeling. Closure legs: `item_074_finding_accelerated_lane_must_report_public_ids`
  (reversed id build, rank-1 id 0) + NEW
  `item_074_gpu_purged_rows_never_resurface_live_ids_fill_k` (purge x GPU on a
  reversed-id build: purged ids absent from every GPU answer under ANY label,
  live rows always fill k, ids match the exact lane set-for-set; MACHINE-SCOPED
  — gated off where no OpenCL device claims the lane, mirroring the finding
  leg's host note).
- **F-CL-4 (P2) CLOSED** — `src/engines/routing.rs::probe_order_into` selects
  the argmin unconditionally (`select_nth_unstable_by(n - 1, ..)` guarded only
  against the empty `n == 0` case); nprobe=1 now follows the query. n >= 2
  behavior unchanged (same selection + sort). Closure leg:
  `item_103_finding_nprobe1_must_probe_the_nearest_list` (pure-function
  argmin repro + the `scanned_vectors == probed list size` pipeline pin);
  n >= 2 pins stayed green.
- **F-CL-1 (P2) CLOSED (clamp)** — the nlist auto-scale in
  `src/engines/index.rs` (`IvfIndex::build` + `build_streaming_chunked`) is
  clamped to n itself (`sqrt(n).ceil().max(2).min(n)`), so an n=1 corpus gets
  nlist=1 instead of tripping the k-means `assert!(n >= nlist)`. Item 66's
  cap pins unaffected (the n/4 branch and the floor-2 behavior for n >= 2 are
  unchanged). Closure leg: `item_063_finding_n1_shape_derived_config_must_not_panic`
  (accepts refuse-or-serve; the build now serves).
- **F-CL-2 (P2) CLOSED (refuse by name)** — both build entries refuse
  `index.train_sample = 0` with `IndexError::InvalidConfig("index.train_sample
  must be positive: ...")` BEFORE any training; an empty training sample is
  never legitimate. Closure leg:
  `item_281_finding_train_sample_zero_must_refuse_cleanly` (refuse-or-degenerate
  accepted; the build now refuses by name).
- **F-BK-2 (P2, harness) CLOSED** — `tests/checklist/common.rs` gained
  build-window acquisition helpers (`build_engine_locked`,
  `build_engine_cpu_locked`, `ix_build_locked`, `engine_build_locked`): each
  holds `build_lock()` for the WHOLE build (so it can never overlap item
  308's process-global token window) AND retries exactly the named
  "cancelled at a safe point" error a bounded number of times (belt and
  braces). ALL cat10 build acquisition sites were converted
  (281/282/283/284/285/286/287/288 x3/290/291/292 x2/293/294 x2/296/298/299
  via `build_index`/301/302/303/305/307/309/310); item 308's own builds stay
  bare (they must observe the token). No assertion changed — only the build
  acquisition path.
- **F-BK-3 (P2, process) CLOSED** — certification now runs
  `cargo test --no-fail-fast` (one log, all 27 target result lines); the
  finding legs were never #[ignore]d and are green post-fix.
- **F-BK-4 (P3) CLOSED** — item 295's recall measurement moved from
  `index.exact_search` (seed-independent full scan, always 1.0 — a
  tautology) to the REAL ANN lane (`RetrievalEngine::search` at the shipped
  balanced budget) on the item-106 uniform discriminating distribution
  (clustered corpora saturate the ANN lane at 1.0 for every seed — measured
  and documented in the test). The spread is asserted genuinely non-zero.
  Measured: [0.813, 0.727, 0.780, 0.737, 0.797] (spread 0.087, floor 0.60 and
  cap 0.15 hold).
- **F-BK-5 (P3, hygiene) CLOSED** — the fully duplicated (and truncated
  mid-row-177) Category-6 block was removed (the complete block is kept);
  all ~30 unused-import warnings across the checklist runners swept (assertions
  untouched; one used import removed by the sweep was restored,
  `RerankPrecision` in test_285 — the build compiles warning-clean).

Refinement snapshot: `cargo test --no-fail-fast --test checklist_cat1 ...
--test checklist_cat10` = 385/385 GREEN (393 test fns incl. the two new
closure legs; the 385-item matrix + 8 new legs, zero reds); full
`cargo test --no-fail-fast` (default parallel) = house suites exactly
493 passed / 0 failed / 7 ignored + the 10 checklist targets green.
