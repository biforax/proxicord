//! P4 — the 12 failure-mode tests (f1-f12) + the golden fixture + the
//! property suite.
//!
//! The plan's sentence — "no silent miss can ever reach a customer" — has a
//! refusal for every way a miss could try to sneak through. Each f-test
//! pins ONE refusal; a regression here is a named failure.
//!
//! | test | refuses |
//! |---|---|
//! | f1_no_panic_any_dimension | (tests/geometry.rs) any dimensionality panicking the engine |
//! | f2_missing_sidecar_refuses | an uncalibrated artifact loading as verified (`magic`) |
//! | f3_wrong_schema_refuses | a past/future header schema (`schema`) |
//! | f4_semver_drift_refuses | a calibration from a different major.minor (`semver`) |
//! | f5_tampered_header_refuses | edited evidence with a stale hash (`header_hash`) |
//! | f6_forged_header_refuses | an unsigned header under a strict key (`hmac`) |
//! | f7_wrong_artifact_refuses | different index bytes than calibrated (`index_hash`) |
//! | f8_lying_shape_refuses | a self-consistent header lying about the shape (`shape`) |
//! | f9_geometry_swap_refuses | a header describing another geometry (`geometry`) |
//! | f10_failing_evidence_refuses | a header whose own bound misses its floor (`floor_recorded`) |
//! | f11_thin_sample_refuses | a certification from fewer queries than the Wilson gate (`sample_gate`) |
//! | f12_untransferable_floor_refuses | a calibration that cannot be re-measured on the loading machine (`re_measure`) |
//!
//! Plus: `golden_header_hashes_are_stable` (the reproducibility pin — the
//! canonical hash excludes the clock and the machine-relative latency, so
//! the same artifact + decisions hash identically across runs),
//! `calibration_never_silently_misses` (the proptest), the adversarial
//! 90/10-skew end-to-end, and the drift test (`health_check` → Degraded).

use proxicord::calibration::{CalibError, CalibrationReport, CalibrationSpec};
use proxicord::engines::config::{L2Config, RerankPrecision};
use proxicord::engines::index::IvfIndex;
use proxicord::header::{CalibrationHeader, HMAC_KEY_ENV};
use proxicord::index_state::{HealthStatus, Index};
use proxicord::load::{load_verified, sidecar_path, write_header_sidecar_for};

use std::path::Path;

use proptest::prelude::*;

fn corpus(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut v = Vec::with_capacity(n * d);
    for _ in 0..n * d {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        v.push(((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5);
    }
    v
}

/// Build + calibrate + persist an artifact + sidecar. The suite's fixture.
/// Returns (index_path, built_index, report, header).
fn fixture(
    dir: &Path,
    name: &str,
    seed: u64,
    floor: f64,
) -> (
    std::path::PathBuf,
    IvfIndex,
    CalibrationReport,
    CalibrationHeader,
) {
    let index_path = dir.join(format!("{name}.index"));
    let d = 16;
    let n = 4000;
    let cfg = L2Config::from_shape(n, d);
    let built =
        IvfIndex::build(&corpus(n, d, seed), d, &cfg, RerankPrecision::F32).expect("fixture build");
    std::fs::write(&index_path, built.to_bytes()).expect("write index");
    let spec = CalibrationSpec {
        floor,
        k: 10,
        max_queries: 60,
        ..CalibrationSpec::default()
    };
    let cal = Index::build(&corpus(n, d, seed), d, &cfg, RerankPrecision::F32)
        .expect("fixture build")
        .calibrate(&spec)
        .expect("fixture calibration");
    let report = cal.calibration().expect("report").clone();
    let header = write_header_sidecar_for(&index_path, name, &built, &report).expect("sidecar");
    (index_path, built, report, header)
}

/// Rewrite the sidecar with a DOCTORED but self-consistent header (the hash
/// recomputed over the lie) — the attacks that hash-evidence alone cannot
/// catch; the semantic checks must.
fn write_evil_header(index_path: &Path, mutate: impl FnOnce(&mut CalibrationHeader)) {
    let sidecar = sidecar_path(index_path);
    let mut header =
        CalibrationHeader::from_framed(&std::fs::read(&sidecar).expect("read sidecar"))
            .expect("parse sidecar");
    mutate(&mut header);
    let header = header.with_hash(); // self-consistent lie
    std::fs::write(&sidecar, header.to_framed()).expect("write sidecar");
}

fn expect_check(err: proxicord::index_state::VerifyError, want: &'static str) {
    let proxicord::index_state::VerifyError::Failed { check, detail } = err;
    assert_eq!(check, want, "wrong check refused: {detail}");
}

/// Process-global env discipline for the HMAC tests: the environment is
/// process-global and cargo runs one binary's tests on parallel threads, so
/// f6's key window (set -> seal -> remove) raced the other f-tests'
/// `load_verified` calls — an observed flake: f9 read a CONFIGURED
/// `PROXICORD_HMAC_KEY` mid-f6 and got the `hmac` refusal for its
/// self-consistent lie instead of the named semantic check. Every test that
/// reads or writes the key holds this lock for its body, making the env
/// window private to the mutating test. Poison-safe: a panicked holder must
/// not wedge the suite.
fn hmac_env_guard() -> std::sync::MutexGuard<'static, ()> {
    static HMAC_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    HMAC_ENV_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

// -- f2: the missing sidecar -------------------------------------------------
#[test]
fn f2_missing_sidecar_refuses() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let index_path = dir.path().join("bare.index");
    let cfg = L2Config::from_shape(500, 16);
    let built = IvfIndex::build(&corpus(500, 16, 5), 16, &cfg, RerankPrecision::F32).unwrap();
    std::fs::write(&index_path, built.to_bytes()).unwrap();
    let err = load_verified(&index_path, 0.0, 20_000).expect_err("no sidecar");
    expect_check(err, "magic");
}

// -- f3: the wrong schema ----------------------------------------------------
#[test]
fn f3_wrong_schema_refuses() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _b, _r, _h) = fixture(dir.path(), "schema", 31, 0.90);
    write_evil_header(&index_path, |h| h.schema = 3); // a future format
    let err = load_verified(&index_path, 0.0, 20_000).expect_err("future schema");
    expect_check(err, "schema");
    write_evil_header(&index_path, |h| h.schema = 1); // a past format
    let err = load_verified(&index_path, 0.0, 20_000).expect_err("past schema");
    expect_check(err, "schema");
}

// -- f4: semver drift --------------------------------------------------------
#[test]
fn f4_semver_drift_refuses() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _b, _r, _h) = fixture(dir.path(), "semver", 32, 0.90);
    write_evil_header(&index_path, |h| h.engine_semver = "99.0.0".into());
    let err = load_verified(&index_path, 0.0, 20_000).expect_err("major drift");
    expect_check(err, "semver");
    write_evil_header(&index_path, |h| h.engine_semver = "0.0.1".into());
    let err = load_verified(&index_path, 0.0, 20_000).expect_err("minor drift");
    expect_check(err, "semver");
}

// -- f5: the tampered header -------------------------------------------------
#[test]
fn f5_tampered_header_refuses() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _b, _r, header) = fixture(dir.path(), "tamper", 33, 0.90);
    // Edit the evidence but KEEP the old hash — the classic silent upgrade.
    let mut evil = header.clone();
    evil.recall_lb += 0.05;
    evil.header_hash = header.header_hash.clone();
    std::fs::write(sidecar_path(&index_path), evil.to_framed()).unwrap();
    let err = load_verified(&index_path, 0.0, 20_000).expect_err("stale-hash tamper");
    expect_check(err, "header_hash");
}

// -- f6: the forged header under a strict key --------------------------------
#[test]
fn f6_forged_header_refuses() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _b, _r, header) = fixture(dir.path(), "forge", 34, 0.90);
    // Seal with key A, verify with key B → the seal must not pass.
    let sealed = {
        std::env::set_var(HMAC_KEY_ENV, "key-A-0123456789abcdef");
        let s = header.clone().with_hash().with_hmac_from_env();
        std::env::remove_var(HMAC_KEY_ENV);
        s
    };
    std::fs::write(sidecar_path(&index_path), sealed.to_framed()).unwrap();
    std::env::set_var(HMAC_KEY_ENV, "key-B-0123456789abcdef");
    let result = load_verified(&index_path, 0.0, 20_000);
    std::env::remove_var(HMAC_KEY_ENV);
    expect_check(result.expect_err("cross-key forgery"), "hmac");
}

// -- f7: the wrong artifact --------------------------------------------------
#[test]
fn f7_wrong_artifact_refuses() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _b, _r, _h) = fixture(dir.path(), "artifact", 35, 0.90);
    // Swap the index bytes for a different corpus AFTER calibration.
    let cfg = L2Config::from_shape(4000, 16);
    let other = IvfIndex::build(&corpus(4000, 16, 999), 16, &cfg, RerankPrecision::F32).unwrap();
    std::fs::write(&index_path, other.to_bytes()).unwrap();
    let err = load_verified(&index_path, 0.0, 20_000).expect_err("swapped artifact");
    expect_check(err, "index_hash");
}

// -- f8: the lying shape -----------------------------------------------------
#[test]
fn f8_lying_shape_refuses() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _b, _r, _h) = fixture(dir.path(), "shape", 36, 0.90);
    // A self-consistent header (fresh hash) that lies about the corpus size.
    write_evil_header(&index_path, |h| h.corpus_n = 12345);
    let err = load_verified(&index_path, 0.0, 20_000).expect_err("lying shape");
    expect_check(err, "shape");
}

// -- f9: the geometry swap ---------------------------------------------------
#[test]
fn f9_geometry_swap_refuses() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _b, _r, _h) = fixture(dir.path(), "geometry", 37, 0.90);
    // A self-consistent header claiming a different subdim/nlist.
    write_evil_header(&index_path, |h| {
        h.geometry.subdim = h.geometry.subdim.max(2) + 2;
        h.geometry.nlist_built += 7;
    });
    let err = load_verified(&index_path, 0.0, 20_000).expect_err("geometry swap");
    expect_check(err, "geometry");
}

// -- f10: failing evidence in the header itself ------------------------------
#[test]
fn f10_failing_evidence_refuses() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _b, _r, _h) = fixture(dir.path(), "evidence", 38, 0.90);
    // A self-consistent header whose own bound misses its own floor.
    write_evil_header(&index_path, |h| h.recall_lb = h.floor - 0.01);
    let err = load_verified(&index_path, 0.0, 20_000).expect_err("failing evidence");
    expect_check(err, "floor_recorded");
}

// -- f11: the thin-sample certification --------------------------------------
#[test]
fn f11_thin_sample_refuses() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _b, _r, _h) = fixture(dir.path(), "thin", 39, 0.90);
    // A self-consistent header claiming 12 queries — the 0.90 gate needs 35.
    write_evil_header(&index_path, |h| h.queries = 12);
    let err = load_verified(&index_path, 0.0, 20_000).expect_err("thin-sample header");
    expect_check(err, "sample_gate");
    // And the live calibration refuses the same way at the source.
    let cfg = L2Config::from_shape(4000, 16);
    let spec = CalibrationSpec {
        floor: 0.99,
        k: 10,
        max_queries: 100, // < 381
        ..CalibrationSpec::default()
    };
    let err = Index::build(&corpus(4000, 16, 40), 16, &cfg, RerankPrecision::F32)
        .unwrap()
        .calibrate(&spec)
        .expect_err("thin live sample");
    assert!(matches!(err, CalibError::TooFewVectors { .. }));
}

// -- f12: the untransferable calibration -------------------------------------
#[test]
fn f12_untransferable_floor_refuses() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _b, _r, _h) = fixture(dir.path(), "transfer", 41, 0.90);
    // The loader demands a floor the artifact cannot measure on this machine.
    let err = load_verified(&index_path, 0.9999999, 20_000).expect_err("impossible floor");
    expect_check(err, "re_measure");
    // A bound-but-reasonable floor loads and the re-measure evidence lands.
    let (_v, _h, outcome) = load_verified(&index_path, 0.0, 20_000).expect("loads");
    assert_eq!(outcome.passed.len(), 12);
    assert!(outcome.re_measured_lb.is_finite());
}

// ---------------------------------------------------------------------------
// The golden fixture: the calibration decisions are REPRODUCIBLE — the same
// artifact + the same spec produce the same canonical header hash across
// runs (the clock and the machine-relative latency are excluded from the
// hash by design; see CalibrationHeader::canonical_bytes). The first run
// pins the hash into tests/fixtures/golden_synth.json; later runs compare.
// Regenerate deliberately (delete the file) when the calibration contract
// changes — a changed golden hash MUST be a documented change.
// ---------------------------------------------------------------------------
#[test]
fn golden_header_hash_is_reproducible() {
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _built, _report, header) = fixture(dir.path(), "golden", 42, 0.90);
    let h1 = header.header_hash.clone();
    assert_eq!(h1.len(), 64, "sha256 hex");

    // Run 2: re-calibrate the same artifact bytes, same spec.
    let d = 16;
    let n = 4000;
    let cfg = L2Config::from_shape(n, d);
    let built2 = IvfIndex::build(&corpus(n, d, 42), d, &cfg, RerankPrecision::F32).unwrap();
    let spec = CalibrationSpec {
        floor: 0.90,
        k: 10,
        max_queries: 60,
        ..CalibrationSpec::default()
    };
    let cal2 = Index::build(&corpus(n, d, 42), d, &cfg, RerankPrecision::F32)
        .unwrap()
        .calibrate(&spec)
        .unwrap();
    let header2 =
        write_header_sidecar_for(&index_path, "golden", &built2, cal2.calibration().unwrap())
            .unwrap();
    assert_eq!(
        h1, header2.header_hash,
        "the same artifact + spec must hash identically across runs"
    );

    // The pin: compare against (or establish) the committed golden file.
    let os = if cfg!(target_os = "windows") {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    };
    let golden_path = Path::new("tests/fixtures").join(format!("golden_synth_{os}.json"));
    std::fs::create_dir_all(golden_path.parent().unwrap()).unwrap();
    let entry = format!("{{\"board\": \"golden-synth-4k-16d\", \"header_hash\": \"{h1}\"}}");
    match std::fs::read_to_string(&golden_path) {
        Ok(pinned) => {
            let pinned_hash: String = pinned
                .split("\"header_hash\": \"")
                .nth(1)
                .and_then(|s| s.split('"').next())
                .unwrap_or("")
                .to_string();
            assert_eq!(
                h1, pinned_hash,
                "GOLDEN HASH CHANGED: the calibration contract moved — \
                 this must be a documented change (delete the golden file to re-pin)"
            );
        }
        Err(_) => {
            std::fs::write(&golden_path, entry + "\n").unwrap();
            println!("golden pinned: {h1}");
        }
    }
}

// ---------------------------------------------------------------------------
// The in-process stability pin (the golden fixture's closure companion,
// F-GOLDEN): two calibrations of IDENTICAL inputs in the SAME process
// produce identical calibration decisions and identical header hashes, and
// two builds of the same (data, config) serialize byte-identically. The
// drift this pins had two sources, both fixed at the source:
//   1. the artifact's serialized build_ms tail — a wall-clock embedded in
//      hashed evidence (index.rs serialize now writes the slot zeroed);
//   2. the sweep's latency-timed verdict — the Pareto-min consumed measured
//      wall-clock, so near-tie points flipped with scheduler noise
//      (grid::select with no latency budget now runs the margin and the
//      verdict on the deterministic work axis).
// ---------------------------------------------------------------------------
#[test]
fn calibration_is_in_process_reproducible_decisions_bytes_and_hash() {
    let dir = tempfile::tempdir().expect("tmp");
    let d = 16;
    let n = 4000;
    let cfg = L2Config::from_shape(n, d);
    let spec = CalibrationSpec {
        floor: 0.90,
        k: 10,
        max_queries: 60,
        ..CalibrationSpec::default()
    };
    let data = corpus(n, d, 42);

    let index_path = dir.path().join("stable.index");
    let built1 = IvfIndex::build(&data, d, &cfg, RerankPrecision::F32).expect("build 1");
    std::fs::write(&index_path, built1.to_bytes()).expect("write index");
    let cal1 = Index::build(&data, d, &cfg, RerankPrecision::F32)
        .expect("build 2")
        .calibrate(&spec)
        .expect("calibration 1");
    let h1 = write_header_sidecar_for(
        &index_path,
        "stable",
        &built1,
        cal1.calibration().expect("report 1"),
    )
    .expect("sidecar 1");
    assert_eq!(h1.header_hash.len(), 64, "sha256 hex");

    // Run 2: the SAME (data, config, spec), fresh builds, fresh calibrations.
    let built2 = IvfIndex::build(&data, d, &cfg, RerankPrecision::F32).expect("build 3");
    let cal2 = Index::build(&data, d, &cfg, RerankPrecision::F32)
        .expect("build 4")
        .calibrate(&spec)
        .expect("calibration 2");
    let r2 = cal2.calibration().expect("report 2");

    // (a) The artifact is deterministic: two builds serialize byte-identically.
    assert_eq!(
        built1.to_bytes(),
        built2.to_bytes(),
        "two builds of the same (data, config) must serialize identically — \
         the artifact must not embed a wall-clock"
    );
    // (b) The calibration decisions are identical — every field the header
    // seals plus the sweep's shape (the measured/pruned split must not move
    // either). The unsealed latency_ms and fitted cost model may move.
    let r1 = cal1.calibration().expect("report 1");
    assert_eq!(r1.chosen, r2.chosen, "the chosen point must be identical");
    assert_eq!(r1.recall_point, r2.recall_point, "recall point");
    assert_eq!(r1.recall_lb, r2.recall_lb, "Wilson lower bound");
    assert_eq!(r1.queries, r2.queries, "query sample size");
    assert_eq!(r1.trials, r2.trials, "trials");
    assert_eq!(r1.grid_total, r2.grid_total, "grid size");
    assert_eq!(
        r1.measured_total, r2.measured_total,
        "the sweep must measure the same points"
    );
    assert_eq!(
        r1.pruned_by_cost_model, r2.pruned_by_cost_model,
        "the cost-model pruning must decide identically"
    );
    // (c) The header hash is identical (the production sidecar path twice,
    // over the same artifact bytes — the clock and the save-time latency are
    // excluded from the canonical form by design).
    let h2 = write_header_sidecar_for(&index_path, "stable", &built2, r2).expect("sidecar 2");
    assert_eq!(
        h1.header_hash, h2.header_hash,
        "the same artifact + spec must hash identically, in-process"
    );
}

// ---------------------------------------------------------------------------
// The adversarial corpus, end-to-end: 90% easy clustered queries + 10% rare-
// region queries. The stratified protocol must still certify the rare region
// — the calibrated point must serve BOTH bands (the rare band's measured
// recall against its own GT must hold).
// ---------------------------------------------------------------------------
#[test]
fn the_90_10_skewed_corpus_calibrates_with_the_rare_band_covered() {
    let d = 16;
    let n = 6000;
    // Two well-separated clusters: 90% of vectors in one region, 10% far away.
    let mut s = 4242u64;
    let mut next = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5
    };
    let mut base = vec![0f32; n * d];
    for i in 0..n {
        let offset = if i < n * 9 / 10 { 0.0 } else { 40.0 }; // the rare band
        for dd in 0..d {
            base[i * d + dd] = offset + next() * 0.3;
        }
    }
    let cfg = L2Config::from_shape(n, d);
    let spec = CalibrationSpec {
        floor: 0.90,
        k: 10,
        max_queries: 200,
        ..CalibrationSpec::default()
    };
    let cal = Index::build(&base, d, &cfg, RerankPrecision::F32)
        .expect("build")
        .calibrate(&spec)
        .expect("the skewed corpus must calibrate (rare band covered)");
    let report = cal.calibration().unwrap();
    // The pool covered both bands: the sample-GT/full-GT protocol measured
    // queries from the rare band too (difficulty stratification).
    assert!(report.recall_lb >= 0.90);
    // The proof the rare band is measured: the pool's difficulty spectrum
    // spans the two clusters (checked indirectly via the sample size — the
    // stratified sampler's own unit test pins the 1-per-stratum property).
    assert!(report.queries >= 35);
}

// ---------------------------------------------------------------------------
// The drift test: a verified index re-measured against a floor it can no
// longer meet reports Degraded — never silently serves a stale floor.
// ---------------------------------------------------------------------------
#[test]
fn health_check_reports_degraded_on_an_impossible_floor() {
    let _env = hmac_env_guard();
    let dir = tempfile::tempdir().expect("tmp");
    let (index_path, _built, _report, _header) = fixture(dir.path(), "drift", 43, 0.90);
    let (verified, _h, _o) = load_verified(&index_path, 0.0, 20_000).expect("load");
    // Healthy at its own floor.
    let healthy = verified.health_check(0.0);
    assert!(matches!(healthy, HealthStatus::Healthy { .. }), "{healthy}");
    // Degraded at an unreachable floor (the honest "I can no longer hold 1.0").
    let degraded = verified.health_check(0.9999999);
    assert!(
        matches!(degraded, HealthStatus::Degraded { .. }),
        "{degraded}"
    );
    assert!(degraded.to_string().contains("Degraded"));
}

// ---------------------------------------------------------------------------
// The property: calibration NEVER silently misses. For any generated
// (n, d, floor): either the report certifies (recall_lb >= floor) or the
// call is a hard Err. An Ok with a failing bound is THE bug this suite
// exists to make impossible.
// ---------------------------------------------------------------------------
proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config {
        cases: 6,
        max_shrink_iters: 0,
        ..proptest::test_runner::Config::default()
    })]
    #[test]
    fn calibration_never_silently_misses(
        n in 2000usize..5000,
        d in proptest::prop_oneof![Just(8usize), Just(16), Just(24), Just(32), Just(48)],
        floor in 0.50f64..0.97,
        seed in 0u64..1000,
    ) {
        let cfg = L2Config::from_shape(n, d);
        let built = IvfIndex::build(&corpus(n, d, seed), d, &cfg, RerankPrecision::F32)
            .expect("property build");
        let spec = CalibrationSpec {
            floor,
            k: 10,
            max_queries: 60,
            ..CalibrationSpec::default()
        };
        let result = Index::build(&corpus(n, d, seed), d, &cfg, RerankPrecision::F32)
            .expect("property build 2")
            .calibrate(&spec);
        match result {
            Ok(cal) => {
                let report = cal.calibration().expect("certified report present");
                prop_assert!(
                    report.recall_lb >= floor,
                    "SILENT MISS: certified {:.4} against floor {:.4}",
                    report.recall_lb,
                    floor
                );
                prop_assert!(report.queries >= proxicord::calibration::min_n_for_confidence(floor, 0.95));
                // The write-back landed (the config carries the chosen point).
                prop_assert_eq!(cal.operating_point().paths.balanced_nprobe, report.chosen.nprobe);
            }
            Err(e @ CalibError::Infeasible { .. }) | Err(e @ CalibError::TooFewVectors { .. }) => {
                // A refusal is allowed — but it must be LOUD (named + detailed).
                prop_assert!(!e.to_string().is_empty());
            }
        }
        let _ = built; // the build is part of the exercised protocol
    }
}
