//! Checklist item 215 — Corrupted Metadata Store Sidecar.
//!
//! ADAPTATION: proxicord's sidecars are the checksummed tombstone file
//! (`<path>.tomb`) and the calibration header (`<path>.calib`). Pin: corrupt
//! the SIDECAR while the vector artifact stays intact — both load paths must
//! refuse by name and never fall back to a silently-partial load.

use crate::common::{build_engine, calibrated_fixture};
use proxicord::api::ProxicordEngine;

#[test]
fn item_215_corrupted_sidecars_refuse() {
    let dim = 16;

    // Sidecar 1: the tombstone file. Corrupt its magic while the index file
    // is intact — the engine-level load must refuse (coordinated refusal,
    // never "index without deletions").
    let e = build_engine(800, dim, 2151);
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx215.bin");
    e.remove_vectors(&(0..50u32).collect::<Vec<_>>())
        .expect("purge some");
    e.save_index(Some(path.to_str().unwrap()))
        .expect("save with tombstones");
    let tomb = dir.path().join("idx215.bin.tomb");
    assert!(tomb.exists(), "tomb sidecar must exist");
    let index_bytes = std::fs::read(&path).expect("index intact");
    let mut tomb_bytes = std::fs::read(&tomb).expect("read tomb");
    tomb_bytes[3] ^= 0xFF; // corrupt inside the magic ("L2STMB01")
    std::fs::write(&tomb, &tomb_bytes).expect("corrupt tomb");

    let mut fresh = ProxicordEngine::new(crate::common::small_config(800, dim));
    let err = fresh
        .load_index(Some(path.to_str().unwrap()))
        .expect_err("corrupted tomb sidecar must refuse the whole load");
    assert!(
        err.contains("tombstone") && err.contains("magic"),
        "named tombstone refusal expected, got: {err}"
    );
    // The vector artifact itself is untouched and parses standalone.
    assert_eq!(std::fs::read(&path).expect("still intact"), index_bytes);

    // Sidecar 2: the calibration header (`load_verified`). Corrupt its
    // bytes while the index artifact is intact — the 12-check load path
    // refuses at check 'magic' by name.
    let dir2 = tempfile::tempdir().expect("tmp");
    let index_path = calibrated_fixture(dir2.path(), "item215");
    let sidecar = index_path.with_file_name("item215.index.calib");
    assert!(sidecar.exists(), "calibration sidecar must exist");
    let mut calib = std::fs::read(&sidecar).expect("read sidecar");
    calib[2] ^= 0xFF;
    std::fs::write(&sidecar, &calib).expect("corrupt sidecar");
    let err = proxicord::load::load_verified(&index_path, 0.0, 20_000)
        .expect_err("corrupted calibration sidecar must refuse");
    let proxicord::index_state::VerifyError::Failed { check, detail } = err;
    assert_eq!(
        check, "magic",
        "the corrupted sidecar must refuse at magic: {detail}"
    );
}
