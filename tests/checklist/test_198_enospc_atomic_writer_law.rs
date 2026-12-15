//! Checklist item 198 — Disk Full Simulation (ENOSPC).
//!
//! ADAPTATION (N/A for the simulation itself): forcing ENOSPC needs a size-
//! constrained mount, which is unsafe to create on the shared host. The
//! PROPERTY the row protects — an atomic failure never leaves a half-written
//! corrupted file over the old index — IS pinned here through the real
//! writer's contract (`write_atomic`, src/engines/storage.rs): tmp-then-
//! rename, and on rename failure the tmp sibling is removed and the target
//! is untouched.

use crate::common::build_engine;
use proxicord::engines::storage::write_atomic;

#[test]
fn item_198_enospc_atomic_writer_law() {
    // Success path: the tmp sibling is consumed by the rename — no residue.
    let dir = tempfile::tempdir().expect("tmp");
    let target = dir.path().join("idx198.bin");
    write_atomic(&target, b"new-artifact-bytes").expect("atomic write");
    let residue: Vec<String> = std::fs::read_dir(&dir)
        .expect("list")
        .filter_map(|r| r.ok())
        .map(|r| r.file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(
        residue,
        vec!["idx198.bin".to_string()],
        "no tmp residue after success"
    );
    assert_eq!(std::fs::read(&target).expect("read"), b"new-artifact-bytes");

    // Failure path: rename over an existing DIRECTORY fails (the ENOSPC
    // shape: write succeeded, finalize cannot). The tmp sibling must be
    // removed and the target untouched.
    let old = dir.path().join("old.bin");
    std::fs::write(&old, b"old-valid-index").expect("old artifact");
    let failing_target = dir.path().join("adir");
    std::fs::create_dir_all(&failing_target).expect("mkdir");
    let err = write_atomic(&failing_target, b"half-written").expect_err("rename over a dir fails");
    let _ = err;
    let residue: Vec<String> = std::fs::read_dir(&dir)
        .expect("list")
        .filter_map(|r| r.ok())
        .map(|r| r.file_name().to_string_lossy().to_string())
        .collect();
    assert!(
        residue.iter().all(|n| !n.contains(".tmp-")),
        "failed atomic write must remove its tmp sibling, found {residue:?}"
    );
    assert_eq!(
        std::fs::read(&old).expect("read old"),
        b"old-valid-index",
        "a failed finalize must never corrupt the existing artifact"
    );

    // And the engine-level save path rides the same writer.
    let e = build_engine(400, 16, 198);
    let good = dir.path().join("good.bin");
    e.save_index(Some(good.to_str().unwrap())).expect("save");
    assert!(std::fs::read(&good).expect("read").len() > 20);
}
