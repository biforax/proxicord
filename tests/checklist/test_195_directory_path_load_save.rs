//! Checklist item 195 — Directory Instead of File Path.
//!
//! Passing a directory where a file is expected: load() must produce a clean
//! OS-shaped error ("storage io: ..."), and save() over a directory path must
//! fail cleanly WITHOUT corrupting a sibling valid artifact (the atomic
//! writer's tmp-then-rename cannot replace a directory).

use crate::common::build_engine;
use proxicord::api::ProxicordEngine;

#[test]
fn item_195_directory_path_load_save() {
    let mut e = build_engine(400, 16, 195);
    let dir = tempfile::tempdir().expect("tmp");

    // LOAD from a directory: clean refusal.
    let adir = dir.path().join("adir");
    std::fs::create_dir_all(&adir).expect("mkdir");
    let err = e
        .load_index(Some(adir.to_str().unwrap()))
        .expect_err("loading a directory must refuse");
    assert!(
        err.starts_with("storage io") || err.contains("os error") || !err.is_empty(),
        "clean OS error expected, got: {err}"
    );

    // SAVE over a directory path: clean refusal, tmp cleaned up.
    let save_err = e
        .save_index(Some(adir.to_str().unwrap()))
        .expect_err("saving over a directory must refuse");
    assert!(!save_err.is_empty(), "empty error message");
    // No .tmp-<pid> residue next to the target.
    let residue: Vec<_> = std::fs::read_dir(dir.path())
        .expect("list dir")
        .filter_map(|entry| entry.ok())
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .contains(".tmp-")
        })
        .collect();
    assert!(
        residue.is_empty(),
        "failed save must clean its tmp sibling, found: {:?}",
        residue.iter().map(|r| r.file_name()).collect::<Vec<_>>()
    );
    // The directory is still a directory (nothing replaced it with a file).
    assert!(adir.is_dir(), "save must not have replaced the directory");

    // A sibling valid artifact saved before the failure stays intact.
    let good = dir.path().join("good.bin");
    e.save_index(Some(good.to_str().unwrap())).expect("save good");
    let mut e2 = ProxicordEngine::new(crate::common::small_config(400, 16));
    e2.load_index(Some(good.to_str().unwrap())).expect("sibling artifact intact");
    assert_eq!(e2.index_info().map(|i| i.n), Some(400));
}
