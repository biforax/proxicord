//! Checklist item 197 — Read-Only Filesystem / Permission Denied on Save.
//!
//! ADAPTATION (host-honest): chmod 0444 on a DIRECTORY does not block file
//! creation on Windows, so the pin targets the read-only FILE — the artifact
//! the save would overwrite. Windows: MoveFileEx(REPLACE_EXISTING) refuses a
//! read-only target, so the atomic writer must fail cleanly and leave the
//! old artifact intact. Unix: the same via a read-only parent directory.
//! Either way: clean error, no corruption, no tmp residue.

use crate::common::build_engine;
use proxicord::api::ProxicordEngine;
use std::path::Path;

fn set_readonly(path: &Path, ro: bool) {
    let mut perms = std::fs::metadata(path).expect("meta").permissions();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        perms.set_mode(if ro { 0o444 } else { 0o644 });
    }
    #[cfg(windows)]
    {
        perms.set_readonly(ro);
    }
    std::fs::set_permissions(path, perms).expect("set perms");
}

#[test]
fn item_197_readonly_target_save() {
    let e = build_engine(400, 16, 197);
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx197.bin");
    e.save_index(Some(path.to_str().unwrap()))
        .expect("save baseline");
    let original = std::fs::read(&path).expect("read original");

    // Make the existing artifact read-only and attempt the overwrite.
    set_readonly(&path, true);
    let attempted = e.save_index(Some(path.to_str().unwrap()));
    set_readonly(&path, false);

    #[cfg(windows)]
    {
        let err = attempted.expect_err("Windows rename must refuse a read-only target");
        assert!(!err.is_empty(), "empty error message");
    }
    #[cfg(unix)]
    {
        // The tmp write into a read-only DIRECTORY is the unix refusal; make
        // the dir read-only and retry if the file-readonly overwrite was
        // tolerated (rename does not consult the target's file mode there).
        if attempted.is_ok() {
            use std::os::unix::fs::PermissionsExt;
            let mut dp = std::fs::metadata(&dir).expect("dir meta").permissions();
            dp.set_mode(0o555);
            std::fs::set_permissions(&dir, dp).expect("lock dir");
            let retry = e.save_index(Some(path.to_str().unwrap()));
            let mut dp = std::fs::metadata(&dir).expect("dir meta").permissions();
            dp.set_mode(0o755);
            std::fs::set_permissions(&dir, dp).expect("unlock dir");
            let err = retry.expect_err("read-only directory must refuse the tmp write");
            assert!(!err.is_empty(), "empty error message");
        }
    }
    let _ = attempted;

    // The existing artifact is intact and loadable.
    let after = std::fs::read(&path).expect("read after");
    assert_eq!(original, after, "the read-only artifact must be untouched");
    let mut e2 = ProxicordEngine::new(crate::common::small_config(400, 16));
    e2.load_index(Some(path.to_str().unwrap()))
        .expect("original artifact must still load");
    // No tmp residue.
    let residue = std::fs::read_dir(&dir)
        .expect("list")
        .filter_map(|r| r.ok())
        .any(|r| r.file_name().to_string_lossy().contains(".tmp-"));
    assert!(!residue, "failed save must clean its tmp sibling");
}
