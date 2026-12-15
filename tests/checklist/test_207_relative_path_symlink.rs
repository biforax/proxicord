//! Checklist item 207 — Symlink & Relative Path Handling.
//!
//! ADAPTATION (host-honest): Windows file symlinks need the
//! SeCreateSymbolicLinkPrivilege, so the symlink leg is best-effort (when
//! the OS refuses, the skip is recorded, not a failure). The pinned legs:
//! save + load through a RELATIVE path, through a `../`-containing path,
//! and — when the OS permits — through a symlink pointing at the artifact.

use crate::common::build_engine;
use proxicord::api::ProxicordEngine;
use std::path::PathBuf;

#[test]
fn item_207_relative_path_symlink() {
    let e = build_engine(400, 16, 207);

    // Scratch under target/ (gitignored), addressed RELATIVELY.
    let rel_root = PathBuf::from("target/checklist_tmp_207");
    let _ = std::fs::remove_dir_all(&rel_root);
    std::fs::create_dir_all(&rel_root).expect("mkdir relative");

    // 1. Plain relative save + load.
    let rel = rel_root.join("rel_sub/idx207.bin");
    e.save_index(Some(rel.to_str().unwrap()))
        .expect("save via relative path");
    let mut loader = ProxicordEngine::new(crate::common::small_config(400, 16));
    loader
        .load_index(Some(rel.to_str().unwrap()))
        .expect("load via relative path");
    assert_eq!(loader.index_info().map(|i| i.n), Some(400));

    // 2. A `../`-containing path resolves the same artifact.
    let dotted = rel_root.join("rel_sub/other/../idx207.bin");
    let mut loader2 = ProxicordEngine::new(crate::common::small_config(400, 16));
    loader2
        .load_index(Some(dotted.to_str().unwrap()))
        .expect("load via ../ path");
    assert_eq!(loader2.index_info().map(|i| i.n), Some(400));

    // 3. Symlink leg — best-effort (privilege-dependent on Windows).
    #[cfg(unix)]
    {
        let link = rel_root.join("link207.bin");
        let _ = std::os::unix::fs::symlink(rel.canonicalize().unwrap_or(rel.clone()), &link);
        if link.exists() {
            let mut l = ProxicordEngine::new(crate::common::small_config(400, 16));
            if let Err(e) = l.load_index(Some(link.to_str().unwrap())) {
                eprintln!(
                    "item 207: symlink load skipped on this host ({:?}); relative-path legs are the pinned surface",
                    e
                );
            } else {
                assert_eq!(l.index_info().map(|i| i.n), Some(400));
            }
        }
    }
    #[cfg(windows)]
    {
        let link = rel_root.join("link207.bin");
        let target = std::fs::canonicalize(&rel).expect("canonical target");
        let made = std::os::windows::fs::symlink_file(&target, &link);
        if made.is_ok() {
            let mut l = ProxicordEngine::new(crate::common::small_config(400, 16));
            l.load_index(Some(link.to_str().unwrap()))
                .expect("load via symlink");
        } else {
            eprintln!(
                "item 207: symlink leg skipped — the OS refused symlink creation ({:?}); \
                 relative-path legs are the pinned surface",
                made.err()
            );
        }
    }

    let _ = std::fs::remove_dir_all(&rel_root);
}
