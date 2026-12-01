//! Checklist item 194 — Version Mismatch Header.
//!
//! A version field edited in the artifact must be refused by name with the
//! unsupported-version error. The gate accepts exactly {5, 4, 3}
//! (`StorageEngine::load_index`); anything else is `BadVersion(v)`.

use crate::common::build_engine;

#[test]
fn item_194_version_mismatch_refusal() {
    let mut e = build_engine(600, 16, 194);
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx194.bin");
    e.save_index(Some(path.to_str().unwrap())).expect("save");
    let bytes = std::fs::read(&path).expect("read artifact");

    for (label, version) in [("future", 6u32), ("ancient", 2), ("garbage", 0xFFFF_FFFF)] {
        let mut forged = bytes.clone();
        forged[8..12].copy_from_slice(&version.to_le_bytes());
        let p = dir.path().join(format!("idx194_{label}.bin"));
        std::fs::write(&p, &forged).expect("write");
        let err = e
            .load_index(Some(p.to_str().unwrap()))
            .expect_err("version mismatch must refuse");
        assert!(
            err.contains("unsupported format version") && err.contains(&version.to_string()),
            "{label}: named version refusal expected, got: {err}"
        );
    }
}
