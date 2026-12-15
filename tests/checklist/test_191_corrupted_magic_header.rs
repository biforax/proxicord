//! Checklist item 191 — Corrupted Magic Header.
//!
//! Flip bytes in the first 16 bytes of the artifact: a magic-byte flip must
//! produce the named "bad magic" corruption error; a version-field flip in
//! that same window must produce the named unsupported-version error. Both
//! BEFORE any payload parse.

use crate::common::build_engine;

#[test]
fn item_191_corrupted_magic_header() {
    let mut e = build_engine(600, 16, 191);
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx191.bin");
    e.save_index(Some(path.to_str().unwrap())).expect("save");
    let bytes = std::fs::read(&path).expect("read artifact");

    // Byte 0: inside the 8-byte magic ("L2SPX001").
    let mut magic_flip = bytes.clone();
    magic_flip[0] ^= 0x01;
    let p = dir.path().join("idx191_magic.bin");
    std::fs::write(&p, &magic_flip).expect("write");
    let err = e
        .load_index(Some(p.to_str().unwrap()))
        .expect_err("magic flip must refuse");
    assert!(err.contains("bad magic"), "got: {err}");

    // Byte 8: the low byte of the little-endian version field (5) -> a
    // garbage version, refused by name.
    let mut ver_flip = bytes.clone();
    ver_flip[8] ^= 0xFF;
    let p = dir.path().join("idx191_version.bin");
    std::fs::write(&p, &ver_flip).expect("write");
    let err = e
        .load_index(Some(p.to_str().unwrap()))
        .expect_err("version flip must refuse");
    assert!(
        err.contains("unsupported format version"),
        "version-field corruption must be named, got: {err}"
    );

    // Byte 15: inside the checksum window -> checksum mismatch (not a parse).
    let mut sum_flip = bytes.clone();
    sum_flip[15] ^= 0x01;
    let p = dir.path().join("idx191_checksum.bin");
    std::fs::write(&p, &sum_flip).expect("write");
    let err = e
        .load_index(Some(p.to_str().unwrap()))
        .expect_err("checksum flip must refuse");
    assert!(err.contains("checksum mismatch"), "got: {err}");
}
