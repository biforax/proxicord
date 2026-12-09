//! Checklist item 189 — Zero-Byte Index File Load.
//!
//! A 0-byte file (and any file under the 20-byte envelope minimum) must be
//! refused with the named "bad magic" corruption error — no segfault, no
//! panic, no fabricated index.

use crate::common::build_engine;

#[test]
fn item_189_zero_byte_file_load() {
    let mut e = build_engine(400, 16, 189);
    let dir = tempfile::tempdir().expect("tmp");

    // Exactly 0 bytes.
    let zero = dir.path().join("zero.bin");
    std::fs::write(&zero, b"").expect("write zero bytes");
    let err = e
        .load_index(Some(zero.to_str().unwrap()))
        .expect_err("0-byte load must refuse");
    assert!(
        err.contains("bad magic"),
        "named refusal expected, got: {err}"
    );
    // The engine still works after the refusal.
    assert!(
        e.index_info().is_some(),
        "refused load must not clobber the engine"
    );

    // Sub-envelope sizes: 1, 8, 19 bytes — all under the 20-byte minimum.
    for len in [1usize, 8, 19] {
        let short = dir.path().join(format!("short{len}.bin"));
        std::fs::write(&short, vec![0u8; len]).expect("write short file");
        let err = e
            .load_index(Some(short.to_str().unwrap()))
            .expect_err("sub-envelope load must refuse");
        assert!(err.contains("bad magic"), "len {len}: got: {err}");
    }
}
