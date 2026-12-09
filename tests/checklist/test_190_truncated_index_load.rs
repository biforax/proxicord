//! Checklist item 190 — Truncated Index File (cut at 10%, 50%, 99%).
//!
//! The envelope checksum is over the payload; truncation shortens the
//! payload, so every cut must be caught by the FNV-1a checksum (or, below
//! the 20-byte minimum, by the magic/length gate) with a NAMED error.

use crate::common::build_engine;

#[test]
fn item_190_truncated_index_load() {
    let mut e = build_engine(600, 16, 190);
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx190.bin");
    e.save_index(Some(path.to_str().unwrap())).expect("save");
    let bytes = std::fs::read(&path).expect("read artifact");
    assert!(bytes.len() > 1000, "fixture artifact unexpectedly tiny");

    for frac in [0.10f64, 0.50, 0.99] {
        let cut = ((bytes.len() as f64) * frac) as usize;
        let truncated_path = dir
            .path()
            .join(format!("idx190_cut{}.bin", (frac * 100.0) as u32));
        std::fs::write(&truncated_path, &bytes[..cut.max(0)]).expect("write truncated");
        let err = e
            .load_index(Some(truncated_path.to_str().unwrap()))
            .expect_err("truncated artifact must refuse");
        assert!(!err.is_empty(), "frac {frac}: empty error message");
        // The 99% cut removes 1 byte off the tail: the payload is shorter,
        // so the CHECKSUM must be the named catcher.
        if frac > 0.9 {
            assert!(
                err.contains("checksum mismatch"),
                "99% truncation must be caught by the checksum, got: {err}"
            );
        }
    }

    // The engine is untouched by the refusals.
    assert!(e.index_info().is_some());
}
