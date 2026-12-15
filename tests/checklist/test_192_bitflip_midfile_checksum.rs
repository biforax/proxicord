//! Checklist item 192 — Bit-Flip Corruption in Vector Data.
//!
//! Flip one bit in the middle of the artifact (deep in the payload: PQ
//! codebook / rerank-store bytes) — the envelope FNV-1a checksum must catch
//! it BEFORE the parser touches the bytes. A checksum-repaired variant of
//! the same corruption is the parse-level story (item 193).

use crate::common::build_engine;

#[test]
fn item_192_bitflip_midfile_checksum() {
    let mut e = build_engine(600, 16, 192);
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx192.bin");
    e.save_index(Some(path.to_str().unwrap())).expect("save");
    let bytes = std::fs::read(&path).expect("read artifact");

    // Single bit flips at 25%, 50%, 75% of the file — every one must be
    // caught by the checksum, never tolerated.
    for frac in [0.25f64, 0.50, 0.75] {
        let mut corrupted = bytes.clone();
        let mid = (bytes.len() as f64 * frac) as usize;
        corrupted[mid] ^= 0b0000_0001;
        let p = dir
            .path()
            .join(format!("idx192_flip{}.bin", (frac * 100.0) as u32));
        std::fs::write(&p, &corrupted).expect("write corrupted");
        let err = e
            .load_index(Some(p.to_str().unwrap()))
            .expect_err("mid-file bit flip must refuse");
        assert!(
            err.contains("checksum mismatch"),
            "frac {frac}: checksum must be the named catcher, got: {err}"
        );
    }
    // The engine still serves from its in-memory index.
    let info = e.index_info().expect("index intact");
    assert_eq!(info.n, 600);
}
