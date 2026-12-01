//! Checklist item 210 — Cross-Endianness / Architecture Header Check.
//!
//! ADAPTATION: the format is little-endian with no explicit architecture
//! tag (a big-endian host is out of scope for this CPU-first engine); the
//! compatibility gate the row targets is the version field's validation.
//! A big-endian-produced header (version 5 written big-endian = 0x05000000
//! read little-endian) must be REFUSED by name — not misparsed into a
//! loadable-but-wrong index.

use crate::common::build_engine;

#[test]
fn item_210_endian_header_gate() {
    let mut e = build_engine(400, 16, 210);
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx210.bin");
    e.save_index(Some(path.to_str().unwrap())).expect("save");
    let bytes = std::fs::read(&path).expect("read artifact");
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 5);

    // Version 5 in BIG-endian byte order, read by the little-endian gate.
    let mut swapped = bytes.clone();
    swapped[8..12].copy_from_slice(&5u32.to_be_bytes());
    let p = dir.path().join("idx210_be.bin");
    std::fs::write(&p, &swapped).expect("write");
    let err = e
        .load_index(Some(p.to_str().unwrap()))
        .expect_err("a big-endian header must be refused, never misparsed");
    assert!(
        err.contains("unsupported format version") && err.contains("83886080"),
        "named refusal expected, got: {err}"
    );
}
