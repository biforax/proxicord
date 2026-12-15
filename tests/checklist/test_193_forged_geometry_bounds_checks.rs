//! Checklist item 193 — Bit-Flip Corruption in Graph Neighbor Links.
//!
//! ADAPTATION: proxicord's on-disk structure is IVF lists (offsets + list
//! ids), not graph adjacency — and the envelope checksum catches ANY
//! mid-payload flip before the parser runs. So this file pins the two REAL
//! layers the item targets:
//! 1. the envelope: a flipped list-id byte is refused by checksum;
//! 2. the parser: corruption that BYPASSES the envelope (checksum recomputed
//!    over the forged bytes) is refused by the load path's named bounds
//!    checks — forged header geometry (dim/subdim/m inconsistency) and
//!    forged count fields must never parse into a queryable index
//!    (the L2-008 hardening in src/engines/index.rs::from_bytes).

use crate::common::build_engine;
use proxicord::engines::config::StorageConfig;
use proxicord::engines::storage::{fnv1a64, StorageEngine};

/// The artifact envelope: magic (8) + version (4) + checksum (8).
const MAGIC: &[u8; 8] = b"L2SPX001";
const FORMAT_VERSION: u32 = 5;

fn rewrap(payload: &[u8]) -> Vec<u8> {
    let mut w = Vec::with_capacity(payload.len() + 20);
    w.extend_from_slice(MAGIC);
    w.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    w.extend_from_slice(&fnv1a64(payload).to_le_bytes());
    w.extend_from_slice(payload);
    w
}

#[test]
fn item_193_forged_geometry_bounds_checks() {
    let mut e = build_engine(600, 16, 193);
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx193.bin");
    e.save_index(Some(path.to_str().unwrap())).expect("save");
    let bytes = std::fs::read(&path).expect("read artifact");

    // Layer 1: a flip inside the list-id region (mid-payload) — envelope
    // checksum refuses before parse.
    let mut flipped = bytes.clone();
    flipped[bytes.len() / 2] ^= 0x80;
    let p = dir.path().join("idx193_flip.bin");
    std::fs::write(&p, &flipped).expect("write");
    let err = e
        .load_index(Some(p.to_str().unwrap()))
        .expect_err("flip must refuse");
    assert!(err.contains("checksum mismatch"), "got: {err}");

    // Layer 2a: forged dim field (payload[0..4], LE u32) with the checksum
    // REPAIRED — the parser's geometry bounds check must refuse by name
    // (m must equal dim/subdim).
    let payload = bytes[20..].to_vec();
    let mut forged = payload.clone();
    let dim_le = 32u32.to_le_bytes(); // was 16: m no longer matches dim/subdim
    forged[0..4].copy_from_slice(&dim_le);
    let p = dir.path().join("idx193_forged_dim.bin");
    std::fs::write(&p, rewrap(&forged)).expect("write");
    let err = e
        .load_index(Some(p.to_str().unwrap()))
        .expect_err("forged dim must refuse at the geometry bounds check");
    assert!(
        err.contains("corrupt header") && err.contains("must equal dim/subdim"),
        "named geometry refusal expected, got: {err}"
    );

    // Layer 2b: forged subdim = 0 (payload[16..20]) with repaired checksum —
    // the div-by-zero hardening must refuse by name.
    let mut forged = payload.clone();
    forged[16..20].copy_from_slice(&0u32.to_le_bytes());
    let p = dir.path().join("idx193_forged_subdim.bin");
    std::fs::write(&p, rewrap(&forged)).expect("write");
    let err = e
        .load_index(Some(p.to_str().unwrap()))
        .expect_err("forged subdim=0 must refuse");
    assert!(
        err.contains("subdim") && err.contains("must be > 0"),
        "named subdim refusal expected, got: {err}"
    );

    // Layer 2c: length bomb — forged n = 2^60 (payload[4..12], LE u64) with
    // repaired checksum: the count-capping hardening must fail cleanly
    // (EOF-shaped error), never allocate 2^60 rows.
    let mut forged = payload.clone();
    forged[4..12].copy_from_slice(&(1u64 << 60).to_le_bytes());
    let p = dir.path().join("idx193_forged_n.bin");
    std::fs::write(&p, rewrap(&forged)).expect("write");
    let err = e
        .load_index(Some(p.to_str().unwrap()))
        .expect_err("length bomb must refuse");
    assert!(!err.is_empty(), "empty error for a length bomb");

    // The parser-level gate directly (no envelope): the same forgeries must
    // refuse through IvfIndex::from_bytes too.
    let engine = StorageEngine::new(StorageConfig::default());
    let _ = engine; // the load path used above is the same parser + envelope
    let direct = proxicord::engines::index::IvfIndex::from_bytes(&forged);
    assert!(
        direct.is_err(),
        "forged payload must refuse the direct parser"
    );
}
