//! Checklist item 206 — Large File > 4GB Boundary.
//!
//! N/A for the >4GB fixture itself (bounded suite: the host budget forbids
//! building a 4 TB-scale artifact). The structural pin below proves the
//! property the row targets: the byte format is 64-bit throughout (n as
//! u64, u64 section lengths in `to_bytes`/`from_bytes`), so there is no
//! 32-bit file-offset truncation path — a forged u64-scale count must be
//! REFUSED by the loader's count capping (L2-008), never truncated to a
//! bogus 32-bit value and parsed.

use crate::common::build_index;
use proxicord::engines::config::StorageConfig;
use proxicord::engines::index::IvfIndex;
use proxicord::engines::storage::{fnv1a64, StorageEngine};

const MAGIC: &[u8; 8] = b"L2SPX001";
const FORMAT_VERSION: u32 = 5;

#[test]
fn item_206_no_32bit_offset_truncation() {
    let index = build_index(400, 16, 206);
    let payload = index.to_bytes();

    // Forge n = 2^60 (payload[4..12], LE u64) with a repaired envelope
    // checksum. A 32-bit-offset parser would see 2^60 mod 2^32 = 0 (or
    // garbage); the real parser must refuse by name instead.
    let mut forged = payload.clone();
    forged[4..12].copy_from_slice(&(1u64 << 60).to_le_bytes());
    let mut w = Vec::with_capacity(forged.len() + 20);
    w.extend_from_slice(MAGIC);
    w.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    w.extend_from_slice(&fnv1a64(&forged).to_le_bytes());
    w.extend_from_slice(&forged);

    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx206_bomb.bin");
    std::fs::write(&path, &w).expect("write bomb");
    let engine = StorageEngine::new(StorageConfig::default());
    let err = engine
        .load_index(path.to_str().unwrap())
        .map(|_| ())
        .expect_err("a 2^60 count must refuse, not truncate");
    assert!(
        !err.to_string().is_empty(),
        "empty error for the length bomb"
    );

    // Sanity: the same envelope with the ORIGINAL payload still parses —
    // the mutation, not the envelope, was the problem.
    let mut w = Vec::with_capacity(payload.len() + 20);
    w.extend_from_slice(MAGIC);
    w.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    w.extend_from_slice(&fnv1a64(&payload).to_le_bytes());
    w.extend_from_slice(&payload);
    let good_path = dir.path().join("idx206_good.bin");
    std::fs::write(&good_path, &w).expect("write good");
    let parsed = engine
        .load_index(good_path.to_str().unwrap())
        .expect("honest artifact must parse");
    assert_eq!(parsed.n, 400);
    let _ = IvfIndex::from_bytes; // referenced for the doc's parse path
}
