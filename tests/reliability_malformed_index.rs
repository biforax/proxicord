//! Phase 07: malformed-index trust-boundary tests.
//!
//! These tests treat an index file as untrusted input. They mutate a real,
//! checksum-valid tiny index and assert that the loader returns a named error
//! instead of panicking, reading out of bounds, or allocating from forged
//! counts. The single-byte campaign is deterministic (no random seed).

use std::panic::{catch_unwind, AssertUnwindSafe};

use proxicord::engines::config::{L2Config, RerankPrecision};
use proxicord::engines::index::IvfIndex;
use proxicord::engines::storage::StorageEngine;

fn tiny_index_bytes() -> Vec<u8> {
    let dim = 8usize;
    let n = 64usize;
    let vectors: Vec<f32> = (0..n * dim)
        .map(|i| ((i * 37 + 11) % 97) as f32 * 0.01)
        .collect();
    let mut cfg = L2Config::default();
    cfg.index.nlist = 16;
    cfg.index.train_sample = 64;
    cfg.index.kmeans_iters = 2;
    cfg.index.pq_iters = 2;
    cfg.quant.subdim = 8;
    let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).expect("tiny build");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tiny.index");
    let path_str = path.to_str().expect("utf8 path");
    StorageEngine::new(Default::default())
        .save_index(&index, path_str)
        .expect("save");
    std::fs::read(path).expect("read saved index")
}

fn parse_without_panic(payload: &[u8]) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(|| IvfIndex::from_bytes(payload))) {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(_)) => Ok(()),
        Err(_) => Err("IvfIndex::from_bytes panicked".to_string()),
    }
}

fn read_u32(payload: &[u8], off: &mut usize) -> u32 {
    let v = u32::from_le_bytes(payload[*off..*off + 4].try_into().unwrap());
    *off += 4;
    v
}

fn read_u64(payload: &[u8], off: &mut usize) -> u64 {
    let v = u64::from_le_bytes(payload[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}

/// Offsets of the two counts a forged payload can use to drive allocation.
fn count_offsets(payload: &[u8]) -> (usize, usize, usize) {
    let mut o = 0usize;
    let _dim = read_u32(payload, &mut o);
    let _n = read_u64(payload, &mut o);
    let _nlist = read_u32(payload, &mut o);
    let _subdim = read_u32(payload, &mut o);
    let m = read_u32(payload, &mut o) as usize;
    o += m; // bits
    o += 1; // residual
    let n_centroids = read_u32(payload, &mut o) as usize;
    o += n_centroids * 4;
    let n_norms = read_u32(payload, &mut o) as usize;
    o += n_norms * 4;
    let codebook_len = read_u32(payload, &mut o) as usize;
    o += codebook_len * 4;
    let n_offsets_off = o;
    let n_offsets = read_u32(payload, &mut o) as usize;
    o += n_offsets * 4;
    let n_ids_off = o;
    (n_offsets_off, n_ids_off, o)
}

#[test]
fn envelope_failures_are_named_refusals() {
    let valid = tiny_index_bytes();
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::new(Default::default());
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        ("short-header", valid[..10].to_vec()),
        ("bad-magic", {
            let mut b = valid.clone();
            b[0] = b'X';
            b
        }),
        ("bad-version", {
            let mut b = valid.clone();
            b[8..12].copy_from_slice(&99u32.to_le_bytes());
            b
        }),
        ("checksum", {
            let mut b = valid.clone();
            b[20] ^= 0xFF;
            b
        }),
        ("truncated-payload", valid[..valid.len() - 3].to_vec()),
    ];
    for (name, bytes) in cases {
        let path = dir.path().join(format!("{name}.index"));
        std::fs::write(&path, bytes).expect("write case");
        let err = match engine.load_index(path.to_str().unwrap()) {
            Ok(_) => panic!("{name}: malformed envelope must refuse"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("corrupt") || msg.contains("unsupported") || msg.contains("io"),
            "{name}: unexpected error {msg}"
        );
    }
}

#[test]
fn forged_huge_counts_are_refused_without_allocation() {
    let valid = tiny_index_bytes();
    let payload = valid[20..].to_vec();
    let (n_offsets_off, n_ids_off, _) = count_offsets(&payload);

    // n = 2^63, spill = 2: the old `n * spill` wrapped to 0 and then allocated
    // a row table of n entries. The checked product must refuse first.
    let mut forged = payload.clone();
    forged[4..12].copy_from_slice(&((usize::MAX / 2 + 1) as u64).to_le_bytes());
    forged[n_ids_off..n_ids_off + 8].copy_from_slice(&0u64.to_le_bytes());
    let n_offsets =
        u32::from_le_bytes(forged[n_offsets_off..n_offsets_off + 4].try_into().unwrap()) as usize;
    for i in 0..n_offsets {
        let at = n_offsets_off + 4 + i * 4;
        forged[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
    }
    forged.extend_from_slice(b"SP01");
    forged.extend_from_slice(&2u32.to_le_bytes());
    let err = match IvfIndex::from_bytes(&forged) {
        Ok(_) => panic!("overflowing n must refuse"),
        Err(e) => e,
    };
    let msg = err.to_string();
    assert!(
        msg.contains("overflows") || msg.contains("list_ids") || msg.contains("corrupt"),
        "unexpected error: {msg}"
    );

    // A huge nlist must not index past a short offsets table.
    let mut huge_nlist = payload.clone();
    huge_nlist[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(IvfIndex::from_bytes(&huge_nlist).is_err());
}

#[test]
fn deterministic_single_byte_mutations_never_panic() {
    let valid = tiny_index_bytes();
    let payload = valid[20..].to_vec();
    let mut checked = 0usize;
    // Header and early sections: every byte. The rest: a deterministic stride.
    for i in 0..payload.len() {
        if i >= 256 && i % 13 != 0 {
            continue;
        }
        let mut mutated = payload.clone();
        mutated[i] ^= 0xFF;
        if let Err(why) = parse_without_panic(&mutated) {
            panic!("mutation at payload byte {i}: {why}");
        }
        checked += 1;
    }
    assert!(checked > 200, "campaign must cover the header and sections");
}
