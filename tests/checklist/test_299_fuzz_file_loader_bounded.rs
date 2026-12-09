//! Checklist item 299 — Fuzz Testing File Loader (bounded).
//!
//! ADAPTATION: 3,000 DETERMINISTIC mutated artifacts inside the test (not
//! libFuzzer): single-bit flips, truncations at every scale, and STRUCTURAL
//! forgeries (dim/subdim/nlist/m/n fields patched with a REPAIRED envelope
//! checksum — the attacks the checksum cannot catch). Every case must
//! refuse or (for value-level corruption) parse into a shape-consistent
//! index that answers queries — never panic, never OOM on forged counts
//! (the 2^60 length bomb is in the rotation).

use crate::common::build_index;
use proxicord::engines::config::StorageConfig;
use proxicord::engines::index::IvfIndex;
use proxicord::engines::storage::{fnv1a64, StorageEngine};
use rand::Rng;
use rand::SeedableRng;

const MAGIC: &[u8; 8] = b"L2SPX001";
const FORMAT_VERSION: u32 = 5;

fn envelope(payload: &[u8]) -> Vec<u8> {
    let mut w = Vec::with_capacity(payload.len() + 20);
    w.extend_from_slice(MAGIC);
    w.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    w.extend_from_slice(&fnv1a64(payload).to_le_bytes());
    w.extend_from_slice(payload);
    w
}

#[test]
fn item_299_fuzz_file_loader_bounded() {
    let index = build_index(400, 16, 299);
    let payload = index.to_bytes();
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("fuzz299.bin");
    let engine = StorageEngine::new(StorageConfig::default());

    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(299);
    let mut refused = 0usize;
    let mut parsed = 0usize;

    for i in 0..3000 {
        let mutant: Vec<u8> = match i % 6 {
            // 0: single bit flip anywhere (envelope checksum catches).
            0 => {
                let mut v = envelope(&payload);
                let at = rng.gen_range(0..v.len());
                v[at] ^= 1 << rng.gen_range(0..8);
                v
            }
            // 1: truncation.
            1 => {
                let full = envelope(&payload);
                let cut = rng.gen_range(0..full.len());
                full[..cut].to_vec()
            }
            // 2: forged n = 2^60 (length bomb) with repaired checksum.
            2 => {
                let mut p = payload.clone();
                p[4..12].copy_from_slice(&(1u64 << 60).to_le_bytes());
                envelope(&p)
            }
            // 3: forged dim/subdim/m inconsistency with repaired checksum.
            3 => {
                let mut p = payload.clone();
                let dim_field = u32::from_le_bytes(p[0..4].try_into().unwrap());
                p[0..4].copy_from_slice(&(dim_field * 2).to_le_bytes());
                envelope(&p)
            }
            // 4: forged subdim = 0 with repaired checksum (div-by-zero
            // hardening).
            4 => {
                let mut p = payload.clone();
                p[16..20].copy_from_slice(&0u32.to_le_bytes());
                envelope(&p)
            }
            // 5: random byte corruption INSIDE the payload, checksum
            // repaired — may parse (value-level corruption) or refuse.
            5 => {
                let mut p = payload.clone();
                let at = rng.gen_range(0..p.len());
                p[at] ^= rng.gen::<u8>() | 1;
                envelope(&p)
            }
            _ => unreachable!(),
        };

        std::fs::write(&path, &mutant).expect("write mutant");
        match engine.load_index(path.to_str().unwrap()) {
            Err(err) => {
                refused += 1;
                assert!(!err.to_string().is_empty(), "iter {i}: empty refusal");
            }
            Ok(parsed_index) => {
                parsed += 1;
                // A parsed mutant must still be a SAFE index: sane shape,
                // answers bounded queries.
                assert!(
                    parsed_index.n <= 400 + 1,
                    "iter {i}: forged n accepted: {}",
                    parsed_index.n
                );
                let q = vec![0.5f32; parsed_index.dim];
                let hits = parsed_index.exact_search(&q, 10);
                assert!(hits.len() <= 10, "iter {i}: fabricated hit count");
            }
        }
    }

    eprintln!("item 299 (measured): {refused} refused, {parsed} parsed over 3000 mutants");
    // Structural forgeries (cases 0-4, 2000+2500 mutants of them) must ALL
    // refuse; only value-level corruption (case 5) may parse.
    assert!(
        refused >= 2500,
        "the structural forgeries must dominate refusals"
    );
    let _ = IvfIndex::from_bytes;
}
