//! One-off fixture generator for the export smoke proofs.
//!
//! Builds the SAME tiny deterministic clustered corpus the ABI smoke test
//! (tests/ffi_smoke.rs) uses — 500 vectors x 16 dims, 8 clusters, seed 99,
//! nlist 32 — saves it as an index artifact, and writes the query sidecar
//! the ctypes smoke (`scripts/ffi_smoke_ctypes.py`) uses: corpus row 7,
//! which MUST rank 1 against itself.
//!
//! The artifact format is portable (little-endian on disk by contract, see
//! tests/checklist/test_210_endian_header_gate.rs), so one fixture serves
//! every export artifact: product_x86_64.dll, product_arm64.dll,
//! product_x86_64.so, product_aarch64.so, product.dylib.
//!
//! Run (from the repo root, default features — the example needs only the
//! engine API, not the benchmark pipeline):
//! ```bash
//! cargo run --release --example ffi_fixture -- exports/fixture
//! ```
//!
//! Outputs:
//!   <dir>/ffi_tiny.index        the loadable index artifact
//!   <dir>/ffi_tiny.query.json   {"dim": 16, "row": 7, "query": [...], "k": 10}

use std::path::PathBuf;

use rand::Rng;
use rand::SeedableRng;

/// Tiny deterministic clustered corpus (byte-identical logic to the ABI
/// smoke test — same shape as the lib tests).
fn synthetic(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<f32> {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mut out = vec![0.0f32; n * dim];
    for i in 0..n {
        let c = (i % clusters) as f32;
        let row = &mut out[i * dim..(i + 1) * dim];
        for cell in row.iter_mut().take(dim) {
            *cell = c * 10.0 + rng.gen::<f32>() * 0.8;
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("exports/fixture"));
    std::fs::create_dir_all(&dir)?;

    let dim = 16usize;
    let vectors = synthetic(500, dim, 8, 99);

    let mut cfg = proxicord::engines::config::L2Config::default();
    cfg.index.nlist = 32;
    cfg.index.train_sample = 300;
    cfg.index.kmeans_iters = 4;
    cfg.index.pq_iters = 4;
    let index = proxicord::engines::index::IvfIndex::build(
        &vectors,
        dim,
        &cfg,
        proxicord::engines::config::RerankPrecision::F32,
    )?;

    let index_path = dir.join("ffi_tiny.index");
    let storage = proxicord::engines::storage::StorageEngine::new(Default::default());
    storage.save_index(&index, index_path.to_str().expect("utf-8 out dir"))?;

    // The query sidecar: corpus row 7 — the smoke asserts rank 1 = itself.
    let query: Vec<f32> = vectors[7 * dim..(7 + 1) * dim].to_vec();
    let sidecar = serde_json::json!({
        "dim": dim,
        "row": 7,
        "n_vectors": 500usize,
        "k": 10,
        "query": query,
    });
    let sidecar_path = dir.join("ffi_tiny.query.json");
    std::fs::write(&sidecar_path, serde_json::to_vec_pretty(&sidecar)?)?;

    println!("fixture index : {}", index_path.display());
    println!("query sidecar : {}", sidecar_path.display());
    Ok(())
}
