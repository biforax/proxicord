# Proxicord — Index Creation Guide

## Summary

Index construction is available through the **Rust API only** in this version.
Python, Node.js, and the C ABI can load and search an index, but cannot build
one. If your application is Python- or Node-only, build the index once in Rust
and ship the `.index` file with your application.

This is a documented limitation, not a hidden one. See
`docs/KNOWN_LIMITATIONS.md`.

## Input data

- Vector type: `f32` (32-bit float). Rust `Vec<f32>` row-major.
- Dimension: must be divisible by the subquantizer width (default 8). So
  supported dimensions are multiples of 8 in practice. The sample uses 16.
- Dataset size: must be large enough for training. Defaults expect
  `train_sample` rows (default 100,000; the sample fixture uses 300). For
  small datasets, lower `nlist`, `train_sample`, `kmeans_iters`, `pq_iters`.
- Row IDs: `u32`. Use `build_with_ids` to control IDs; `build` assigns
  sequential IDs `0..n`.
- Distance metric: squared L2 only. There is no native cosine metric. For
  cosine similarity, L2-normalize your vectors before building and searching;
  then squared L2 = 2 - 2 * cosine similarity.
- Normalization: not applied by the engine. Normalize yourself if you need it.

## Construction (Rust)

```rust
use proxicord::prelude::*;
use proxicord::engines::config::L2Config;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Your vectors: n * dim floats, row-major.
    let dim = 16usize;
    let vectors: Vec<f32> = /* your data */ vec![];

    let mut cfg = L2Config::default();
    cfg.index.nlist = 32;          // centroids; tune for your corpus size
    cfg.index.train_sample = 300;   // must be <= n
    cfg.index.kmeans_iters = 4;
    cfg.index.pq_iters = 4;

    let mut engine = ProxicordEngine::new(cfg);
    let result = engine.build(vectors, dim)?;
    println!("built {} vectors x {} dims", result.n, result.dim);

    engine.save_index(Some("my.index"))?;
    Ok(())
}
```

With explicit IDs:

```rust
engine.build_with_ids(vectors, &ids, dim)?;
```

## Minimum dataset requirements

- `n >= train_sample` (or lower train_sample).
- `n >= nlist` (centroids need training rows).
- `dim % subdim == 0` (default subdim = 8).
- For the sample fixture: n=500, dim=16, nlist=32, train_sample=300.

## Output artifacts

- `<path>` — the serialized index (binary).
- `<path>.tomb` — tombstone sidecar, only if vectors were removed.
- For verified loading, a `.calib` sidecar is required. The verified lane
  is produced by the calibration pipeline, not by `save_index` alone. See
  `docs/INDEX_LOADING.md`.

## Verification

After building, load and search:

```rust
let mut engine2 = ProxicordEngine::new(L2Config::default());
engine2.load_index(Some("my.index"))?;
let r = engine2.search(&query, 10)?;
```

## Using your own dataset

1. Load your vectors into a `Vec<f32>` (row-major).
2. Choose `nlist` ~ `2 * sqrt(n)` (clamped).
3. Build, save, load, search a known query, check the top-1 is the query's
   own vector (distance ~0).

## What is NOT supported

- Building an index from Python or Node.js.
- Building an index from the CLI (no `build` command).
- Building an index through the C ABI.
- Incremental persistent index updates that survive a process restart without
  save/reload (shadow vectors are in-memory until `merge_shadow` + `save_index`).
