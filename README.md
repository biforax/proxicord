# Proxicord

**CPU-first semantic retrieval engine — IVF-PQ8 + OPQ, dynamic precision quantization, predictive routing, guarded multi-stage retrieval, and 12-check verified index loading.**

- **Repository:** https://github.com/biforax/proxicord
- **Organization:** Biforax (`https://biforax.com`)
- **License:** AGPL-3.0

## Installation

Add the library to your Rust project:

```bash
cargo add proxicord
```

Or install the full CLI binary (including the 10-stage benchmark pipeline):

```bash
cargo install proxicord
```

## Quick Start

```rust
use proxicord::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let embedder = Embedder::new(std::env::var("OPENAI_API_KEY")?)?
        .with_model("text-embedding-3-small");
    let query_vec = embedder.embed("CPU-first semantic retrieval")?;

    let mut engine = ProxicordEngine::new(L2Config::default());
    engine.load_index(Some("path/to/index.bin"))?;
    let results = engine.search(&query_vec, 10)?;
    println!("Top hit: {:?}", results.candidates.first());
    Ok(())
}
```

## CLI Commands

```bash
proxicord --help
proxicord --version
proxicord --benchmark
proxicord --benchmark --sift
proxicord --benchmark --dbpedia
proxicord --benchmark --path "path/to/dataset_folder"
proxicord --stats --json
proxicord --search "semantic retrieval" --top-k 10
proxicord --search-vector "0.1,0.2,0.3" --top-k 5
```

## Highlights

- **Runtime SIMD Dispatch:** AVX-512, AVX2+FMA, SSE4.2, NEON, or scalar fallback with zero async runtime or GPU dependencies.
- **Verified Loading (`proxicord::load::load_verified`):** 12-check calibration sidecar verification (header/index SHA-256 hashes, optional HMAC-SHA256 seal, Wilson sample gate, and live on-machine recall/latency verification).
- **C ABI Export:** Seven-symbol C ABI (`include/proxicord.h`) for cross-language embedding.

## License

Copyright (C) 2026 **Biforax**. Licensed under **AGPL-3.0**. See `LICENSE` for full terms and commercial licensing details.
