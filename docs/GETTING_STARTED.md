# Proxicord — Getting Started (5 minutes to first retrieval)

This guide gets a complete stranger from zero to a real Proxicord search result.
No API key, no account, no GPU, no source checkout.

## What you need

- One runtime: Python 3.9+ **or** Rust 1.70+ **or** Node.js 18+.
- Network access for the one-time package download.
- The small sample index (500 vectors, 16 dimensions). You download it in step 2.

## Step 1 — Install the package

Python:

```bash
pip install proxicord
```

Rust (library):

```bash
cargo add proxicord
```

Rust (CLI, includes the benchmark pipeline):

```bash
cargo install proxicord --locked
```

Node.js:

```bash
npm install proxicord
```

## Step 2 — Download the sample index

Download these three files from the Proxicord website (or copy them from
`exports/fixture/` if you cloned the source):

- `sample.index` — the Proxicord index (500 vectors, 16 dims, 58,102 bytes).
- `query.json` — one 16-dimension query vector plus its source row (row 7).
- `expected-results.json` — the exact top-10 result produced by proxicord 0.2.3.

Verify the download:

```bash
sha256sum -c SHA256SUMS.txt
```

Expected checksums:

```text
726f6832e0e7aa787c7e41a3f721b357bc7637fa347f0ebd4264d0ccbd20c4bc  sample.index
29a9d5ea94a665568681bc19bfb14d033df8e59a78d04598968f7dc67bea41cb  query.json
```

## Step 3 — Run a search

Python:

```python
import json
import proxicord

data = json.load(open("query.json", encoding="utf-8"))
query = data["query"]

with proxicord.open("sample.index") as index:
    hits = index.search(query, k=10)
    for rank, (row_id, distance) in enumerate(hits, start=1):
        print(f"rank {rank}  row {row_id}  distance {distance}")
```

Rust (uses the published crate):

```rust
use proxicord::prelude::*;
use serde_json::Value;
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data: Value = serde_json::from_str(&fs::read_to_string("query.json")?)?;
    let query: Vec<f32> = data["query"]
        .as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as f32).collect();

    let mut engine = ProxicordEngine::new(L2Config::default());
    engine.load_index(Some("sample.index"))?;
    let result = engine.search(&query, 10)?;
    for (rank, hit) in result.hits.iter().enumerate() {
        println!("rank {}  row {}  distance {}", rank + 1, hit.id, hit.distance);
    }
    Ok(())
}
```

Node.js:

```js
const fs = require("fs");
const proxicord = require("proxicord");

const { query } = JSON.parse(fs.readFileSync("query.json", "utf8"));
const index = proxicord.open("sample.index");
try {
  const hits = index.search(query, 10);
  hits.forEach((h, i) => {
    console.log(`rank ${i + 1}  row ${h.id}  distance ${h.distance}`);
  });
} finally {
  index.close();
}
```

## Step 4 — Verify the result

Every language must print this as the first three lines:

```text
rank 1  row 7    distance 0.0
rank 2  row 471  distance 0.6950048208236694
rank 3  row 407  distance 0.8566117882728577
```

A distance of `0.0` means the query is an exact copy of corpus row 7.
The metric is squared L2 distance.

## Step 5 — Next step for your own data

Proxicord returns row identifiers, not documents. Keep your own
`row_id -> document` map in your application.

Index construction is available through the Rust API only in this version.
See `docs/INDEX_CREATION.md`. Python and Node.js bindings load pre-built
indexes; they cannot build one. If your workflow is Python-only, build the
index in Rust (or use the sample index for prototyping) and ship the
`.index` file alongside your application.

## Common errors

- `Failed to open Proxicord index` — wrong path, or the file is not a
  Proxicord index. Check the path and the file size.
- `query dimension mismatch (-2)` — the query length does not equal the
  index dimension (16 for the sample).
- `invalid k <= 0 (-4)` — pass `k >= 1`.

See `docs/TROUBLESHOOTING.md` for more.
