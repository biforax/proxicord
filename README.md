# Proxicord (Node.js / npm)

Node.js bindings, embedding client, and embedded CLI for **Proxicord 2.0** — a CPU-first semantic retrieval engine (IVF-PQ + dynamic precision quantization, predictive routing, guarded multi-stage retrieval, and 12-check verified index loading).

## Installation

```bash
npm install proxicord
```

## Quick Start

### Vector Search

```js
const proxicord = require("proxicord");

const idx = proxicord.open("path/to/index.bin");
try {
  const hits = idx.search([0.1, 0.2, ...], 10);
  const batch = idx.searchBatch([[0.1, 0.2, ...]], 10);
  console.log(hits); // [{ id, distance }, ...]
} finally {
  idx.close();
}

// 12-check verified loader (requires matching .calib sidecar):
const verified = proxicord.openVerified("path/to/index.bin");
```

### Embedding API & Text Search

```js
const proxicord = require("proxicord");

// OpenAI-compatible HTTP endpoint (or set OPENAI_API_KEY env var)
proxicord.configureEmbedding({
  apiKey: "sk-...",
  model: "text-embedding-3-small",
  endpoint: "https://api.openai.com/v1/embeddings",
});

const vec = await proxicord.embed("semantic retrieval");
const vecs = await proxicord.embed(["query one", "query two"]);

const idx = proxicord.open("path/to/index.bin");
const hits = await idx.searchText("semantic retrieval", 10);
idx.close();
```

### CLI & Diagnostics

```bash
npx proxicord --version
npx proxicord --stats --json
```

```js
console.log(proxicord.version());
console.log(proxicord.stats());
```

> Note: The bundled C ABI shared libraries (`lib/`) are built with `--no-default-features` (engine + C ABI + embedded CLI without the 10-stage benchmark download pipeline).

## Publish to npm

```bash
npm publish --dry-run
npm publish
```
