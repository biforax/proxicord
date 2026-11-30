# Proxicord (Node.js)

**CPU-first semantic retrieval engine — Node.js bindings, TypeScript types, OpenAI-compatible embedding client, and embedded CLI.**

- **Repository:** https://github.com/biforax/proxicord
- **Organization:** Biforax (`https://biforax.com`)
- **License:** AGPL-3.0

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
  const hits = idx.search([0.1, 0.2, 0.3], 10);
  const batch = idx.searchBatch([[0.1, 0.2, 0.3]], 10);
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

proxicord.configureEmbedding({
  apiKey: "sk-...",
  model: "text-embedding-3-small",
  endpoint: "https://api.openai.com/v1/embeddings",
});

const vec = await proxicord.embed("CPU-first semantic retrieval");

const idx = proxicord.open("path/to/index.bin");
try {
  const hits = await idx.searchText("CPU-first semantic retrieval", 10);
  console.log(hits);
} finally {
  idx.close();
}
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

> Note: The bundled C ABI shared libraries (`lib/`) are built with `--no-default-features` (engine + C ABI + embedded CLI; for the full 10-stage `--benchmark` pipeline, install via `cargo install proxicord`).

## License

Copyright (C) 2026 **Biforax**. Licensed under **AGPL-3.0**. See `LICENSE` for full terms and commercial licensing details.
