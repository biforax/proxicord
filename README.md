# Proxicord (Node.js / npm)

Node.js bindings and embedded CLI for **Proxicord 2.0** — a CPU-first semantic retrieval engine (IVF-PQ + dynamic precision quantization, predictive routing, guarded multi-stage retrieval, and 12-check verified index loading).

## Installation

```bash
npm install proxicord
```

## Quick Start

### JavaScript / TypeScript API

```js
const proxicord = require("proxicord");

const idx = proxicord.open("path/to/index.bin");
try {
  const hits = idx.search([0.1, 0.2, ...], 10);
  console.log(hits); // [{ id, distance }, ...]
} finally {
  idx.close();
}

// Or use the 12-check verified loader (requires matching .calib sidecar):
const verified = proxicord.openVerified("path/to/index.bin");
```

### CLI

```bash
npx proxicord --version
npx proxicord --stats --json
```

> Note: The bundled C ABI shared libraries (`lib/`) are built with `--no-default-features` (engine + C ABI + embedded CLI without the 10-stage benchmark download pipeline).

## Publish to npm

```bash
npm publish --dry-run
npm publish
```
