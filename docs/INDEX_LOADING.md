# Proxicord — Index Loading Guide

## Supported file formats

- `.index` — the serialized Proxicord index (binary, little-endian).
- `.calib` sidecar — required only for the verified lane.
- `.tomb` sidecar — tombstones from removed vectors, loaded automatically
  if present.

## Ordinary (legacy) loading

Loads whatever parses, at the shipped default operating point. No calibration
evidence is checked.

Rust:

```rust
let mut engine = ProxicordEngine::new(L2Config::default());
engine.load_index(Some("sample.index"))?;
```

Python:

```python
with proxicord.open("sample.index") as index:
    hits = index.search(query, k=10)
```

Node.js:

```js
const index = proxicord.open("sample.index");
```

C ABI:

```c
void *h = proxicord_open("sample.index");
```

## Verified loading

Runs 12 checks before serving. Requires the `.calib` sidecar next to the
index. Refuses (NULL / exception) on any failure.

Rust:

```rust
let (verified, _header, _outcome) =
    proxicord::load::load_verified(std::path::Path::new("sample.index"), 0.0, pool_cap)?;
```

Python:

```python
vidx = proxicord.open_verified("sample.index")
```

Node.js:

```js
const vidx = proxicord.openVerified("sample.index");
```

C ABI:

```c
void *h = proxicord_open_verified("sample.index");
```

## The 12 checks

1. Sidecar framing / magic.
2. Schema compatibility.
3. Engine semver pin.
4. Canonical header hash (SHA-256).
5. Optional HMAC-SHA256 seal (`PROXICORD_HMAC_KEY`).
6. Index-bytes hash (SHA-256).
7. Shape (n, dim).
8. Built geometry (nlist, subdim).
9. Recorded floor.
10. Wilson sample gate.
11. On-this-machine re-measure.
12. Latency budget (if set).

## Errors

- Missing index file -> `proxicord_open` returns NULL / `ProxicordLoadError`.
- Missing `.calib` sidecar -> verified lane returns NULL / raises.
- Corrupted index -> NULL / raises.
- Incompatible engine version -> NULL / raises.
- Failed integrity check -> NULL / raises.

## Resource lifecycle

- Rust: `ProxicordEngine` owns the index; drop frees it. `load_index`
  replaces the active index.
- Python: `close()` frees the handle; context manager (`with`) calls it.
  `__del__` is a safety net.
- Node.js: `close()` frees the handle. Use `try/finally`.
- C ABI: `proxicord_close` / `proxicord_close_verified`. NULL is a no-op.
  Close at most once, with no search in flight.

## Thread safety

A single handle may be shared across threads for search. Close it only when
no search is in flight.

## Do not bypass verification

Do not use the legacy lane to avoid a failed verified check. The verified
lane exists to refuse unsafe artifacts.
