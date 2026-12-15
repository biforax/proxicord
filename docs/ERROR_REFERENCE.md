# Proxicord — Error Reference

## C ABI return codes (proxicord_search*)

| Code | Meaning |
|---|---|
| >= 1 | Number of results written |
| -1 | Null argument or closed handle |
| -2 | Query dimension mismatch |
| -3 | Internal search failure |
| -4 | Invalid k (<= 0) |

## C ABI open returns

- `proxicord_open` / `proxicord_open_verified` return NULL on any failure
  (missing file, corrupt payload, unsupported version, missing sidecar,
  failed check). No error detail crosses the ABI.

## Python exceptions

- `ProxicordLoadError` — open failed.
- `ProxicordSearchError(code, message)` — search failed; `.code` holds
  the C ABI code.
- `ProxicordEmbedError` — embedding failed.
- `ProxicordError` — base class.

## Node.js errors

- `ProxicordLoadError` — open failed.
- `ProxicordSearchError` with `.code` — search failed.
- `ProxicordEmbedError` — embedding failed.

## Rust errors

- `Result<T, String>` from `ProxicordEngine` methods. Messages include:
  - "no index built: run build first"
  - "query dim X != index dim Y"
  - "query contains non-finite values (NaN/Inf)"
  - storage errors (file not found, corrupt, version mismatch)

## CLI exit codes

- 0 — success
- 1 — usage / command error (export builds: --benchmark refuses with this)
- 130 — cancelled (Ctrl+C)
- 101 — internal panic contained

## Common triggers

| Symptom | Cause | Fix |
|---|---|---|
| open returns NULL / LoadError | Missing file, wrong path, corrupt index, version mismatch | Check path; rebuild index with current engine |
| search returns -2 | Query length != index dim | Match dimension (16 for sample) |
| search returns -4 | k <= 0 | Pass k >= 1 |
| open_verified returns NULL | Missing .calib sidecar or failed check | Use legacy lane only if verification is not required; do not bypass |
| Python ImportError | Native library not found | Reinstall package; set PROXICORD_LIB_PATH |
| Node cannot load native lib | Wrong platform/arch prebuild | Reinstall; build from source |
