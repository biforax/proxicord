# Proxicord Index Format Compatibility

This document describes the formats implemented in this checkout. It is a
verified description of the current code, not a promise of unlimited backward
compatibility.

## 1. Index Envelope (`*.index`)

| Field | Size | Encoding | Value |
|---|---:|---|---|
| Magic | 8 B | ASCII | `L2SPX001` |
| Envelope version | 4 B | u32 little-endian | `3`, `4`, or `5` accepted; writer emits `5` |
| Payload checksum | 8 B | u64 little-endian | FNV-1a 64 over the payload bytes |
| Payload | variable | little-endian | serialized `IvfIndex` |

The loader verifies the magic, version, and FNV-1a checksum before parsing the
payload. A wrong version returns `BadVersion`; a checksum mismatch returns
`Corrupt`; the payload parser returns named `InvalidConfig` errors for bad
geometry, counts, offsets, sections, or trailing bytes.

There is no endianness marker. The format is little-endian only.

## 2. Payload Versions

- **v3:** legacy payload. F16 rerank data is stored as u64 per element; the
  loader detects this with a size heuristic.
- **v4:** F16 rerank data is stored as native u16 (2 bytes per element).
- **v5:** adds the optional `TT01` two-tier section and optional `SP01` spill
  section. A v5 payload without those sections is byte-identical to v4.
- **Future versions (`> 5`):** rejected with `BadVersion`. Forward
  compatibility is not claimed.

Required payload sections include header geometry, PQ codebooks, list offsets
and ids, list codes, rerank store metadata/data, and optional binary, coarse,
OPQ, ID-map, two-tier, and spill sections. The parser validates:

- positive `dim`, `subdim`, `nlist`, and valid `m = dim / subdim`;
- quantizer bits are 4 or 8 only;
- counts and lengths fit the remaining payload bytes before allocation;
- `n * spill` is computed with checked arithmetic;
- list offsets and code offsets start at 0, are non-decreasing, and end at
  the matching array length;
- every row appears exactly `spill` times;
- centroid and codebook lengths match the declared geometry;
- rerank count equals `n` and the rerank data covers the declared shape;
- optional OPQ rotation dim equals the index dim;
- no trailing bytes remain;
- the two-tier section's declared total matches the interleaved regions.

## 3. Sidecars

| Sidecar | Magic | Checksum | Notes |
|---|---|---|---|
| `<index>.rerank` | `L2RERK01`, version 1 | FNV-1a 64 over data | Mmap-backed exact rerank rows; metadata (precision, dim, n) must match the index payload. |
| `<index>.tomb` | `L2STMB01` | FNV-1a 64 over payload | Sorted set of u32 tombstone IDs; missing sidecar means no deletions. |
| `<index>.calib` | `PRXCAL02` | SHA-256 header hash + optional HMAC-SHA256 | Schema 2 `CalibrationHeader`, bincode. Required only by the verified lane. |

## 4. Compatibility Policy

Current code (source version `0.2.0`) reads versions 3, 4, and 5. The writer
always emits version 5. This is the verified policy for this checkout:

- **Backward compatibility:** v3/v4 are accepted by code. Only v5 round-trips
  are covered by present automated tests; v3/v4 fixtures are not staged, so
  v3/v4 compatibility is verified by inspection, not by a separate fixture
  test.
- **Forward compatibility:** not claimed. Older binaries reject v5 files
  cleanly with `BadVersion` (tested in `storage::tests`).
- **Cross-platform:** all integers are little-endian; no architecture-specific
  layout or pointer values are serialized. Windows x64 was tested here. Linux
  and macOS artifacts were not executed in Phase 07.
- **Engine version:** verified loading pins major.minor of the producing engine.
- **Rebuild required:** a future format change must increment the envelope
  version and document a rebuild path; this phase does not add a migration
  tool.

## 5. Evidence

- `src/engines/storage.rs` envelope and sidecar code.
- `src/engines/index.rs` `from_bytes_with_rerank_sidecar` validation.
- `tests/reliability_malformed_index.rs` (envelope, forged counts, single-byte
  mutation campaign).
- `tests/failure_modes.rs` (verified-load refusals).
- `artifacts/production-reliability/test-results/baseline-release.log`.
