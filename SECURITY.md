# Security Policy

## Supported Versions

Security updates and fixes are provided for the latest release across all supported distribution channels (`github.com/biforax/proxicord`, `crates.io`, `PyPI`, and `npm`):

| Version | Supported |
| :--- | :--- |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

---

## Reporting a Vulnerability

If you discover a security vulnerability in **Proxicord** (Rust core, C ABI, Python bindings, Node.js bindings, or CLI), please **do not** disclose it in a public GitHub issue.

Report vulnerabilities privately through:

- **GitHub Security Advisories:** `https://github.com/biforax/proxicord/security/advisories/new`
- **Biforax:** `https://biforax.com`

Please include:

1. Affected component and version (`proxicord` crate, `pip` package, `npm` package, or CLI revision).
2. Minimal reproduction steps or proof-of-concept input.
3. Environment details (OS, CPU architecture, language/runtime version).
4. Assessment of potential impact (e.g., memory safety, integrity bypass, DoS, or credential exposure).

Reports are handled as time permits. There is no guaranteed response time. Coordination of a fix and disclosure timeline happens with the reporter before public release.

---

## Security Scope

Relevant security areas include:

- Malformed index files and index deserialization.
- Native memory safety and C ABI input handling (null/closed handles, dimension mismatch, invalid k).
- Integer overflow and bounds checking.
- Concurrent access under live writers.
- Denial of service.
- Dataset archive extraction (tar/gzip).
- HMAC and checksum verification (SHA-256, optional HMAC-SHA256 seal).
- Dependency vulnerabilities (see THIRD_PARTY_NOTICES.md).
- Environment variable handling (OPENAI_API_KEY, PROXICORD_HMAC_KEY, L2_*).

## Security & Integrity Architecture

Proxicord implements the following verified safeguards in its codebase:

- **12-Check Verified Index Loading (`proxicord_open_verified` / `open_verified` / `openVerified`):** Validates container framing and magic bytes, schema compatibility, engine semver pin, SHA-256 header and index hashes, optional HMAC-SHA256 seal (`PROXICORD_HMAC_KEY`), Wilson sample gate, and live on-machine recall/latency verification against the `.calib` sidecar. Any failed check refuses to load the index.
- **Legacy vs. Verified Lanes:** `proxicord_open` / `open` serves raw index files without `.calib` cryptographic verification. Always use the verified lane (`proxicord_open_verified` / `open_verified` / `openVerified`) with `PROXICORD_HMAC_KEY` when loading artifacts from untrusted or external sources.
- **C ABI & Input Bounds Checking:** The C ABI (`include/proxicord.h`) rejects null/closed handles (`-1`), query dimension mismatches (`-2`), search failures (`-3`), and invalid `k <= 0` (`-4`). `--search-vector` rejects empty or non-finite (`NaN`/`Inf`) floats.
- **Explicit Network & Credential Boundaries:** Core index loading and vector search (`search`, `search_batch`, `--search-vector`) perform zero network calls. HTTP requests occur only when explicitly invoking `--search` or `Embedder` with an API key (`OPENAI_API_KEY` or explicit configuration) or when downloading checksum-pinned benchmark corpora (`--sift` MD5, `--dbpedia` SHA-256).

---

## Hardening Recommendations for Operators

- Set `PROXICORD_HMAC_KEY` when building and serving production indexes, and open them exclusively via `open_verified` / `openVerified` / `proxicord_open_verified`.
- Never commit `OPENAI_API_KEY`, `PROXICORD_HMAC_KEY`, or `.calib` signing keys to source control.
- Use `cargo install --git https://github.com/biforax/proxicord --locked` (or `--locked` on local builds) to enforce pinned dependency versions from `Cargo.lock`.

## Phase 07 Reliability and Memory-Safety Update (2026-12-15)

- **Malformed index handling:** `IvfIndex::from_bytes` validates payload geometry,
  section lengths, offsets, and rerank metadata before use. Phase 07 fixed a
  forged `n * spill` overflow that could reach a huge row-table allocation.
  See `tests/reliability_malformed_index.rs` and
  `docs/INDEX_FORMAT_COMPATIBILITY.md`.
- **C ABI panic containment:** open, search, close, and the verified lane now
  catch panics at the ABI boundary. This does not make invalid non-null
  pointers, dangling pointers, or use-after-close safe; those remain caller
  obligations. See `docs/FFI_MEMORY_SAFETY.md`.
- **Dependency audit:** `serde_json` was updated from 1.0.154 to 1.0.157 to
  address RUSTSEC-2026-0649, RUSTSEC-2026-0650, and RUSTSEC-2026-0659.
  `cargo audit --json` then reports 0 vulnerabilities, 2 unmaintained-crate
  warnings (`bincode 1.3.3`, `chrono 0.4.45`), and 4 yanked-crate warnings.
  `cargo-deny` and `pip-audit` were not installed; those audits are BLOCKED.
- **Thread safety:** concurrent searches on one handle are supported; close
  during search is unsupported; Python/Node shared-handle threading is
  UNVERIFIED. See `docs/THREAD_SAFETY.md`.
- **Published packages:** the Phase 07 source repairs are not in the currently
  published Python 0.2.1 / npm 0.2.3 artifacts. A new release is required
  before claiming repaired package behavior.
