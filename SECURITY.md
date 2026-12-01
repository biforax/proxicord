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

Biforax aims to acknowledge receipt within **48 hours**, investigate and validate the report, and coordinate a fix and disclosure timeline with the reporter before public release.

---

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
