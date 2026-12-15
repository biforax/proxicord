# Contributing to Proxicord

Thank you for your interest in contributing to **Proxicord**
(`https://github.com/biforax/proxicord`), maintained by **Biforax**.

## Code of Conduct

All contributors are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Project Overview

Proxicord is a CPU-first vector retrieval engine written in Rust. It ships a
Rust library, a C ABI shared library, Python and Node.js bindings, and a CLI.
The root crate is `proxicord` version 0.2.0.

## Repository Structure

- `src/` — Rust engine, CLI, FFI.
- `include/` — C header (`proxicord.h`).
- `vendor/` — vendored engine crates (acceleration, failsafe, bmp-common).
- `tests/` — integration and gate tests.
- `docs/` — architecture, benchmarks, FFI, tuning.
- `scripts/` — build and verification scripts.
- `exports/` — prebuilt native artifacts and manifests.

## Prerequisites

- Rust stable toolchain (edition 2021; tested with rustc/cargo 1.94+).
- Python 3.9+ (dataset scripts, FFI smoke tests).
- Node.js 18+ (Node bindings).
- Git.

## Clone and Build

```bash
git clone https://github.com/biforax/proxicord.git
cd proxicord
cargo build --release --locked
```

## Test

```bash
cargo test --lib
cargo check --release --no-default-features --lib
```

## Format and Lint

```bash
cargo fmt --all -- --check
cargo clippy --lib -- -D warnings
```

Note: `cargo fmt --all` also checks vendored crates; formatting failures in
`vendor/` are pre-existing and not part of this project's gate.

## Documentation Tests

```bash
cargo test --locked --doc
```

## Benchmark Reproduction

Benchmarks require datasets. To avoid large downloads, use the small fixture:

- `exports/fixture/ffi_tiny.index` (500 vectors, 16 dimensions).

Full benchmark runs:

```bash
cargo run --release -- --benchmark --sift
cargo run --release -- --benchmark --dbpedia
```

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Working Without Large Datasets

Use `--no-download` and a local folder, or the tiny fixture above. Tests use
small fixtures; no credentials are required for core tests.

## Adding Retrieval Functionality

- Preserve the public API and C ABI (7 symbols).
- Preserve serialized index compatibility.
- Add tests in `tests/`.
- Run the gate tests: `cargo test --test gates`.

## Pull Request Process

1. Fork and branch from `main`.
2. Make focused, tested changes.
3. Complete the pull request template.
4. Ensure CI checks pass.

## Commit Conventions

Use clear, imperative commit messages. No strict format is enforced.

## Backward Compatibility

- Do not break the public Rust API, C ABI, or index format without discussion.
- Document any compatibility change.

## Performance Regression Expectations

Performance-affecting changes should include before/after benchmark evidence
where feasible.

## Security Reporting

See [SECURITY.md](SECURITY.md). Do not file security issues in public.

## License

By contributing, you agree your contributions are licensed under AGPL-3.0.
See [LICENSE](LICENSE).
