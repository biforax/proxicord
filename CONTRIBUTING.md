# Contributing to Proxicord

Thank you for your interest in contributing to **Proxicord** (`https://github.com/biforax/proxicord`), maintained by **Biforax**.

## Code of Conduct

All contributors and participants are expected to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## Getting Started

### Prerequisites

- **Rust** (stable toolchain, edition 2021 — tested with `rustc` / `cargo` 1.94+)
- **Python 3.9+** (for Python package tests and dataset scripts)
- **Node.js 18+** (for Node.js package tests)

### Clone & Build

```bash
git clone https://github.com/biforax/proxicord.git
cd proxicord
cargo build --release --locked
```

## Verification Before Opening a Pull Request

Please ensure all relevant checks pass locally before submitting a PR:

1. **Full library unit tests:**
   ```bash
   cargo test --lib
   ```
2. **Feature-gated export build (`--no-default-features`):**
   ```bash
   cargo check --release --no-default-features --lib
   ```
3. **Formatter & linter:**
   ```bash
   cargo fmt --check
   cargo clippy --lib -- -D warnings
   ```

## Engineering Standards

- **Zero fabricated metrics or mocks:** Do not introduce placeholder implementations, hardcoded benchmark results, or stubbed paths presented as production behavior.
- **Keep the public CLI & C ABI surfaces stable:** Changes to `src/cli/mod.rs` or `include/proxicord.h` (`src/ffi.rs`) must preserve existing contracts and error codes.
- **No secrets or large datasets in commits:** Never commit API keys (`OPENAI_API_KEY`, `PROXICORD_HMAC_KEY`), `.index` artifacts, or dataset files (`datasets/`, `results/`, `artifacts/`).

## Pull Request Process

1. Fork the repository and create a branch from `main`.
2. Make focused, well-tested changes with clear commit messages.
3. Complete the [Pull Request Template](.github/PULL_REQUEST_TEMPLATE.md).
4. Ensure CI checks pass.

## License

By contributing to Proxicord, you agree that your contributions will be licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** as described in [LICENSE](LICENSE).
