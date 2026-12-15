# Proxicord — Troubleshooting

## Proxicord will not install

- Python: `pip install proxicord`. Requires Python >= 3.9. If pip fails,
  upgrade pip: `pip install --upgrade pip`.
- Rust: `cargo install proxicord --locked`. Requires Rust >= 1.70.
- Node: `npm install proxicord`. Requires Node >= 18.

## Python imports fail

- `ModuleNotFoundError: No module named 'proxicord'` — install in the active
  environment: `pip install proxicord`.
- `ProxicordLoadError: ... library not found` — the native library is missing.
  Reinstall the package or set `PROXICORD_LIB_PATH` to the `.dll`/`.so`/`.dylib`.

## Node.js cannot load native libraries

- Missing prebuild for your platform/arch. Run `npm run build:native` or set
  `PROXICORD_LIB_PATH`.

## Cargo compilation fails

- Ensure `Cargo.lock` is present and run `cargo build --locked`.
- Vendored crates are under `vendor/`; do not delete them.

## CLI executable cannot be found

- `cargo install` puts the binary on PATH. Check `~/.cargo/bin` is on PATH.
- Or run via `cargo run --`.

## Index cannot be opened

- Check the path and file existence.
- Check the file is a Proxicord index (not a JSON or text file).
- Engine version mismatch: rebuild the index with the current engine.

## Search returns unexpected results

- Verify the query dimension matches the index dimension.
- Verify the query is not all zeros unless intended.
- Check that you are using the same metric (squared L2) and normalization.

## Query dimensions do not match

- The sample index is 16-d. Your query must have 16 floats.

## Recall is lower than expected

- Increase nprobe / rerank (see docs/TUNING.md).
- Use verified loading to ensure the index is intact.

## Memory usage is higher than expected

- Use a smaller rerank precision (P4/P6) or fewer workers.

## Verified loading fails

- Ensure the `.calib` sidecar sits next to the `.index` file.
- Do not bypass verification; fix the underlying issue (corrupt file,
  wrong version, failed re-measure).

## Unsupported operating system / architecture

- Supported: Windows x86_64/ARM64, Linux x86_64/AArch64, macOS x86_64/ARM64.
- Other platforms are not supported.

## Package and index versions are incompatible

- Published packages are 0.2.3; source is 0.2.0. Rebuild indexes with the
  engine version you serve with.

## Preparing a bug report

Include: OS, arch, runtime versions, package version, index SHA-256, the
exact command, full error output. Do not include credentials or index data.
Link: https://github.com/biforax/proxicord/issues
Discussions: https://github.com/biforax/proxicord/discussions
Security: see SECURITY.md.
