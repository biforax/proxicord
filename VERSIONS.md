# Proxicord Version and Distribution Compatibility

This document is the authoritative version mapping for Proxicord.

## Source Repository

| Item | Value |
| :--- | :--- |
| Repository | https://github.com/biforax/proxicord |
| Branch | main |
| Source version (Cargo.toml) | 0.2.0 |
| Rust edition | 2021 |
| License | AGPL-3.0 |
| `publish` flag | false (deliberate; see Cargo publishing architecture below) |

## Published Packages

| Ecosystem | Package | Published version | Source version |
| :--- | :--- | :--- | :--- |
| crates.io | proxicord | 0.2.3 | 0.2.0 |
| PyPI | proxicord | 0.2.3 | 0.2.0 |
| npm | proxicord | 0.2.3 | 0.2.0 |

## Vendored Engine Crates (source only, not published independently)

| Crate | Version | License |
| :--- | :--- | :--- |
| rho-acceleration-engine | 0.1.0 | MIT OR Apache-2.0 |
| biforax-failsafe-engine | 0.1.0 | (no license field) |
| bmp-common | 0.1.0 | MIT OR Apache-2.0 |

## ABI and Index Format

| Item | Value |
| :--- | :--- |
| C ABI symbol count | 7 (frozen) |
| Index format | Proxicord binary index (validated by 12-check loader) |
| ABI compatibility policy | Preserve existing public API and ABI |

## Cargo Publishing Architecture

The root `Cargo.toml` sets `publish = false`. This is deliberate, not an
accident: the three engine crates under `vendor/` are path dependencies with
no registry version, so a packaged crate could not be built by a consumer.
Publishing would first require publishing those crates (or vendoring them
into this one).

There is no staging directory, generated manifest, or publishing script in
this repository. The published crates.io package (0.2.3) therefore comes from
a packaging process that is not reproducible from this repository. This is a
known gap. No `cargo publish` was executed during this phase.

## Versioning Policy

Source and published package versions are not currently synchronized. Versions
are not bumped solely to make numbers appear consistent. Published versions
are never reused for different contents.
