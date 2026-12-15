# Third-Party Notices

Proxicord is licensed under AGPL-3.0 (see [LICENSE](LICENSE)).

## Root Package

- `proxicord` 0.2.0 — AGPL-3.0

## Vendored Engine Crates

| Crate | Version | Declared license | Note |
| :--- | :--- | :--- | :--- |
| rho-acceleration-engine | 0.1.0 | MIT OR Apache-2.0 | Vendored under `vendor/acceleration_engine/`. |
| bmp-common | 0.1.0 | MIT OR Apache-2.0 | Vendored under `vendor/bmp-common/`. |
| biforax-failsafe-engine | 0.1.0 | (none declared) | **Missing license metadata.** Requires verification before redistribution. |

## Dependency License Summary

Dependencies were inventoried with `cargo metadata --format-version 1`. The
majority are licensed under MIT and/or Apache-2.0. Notable exceptions:

- Unicode-3.0: ICU/Unicode crates (icu_*, litemap, potential_utf, tinystr, writeable, yoke, zerofrom, zerotrie, zerovec).
- CDLA-Permissive-2.0: webpki-roots.
- ISC: rustls-webpki, untrusted.
- BSD-2-Clause: zerocopy.
- (MIT OR Apache-2.0) AND Unicode-3.0: unicode-ident.
- Apache-2.0 AND ISC: ring.
- Unlicense: jiff, memchr, termcolor, winapi-util.
- 0BSD: adler2.
- LGPL-2.1-or-later option: r-efi.

## Advisories (cargo audit)

- RUSTSEC-2026-0659: bincode 1.3.3 unmaintained.
- RUSTSEC-2025-0141: chrono 0.4.45 unmaintained.
- Yanked: serde 1.0.229, serde_core, serde_derive, pin-project-lite 0.2.18.

No dependency was upgraded during this phase. These are recorded for
investigation in a future phase.

## Regeneration

Regenerate the dependency list with:

```bash
cargo metadata --format-version 1
```
