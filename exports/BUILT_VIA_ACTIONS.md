# product.dylib — BUILT via GitHub Actions (2026-11-20)

Built on a native macOS runner (abhis-byte/proxicord, run 44824483393):
rust stable, targets x86_64-apple-darwin + aarch64-apple-darwin,
`cargo build --release --lib --no-default-features` per slice, `lipo -create`
→ the universal fat binary. The Darwin feature-gate check + the lib test
suite ran on the same runner before the binaries were trusted. All 7 C ABI
symbols verified per slice (`nm -gU`, Apple's leading underscore stripped
before the exact-name check — dlsym resolves it at load time).

SHA-256: ee8ed930f534db1006492f2645e32486c4de37bd52f4e85a2509098f0e1a31bd
Universal fat: x86_64 4,037,928 B + ARM64 3,802,448 B = 7,849,296 B total.
