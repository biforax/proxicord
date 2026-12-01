# proxicord exports -- NOT BUILT (honest ledger)

Nothing in this file is faked: each entry names the exact blocker and the
exact commands that produce the artifact elsewhere.


### product.dylib -- macOS universal (x86_64 + ARM64) -- NOT BUILT

This host is Windows: Apple does not ship a macOS SDK for Windows, and
`lipo`/`ld64` are Apple toolchains. Do NOT trust any .dylib from elsewhere --
build it on a Mac:

```bash
rustup target add aarch64-apple-darwin x86_64-apple-darwin
cargo build --release --lib --no-default-features --target aarch64-apple-darwin
cargo build --release --lib --no-default-features --target x86_64-apple-darwin
lipo -create -output product.dylib \
    target/aarch64-apple-darwin/release/libproxicord.dylib \
    target/x86_64-apple-darwin/release/libproxicord.dylib
# symbol proof (both slices):
nm -gU product.dylib | grep proxicord
# live proof on the Mac itself:
python3 scripts/ffi_smoke_ctypes.py product.dylib exports/fixture
```


(An entry disappears from this file the moment the artifact builds; MANIFEST.md
is the ledger of what DID build. No artifact in exports/ is a placeholder.)
