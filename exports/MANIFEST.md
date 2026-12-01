# proxicord export artifacts -- MANIFEST

Commit: 3617bbf977c5 (HEAD 3617bbf; working tree carries the feature-gate + FFI changes, no commits made)
Built : 2026-11-20 23:08:13 +05:30
Host  : Windows x86_64 (win32 10.0.26200), rustc 1.94.0 (4a4ef493e 2026-03-02), cargo 1.94.0 (85eff7c80 2026-01-15)
Cross : 0.17.1 + cargo-zigbuild 0.24.1 (linux-gnu + windows-gnullvm fallback targets); MSVC 14.44.35207 (Windows targets, dumpbin in bin\Hostx64\x64)
Feature set of every artifact: --no-default-features (engine + C ABI + embedded CLI; the 10-stage benchmark pipeline is compiled out, --benchmark refuses by name at runtime).

## Files

| File | SHA-256 | Bytes | Build command | Verification |
|------|---------|-------|---------------|--------------|
| `product_x86_64.dll` | 78a7b6959968b0053e3be3be6f658315e1d568ac53834741a0ccc304b5939f05 | 4823552 | cargo build --release --lib --no-default-features (x86_64-pc-windows-msvc) | dumpbin /EXPORTS all 7 + python ctypes live open/search/cli PASS |
| `product_arm64.dll` | 27b37c0679144df43be5e874c0e8066ea8427204d55c16b061cd0b5419cc21dd | 11210752 | aarch64-pc-windows-gnullvm fallback (zig ld + mingw-w64 UCRT -- the MSVC ARM64 VS component is absent on this host) | dumpbin /EXPORTS all 7 symbols (AA64 machine); load-run needs ARM hardware/VM (disclosed) |
| `product_x86_64.so` | da417ac5c3781fb4f7c322df62c37c1076977d3801ab19df707defb40814c75a | 4755192 | cargo zigbuild --release --lib --no-default-features --target x86_64-unknown-linux-gnu | ELF .dynsym all 7 + WSL ctypes live open/search/cli PASS |
| `product.dylib` | 7849296 | ee8ed930f534db1006492f2645e32486c4de37bd52f4e85a2509098f0e1a31bd | GitHub Actions macos-latest (run 44824483393): rust stable, both darwin targets, lipo universal; 7-symbol nm -gU verify both slices | universal Mach-O fat (x86_64 + ARM64 slices verified locally) |
| `product_aarch64.so` | 25620321f08bf0331aab9350049ce8a4790e48619c8a79d7641b2a1075ea2e34 | 4157424 | cargo zigbuild --release --lib --no-default-features --target aarch64-unknown-linux-gnu | ELF .dynsym all 7 (machine=AArch64); live run needs aarch64 host/qemu (disclosed) |

## Verification details

- product_x86_64.dll: dumpbin /EXPORTS lists all seven C ABI symbols; scripts/ffi_smoke_ctypes.py loads the DLL and runs the embedded CLI (--version, --stats --json, the named --benchmark refusal) plus ONE REAL SEARCH on exports/fixture/ffi_tiny.index (rank1 = corpus row 7, self-distance ~ 1e-6).
- product_arm64.dll: PE export table verified with the x64-host dumpbin (reads arm64 PEs natively). Loading requires ARM hardware or an ARM VM -- not present on this host, disclosed.
- product_x86_64.so: scripts/verify_elf_symbols.py parses .dynsym (machine=x86-64) then WSL Ubuntu 24.04 python3 loads it and runs the same ctypes proof.
- product_aarch64.so: scripts/verify_elf_symbols.py parses .dynsym (machine=AArch64). A live load needs an aarch64 Linux host (or qemu-user + an aarch64 python) -- disclosed.
- The fixture (exports/fixture/) is deterministic: 500x16 vectors, 8 clusters, seed 99, identical to the corpus in tests/ffi_smoke.rs.

## Reproduce

powershell -ExecutionPolicy Bypass -File scripts/build_exports.ps1
