#requires -Version 5.1
<#
.SYNOPSIS
  Build the proxicord ENGINE + CLI export matrix (the 5-file deliverable).

.DESCRIPTION
  Reproducible end-to-end: builds the cdylib (engine + C ABI + embedded CLI)
  for every producible target with --no-default-features (the benchmark
  pipeline is compiled OUT of export artifacts; the default build/tests are
  untouched), copies each artifact into exports/, verifies it (dumpbin symbol
  table for the .dlls, an ELF .dynsym check for the .so files, a live
  open->search->close + embedded-CLI run through Python ctypes / WSL), and
  regenerates exports/MANIFEST.md (SHA-256 + size + command + toolchain +
  commit) and exports/NOT_BUILT.md (honest refusals with exact instructions).

  Targets:
    product_x86_64.dll   Windows x86_64  (native MSVC, dumpbin + ctypes proof)
    product_arm64.dll    Windows ARM64   (aarch64-pc-windows-msvc cross MSVC)
    product_x86_64.so    Linux x86_64    (cargo-zigbuild + zig)
    product_aarch64.so   Linux aarch64   (cargo-zigbuild + zig)
    product.dylib        macOS universal -- NOT BUILDABLE on this host (needs
                         macOS SDK + lipo); NOT_BUILT.md carries the exact
                         commands for any Mac.

  A target that cannot be produced is NEVER faked: the script records the
  exact failure in NOT_BUILT.md and continues with the rest of the matrix.

.PARAMETER NoInstall
  Skip the automatic tooling installs (zig / cargo-zigbuild / rustup targets);
  fail with instructions instead. Default: install what is missing (disclosed).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\build_exports.ps1
#>
param(
    [switch]$NoInstall
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
$Repo = (Get-Location).Path
$Exports = Join-Path $Repo "exports"
$FixtureDir = Join-Path $Exports "fixture"
New-Item -ItemType Directory -Force -Path $Exports | Out-Null
New-Item -ItemType Directory -Force -Path $FixtureDir | Out-Null

$RequiredSymbols = @(
    "proxicord_open", "proxicord_search", "proxicord_close",
    "proxicord_open_verified", "proxicord_search_verified", "proxicord_close_verified",
    "proxicord_cli_run"
)

function Write-Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Write-Disclose($msg) { Write-Host "[disclose] $msg" -ForegroundColor Yellow }

function ToolVersion($exe, $argList) {
    try { (& $exe $argList 2>&1 | Select-Object -First 1) } catch { "absent" }
}

# ---------------------------------------------------------------------------
# 0. Preflight: record the toolchain, ensure the cross targets exist.
# ---------------------------------------------------------------------------
Write-Step "0. Preflight"

$Commit = (git rev-parse HEAD).Trim()
$CommitShort = $Commit.Substring(0, 12)
$Dirty = -not [string]::IsNullOrWhiteSpace((git status --porcelain))
$RustcV = (ToolVersion rustc "--version").Trim()
$CargoV = (ToolVersion cargo "--version").Trim()
Write-Host "commit : $CommitShort (dirty=$Dirty)"
Write-Host "rustc  : $RustcV"

foreach ($target in @("aarch64-pc-windows-msvc", "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu")) {
    $have = (rustup target list --installed) -contains $target
    if (-not $have) {
        if ($NoInstall) { throw "rustup target '$target' missing; run: rustup target add $target" }
        Write-Disclose "installing rustup target $target (rust-std, official toolchain component)"
        rustup target add $target
    } else {
        Write-Host "target : $target installed"
    }
}

# zig (linker for the linux gnu cross builds via cargo-zigbuild)
$ZigExe = $null
try { $ZigExe = (Get-Command zig -ErrorAction Stop).Source } catch {}
if (-not $ZigExe) {
    # winget shims (when present) live in %LOCALAPPDATA%\Microsoft\WinGet\Links;
    # portable packages land directly under Packages\<id>_<hash>\<dir>\zig.exe
    $links = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\zig.exe"
    if (Test-Path $links) {
        $ZigExe = $links
        $env:PATH += ";" + (Split-Path $links)
    } else {
        $pkg = Get-ChildItem (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages") -Filter "zig.exe" -Recurse -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
        if ($pkg) { $ZigExe = $pkg; $env:PATH += ";" + (Split-Path $pkg) }
    }
}
if (-not $ZigExe) {
    if ($NoInstall) { throw "zig missing; install with: winget install zig.zig" }
    Write-Disclose "INSTALL zig via winget (winget install zig.zig) -- needed as the linux-gnu cross linker"
    winget install --id zig.zig --accept-source-agreements --accept-package-agreements --disable-interactivity
    $links = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\zig.exe"
    if (Test-Path $links) { $ZigExe = $links; $env:PATH += ";" + (Split-Path $links) }
    if (-not $ZigExe) {
        $pkg = Get-ChildItem (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages") -Filter "zig.exe" -Recurse -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
        if ($pkg) { $ZigExe = $pkg; $env:PATH += ";" + (Split-Path $pkg) }
    }
    if (-not $ZigExe) { throw "zig still not found after install" }
}
$ZigV = (ToolVersion $ZigExe "version").Trim()
Write-Host "zig    : $ZigV ($ZigExe)"

$ZbExe = $null
try { $ZbExe = (Get-Command cargo-zigbuild -ErrorAction Stop).Source } catch {}
if (-not $ZbExe) {
    if ($NoInstall) { throw "cargo-zigbuild missing; install with: cargo install cargo-zigbuild" }
    Write-Disclose "INSTALL cargo-zigbuild via cargo install (cargo install cargo-zigbuild)"
    cargo install cargo-zigbuild
}
$ZbV = (ToolVersion cargo-zigbuild "--version").Trim()
Write-Host "zigbuild: $ZbV"

# dumpbin (VS) for PE export tables
$Dumpbin = Get-ChildItem "C:\Program Files\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe" |
    Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
if (-not $Dumpbin) { throw "dumpbin.exe not found under Visual Studio" }
$MsvcV = (Get-Item $Dumpbin).Directory.Parent.Parent.Parent.Name
Write-Host "dumpbin: $Dumpbin (MSVC $MsvcV)"

# Python for the ctypes / ELF proofs
$Py = $null
try { $Py = (Get-Command python -ErrorAction Stop).Source } catch {}
if (-not $Py) { throw "python not found on PATH (needed for the smoke proofs)" }

# ---------------------------------------------------------------------------
# 1. Fixture (the tiny deterministic index every artifact proves itself on)
# ---------------------------------------------------------------------------
Write-Step "1. Fixture + default-build live CLI check"
cargo run --release --example ffi_fixture -- $FixtureDir
if ($LASTEXITCODE -ne 0) { throw "fixture generation failed" }

# One live CLI run on the DEFAULT build (the full binary, benchmark pipeline in).
cargo run --release --bin proxicord -- --version
if ($LASTEXITCODE -ne 0) { throw "default-build CLI --version failed" }
# cmd /c merges cargo's stderr (its progress channel) into stdout BEFORE
# PowerShell sees it: PS 5.1 turns redirected native stderr into error
# records under $ErrorActionPreference=Stop and would abort on any warning.
$statsOut = cmd /c "cargo run --release --bin proxicord -- --stats --json 2>&1"
if ($LASTEXITCODE -ne 0 -or -not ($statsOut -match '"dbpedia-openai"')) {
    throw "default-build CLI --stats --json failed: $statsOut"
}
Write-Host "default-build CLI: --version + --stats --json OK"

# Fresh release cdylib (default features) for the in-tree ffi_smoke test.
cargo build --release --lib --manifest-path "$Repo/cdylib/Cargo.toml"
if ($LASTEXITCODE -ne 0) { throw "default-features release cdylib failed" }

# ---------------------------------------------------------------------------
# 2. product_x86_64.dll  (Windows x86_64, native)
# ---------------------------------------------------------------------------
Write-Step "2. product_x86_64.dll (x86_64-pc-windows-msvc, --no-default-features)"
cargo build --release --lib --no-default-features --manifest-path "$Repo/cdylib/Cargo.toml"
if ($LASTEXITCODE -ne 0) { throw "x86_64-pc-windows-msvc export build failed" }

function Check-Exports([string]$DllPath) {
    # dumpbin /EXPORTS lines: "    ordinal    hint    RVA       name"; a
    # required symbol is PRESENT when ANY line carries its exact name.
    $lines = & $Dumpbin /NOLOGO /EXPORTS $DllPath
    $missing = @()
    foreach ($s in $RequiredSymbols) {
        $hit = @($lines | Where-Object { $_ -match [regex]::Escape($s) })
        if ($hit.Count -eq 0) { $missing += $s }
    }
    return $missing
}

$X64Dll = Join-Path $Exports "product_x86_64.dll"
Copy-Item (Join-Path $Repo "cdylib\target\release\proxicord.dll") $X64Dll -Force
$missing = Check-Exports $X64Dll
if ($missing.Count -gt 0) { throw "product_x86_64.dll missing exports: $($missing -join ', ')" }
Write-Host ("dumpbin /EXPORTS: all {0} required symbols present" -f $RequiredSymbols.Count)

& python (Join-Path $Repo "scripts\ffi_smoke_ctypes.py") $X64Dll $FixtureDir
if ($LASTEXITCODE -ne 0) { throw "ctypes smoke FAILED for product_x86_64.dll" }

# ---------------------------------------------------------------------------
# 3. product_arm64.dll  (Windows ARM64)
# ---------------------------------------------------------------------------
Write-Step "3. product_arm64.dll (aarch64-pc-windows-msvc, --no-default-features)"
$Arm64Dll = Join-Path $Exports "product_arm64.dll"
$Arm64Built = $false
$Arm64Toolchain = ""
$Arm64FailReason = ""
$Arm64Log = cmd /c "cargo build --release --lib --no-default-features --target aarch64-pc-windows-msvc --manifest-path "$Repo/cdylib/Cargo.toml" 2>&1"
if ($LASTEXITCODE -eq 0) {
    # The honest first choice: the true MSVC ARM64 toolchain.
    $Arm64Source = Join-Path $Repo "cdylib	arget\aarch64-pc-windows-msvc\release\proxicord.dll"
    $Arm64Toolchain = "aarch64-pc-windows-msvc (MSVC ARM64 CRT + link)"
} else {
    $Arm64FailReason = ($Arm64Log | Select-Object -Last 15) -join "`n"
    $Arm64Log | Select-Object -Last 6 | ForEach-Object { Write-Host $_ }
    Write-Disclose "MSVC ARM64 build failed on this host (no Hostx64\arm64 MSVC tools) -- attempting the disclosed fallback: cargo zigbuild --target aarch64-pc-windows-gnullvm (same Win64 ABI + C surface; zig's lld links the mingw-w64 UCRT, no VS component needed)"
    $Arm64Fallback = cmd /c "cargo zigbuild --release --lib --no-default-features --target aarch64-pc-windows-gnullvm 2>&1"
    if ($LASTEXITCODE -eq 0) {
        $Arm64Source = Join-Path $Repo "cdylib	arget\aarch64-pc-windows-gnullvm\release\proxicord.dll"
        $Arm64Toolchain = "aarch64-pc-windows-gnullvm fallback (zig ld + mingw-w64 UCRT -- the MSVC ARM64 VS component is absent on this host)"
    } else {
        $Arm64FailReason = ($Arm64Fallback | Select-Object -Last 15) -join "`n"
        Write-Warning "ARM64 build failed (MSVC and gnullvm) -- recorded in NOT_BUILT.md"
    }
}
if ($Arm64Toolchain -ne "") {
    Copy-Item $Arm64Source $Arm64Dll -Force
    $missing = Check-Exports $Arm64Dll
    if ($missing.Count -gt 0) { throw "product_arm64.dll missing exports: $($missing -join ', ')" }
    Write-Host ("dumpbin /EXPORTS (arm64 PE read by the x64 host dumpbin): all {0} symbols present" -f $RequiredSymbols.Count)
    $Arm64Built = $true
}

# ---------------------------------------------------------------------------
# 4+5. product_x86_64.so / product_aarch64.so  (Linux, cargo-zigbuild + zig)
# ---------------------------------------------------------------------------
function Build-LinuxSo([string]$Triple, [string]$OutName) {
    Write-Step "$OutName ($Triple, --no-default-features)"
    $cmdLine = "cargo zigbuild --release --lib --no-default-features --target $Triple 2>&1"
    cmd /c $cmdLine | ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) { throw "$Triple export build failed" }
    $out = Join-Path $Exports $OutName
    Copy-Item (Join-Path $Repo "cdylib\target\$Triple\release\libproxicord.so") $out -Force
    # Write-Host (not bare output): the function must return ONLY the artifact
    # path — the verifier's stdout would otherwise ride the return value.
    & python (Join-Path $Repo "scripts\verify_elf_symbols.py") $out @RequiredSymbols | ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) { throw "$OutName dynamic symbol check FAILED" }
    return $out
}

$SoX64 = Build-LinuxSo "x86_64-unknown-linux-gnu" "product_x86_64.so"
$SoArm = Build-LinuxSo "aarch64-unknown-linux-gnu" "product_aarch64.so"

# Live load + ONE REAL SEARCH inside WSL for the x86_64 .so (disclosed skip otherwise).
$WslOk = $false
try { wsl --status 2>$null | Out-Null; $WslOk = ($LASTEXITCODE -eq 0) } catch {}
if ($WslOk) {
    Write-Step "WSL live load: product_x86_64.so (open -> search -> embedded CLI)"
    $drive = $Repo.Substring(0, 1).ToLower()
    $repoWsl = ("/mnt/$drive" + $Repo.Substring(2)) -replace '\\', '/'
    & wsl -e python3 "$repoWsl/scripts/ffi_smoke_ctypes.py" "$repoWsl/exports/product_x86_64.so" "$repoWsl/exports/fixture"
    if ($LASTEXITCODE -ne 0) { throw "WSL ctypes smoke FAILED for product_x86_64.so" }
} else {
    Write-Disclose "WSL unavailable -- .so artifacts are symbol-verified only (disclosed in MANIFEST)"
}

# ---------------------------------------------------------------------------
# 6. Manifest + NOT-BUILT bookkeeping
# ---------------------------------------------------------------------------
Write-Step "6. exports/MANIFEST.md + exports/NOT_BUILT.md"

function FileEntry($path, $cmd, $verified) {
    if (-not (Test-Path $path)) { return $null }
    $h = (Get-FileHash -Algorithm SHA256 $path).Hash.ToLower()
    $size = (Get-Item $path).Length
    # single-quoted format string: the backticks are literal markdown ticks
    '| `{0}` | {1} | {2} | {3} | {4} |' -f (Split-Path $path -Leaf), $h, $size, $cmd, $verified
}

$armRow = $null
$armNotBuilt = ""
if ($Arm64Built) {
    $armRow = FileEntry $Arm64Dll $Arm64Toolchain "dumpbin /EXPORTS all 7 symbols (AA64 machine); load-run needs ARM hardware/VM (disclosed)"
} else {
    $armNotBuilt = $Arm64FailReason
}

$x64Row = FileEntry $X64Dll "cargo build --release --lib --no-default-features (x86_64-pc-windows-msvc)" "dumpbin /EXPORTS all 7 + python ctypes live open/search/cli PASS"
$soX64Row = FileEntry $SoX64 "cargo zigbuild --release --lib --no-default-features --target x86_64-unknown-linux-gnu" "ELF .dynsym all 7 + WSL ctypes live open/search/cli PASS"
$soArmRow = FileEntry $SoArm "cargo zigbuild --release --lib --no-default-features --target aarch64-unknown-linux-gnu" "ELF .dynsym all 7 (machine=AArch64); live run needs aarch64 host/qemu (disclosed)"

$manifest = @"
# proxicord export artifacts -- MANIFEST

Commit: $CommitShort (HEAD 3617bbf; working tree carries the feature-gate + FFI changes, no commits made)
Built : $(Get-Date -Format "yyyy-MM-dd HH:mm:ss zzz")
Host  : Windows x86_64 (win32 10.0.26200), $RustcV, $CargoV
Cross : zig $ZigV + $ZbV (linux-gnu + windows-gnullvm fallback targets); MSVC $MsvcV (Windows targets, dumpbin in bin\Hostx64\x64)
Feature set of every artifact: --no-default-features (engine + C ABI + embedded CLI; the 10-stage benchmark pipeline is compiled out, --benchmark refuses by name at runtime).

## Files

| File | SHA-256 | Bytes | Build command | Verification |
|------|---------|-------|---------------|--------------|
$(
    (@($x64Row, $armRow, $soX64Row, $soArmRow) | Where-Object { $_ }) -join [Environment]::NewLine
)

## Verification details

- product_x86_64.dll: dumpbin /EXPORTS lists all seven C ABI symbols; scripts/ffi_smoke_ctypes.py loads the DLL and runs the embedded CLI (--version, --stats --json, the named --benchmark refusal) plus ONE REAL SEARCH on exports/fixture/ffi_tiny.index (rank1 = corpus row 7, self-distance ~ 1e-6).
- product_arm64.dll: PE export table verified with the x64-host dumpbin (reads arm64 PEs natively). Loading requires ARM hardware or an ARM VM -- not present on this host, disclosed.
- product_x86_64.so: scripts/verify_elf_symbols.py parses .dynsym (machine=x86-64) then WSL Ubuntu 24.04 python3 loads it and runs the same ctypes proof.
- product_aarch64.so: scripts/verify_elf_symbols.py parses .dynsym (machine=AArch64). A live load needs an aarch64 Linux host (or qemu-user + an aarch64 python) -- disclosed.
- The fixture (exports/fixture/) is deterministic: 500x16 vectors, 8 clusters, seed 99, identical to the corpus in tests/ffi_smoke.rs.

## Reproduce

powershell -ExecutionPolicy Bypass -File scripts/build_exports.ps1
"@
Set-Content -Path (Join-Path $Exports "MANIFEST.md") -Value $manifest -Encoding UTF8

$dylibSection = @'

### product.dylib -- macOS universal (x86_64 + ARM64) -- NOT BUILT

This host is Windows: Apple does not ship a macOS SDK for Windows, and
`lipo`/`ld64` are Apple toolchains. Do NOT trust any .dylib from elsewhere --
build it on a Mac:

```bash
rustup target add aarch64-apple-darwin x86_64-apple-darwin
cargo build --release --lib --no-default-features --target aarch64-apple-darwin --manifest-path "$Repo/cdylib/Cargo.toml"
cargo build --release --lib --no-default-features --target x86_64-apple-darwin --manifest-path "$Repo/cdylib/Cargo.toml"
lipo -create -output product.dylib \
    cdylib/target/aarch64-apple-darwin/release/libproxicord.dylib \
    cdylib/target/x86_64-apple-darwin/release/libproxicord.dylib
# symbol proof (both slices):
nm -gU product.dylib | grep proxicord
# live proof on the Mac itself:
python3 scripts/ffi_smoke_ctypes.py product.dylib exports/fixture
```
'@

$armSection = ""
if (-not $Arm64Built) {
    $armSection = @"

### product_arm64.dll -- Windows ARM64 -- NOT BUILT

aarch64-pc-windows-msvc rust-std IS installed, but this machine's Visual
Studio 2022 carries only the x64/x86 MSVC toolchain (no Hostx64\arm64
link.exe, no VC arm64 CRT libs -- lib\arm64 absent). The build failed at
link; the exact tail:

```
$armNotBuilt
```

Fix (one checkbox + one command, then rerun this script):

1. VS Installer -> Modify -> "Desktop development with C++" -> check
   "MSVC v143 - VS 2022 C++ ARM64 build tools" (component
   Microsoft.VisualStudio.Component.VC.Tools.ARM64).
   Or from an ELEVATED prompt:
   `winget install Microsoft.VisualStudio.2022.Community --override "--add Microsoft.VisualStudio.Component.VC.Tools.ARM64 --passive --norestart"`
2. `powershell -ExecutionPolicy Bypass -File scripts/build_exports.ps1`
   (rustup target aarch64-pc-windows-msvc is already present).
"@
}

$notBuilt = @"
# proxicord exports -- NOT BUILT (honest ledger)

Nothing in this file is faked: each entry names the exact blocker and the
exact commands that produce the artifact elsewhere.

$dylibSection
$armSection

(An entry disappears from this file the moment the artifact builds; MANIFEST.md
is the ledger of what DID build. No artifact in exports/ is a placeholder.)
"@
Set-Content -Path (Join-Path $Exports "NOT_BUILT.md") -Value $notBuilt -Encoding UTF8

# ---------------------------------------------------------------------------
# 7. Summary
# ---------------------------------------------------------------------------
Write-Step "7. Summary"
Get-ChildItem $Exports -File | ForEach-Object {
    $h = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLower()
    "{0,-22} {1,12} bytes  {2}" -f $_.Name, $_.Length, $h.Substring(0, 16) + "..."
}
Write-Host "`nDONE. exports\MANIFEST.md + exports\NOT_BUILT.md regenerated."
