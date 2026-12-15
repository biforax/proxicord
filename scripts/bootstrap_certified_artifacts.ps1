# Bootstrap the certified index artifacts required by
# `calibrated_headline_artifacts_exist` (src/engines/benchmark.rs).
#
# The test requires:
#   artifacts/pitch/deep1m.index        (deep1m, spill=1, residual=false)
#   artifacts/pitch/sift1m_spill2.index (sift1m, spill=2, residual=false)
#
# These files are generated locally by the benchmark pipeline and are
# gitignored (never committed). This script builds them through the real
# `proxicord --benchmark` pipeline and copies the produced index artifacts
# into artifacts/pitch/. It refuses to overwrite an existing artifact and
# never fabricates a file: if a dataset or the built binary is missing it
# stops with an explicit message.
#
# Prerequisites:
#   * cargo build --release (target\release\proxicord.exe exists)
#   * datasets/sift1m/{sift_base.fvecs,sift_query.fvecs,sift_groundtruth.ivecs}
#   * datasets/deep1m/{deep_base.fvecs,deep_query.fvecs,deep_groundtruth.ivecs}
#     (deep1m is NOT staged in this checkout; obtain the official DEEP-1M
#      corpus or restore the certified staging before running this script)
#
# Usage:
#   powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap_certified_artifacts.ps1
#   powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap_certified_artifacts.ps1 -Only sift

param(
    [ValidateSet("all", "sift", "deep")]
    [string]$Only = "all"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$Exe = Join-Path $Root "target\release\proxicord.exe"
if (-not (Test-Path $Exe)) {
    Write-Error "built binary missing: $Exe (run: cargo build --release)"
    exit 1
}

$Pitch = Join-Path $Root "artifacts\pitch"
New-Item -ItemType Directory -Force -Path $Pitch | Out-Null

function Build-One {
    param(
        [string]$Name,
        [string]$DatasetDir,
        [string]$TargetName,
        [string[]]$BenchArgs
    )
    $target = Join-Path $Pitch $TargetName
    if (Test-Path $target) {
        Write-Host "[skip] $target already exists (never overwritten)"
        return
    }
    $baseFile = Get-ChildItem -Path $DatasetDir -Filter "*base.fvecs" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $baseFile) {
        Write-Error "dataset '$Name' is not staged under $DatasetDir - cannot build $TargetName"
        exit 1
    }
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $resultsRoot = Join-Path $Root "results\bootstrap-$Name-$stamp"
    $env:L2_BENCH_RESULTS_DIR = $resultsRoot
    Write-Host "[build] $Name -> $resultsRoot"
    & $Exe @BenchArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Error "benchmark pipeline failed for $Name (exit $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
    $artifact = Get-ChildItem -Path $resultsRoot -Recurse -Filter "*.index" |
        Where-Object { $_.Length -gt 0 } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $artifact) {
        Write-Error "no index artifact produced for $Name under $resultsRoot"
        exit 1
    }
    Copy-Item -Path $artifact.FullName -Destination $target
    $hash = (Get-FileHash -Algorithm SHA256 -Path $target).Hash
    Write-Host "[ok] $target ($($artifact.Length) bytes, sha256 $hash)"
}

if ($Only -eq "all" -or $Only -eq "sift") {
    Build-One -Name "sift1m" -DatasetDir (Join-Path $Root "datasets\sift1m") `
        -TargetName "sift1m_spill2.index" -BenchArgs @("--benchmark", "--sift", "--protocol", "burst")
}

if ($Only -eq "all" -or $Only -eq "deep") {
    Build-One -Name "deep1m" -DatasetDir (Join-Path $Root "datasets\deep1m") `
        -TargetName "deep1m.index" -BenchArgs @("--benchmark", "--path", (Join-Path $Root "datasets\deep1m"), "--protocol", "burst")
}

Write-Host "Certified artifact bootstrap complete. Re-run:"
Write-Host "  cargo test --release --lib calibrated_headline_artifacts_exist"
