# Titanium Hub publisher (D35, user order 2026-12-06, Gemini counsel D2278).
#
# Builds the ONE canonical hub pair, publishes it into an immutable
# dist/builds/<build_id>/ directory with a BUILD_STAMP, self-checks both
# binaries against the stamp, and only then flips dist/CURRENT.
#
# Requirements:
#   - run from the canonical tree (C:\gitProjects\hub-tsn4)
#   - explicit optimized-build GO: TI_ALLOW_OPTIMIZED=1 (D30)
#   - no ti / ti-worker process running (stop gen cleanly first)
#   - -AllowDirty is required while the source tree has uncommitted changes
#
# Usage:
#   $env:TI_ALLOW_OPTIMIZED='1'; powershell -File tools\publish_hub.ps1 -AllowDirty
param(
    [switch]$AllowDirty,
    [switch]$KeepPrevious
)
$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$canonical = if ($env:TI_HUB_CANONICAL_ROOT) { $env:TI_HUB_CANONICAL_ROOT } else { 'C:\gitProjects\hub-tsn4' }
if ((Resolve-Path $root).Path -ne (Resolve-Path $canonical).Path) {
    throw "D35: publish only from the canonical hub tree ($canonical), not $root"
}
if ($env:TI_ALLOW_OPTIMIZED -ne '1') {
    throw "D30: optimized build needs explicit user GO: set TI_ALLOW_OPTIMIZED=1 for this run"
}

$running = Get-Process -Name ti,ti-worker -ErrorAction SilentlyContinue
if ($running) {
    $ids = ($running | ForEach-Object { "$($_.Name)#$($_.Id)" }) -join ', '
    throw "hub processes are running ($ids); stop gen cleanly (STOP) and retry"
}

$dirty = @(git -C $root status --porcelain)
if ($dirty.Count -gt 0 -and -not $AllowDirty) {
    throw "source tree has $($dirty.Count) uncommitted change(s); publish is a deliberate act, rerun with -AllowDirty (the tree hash binds the binary to exactly this source)"
}

$target = 'x86_64-pc-windows-gnu'
$exeRel = "target/$target/release"
$tiSrc = Join-Path $root "$exeRel/ti.exe"
$workerSrc = Join-Path $root "$exeRel/ti-worker.exe"

Write-Host "[publish] building ti + ti-worker ($target, release)"
$env:CARGO_INCREMENTAL = '0'
& cargo build --release --target $target -p ti -p ti-worker
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
foreach ($p in @($tiSrc, $workerSrc)) {
    if (-not (Test-Path $p)) { throw "missing build output: $p" }
}

# Read the identity the freshly built launcher embeds.
$stampLines = @(& $tiSrc --hub-stamp)
if ($LASTEXITCODE -ne 0) { throw "ti --hub-stamp failed" }
$map = @{}
foreach ($line in $stampLines) {
    if ($line -match '^([^=]+)=(.*)$') { $map[$Matches[1]] = $Matches[2] }
}
foreach ($k in @('build_id','git_head','tree_hash','built_at','profile','root')) {
    if (-not $map.ContainsKey($k)) { throw "stamp metadata missing key '$k': $stampLines" }
}
$id = $map['build_id']
if ($map['profile'] -ne 'release') { throw "publish build profile is '$($map['profile'])', expected release" }
Write-Host "[publish] build_id=$id git=$($map['git_head'].Substring(0,8)) tree=$($map['tree_hash'])"

$dist = Join-Path $root 'dist'
$builds = Join-Path $dist 'builds'
$outDir = Join-Path $builds $id
New-Item -ItemType Directory -Force -Path $builds | Out-Null

# Copy into a temp dir, stamp it, self-check it, then move the complete pair
# into place. A crash can leave a temp dir, never a half-published pair.
$tmp = Join-Path $builds ("$id.tmp-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
try {
    Copy-Item $tiSrc (Join-Path $tmp 'ti.exe') -Force
    Copy-Item $workerSrc (Join-Path $tmp 'ti-worker.exe') -Force

    $tiHash = (& (Join-Path $tmp 'ti.exe') --self-hash).Trim()
    $wHash = (& (Join-Path $tmp 'ti-worker.exe') --self-hash).Trim()
    if ($tiHash -notmatch '^[0-9a-f]{16}$') { throw "bad ti.exe self hash '$tiHash'" }
    if ($wHash -notmatch '^[0-9a-f]{16}$') { throw "bad ti-worker.exe self hash '$wHash'" }

    $stampText = ($stampLines -join "`r`n") + "`r`n" +
        "fnv64_ti.exe=$tiHash`r`n" +
        "fnv64_ti-worker.exe=$wHash`r`n"
    [System.IO.File]::WriteAllText((Join-Path $tmp 'BUILD_STAMP'), $stampText, (New-Object System.Text.UTF8Encoding($false)))

    # Real guard check: --help parses clap, so the binaries verify the stamp and
    # the live source tree before exiting 0. --hub-stamp alone bypasses the guard.
    & (Join-Path $tmp 'ti.exe') --help | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "published pair failed the startup guard (--help exit $LASTEXITCODE)" }

    if (Test-Path $outDir) { Remove-Item $outDir -Recurse -Force }
    Move-Item $tmp $outDir
} catch {
    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue }
    throw
}

# Flip the pointer LAST. hub.cmd reads it; nothing is runnable from the old
# build after this point.
$curTmp = Join-Path $dist 'CURRENT.tmp'
[System.IO.File]::WriteAllText($curTmp, $id + "`r`n", (New-Object System.Text.UTF8Encoding($false)))
Move-Item $curTmp (Join-Path $dist 'CURRENT') -Force

# Purge older published builds (only after the new one is live).
if (-not $KeepPrevious) {
    Get-ChildItem $builds -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne $id } | ForEach-Object {
        try { Remove-Item $_.FullName -Recurse -Force }
        catch { Write-Warning "could not remove old build $($_.Name): $($_.Exception.Message)" }
    }
}

# Purge the unpublishable target/release pair so nobody launches from there by
# habit. The incremental dependency cache stays; only these two links go.
foreach ($stale in @($tiSrc, $workerSrc, (Join-Path $root "$exeRel/ti-worker-old.exe"))) {
    if (Test-Path $stale) {
        try { Remove-Item $stale -Force } catch { Write-Warning "could not remove stale $stale" }
    }
}

Write-Host "[publish] OK: $outDir"
Write-Host "[publish] entry point: $root\tools\hub.cmd"
Write-Host "[publish] BUILD_STAMP:"
Get-Content (Join-Path $outDir 'BUILD_STAMP')
