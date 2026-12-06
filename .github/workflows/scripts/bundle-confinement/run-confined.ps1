# File: .github/workflows/scripts/bundle-confinement/run-confined.ps1
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# THE OS-ENFORCED CHECK THAT A NATIVE DISTRIBUTION WRITES ONLY INSIDE ITSELF,
# for Windows (run-confined.sh is the Linux and macOS one).
#
#     powershell -File run-confined.ps1 -Dist C:\path\to\dist [-Backend cpu] [-Frames 3]
#                                       [-Fixtures DIR]
#
# It runs exercise.py (the distribution's own server: upload, build, a few
# solver frames; then the frontend API a notebook uses, with an export) with
# every location variable a process may read for a place of its own
# (USERPROFILE, HOME, APPDATA, LOCALAPPDATA, TEMP, TMP, TMPDIR, XDG_*) pointed
# at a fresh SENTINEL directory outside the distribution, and
#
#   * each sentinel's ACL DENIES the current user every write (an explicit
#     Deny entry, inherited by anything below it), so a process that writes to
#     a location it took from one of those variables fails where it writes,
#     and the run fails with it; and
#   * the real per-user locations those variables normally name (the user's
#     own %TEMP%, %LOCALAPPDATA% and %APPDATA%, read before they are
#     redirected) are listed before and after, and an entry created during the
#     run under one of them fails the check. That catches a write that does not
#     go through the variables at all, such as one through a known-folder API.
#
# Exit 0 only when the run passed, every sentinel is empty, nothing new
# appeared in the user's own locations, and the disk modules recorded no
# refusal (<Dist>\cache\ppf-cts\outside-access.log).
param(
    [Parameter(Mandatory = $true)][string]$Dist,
    [string]$Backend = 'cpu',
    [int]$Frames = 3,
    [string]$Work = '',
    [string]$Fixtures = ''
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Dist = (Resolve-Path -LiteralPath $Dist).Path.TrimEnd('\')
$python = Join-Path $Dist 'python\python.exe'
if (-not (Test-Path -LiteralPath $python)) { Write-Host "ERROR: $python is not the distribution's interpreter"; exit 2 }

if (-not $Work) { $Work = Join-Path (Split-Path -Parent $Dist) ("confined-run-" + [guid]::NewGuid().ToString('N').Substring(0, 8)) }
New-Item -ItemType Directory -Force -Path $Work | Out-Null
$Work = (Resolve-Path -LiteralPath $Work).Path
if ($Work.StartsWith($Dist + '\', [StringComparison]::OrdinalIgnoreCase)) {
    Write-Host "ERROR: the sentinels ($Work) must be outside $Dist"; exit 2
}

# The user's own locations, read BEFORE the variables are redirected.
$watched = @()
foreach ($p in @($env:TEMP, $env:LOCALAPPDATA, $env:APPDATA)) {
    if ($p -and (Test-Path $p) -and -not ($watched -contains $p)) { $watched += $p }
}
function Snapshot {
    $set = @{}
    foreach ($root in $watched) {
        Get-ChildItem -LiteralPath $root -Force -ErrorAction SilentlyContinue | ForEach-Object { $set[$_.FullName] = $_.CreationTimeUtc }
        # One level further for the per-vendor folders a cache lands in
        # (NVIDIA\ComputeCache, matplotlib, Jupyter).
        Get-ChildItem -LiteralPath $root -Directory -Force -ErrorAction SilentlyContinue | ForEach-Object {
            Get-ChildItem -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue | ForEach-Object { $set[$_.FullName] = $_.CreationTimeUtc }
        }
    }
    return $set
}

$sentinel = Join-Path $Work 'sentinels'
$names = @('home', 'appdata', 'localappdata', 'tmp', 'xdg-cache', 'xdg-config', 'xdg-data', 'xdg-state')
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
foreach ($n in $names) {
    $d = Join-Path $sentinel $n
    New-Item -ItemType Directory -Force -Path $d | Out-Null
    # Deny this user every kind of write in the sentinel and below it. A Deny
    # entry is evaluated before any Allow, so ownership does not lift it.
    & icacls $d /deny "${user}:(OI)(CI)(W,AD,WD,WA,WEA,DC)" | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: icacls could not deny writes on $d"; exit 2 }
}
# The denial is proved rather than assumed: a write into a sentinel must fail.
$probe = Join-Path $sentinel 'tmp\probe.txt'
$denied = $false
try { Set-Content -LiteralPath $probe -Value 'x' -ErrorAction Stop } catch { $denied = $true }
if (-not $denied) { Write-Host "ERROR: the sentinel ACL did not deny a write ($probe)"; exit 2 }

Write-Host "confined run of $Dist"
Write-Host "  sandbox:   write-denying ACL on every sentinel ($user), plus a before/after listing of"
Write-Host "             $($watched -join ', ')"
Write-Host "  sentinels: $sentinel ($($names -join ' '))"

# A refusal record left by an earlier run is not this run's.
$refusals = Join-Path $Dist 'cache\ppf-cts\outside-access.log'
Remove-Item -LiteralPath $refusals -Force -ErrorAction SilentlyContinue

$before = Snapshot
$started = (Get-Date).ToUniversalTime()

$saved = @{}
$redirect = @{
    'USERPROFILE' = 'home'; 'HOME' = 'home'; 'APPDATA' = 'appdata'; 'LOCALAPPDATA' = 'localappdata'
    'TEMP' = 'tmp'; 'TMP' = 'tmp'; 'TMPDIR' = 'tmp'
    'XDG_CACHE_HOME' = 'xdg-cache'; 'XDG_CONFIG_HOME' = 'xdg-config'; 'XDG_DATA_HOME' = 'xdg-data'; 'XDG_STATE_HOME' = 'xdg-state'
}
foreach ($k in $redirect.Keys) {
    $saved[$k] = [Environment]::GetEnvironmentVariable($k, 'Process')
    [Environment]::SetEnvironmentVariable($k, (Join-Path $sentinel $redirect[$k]), 'Process')
}
$t0 = Get-Date
try {
    $extra = @()
    if ($Fixtures) { $extra = @('--fixtures', $Fixtures) }
    # Windows PowerShell turns a native command's stderr line into an error
    # record when its output is redirected, and under 'Stop' that ends this
    # script before the checks below run; the exit code is what decides.
    $ErrorActionPreference = 'Continue'
    & $python -B (Join-Path $here 'exercise.py') $Dist --backend $Backend --frames $Frames @extra
    $rc = $LASTEXITCODE
} finally {
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], 'Process') }
}
Write-Host ("exercise exit {0} after {1:N0} s" -f $rc, ((Get-Date) - $t0).TotalSeconds)

$bad = 0
foreach ($n in $names) {
    $found = @(Get-ChildItem -LiteralPath (Join-Path $sentinel $n) -Recurse -Force -ErrorAction SilentlyContinue)
    if ($found.Count -gt 0) {
        Write-Host "ERROR: written under the sentinel for ${n}:"
        $found | Select-Object -First 20 | ForEach-Object { Write-Host "  $($_.FullName)" }
        $bad = 1
    }
}
$after = Snapshot
$new = @($after.Keys | Where-Object { -not $before.ContainsKey($_) -and $after[$_] -ge $started })
if ($new.Count -gt 0) {
    Write-Host "ERROR: created in the user's own locations during the run:"
    $new | Sort-Object | Select-Object -First 40 | ForEach-Object { Write-Host "  $_" }
    $bad = 1
}
# Every refusal the disk modules made (crates/ppf-cts-disk, frontend/_disk_.py)
# is recorded here, including one whose caller swallowed the error.
if ((Test-Path -LiteralPath $refusals) -and (Get-Item -LiteralPath $refusals).Length -gt 0) {
    Write-Host "ERROR: the distribution tried to touch locations outside itself (${refusals}):"
    Get-Content -LiteralPath $refusals -TotalCount 40 | ForEach-Object { Write-Host "  $_" }
    $bad = 1
}
if ($rc -ne 0) {
    Write-Host "ERROR: the run failed. A write into a sentinel is refused with 'Access is denied'"
    Write-Host "       at the call that made it; the output above names it."
}
if ($rc -eq 0 -and $bad -eq 0) {
    Write-Host "PASS: the distribution built and ran with every per-user location write-denied and wrote nothing outside $Dist"
    exit 0
}
exit 1
