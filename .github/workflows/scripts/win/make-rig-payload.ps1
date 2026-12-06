# File: make-rig-payload.ps1
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Runs on the Blender CI BUILD instance: packs everything a rig instance needs
# to run the rig from `C:\ppf-contact-solver`, and nothing it does not, into one
# tar the builder then pushes to every rig over the VPC.
#
# IN TWO PHASES, BECAUSE THE TAR IS THE SLOW PART AND MOST OF IT IS READY EARLY.
# Measured on run 46680647838: 3 minutes 25 seconds of the 4.2 minute pack went
# to `tar` writing 1.8 GB in about 30,000 files, nearly all of them the source
# tree and the embedded Python's packages, which are final once warmup.bat has
# run. So `-Phase stage`, which run-build.ps1 starts beside build.bat, copies
# and tars those, and `-Phase finish`, after the build, APPENDS only what the
# build made (`tar -r`: the archive is uncompressed, so an append writes just
# the new entries). No file is in both halves, so no entry is shadowed by a
# later one. `-Phase all`, the default, packs everything at once; finish falls
# back to it when no stage was recorded for the same backends, so a stage that
# failed costs the old pack time and never a payload.
#
# WHAT A RIG READS, taken from run-blender-rig.ps1 and install-addon.ps1: the
# source tree (blender_addon, frontend, examples, install-blender-addon.ps1),
# each backend's three artifacts and marker in target\<backend>\release, the
# backend libraries in crates\ppf-cts-compute\<backend>\build\lib, and from
# the toolchain only what runs at run time: the embedded Python with its
# packages, cuda\bin (cudart), rocm\bin (the HIP runtime DLLs) and mingit.
#
# WHAT IT LEAVES BEHIND, because a rig compiles nothing: the toolchain's
# compilers and SDKs (msvc, msys64, rust, the rest of cuda and rocm), the
# downloaded installers, cargo's intermediates under target (deps, build,
# incremental, .fingerprint), the CUDA and ROCm object directories, and .git.
# Measured, that is the difference between a tree of tens of gigabytes and a
# payload of a few.
#
# THE EMBEDDED INTERPRETER PINS ITS TREE. python311._pth lists the checkout
# as a sys.path entry and puts CPython in isolated mode, so a Python warmed
# under one path imports THAT tree's frontend wherever the directory is later
# copied. The payload therefore must land at the same path it was built
# under, and this script refuses to pack an
# interpreter whose ._pth names anything else.

param(
    [string]$Src = "C:\ppf-contact-solver",
    [string]$Out = "C:\rig-payload.tar",
    # Space-separated GPU backends whose builds go in (cpu always does).
    [string]$GpuBackends = "cuda rocm",
    # all: everything, now. stage: what warmup.bat leaves final, into $Out.
    # finish: append what build.bat made to a staged $Out.
    [ValidateSet("all", "stage", "finish")][string]$Phase = "all"
)

$ErrorActionPreference = "Stop"
$Stage = "C:\rig-payload"
$Dest = Join-Path $Stage "ppf-contact-solver"
$backends = @("cpu") + @($GpuBackends -split '\s+' | Where-Object { $_ })
# The stage's record of what it holds, written after its tar is complete, so a
# finish that finds it knows the base is whole and for the same backends.
$StagedMark = "$Out.staged"
$bw = Join-Path $Src "build-win-native"
$bwDest = Join-Path $Dest "build-win-native"
# The two files build.bat writes into the embedded Python after warmup.bat:
# python3.exe (a copy of python.exe its build scripts call) and the ._pth it
# rewrites. They belong to the finish, which is also why the stage, running
# beside build.bat, never reads them half written.
$pyLate = @((Join-Path $bw "python\python3.exe"), (Join-Path $bw "python\python311._pth"))

function Copy-Tree([string]$from, [string]$to, [string[]]$excludeDirs, [string[]]$excludeFiles = @()) {
    New-Item -ItemType Directory -Path $to -Force | Out-Null
    $args = @($from, $to, "/E", "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/R:2", "/W:2")
    if ($excludeDirs.Count) { $args += "/XD"; $args += $excludeDirs }
    if ($excludeFiles.Count) { $args += "/XF"; $args += $excludeFiles }
    & robocopy @args | Out-Null
    # robocopy exit codes below 8 are successes.
    if ($LASTEXITCODE -ge 8) { throw "robocopy $from -> $to failed with exit $LASTEXITCODE" }
}

function New-Stage {
    if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
    New-Item -ItemType Directory -Path $Dest -Force | Out-Null
}

# What warmup.bat leaves final: the source tree and the toolchain's run-time
# pieces. Nothing here is written by build.bat.
function Copy-Base {
    # 1. The source tree, without .git, target, the toolchain and the object
    #    dirs; those parts that ARE needed are copied back, narrowly. Wheels
    #    and Python byte code are left out too: the wheels are fetched at the
    #    finish (step 1b), and byte code is rewritten by whichever interpreter
    #    imports the module, so a copy made while the build runs Python could
    #    catch one mid-write.
    $excl = @(
        (Join-Path $Src ".git"),
        (Join-Path $Src "target"),
        (Join-Path $Src "build-win-native"),
        (Join-Path $Src "crates\ppf-cts-compute\cuda\build"),
        (Join-Path $Src "crates\ppf-cts-compute\rocm\build"),
        # Outputs and caches a build or a smoke run leaves in the tree: measured
        # 572 MB of `export` alone on a tree that had run an example.
        (Join-Path $Src "export"),
        (Join-Path $Src "cache"),
        (Join-Path $Src "local"),
        (Join-Path $Src ".pytest_cache"),
        (Join-Path $Src ".ruff_cache"),
        "__pycache__"
    )
    Copy-Tree $Src $Dest $excl @("*.whl")

    # 3. The toolchain's run-time pieces only.
    Copy-Tree (Join-Path $bw "python") (Join-Path $bwDest "python") @() $pyLate
    Copy-Tree (Join-Path $bw "mingit") (Join-Path $bwDest "mingit") @()
    Copy-Tree (Join-Path $bw "cuda\bin\x64") (Join-Path $bwDest "cuda\bin\x64") @()
    if ($backends -contains "rocm") {
        Copy-Tree (Join-Path $bw "rocm\bin") (Join-Path $bwDest "rocm\bin") @()
    }
}

# What build.bat makes or rewrites, and what is fetched after it.
function Copy-Built {
    # THE EMBEDDED INTERPRETER PINS ITS TREE, and build.bat writes the file that
    # pins it, so this is checked here, after the build.
    $pth = Get-ChildItem -Path "$bw\python" -Filter "python*._pth" | Select-Object -First 1
    if (-not $pth) { throw "no python*._pth under $bw\python; was warmup.bat run?" }
    $pinned = Get-Content $pth.FullName | Where-Object { $_ -match '^[A-Za-z]:\\' }
    foreach ($line in $pinned) {
        if (-not $line.StartsWith($Src, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "the embedded interpreter's $($pth.Name) names '$line', not a path under $Src; a rig would import that tree"
        }
    }
    if ($pyLate -notcontains $pth.FullName) {
        throw "the embedded interpreter's search path file is $($pth.Name), and the stage leaves out only python311._pth; update `$pyLate"
    }

    # 1b. The cbor2 wheels the add-on installer needs, fetched HERE so that a
    #     rig reads them from the payload and never from PyPI.
    #     install-blender-addon.ps1 runs wheels\fetch.py, which downloads any
    #     wheel not already on disk and is a no-op for one whose hash matches;
    #     on run 35180161718 that download failed on all four rig instances at
    #     once (exit 1, the reason not captured) while this builder had fetched
    #     the same files in earlier runs, so the network step is done where it
    #     is known to work and the rigs take the idempotent path.
    $py = Join-Path $bw "python\python.exe"
    if (-not (Test-Path $py)) { throw "$py is missing; was warmup.bat run?" }
    & $py (Join-Path $Src "blender_addon\wheels\fetch.py")
    if ($LASTEXITCODE -ne 0) { throw "blender_addon\wheels\fetch.py exited $LASTEXITCODE on the builder" }
    $wheels = @(Get-ChildItem -Path (Join-Path $Src "blender_addon\wheels") -Filter "*.whl")
    if ($wheels.Count -eq 0) { throw "fetch.py left no wheel under blender_addon\wheels" }
    $wheelDest = Join-Path $Dest "blender_addon\wheels"
    New-Item -ItemType Directory -Path $wheelDest -Force | Out-Null
    $wheels | Copy-Item -Destination $wheelDest
    Write-Output ("cbor2 wheels in the payload: {0}" -f $wheels.Count)

    # 2. Each backend's artifacts and marker.
    foreach ($b in $backends) {
        $rel = "target\$b\release"
        $from = Join-Path $Src $rel
        if (-not (Test-Path $from)) { throw "no build under $from (backend $b)" }
        $to = Join-Path $Dest $rel
        New-Item -ItemType Directory -Path $to -Force | Out-Null
        foreach ($f in @("ppf-contact-solver.exe", "ppf-cts-server.exe", "_ppf_cts_py.dll", ".ppf-backend")) {
            $p = Join-Path $from $f
            if (-not (Test-Path $p)) { throw "$p is missing; build.bat did not finish that backend" }
            Copy-Item $p $to
        }
        if ($b -ne "cpu") {
            $lib = Join-Path $Src "crates\ppf-cts-compute\$b\build\lib"
            if (-not (Test-Path $lib)) { throw "$lib is missing; the $b backend library was not built" }
            Copy-Tree $lib (Join-Path $Dest "crates\ppf-cts-compute\$b\build\lib") @()
        }
    }

    # 3b. The two files build.bat writes into the embedded Python, and the
    #     batch files beside it, which build.bat's launchers and config read.
    $pyDest = Join-Path $bwDest "python"
    New-Item -ItemType Directory -Path $pyDest -Force | Out-Null
    foreach ($f in $pyLate) {
        if (-not (Test-Path $f)) { throw "$f is missing; build.bat writes it" }
        Copy-Item $f $pyDest
    }
    Get-ChildItem -Path $bw -Filter "*.bat" | Copy-Item -Destination $bwDest
    if (Test-Path (Join-Path $bw "scripts")) { Copy-Tree (Join-Path $bw "scripts") (Join-Path $bwDest "scripts") @() }
}

# 4. No reparse points in the payload. Where the checkout carries a symbolic
#    link, robocopy stages it as a link and Windows tar then fails on it with
#    `Cannot stat: Invalid argument` (measured). None is read by the rig, so
#    they are dropped rather than resolved.
function Remove-Links {
    $links = @(Get-ChildItem -Recurse -Force -Path $Dest -Attributes ReparsePoint -ErrorAction SilentlyContinue)
    foreach ($l in $links) { Remove-Item -Force -Recurse $l.FullName -ErrorAction SilentlyContinue }
    Write-Output ("dropped {0} reparse point(s)" -f $links.Count)
}

# 5. One tar, uncompressed: the bulk is already-compressed DLLs and wheels,
#    and the copy is in-VPC, so time goes to disk, not to the wire. `-r`
#    appends to the staged tar, which only an uncompressed archive allows.
function Write-Tar([string]$mode) {
    & tar $mode $Out -C $Stage "ppf-contact-solver"
    if ($LASTEXITCODE -ne 0) { throw "tar $mode exited $LASTEXITCODE" }
}

$wanted = $backends -join " "
function Write-Whole {
    Remove-Item -Force $StagedMark -ErrorAction SilentlyContinue
    if (Test-Path $Out) { Remove-Item -Force $Out }
    New-Stage
    Copy-Base
    Copy-Built
    Remove-Links
    Write-Tar "-cf"
}

if ($Phase -eq "stage") {
    Remove-Item -Force $StagedMark -ErrorAction SilentlyContinue
    if (Test-Path $Out) { Remove-Item -Force $Out }
    New-Stage
    Copy-Base
    Remove-Links
    Write-Tar "-cf"
    Set-Content -Path $StagedMark -Value $wanted -Encoding ASCII -NoNewline
} elseif ($Phase -eq "finish") {
    $have = if (Test-Path $StagedMark) { (Get-Content $StagedMark -Raw).Trim() } else { "" }
    if ((Test-Path $Out) -and $have -eq $wanted) {
        Write-Output "appending the build's outputs to the payload staged during the build ($wanted)"
        New-Stage
        Copy-Built
        Remove-Links
        # Consumed before the append, so a second finish, or one after an
        # append that failed partway, packs everything rather than appending
        # the build twice or to a damaged archive.
        Remove-Item -Force $StagedMark
        $appended = $true
        try { Write-Tar "-rf" } catch {
            Write-Output "the append failed ($_); packing the whole payload"
            $appended = $false
        }
        if (-not $appended) { Write-Whole }
    } else {
        Write-Output ("no staged payload for backends '{0}' (found: '{1}'); packing the whole payload" -f $wanted, $have)
        Write-Whole
    }
} else {
    Write-Whole
}
$size = (Get-Item $Out).Length
Write-Output ("rig payload ({0}): {1} ({2:N0} MB, backends {3})" -f $Phase, $Out, ($size / 1MB), $wanted)
Remove-Item -Recurse -Force $Stage
