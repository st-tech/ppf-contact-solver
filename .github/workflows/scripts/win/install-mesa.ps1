# File: install-mesa.ps1
# Code: Claude Code
# License: Apache v2.0
#
# A COPY OF BLENDER THAT CAN OPEN A WINDOW WHATEVER THE GPU'S DRIVER MODEL.
# A CI Windows GPU comes up compute-only (TCC), with no OpenGL, so Blender
# cannot open a window on it. Mesa's software OpenGL placed beside a copy of
# blender.exe gives that copy one, drawn on the CPU; the solver still runs on
# the GPU, and the original Blender is left as it was. Needs download-blender.ps1
# to have run. Writes the copy's blender.exe to C:\blender_mesa_bin.txt.
#
# Run it with GALLIUM_DRIVER=llvmpipe. -Archive takes an archive already on the
# host instead of downloading it; the checksum is checked either way.

param([string]$Archive = "")

$ErrorActionPreference = "Stop"

# pal1000/mesa-dist-win, pinned: the version and the archive's SHA-256 change
# together.
$Version = "26.3.1"
$Sha256 = "64e84cf13d67dd354640bf443ed0445e6a83afd06a5729f0750b3744d633b3f1"
$Url = "https://github.com/pal1000/mesa-dist-win/releases/download/$Version/mesa3d-$Version-release-msvc.7z"

if (-not $Archive) {
    $Archive = "C:\mesa.7z"
    & curl.exe --silent --show-error --fail --location --retry 5 --retry-delay 5 `
        --retry-connrefused --connect-timeout 20 --output $Archive $Url
    if ($LASTEXITCODE -ne 0) { throw "curl exit code $LASTEXITCODE downloading $Url" }
}
$got = (Get-FileHash -Algorithm SHA256 $Archive).Hash.ToLower()
if ($got -ne $Sha256) { throw "$Archive has SHA-256 $got, not the pinned $Sha256" }

$unpacked = "C:\mesa-$Version"
New-Item -ItemType Directory -Path $unpacked -Force | Out-Null
& tar.exe -xf $Archive -C $unpacked x64/opengl32.dll x64/libgallium_wgl.dll
if ($LASTEXITCODE -ne 0) { throw "tar exit code $LASTEXITCODE unpacking $Archive" }

$blender = (Get-Content "C:\blender_bin.txt" -Raw).Trim()
$copy = "C:\blender-mesa"
& robocopy (Split-Path $blender) $copy /MIR /NFL /NDL /NJH /NJS /NP | Out-Null
# robocopy's exit codes below 8 all mean the copy succeeded.
if ($LASTEXITCODE -ge 8) { throw "robocopy exit code $LASTEXITCODE copying Blender" }
Copy-Item "$unpacked\x64\opengl32.dll", "$unpacked\x64\libgallium_wgl.dll" $copy -Force

Set-Content -Path "C:\blender_mesa_bin.txt" -Value "$copy\blender.exe" -NoNewline
Write-Host "Blender with Mesa $Version software OpenGL: $copy\blender.exe"
exit 0
