# File: run-build.ps1
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Runs DETACHED on the Blender CI build instance (launch-build.ps1 starts it):
# warmup.bat then build.bat, both through `call`, without which `cmd /c`
# loses an `exit /b` fired inside a parenthesized block, for the backends
# named, with every line they print in C:\ci\build.log and the
# exit code in C:\ci\build_exit.txt, written last, in a `finally`, so its
# presence is the finish signal poll-build.ps1 reports.
#
# WHY DETACHED. A blocking ssh through an ec2-instance-connect tunnel dies at
# 60 minutes, and warmup plus a three-backend build sat near that line. More
# to the point, while this runs the workflow prepares the rig instances
# (driver, Blender) in parallel, which a blocking step could not allow.
#
# WITH -StagePayload, THE RIG PAYLOAD'S SLOW HALF IS PACKED DURING THE BUILD.
# Once warmup.bat has passed, make-rig-payload.ps1 -Phase stage runs beside
# build.bat and tars what warmup left final (the source tree, the embedded
# Python, MinGit, the CUDA and ROCm run-time DLLs), which was most of the old
# 4.2 minute pack step; the pack step then only appends the build's outputs.
# The stage is waited for before the exit file is written, and its result goes
# to build.log; a failed stage does not fail the build, because the pack step
# then packs the whole payload as it always did.

param(
    [string]$Backends = "cuda rocm cpu",
    [string]$Src = "C:\ppf-contact-solver",
    [switch]$StagePayload
)

$CiDir = "C:\ci"
New-Item -ItemType Directory -Path $CiDir -Force | Out-Null
$Log = "$CiDir\build.log"
$ExitFile = "$CiDir\build_exit.txt"
$StageLog = "$CiDir\stage-payload.log"
$stage = $null
Remove-Item $ExitFile -ErrorAction SilentlyContinue
$env:PPF_WIN_BACKENDS = $Backends

$code = 1
try {
    Add-Content $Log ("[{0}] warmup.bat + build.bat for backends: {1}" -f (Get-Date -Format o), $Backends)
    # cmd runs each batch file; a failed warmup stops here and its exit code
    # is the chain's. The batch files' own output is appended by cmd's
    # redirection.
    & $env:ComSpec /c "cd /d `"$Src\build-win-native`" && call warmup.bat /nopause >> `"$Log`" 2>&1"
    $code = $LASTEXITCODE
    Add-Content $Log ("[{0}] warmup.bat exit {1}" -f (Get-Date -Format o), $code)
    if ($code -eq 0) {
        if ($StagePayload) {
            $gpu = (@($Backends -split '\s+' | Where-Object { $_ -and $_ -ne "cpu" }) -join " ")
            Remove-Item $StageLog, "$StageLog.err" -ErrorAction SilentlyContinue
            $stage = Start-Process -FilePath "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" `
                -ArgumentList @("-ExecutionPolicy", "Bypass", "-File", "C:/make_rig_payload.ps1",
                                "-Phase", "stage", "-GpuBackends", "`"$gpu`"") `
                -RedirectStandardOutput $StageLog -RedirectStandardError "$StageLog.err" `
                -WindowStyle Hidden -PassThru
            # Touching the handle now is what lets ExitCode be read after the
            # process ends: Windows PowerShell 5.1 otherwise reports it empty.
            $null = $stage.Handle
            Add-Content $Log ("[{0}] rig payload staging started, pid {1}, GPU backends '{2}'" -f (Get-Date -Format o), $stage.Id, $gpu)
        }
        & $env:ComSpec /c "cd /d `"$Src\build-win-native`" && call build.bat /nopause >> `"$Log`" 2>&1"
        $code = $LASTEXITCODE
    }
    Add-Content $Log ("[{0}] build chain exit {1}" -f (Get-Date -Format o), $code)
} catch {
    Add-Content $Log "EXCEPTION: $_"
    $code = 1
} finally {
    if ($stage) {
        # Bounded: the stage copies and tars about 1.8 GB, a few minutes, and
        # one that hangs is ended so the pack step's fallback does not race it.
        # A failed build has no payload to pack, so its stage is ended at once.
        if ($code -ne 0 -and -not $stage.HasExited) {
            # The tree, so a tar or robocopy it started is not left writing.
            & taskkill.exe /T /F /PID $stage.Id 2>&1 | Out-Null
            $null = $stage.WaitForExit(30 * 1000)
            Add-Content $Log ("[{0}] the build failed; rig payload staging stopped" -f (Get-Date -Format o))
        } elseif (-not $stage.WaitForExit(20 * 60 * 1000)) {
            # The tree, so a tar or robocopy it started is not left writing.
            & taskkill.exe /T /F /PID $stage.Id 2>&1 | Out-Null
            Add-Content $Log ("[{0}] rig payload staging did not finish in 20 minutes and was stopped; the pack step packs everything" -f (Get-Date -Format o))
        } else {
            Add-Content $Log ("[{0}] rig payload staging exit {1}{2}" -f (Get-Date -Format o), $stage.ExitCode,
                $(if ($stage.ExitCode -ne 0) { "; the pack step packs everything" } else { "" }))
        }
        foreach ($f in @($StageLog, "$StageLog.err")) {
            if (Test-Path $f) { Get-Content $f | ForEach-Object { Add-Content $Log "  [stage] $_" } }
        }
    }
    Set-Content -Path $ExitFile -Value "$code" -Encoding ASCII -NoNewline
}
exit $code
