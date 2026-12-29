// File: crates/ppf-cts-core/src/datamodel/session/scripts.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Solver-launcher script body + persistence, ffmpeg invocation
// formatting, and the `subprocess.Popen` command-line builders. Pure
// formatting / pure I/O wrappers; no actual subprocess work happens
// here (the caller drives `subprocess.run` etc.).

use std::path::{Path, PathBuf};

use super::types::Platform;
use ppf_cts_formats::files::LAUNCHER_ENV;

/// The directories a Windows solver's backend DLL can sit in under
/// `proj_root`, in the order the launcher searches them: a checkout's build
/// output (`build-win-native/build.bat`'s `LIB_DIR`), then a bundle's `bin`.
///
/// ONE LIST FOR EVERY CALLER THAT RUNS THE SOLVER. The solver IMPORTS this
/// DLL, so it does not start at all unless one of these is on PATH. The
/// session launcher puts both there for every solve, and `ppf-cts-server`
/// puts the same pair there for the one direct exec it makes (asking the
/// solver `--backend`), so the next time the directory moves neither caller
/// can be left naming the old one.
pub fn windows_library_dirs(proj_root: &Path) -> [PathBuf; 2] {
    [
        proj_root.join("crates/ppf-cts-compute/cuda/build/lib"),
        proj_root.join("bin"),
    ]
}

/// A path as a literal inside a double-quoted cmd.exe batch string. Inside
/// the quotes `&`, `|`, `<`, `>`, `(`, `)` and `^` are already literal; the
/// one character a batch file still expands there is `%`, which is written
/// as `%%`. `"` cannot occur, being illegal in a Windows filename.
fn bat_quoted(path: &std::path::Path) -> String {
    format!("\"{}\"", path.display().to_string().replace('%', "%%"))
}

/// A path as one POSIX shell word: single-quoted, with each `'` closed,
/// escaped and reopened. Nothing inside single quotes is special, so `$`,
/// a backtick, `"`, `\\` and `!` all reach the solver as written.
fn sh_quoted(path: &std::path::Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', "'\\''"))
}

/// `"NAME=<path>"` for a batch `set`: the quoted-assignment form, which keeps
/// the whole assignment literal and leaves no quotes in the value.
fn bat_quoted_assign(name: &str, path: &std::path::Path) -> String {
    format!("\"{name}={}\"", path.display().to_string().replace('%', "%%"))
}

/// Produce the body of the solver-launcher script.
///
/// Caller persists the returned string to `<session_path>/<filename>`
/// (use `Platform::script_filename`) and `chmod 0o755` on Unix.
pub fn shell_command_script(
    session_path: &Path,
    output_path: &Path,
    proj_root: &Path,
    platform: Platform,
    solver_dir: &Path,
) -> String {
    match platform {
        Platform::Windows => {
            // THE SOLVER IS THE CALLER'S TO NAME, AND USED TO BE GUESSED HERE.
            // This joined `<proj_root>/target/release`, which is right only
            // while CARGO_TARGET_DIR is unset. With it set, `frontend` loads
            // one directory's extension module and this script ran another
            // directory's solver, which is a SPLIT-BACKEND RUN that nothing
            // downstream reports: both binaries answer their own `--backend`
            // honestly and neither is asked about the other. `build.rs`
            // refuses to put two backends in one directory precisely so a
            // directory names exactly one, and this line defeated that.
            //
            // `solver_dir` is where the generating process loaded the cdylib
            // from, and the solver is its sibling on every layout: a dev tree
            // builds both into `target/<profile>`, and the Windows and macOS
            // bundles copy both into `target/release`.
            let program = solver_dir.join("ppf-contact-solver.exe");
            // libsimbackend_cuda.dll lives in two different paths:
            //   - dev tree: `<proj_root>/crates/ppf-cts-compute/cuda/build/lib`
            //   - bundle:   `<proj_root>/bin`
            // Cmd's PATH accepts both as semicolon-separated dirs, so
            // we set both. Whichever exists gets picked up; missing
            // dirs are tolerated by Windows. CUDA_PATH/bin is also
            // included for the cudart runtime.
            //
            // THE DEV PATH IS THE COMPUTE CRATE'S, and it must match
            // `build-win-native/build.bat`'s `LIB_DIR`, which is
            // `crates\ppf-cts-compute\cuda\build\lib`. It named the solver
            // crate's old tree until the backend moved, and nothing noticed
            // because the Windows solver did not LOAD the library at all: it
            // dispatched into its own host renderings, so a wrong PATH cost
            // nothing. Once the solver actually imported the DLL, the stale
            // value became an immediate `STATUS_DLL_NOT_FOUND` (exit
            // 0xC0000135) with no output, and every frontend-launched Windows
            // solve died at startup. A path that only matters once something
            // else is fixed is exactly the kind that rots unnoticed.
            let [lib_dev, lib_bundle] = windows_library_dirs(proj_root);
            // EVERY PATH IS A QUOTED LITERAL, assignments included. A bare
            // `set FOO=C:\Sim & FX\...` ends at the `&` and runs the rest as
            // a command, and a `)` inside the `if` block below closes the
            // block early once `%SOLVER_PATH%` expands to
            // `C:\Program Files (x86)\...`. `set "FOO=..."` and quoted use
            // sites keep both literal, and `bat_quoted` doubles the `%` a
            // batch file would otherwise expand.
            format!(
                r#"@echo off
REM This file is UTF-8, and cmd reads each line in the console code page, so
REM the code page is set before the first line that carries a path.
chcp 65001 >nul
set {solver}
set {lib_dev}
set {lib_bundle}

REM CUDA_PATH should be set by start.bat or the environment
set "PATH=%LIB_PATH_DEV%;%LIB_PATH_BUNDLE%;%CUDA_PATH%\bin;%PATH%"

if not exist "%SOLVER_PATH%" (
    echo Error: Solver does not exist at "%SOLVER_PATH%" >&2
    exit /b 1
)

"%SOLVER_PATH%" --path {session} --output {output} %*
"#,
                solver = bat_quoted_assign("SOLVER_PATH", &program),
                lib_dev = bat_quoted_assign("LIB_PATH_DEV", &lib_dev),
                lib_bundle = bat_quoted_assign("LIB_PATH_BUNDLE", &lib_bundle),
                session = bat_quoted(session_path),
                output = bat_quoted(output_path),
            )
        }
        Platform::Unix => {
            let program = solver_dir.join("ppf-contact-solver");
            // A SELF-CONTAINED TREE KEEPS EVERY CACHE INSIDE ITSELF, and one
            // is written by the SOLVER process rather than the frontend,
            // under $HOME by default: the NVIDIA driver's compute cache,
            // which the driver creates at ~/.nv/ComputeCache when CUDA
            // initializes unless CUDA_CACHE_PATH names another directory.
            // Without this a distribution would write under the user's home
            // however it was started. Every solve runs through this script,
            // from the launcher and from a server the add-on spawns alike, so
            // this is where the tree's own cache directory is handed down. The
            // directory comes from the one resolver every other cache uses, and
            // a value the user exported is kept.
            let cache_exports = if crate::datamodel::app::is_selfcontained(proj_root) {
                let cache = crate::datamodel::app::default_cache_dir(proj_root, None);
                format!(
                    "[ -n \"${{CUDA_CACHE_PATH:-}}\" ] || CUDA_CACHE_PATH={}\nexport CUDA_CACHE_PATH\n",
                    sh_quoted(&cache.join("nv-compute-cache"))
                )
            } else {
                String::new()
            };
            // Every path is one single-quoted word (`sh_quoted`), so a
            // `$`, backtick or `"` in a folder name reaches the solver as
            // written instead of being expanded by bash.
            format!(
                r#"#!/bin/bash
SOLVER_PATH={program}
{cache_exports}
if [ ! -f "$SOLVER_PATH" ]; then
    echo "Error: Solver does not exist at $SOLVER_PATH" >&2
    exit 1
fi

"$SOLVER_PATH" --path {session} --output {output} "$@"
"#,
                program = sh_quoted(&program),
                session = sh_quoted(session_path),
                output = sh_quoted(output_path),
            )
        }
    }
}

/// Persist the solver-launcher script under `<session_path>/<filename>`,
/// chmod 0o755 on Unix, return the absolute path. Caller drives
/// `param.export(...)` separately through `param_export_to_disk`.
pub fn write_shell_command_script(
    session_path: &Path,
    output_path: &Path,
    proj_root: &Path,
    platform: Platform,
    solver_dir: &Path,
) -> std::io::Result<PathBuf> {
    // AN EMPTY SOLVER DIRECTORY IS REFUSED HERE RATHER THAN WRITTEN. It reached
    // this function once: `frontend.artifact_dir()` answered `None` on the path
    // where the cdylib was already registered, the caller passed "", and the
    // launcher went to disk with a bare `ppf-contact-solver` as its
    // `SOLVER_PATH`. The only symptom was the script's own existence check
    // failing at run time, which names a path it never prints, so the caller
    // learned nothing about where the empty string came from.
    if solver_dir.as_os_str().is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "the solver directory is empty: the caller could not say where its \
             own build is. `frontend.artifact_dir()` answers it from the \
             directory the cdylib was loaded from, and returns None only when \
             nothing is built.",
        ));
    }
    let body = shell_command_script(session_path, output_path, proj_root, platform, solver_dir);

    let dest = session_path.join(platform.script_filename());
    if let Some(parent) = dest.parent() {
        ppf_cts_disk::create_dir_all(parent)?;
    }
    ppf_cts_disk::write(&dest, body.as_bytes())?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if matches!(platform, Platform::Unix) {
            let mut perm = ppf_cts_disk::metadata(&dest)?.permissions();
            perm.set_mode(0o755);
            ppf_cts_disk::set_permissions(&dest, perm)?;
        }
    }
    Ok(dest)
}

/// The command that runs the launcher script, and the environment it needs
/// on top of the caller's own:
///     win: `cmd.exe ... /s /c ""%PPF_CTS_LAUNCHER%" --load {load}"`, to be run
///          without a shell
///     unix: `bash '{cmd_path}' --load {load}`, to be run by the shell
///
/// On Windows the path goes through the environment: cmd expands a `%NAME%` in
/// its command line even inside quotes, so a folder named like `%TEMP%` there
/// names another one. A variable is expanded once, and `/s` keeps the quotes
/// around it. The server launches the script the same way. On Unix the path
/// is one single-quoted word, so a `$`, backtick or `"` in a folder name is not
/// expanded.
pub fn solver_subprocess_command(
    cmd_path: &Path,
    load: i64,
    platform: Platform,
) -> (String, Vec<(&'static str, String)>) {
    match platform {
        Platform::Windows => (
            format!(
                r#"cmd.exe /e:ON /v:OFF /d /s /c ""%{LAUNCHER_ENV}%" --load {load}""#
            ),
            vec![(LAUNCHER_ENV, cmd_path.display().to_string())],
        ),
        Platform::Unix => (
            format!("bash {} --load {}", sh_quoted(cmd_path), load),
            Vec::new(),
        ),
    }
}

/// The argument list of the ffmpeg run that makes the video, to be run without
/// a shell: each path is one argument and nothing in it is expanded.
pub fn ffmpeg_video_command(ffmpeg_path: &Path, ext: &str, vid_name: &str) -> Vec<String> {
    let ffmpeg = ffmpeg_path.display().to_string();
    let frames = format!("frame_%d.{ext}.png");
    [
        ffmpeg.as_str(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-r",
        "60",
        "-i",
        &frames,
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        vid_name,
    ]
    .map(String::from)
    .to_vec()
}
