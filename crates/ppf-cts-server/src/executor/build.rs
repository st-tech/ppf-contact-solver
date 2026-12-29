// File: crates/ppf-cts-server/src/executor/build.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Build pipeline plumbing for `DoSpawnBuild`. The build runs in a
// Python subprocess (`frontend/build_worker.py`). The Rust side
// spawns the worker, parses line-oriented progress + error markers
// from its stdout, and forwards a SIGTERM on cooperative cancel.

use ppf_cts_disk::PathExt as _;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

use ppf_cts_core::cancel::CancelHandle;
use ppf_cts_core::events::Event;

use super::{dispatch_re_entrant, dispatch_re_entrant_on_root};
use crate::engine::ServerEngine;

/// Worker stderr lines retained for the failure message. Only used when
/// the worker produced no `ERROR` line of its own (a native crash, where
/// `faulthandler`'s dump on stderr is the whole diagnostic).
const STDERR_TAIL_LINES: usize = 32;

/// Lines retained from a native-crash dump, counted from its banner. A
/// fixed-size tail is the wrong shape for this payload: the dump carries
/// one section per thread, so a worker with a thread pool overruns
/// `STDERR_TAIL_LINES` and the banner and first frames, the part that
/// names the fault, are exactly what gets evicted. Latching at the banner
/// keeps the head of the dump however it ends, including when it ends
/// mid-line because the interpreter faulted again on its way out.
const CRASH_DUMP_MAX_LINES: usize = 256;

/// Banners a hosted interpreter writes when it dies without raising:
/// `faulthandler` emits the first on POSIX and the second on Windows.
const CRASH_BANNERS: [&str; 2] = ["Fatal Python error", "Windows fatal exception"];

/// How long the stderr drain is joined for once the worker has exited.
/// The join orders the drain's last lines before the tail is read; the
/// bound covers a descendant that inherited the pipe and outlives the
/// worker, which leaves the drain with no EOF to wait for.
const STDERR_DRAIN_JOIN_TIMEOUT: Duration = Duration::from_secs(2);

/// How often the stdout drain checks whether the worker has exited.
const WORKER_EXIT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// How long the stdout drain keeps reading after the worker has exited
/// and the stream has gone quiet.
///
/// Everything the worker wrote is in the pipe by the time it exits, so
/// this bounds how long a descendant holding the same write end can keep
/// the drain waiting. It is measured from the last byte read, not from
/// the exit, so a worker still flushing is never cut off mid-report.
const POST_EXIT_DRAIN_GRACE: Duration = Duration::from_millis(500);

/// How long a worker asked to stop by a cancel may go on before the build's
/// status says it has not stopped, naming its pid. The worker is not killed
/// (see `run_build_pipeline`): the hang is shown instead of left silent, the
/// build sitting in BUILDING with nothing to say why a Delete or an upload
/// is refused.
/// Short under test, where a worker made to ignore its cancel waits it out.
const CANCEL_STOP_GRACE: Duration =
    if cfg!(test) { Duration::from_millis(300) } else { Duration::from_secs(30) };

/// Cap on the `ERRORDETAIL` traceback appended to a failure reason. The
/// reason is re-serialized into every status response, so the server
/// bounds it in bytes; the worker separately bounds it in lines for
/// legibility. Different quantities, so neither constant crosses the
/// language boundary.
pub(super) const MAX_ERROR_DETAIL_BYTES: usize = 8192;

/// How long a build waits for a terminated solver to release its lock.
const LIVE_RUN_GRACE: Duration = Duration::from_secs(3);

/// Why a build of `root`'s session is refused, when a solver still holds its
/// liveness lock after [`LIVE_RUN_GRACE`]: a run in progress, or one that
/// has ended (a crash the state reports) and is still exiting.
async fn run_holds_project(root: &str) -> Option<String> {
    let out = ppf_cts_formats::files::session_output_dir(Path::new(root));
    let deadline = tokio::time::Instant::now() + LIVE_RUN_GRACE;
    loop {
        let refusal = ppf_cts_formats::status::build_refusal(&out)?;
        if tokio::time::Instant::now() >= deadline {
            return Some(refusal);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Spawn the build task and install a cancel handle on the engine.
/// The body runs the build in a Python subprocess
/// (`frontend/build_worker.py`) via `run_build_pipeline` ->
/// `drive_build_worker`, translating the worker's stdout
/// PROGRESS/META/ERROR markers into `BuildProgress`/`BuildMetadata`/
/// `BuildFailed` events and forwarding a SIGTERM on cooperative cancel.
pub(super) fn spawn_build_task(engine: &ServerEngine, preserve_output: bool) {
    let (cancel, ticket) = engine.install_build_cancel();
    let supervisor = engine.clone();
    let engine = engine.clone();

    let task = tokio::spawn(async move {
        // Clear any sidecar left by a previous build so a later failure
        // that produces no structured violations (e.g. a tetwild crash)
        // can't inherit stale geometry. `root` is the project dir the
        // worker also writes `build_violations.json` to. We snapshot
        // name/root once here and thread the same values into the
        // pipeline so the sidecar clear/read and the worker's write
        // cannot disagree if the project context flips mid-build.
        let (name, root) = {
            let s = engine.state();
            (s.name, s.root)
        };
        // A run of this project the monitor has not adopted yet (started
        // outside the server a moment ago) holds its session's liveness
        // lock. The state cannot refuse the build, having not seen the run,
        // so the build refuses here, before it clears the run's status
        // record and rewrites the app the solver is running. A kill sends
        // SIGTERM without waiting, so a solver just terminated may still
        // hold the lock while it writes its record: the lock gets a short
        // grace to free before the build reads it as a live run. So may a
        // crashed solver, its crash already reported (an Update Params right
        // after it): the refusal then says that run has ended and is exiting.
        let refusal = if root.is_empty() { None } else { run_holds_project(&root).await };
        if let Some(refusal) = refusal {
            let exiting_run = refusal == ppf_cts_formats::status::EXITING_RUN_REFUSAL;
            let error = refusal.to_string();
            dispatch_re_entrant(
                &engine,
                Event::BuildFailed { error, violations: vec![], exiting_run },
            )
            .await;
            engine.clear_cancel_handle(ticket);
            return;
        }
        // A sidecar or marker that cannot be removed refuses the build: left,
        // it would be read as the record of this build.
        let cleared = clear_earlier_build(&root);
        if let Err(e) = cleared {
            let error = format!("the earlier build's records could not be removed: {e}; the build was not started");
            dispatch_re_entrant(&engine, Event::BuildFailed { error, violations: vec![], exiting_run: false }).await;
            engine.clear_cancel_handle(ticket);
            return;
        }
        // Drop a prior run's status record so the post-rebuild status reads
        // READY/RESUMABLE, not the stale "Failed" a reconnect would
        // otherwise reconstruct from a previous run's status.cbor between
        // build-done and the next run. The next launch scrubs it again;
        // clearing here closes the build-done .. run window.
        if let Err(e) = clear_stale_status(&root) {
            // Left, the earlier run's record would be read as the state of
            // the project this build leaves: the build is refused.
            let error = format!("the earlier run's status record could not be removed: {e}; the build was not started");
            dispatch_re_entrant(&engine, Event::BuildFailed { error, violations: vec![], exiting_run: false }).await;
            engine.clear_cancel_handle(ticket);
            return;
        }

        let result =
            run_build_pipeline(&engine, cancel.clone(), &name, &root, preserve_output).await;

        // Re-entrant dispatch routes through whichever executor the
        // engine was attached to (`ServerEngine::attach_executor`),
        // falling back to a fresh `DefaultExecutor` for tests that
        // drive the build pipeline in isolation.
        match result {
            // A worker that exits 0 has written the marker the build is the
            // proof of: with none (it left before `make()` finished) the
            // state would read Built beside no app.
            BuildOutcome::Completed if !ppf_cts_disk::exists(build_marker(Path::new(&root))) => {
                let error = discard_build(
                    &root,
                    "the build worker exited without error but wrote no build marker".to_string(),
                );
                dispatch_re_entrant(&engine, Event::BuildFailed { error, violations: vec![], exiting_run: false }).await;
            }
            BuildOutcome::Completed => match read_build_exemptions(&root) {
                Ok(exemptions) => {
                    dispatch_re_entrant(&engine, Event::BuildCompleted { exemptions }).await;
                }
                // The build's record of what it exempted cannot be read: the
                // build is not reported as complete beside a record that
                // reads as none.
                Err(e) => {
                    let error = format!("the build finished but its exemptions record is unusable: {e}");
                    let error = discard_build(&root, error);
                    dispatch_re_entrant(&engine, Event::BuildFailed { error, violations: vec![], exiting_run: false }).await;
                }
            },
            BuildOutcome::Cancelled => {
                log::info!(target: "ppf::build", "[BUILD] cancelled by user");
                // The worker may have written the marker before the cancel
                // reached it.
                let left = discard_build(&root, String::new());
                dispatch_re_entrant(&engine, Event::BuildCancelledEvent).await;
                // On this project only: once the cancel is taken the project
                // is no longer busy, and another connection may select
                // another meanwhile, whose state this error is not about.
                if !left.is_empty() {
                    log::error!(target: "ppf::build", "[BUILD] {name}: {left}");
                    dispatch_re_entrant_on_root(&engine, Event::ErrorOccurred { error: left }, &root).await;
                }
            }
            BuildOutcome::Failed(error) => {
                // The worker persists ValidationError's structured
                // geometry to a sidecar; pull it in so the add-on can
                // highlight the offending faces in the viewport.
                let (error, violations) = match read_build_violations(&root) {
                    Ok(violations) => (error, violations),
                    Err(e) => (format!("{error}; the build's violations record is unusable: {e}"), vec![]),
                };
                let error = discard_build(&root, error);
                dispatch_re_entrant(&engine, Event::BuildFailed { error, violations, exiting_run: false }).await;
            }
            BuildOutcome::AlreadyDispatched => {
                // Pipeline body owns the terminal dispatch (e.g.
                // GpuCheckFailed). No further event from us.
            }
        }

        engine.clear_cancel_handle(ticket);
    });
    supervise_build(supervisor, ticket, task);
}

/// Watch the build task: one that panics gives no verdict, and the project
/// stayed Building for good, refusing every later Build, Delete and upload.
/// Its end is reported as the build failing, with the panic's message.
fn supervise_build(engine: ServerEngine, ticket: u64, task: tokio::task::JoinHandle<()>) {
    tokio::spawn(async move {
        let Err(e) = task.await else {
            return;
        };
        let why = if e.is_panic() {
            let panic = e.into_panic();
            if let Some(text) = panic.downcast_ref::<String>() {
                format!("it panicked: {text}")
            } else if let Some(text) = panic.downcast_ref::<&str>() {
                format!("it panicked: {text}")
            } else {
                "it panicked, with a payload that is not text".to_string()
            }
        } else {
            "it was cancelled".to_string()
        };
        let error = format!("The build stopped without a verdict ({why}); build again.");
        log::error!(target: "ppf::build", "{error}");
        dispatch_re_entrant(&engine, Event::BuildFailed { error, violations: vec![], exiting_run: false })
            .await;
        engine.clear_cancel_handle(ticket);
    });
}

/// The sidecar the build worker writes on a SUCCESSFUL build when Allow
/// Existing Intersections exempted the pairs the scene starts tangled with.
/// Same record shape as `build_violations.json`, under the key `exemptions`.
pub(crate) const BUILD_EXEMPTIONS: &str = "build_exemptions.json";

/// Remove what the build before this one left at `root`, the marker FIRST.
/// The marker is what reads the project as built: removed last, a record
/// that failed to go (and the marker with it, or after it) left a project
/// still read as Built (by a restarted server, or a selection from another
/// project) with the sidecars of its build already gone, so its scene summary
/// and exemptions read as empty. Marker first, a failure leaves the project
/// unbuilt, as the refused build says, and a sidecar left over is not read:
/// the answers take them only of a built project.
fn clear_earlier_build(root: &str) -> std::io::Result<()> {
    // Until this build completes the project is not built, as the state
    // reports it from now on, so a selection of it from another project (or
    // by a restarted server) does not read back the build this one is
    // replacing.
    if !root.is_empty() {
        clear_file(&build_marker(Path::new(root)))?;
    }
    clear_build_violations(root)?;
    // Allow Existing Intersections' record of what a build exempted: a build
    // that exempts nothing writes no file, so a stale one would draw a
    // previous build's tangle over this one.
    clear_sidecar(root, BUILD_EXEMPTIONS)?;
    // And the previous build's scene summary, which this build writes anew as
    // it ends.
    clear_sidecar(root, ppf_cts_formats::files::SCENE_INFO_JSON)
}

/// Remove a stale `<root>/build_violations.json` before a build runs so
/// a later failure that produces no structured violations can't inherit
/// the geometry from a previous self-intersection failure.
fn clear_build_violations(root: &str) -> std::io::Result<()> {
    clear_sidecar(root, "build_violations.json")
}

/// What a successful build leaves at `root` (`BlenderApp.make()` writes it
/// last): a selection of the project reads the project as built while it is
/// there (`wire::reconcile_project_from_disk`). The upload that replaces the
/// payload it was made from removes it (`Staged::supersede_build`), and so
/// does the next build as it begins.
pub(crate) fn build_marker(root: &Path) -> PathBuf {
    ppf_cts_core::datamodel::decoder::app_state_persist_paths(root).final_path
}

/// Remove one of the build worker's sidecars from `<root>`; one that is not
/// there needs nothing done.
fn clear_sidecar(root: &str, file: &str) -> std::io::Result<()> {
    if root.is_empty() {
        return Ok(());
    }
    clear_file(&Path::new(root).join(file))
}

/// Remove the marker of a build that did not complete. The worker writes it
/// before it ends, and left in place a later selection of the project (or a
/// restarted server) reads this build back as done. Returns `error`, with the
/// removal's own failure added to it.
fn discard_build(root: &str, error: String) -> String {
    if root.is_empty() {
        return error;
    }
    match clear_file(&build_marker(Path::new(root))) {
        Ok(()) => error,
        Err(e) => {
            let left = format!("the unfinished build's marker could not be removed: {e}");
            if error.is_empty() {
                left
            } else {
                format!("{error}; {left}")
            }
        }
    }
}

/// Remove `path`: its absence needs nothing done, any other failure is the
/// error.
fn clear_file(path: &Path) -> std::io::Result<()> {
    match ppf_cts_disk::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))
        }
        _ => Ok(()),
    }
}

/// Remove stale status markers (`status.cbor`, `terminate_request`) before a
/// build runs so a clean
/// rebuild doesn't leave a reconnect reconstructing `Solver::Failed` from
/// a previous run's status record. A marker that is not there needs nothing
/// done; one that cannot be removed is an error, and the build is refused.
fn clear_stale_status(root: &str) -> std::io::Result<()> {
    if root.is_empty() {
        return Ok(());
    }
    let out = ppf_cts_formats::files::session_output_dir(Path::new(root));
    for f in [
        ppf_cts_formats::files::STATUS_RECORD,
        ppf_cts_formats::files::TERMINATE_REQUEST,
    ] {
        match ppf_cts_disk::remove_file(out.join(f)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
    }
    Ok(())
}

/// Read the structured violation payload the worker wrote to
/// `<root>/build_violations.json` when scene validation failed. Mirrors
/// `monitor::read_intersection_violations`: the state machine carries
/// violations as `Vec<String>` (opaque payload), so each violation dict
/// is JSON-encoded into one entry; the response builder
/// (`response::shape::violations_to_json`) re-parses them into nested
/// JSON the add-on's overlay consumes. A build that failed without
/// structured violations wrote no file: empty. A file that cannot be read
/// or parsed is an error the caller reports.
fn read_build_violations(root: &str) -> Result<Vec<String>, String> {
    read_sidecar_records(root, "build_violations.json", "violations")
}

/// Read what Allow Existing Intersections exempted, from the sidecar a
/// successful build wrote; empty when it wrote none. Read on completion by the
/// build task, and on a re-select of a built project by
/// `wire::reconcile_project_from_disk`, so a reconnect keeps the overlay.
pub(crate) fn read_build_exemptions(root: &str) -> Result<Vec<String>, String> {
    read_sidecar_records(root, BUILD_EXEMPTIONS, "exemptions")
}

/// One sidecar's records under `key`, each re-encoded as a JSON string, the
/// opaque shape the state machine carries. No file is the modelled empty
/// answer; a file that cannot be read, is not JSON, or lacks its list of
/// records is an error.
fn read_sidecar_records(root: &str, file: &str, key: &str) -> Result<Vec<String>, String> {
    if root.is_empty() {
        return Ok(vec![]);
    }
    let path = Path::new(root).join(file);
    let body = match ppf_cts_disk::read_to_string(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let parsed: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("malformed {}: {e}", path.display()))?;
    let items = parsed
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{} has no `{key}` list", path.display()))?;
    Ok(items.iter().map(|rec| rec.to_string()).collect())
}

pub(super) enum BuildOutcome {
    Completed,
    Cancelled,
    /// Decoder / tetrahedralize / FixedScene errors surface here
    /// after the worker prints `ERROR <msg>` and exits non-zero, or
    /// when we cannot launch the worker at all.
    Failed(String),
    /// The pipeline already dispatched a terminal event (e.g.
    /// `GpuCheckFailed`) and the caller must NOT dispatch another
    /// `BuildCompleted` / `BuildCancelledEvent` / `BuildFailed`.
    AlreadyDispatched,
}

/// Runs a blocking `step` off the runtime's worker threads, or returns `None`
/// as soon as the build is cancelled. The GPU check runs a vendor tool that can
/// take seconds, before there is any worker process a Cancel could signal.
/// The abandoned step finishes by itself and its answer is dropped.
async fn unless_cancelled<T: Send + 'static>(
    cancel: &CancelHandle,
    step: impl FnOnce() -> T + Send + 'static,
) -> Option<Result<T, tokio::task::JoinError>> {
    tokio::select! {
        biased;
        _ = cancel.token().cancelled() => None,
        done = tokio::task::spawn_blocking(step) => Some(done),
    }
}

/// The notice that the build worker has not stopped [`CANCEL_STOP_GRACE`]
/// after its cancel: made, and logged, the first time it is due, then the
/// same text every time after. None while no cancel is overdue.
fn hang_notice_due(
    cancel_sent_at: Option<std::time::Instant>,
    child: &Child,
    name: &str,
    notice: &mut Option<String>,
) -> Option<String> {
    if notice.is_none() && cancel_sent_at.is_some_and(|at| at.elapsed() >= CANCEL_STOP_GRACE) {
        let pid = child.id().map_or_else(|| "?".to_string(), |p| p.to_string());
        let text = format!(
            "Cancelling: the build worker (pid {pid}) has not stopped {}s \
             after it was asked to. End that process to free the project.",
            CANCEL_STOP_GRACE.as_secs_f32()
        );
        log::warn!(target: "ppf::build", "[BUILD] {name}: {text}");
        *notice = Some(text);
    }
    notice.clone()
}

/// Run the build pipeline in a Python subprocess.
///
/// Cancel signaling: on Unix the worker installs a SIGTERM handler
/// that translates the signal into `KeyboardInterrupt`, so SIGTERM is
/// the cooperative path. On Windows there is no SIGTERM; we route
/// through `Child::start_kill` (TerminateProcess), which the worker
/// cannot intercept but does cause it to exit (sufficient for
/// `BuildOutcome::Cancelled`). We never escalate to SIGKILL
/// automatically on Unix: a stuck worker is better surfaced as a hung
/// build than as silent data corruption from a half-released GPU
/// buffer. Operators who need to force-kill can do so manually with
/// the worker pid logged at spawn time.
async fn run_build_pipeline(
    engine: &ServerEngine,
    cancel: CancelHandle,
    name: &str,
    root: &str,
    preserve_output: bool,
) -> BuildOutcome {
    // Whether this build needs a GPU at all is `check_gpu`'s own question,
    // answered per backend in `ppf-cts-core::utils`, so the check runs
    // unconditionally here and the backend that cannot use a GPU says so
    // there rather than being skipped by a feature flag at the call site.
    let Some(checked) = unless_cancelled(&cancel, ppf_cts_core::utils::check_gpu).await else {
        return BuildOutcome::Cancelled;
    };
    let checked = match checked {
        Ok(checked) => checked,
        Err(e) => return BuildOutcome::Failed(format!("the GPU check did not finish: {e}")),
    };
    if let Err(e) = checked {
        // GPU check failure is its own event in transitions.
        dispatch_re_entrant(
            engine,
            Event::GpuCheckFailed {
                error: e.to_string(),
            },
        )
        .await;
        // GpuCheckFailed already moved state to Failed; we must NOT
        // dispatch a follow-up BuildCancelledEvent / BuildFailed,
        // both of which would clobber the Failed terminal state.
        return BuildOutcome::AlreadyDispatched;
    }

    if name.is_empty() || root.is_empty() {
        return BuildOutcome::Failed(
            "no project context: name/root must be set before BuildRequested".into(),
        );
    }

    let worker = match locate_build_worker() {
        Some(p) => p,
        None => {
            return BuildOutcome::Failed(
                "build worker script not found (set PPF_CTS_BUILD_WORKER or install frontend/build_worker.py)"
                    .into(),
            );
        }
    };
    let (python, source) = match python_executable() {
        Ok(found) => found,
        Err(reason) => return BuildOutcome::Failed(reason),
    };
    let outcome =
        drive_build_worker(engine, cancel, &python, &worker, name, root, preserve_output).await;
    // Rewrite a bare missing-dependency failure into an actionable
    // message about the interpreter / venv before it surfaces to the user.
    if let BuildOutcome::Failed(reason) = outcome {
        return BuildOutcome::Failed(enrich_build_failure(reason, &python, source));
    }
    outcome
}

/// Spawn the worker process and translate its stdout protocol into
/// engine events. Factored out of `run_build_pipeline` so unit tests
/// can drive a mock worker without going through the GPU check.
/// Kill the worker, for a build that ends without its exit: a worker left
/// running beside a state that has moved on would write the project's files
/// under the next build. Empty when it was told to stop, else why it was not.
fn stop_worker_note(child: &mut Child) -> String {
    match child.start_kill() {
        Ok(()) => String::new(),
        Err(k) => format!("; the worker could not be stopped: {k}"),
    }
}

pub(super) async fn drive_build_worker(
    engine: &ServerEngine,
    cancel: CancelHandle,
    python: &Path,
    worker: &Path,
    name: &str,
    root: &str,
    preserve_output: bool,
) -> BuildOutcome {
    let mut cmd = Command::new(python);
    cmd.arg(worker)
        .arg(name)
        .arg(root)
        // A pipe this server holds and never writes: the worker ends when it
        // closes, which the system does when the server dies however it dies
        // (the worker is in a process group of its own, and outlived a
        // killed server, building into the project the next server read as
        // unbuilt). `child` keeps it open until the worker is waited on.
        .stdin(Stdio::piped())
        .env("PPF_BUILD_SERVER_PIPE", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // Line-buffer Python so PROGRESS lines arrive promptly.
        .env("PYTHONUNBUFFERED", "1")
        // Pin the worker's stdio to UTF-8. The worker reconfigures its
        // streams at import as well; this applies before the interpreter
        // starts, so it also covers an import-time failure that raises
        // before that runs. Without it, Windows follows the console code
        // page and a non-ASCII object name or path makes the report raise
        // `UnicodeEncodeError` inside its own handler, costing us the
        // whole error line.
        .env("PYTHONIOENCODING", "utf-8");
    // Append `--preserve-output` after the positional `<name> <root>`
    // so it lands at worker argv[3] (parsed from argv[3:]) without
    // shifting the name/root positions the worker reads as argv[1]/[2].
    // This keeps `session/output/` checkpoints in place for a resume.
    if preserve_output {
        cmd.arg("--preserve-output");
    }
    // ``frontend`` lives one directory above ``build_worker.py``;
    // exposing that on PYTHONPATH lets the worker import it
    // regardless of the server's cwd (the test rig runs the server
    // from a per-worker temp dir, where ``import frontend`` would
    // otherwise raise ``ModuleNotFoundError``).
    if let Some(repo_root) = worker.parent().and_then(|p| p.parent()) {
        let existing = std::env::var_os("PYTHONPATH");
        let new_path = match existing {
            Some(prev) if !prev.is_empty() => {
                let sep = if cfg!(target_os = "windows") { ";" } else { ":" };
                let mut combined = repo_root.as_os_str().to_owned();
                combined.push(sep);
                combined.push(&prev);
                combined
            }
            _ => repo_root.as_os_str().to_owned(),
        };
        cmd.env("PYTHONPATH", new_path);
    }
    // Detach from the server's process group so a Ctrl-C on the
    // server doesn't blow away an in-flight build (the server's own
    // shutdown path issues SIGTERM through `cancel`).
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    log::info!(
        target: "ppf::build",
        "[BUILD] {name}: spawning {} {} {} {}",
        python.display(),
        worker.display(),
        name,
        root,
    );
    let mut child: Child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return BuildOutcome::Failed(format!(
                "failed to spawn build worker ({}): {}",
                python.display(),
                e
            ));
        }
    };

    let stdout = match child.stdout.take() {
        Some(s) => s,
        None => {
            let stopped = stop_worker_note(&mut child);
            return BuildOutcome::Failed(format!("worker stdout not captured{stopped}"));
        }
    };
    let stderr = child.stderr.take();

    // Drain stderr in a side task so a chatty worker can't deadlock
    // by filling the kernel pipe buffer. We forward each line to the
    // server log under [BUILD] so operators can correlate failures, and
    // keep the last `STDERR_TAIL_LINES` for a failure that reaches us
    // with no `ERROR` line to explain it.
    let stderr_tail = Arc::new(Mutex::new(VecDeque::<String>::new()));
    // Separate from the tail on purpose: the tail answers "what was the
    // worker saying when it died", the dump answers "where did it die",
    // and only the second survives being truncated from the front.
    let crash_dump = Arc::new(Mutex::new(Vec::<String>::new()));
    // Why the drain did not see the whole of stderr (a read that failed, a
    // join that ran out of time), so a failure report that quotes the tail
    // says it is not complete.
    let drain_issue = Arc::new(Mutex::new(None::<String>));
    let stderr_task = stderr.map(|err| {
        let name = name.to_string();
        let tail = stderr_tail.clone();
        let dump = crash_dump.clone();
        let issue = drain_issue.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::new(err);
            let mut buf: Vec<u8> = Vec::new();
            loop {
                buf.clear();
                // `read_until` rather than `lines()`: `lines()` yields an
                // error on the first non-UTF-8 byte and the drain would
                // end there, dropping every later line including the
                // faulthandler dump a native crash writes on its way out.
                match reader.read_until(b'\n', &mut buf).await {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(e) => {
                        log::warn!(
                            target: "ppf::build",
                            "[BUILD] {name}: stderr read error: {e}",
                        );
                        *issue.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(format!("reading it failed: {e}"));
                        break;
                    }
                }
                let line = String::from_utf8_lossy(&buf)
                    .trim_end_matches('\n')
                    .trim_end_matches('\r')
                    .to_string();
                log::warn!(target: "ppf::build", "[BUILD stderr] {name}: {line}");
                {
                    let mut held = dump.lock().unwrap_or_else(|e| e.into_inner());
                    if held.is_empty() {
                        if CRASH_BANNERS.iter().any(|b| line.contains(b)) {
                            held.push(line.clone());
                        }
                    } else if held.len() < CRASH_DUMP_MAX_LINES {
                        held.push(line.clone());
                    }
                }
                let mut kept = tail.lock().unwrap_or_else(|e| e.into_inner());
                if kept.len() == STDERR_TAIL_LINES {
                    kept.pop_front();
                }
                kept.push_back(line);
            }
        })
    });

    let mut reader = BufReader::new(stdout);
    // `read_until` rather than `lines()`, for the same reason the stderr
    // drain gives, and the stakes are higher on this stream: `lines()`
    // yields an error on the first non-UTF-8 byte and the drain ends
    // there, so a library writing straight to fd 1 in the console code
    // page (cp932 on a Japanese Windows install) costs the worker its
    // whole report and not just the bytes it wrote. `from_utf8_lossy`
    // spends one garbled line instead.
    //
    // The buffer outlives an iteration on purpose: the cancel branch can
    // drop a half-finished `read_until`, which leaves the bytes it already
    // took in the buffer, and the next call then appends the rest of that
    // same line rather than losing its head.
    let mut line_buf: Vec<u8> = Vec::new();
    let mut error_reason: Option<String> = None;
    let mut error_detail: Vec<String> = Vec::new();
    let mut error_detail_bytes: usize = 0;
    let mut last_stage: Option<String> = None;
    let mut sigterm_sent = false;
    // When the cancel was signalled, and whether the worker's not stopping
    // since has been told; the last progress, which that telling keeps.
    let mut cancel_sent_at: Option<std::time::Instant> = None;
    // The notice that the worker has not stopped after its cancel: once
    // told, it stays the build's text, or the worker's next PROGRESS line
    // replaced it and the build sat in BUILDING with no word of why.
    let mut hang_notice: Option<String> = None;
    let mut last_progress = 0.0;
    // EOF on this pipe means every process holding its write end has
    // closed it, which is not the same question as whether the worker
    // has exited: a descendant that inherited stdout holds it open, and
    // the drain then waits on a process nobody is supervising. So the
    // worker's own exit is observed separately, and the read that
    // follows it is bounded.
    let mut worker_exit: Option<std::process::ExitStatus> = None;
    let mut quiet_polls_after_exit: u32 = 0;
    let post_exit_quiet_polls =
        (POST_EXIT_DRAIN_GRACE.as_millis() / WORKER_EXIT_POLL_INTERVAL.as_millis()) as u32;

    loop {
        tokio::select! {
            biased;
            _ = cancel.token().cancelled(), if !sigterm_sent => {
                let pid = child.id();
                log::info!(
                    target: "ppf::build",
                    "[BUILD] {name}: cancel observed; signaling worker pid={pid:?}",
                );
                if let Err(reason) = send_cancel_signal(&mut child).await {
                    // A worker already seen to have exited has nothing to
                    // deliver the cancel to: the build ends cancelled below,
                    // as it does for a cancel that lands after the drain.
                    if worker_exit.is_none() {
                        let stopped = stop_worker_note(&mut child);
                        return BuildOutcome::Failed(format!(
                            "the cancel could not be delivered to the build worker: {reason}{stopped}"
                        ));
                    }
                }
                sigterm_sent = true;
                cancel_sent_at = Some(std::time::Instant::now());
                // Don't return yet: keep draining stdout so the
                // worker has a chance to flush a final ERROR line
                // and exit code 130 cleanly.
            }
            read = reader.read_until(b'\n', &mut line_buf) => {
                if let Err(e) = read {
                    // Markers the worker wrote are lost: its exit status
                    // alone cannot say the build is complete.
                    let stopped = stop_worker_note(&mut child);
                    return BuildOutcome::Failed(format!(
                        "reading the build worker's output failed: {e}{stopped}"
                    ));
                }
                // `read_until` hands back whatever it holds when the stream
                // ends without a delimiter, so an unterminated final line
                // still arrives. An empty buffer is therefore EOF with
                // nothing left to deliver, and the byte count is not the
                // test: a call that reads zero bytes still owes us a line
                // the cancel branch interrupted.
                if line_buf.is_empty() {
                    break; // every holder of the write end closed it
                }
                quiet_polls_after_exit = 0;
                let text = String::from_utf8_lossy(&line_buf)
                    .trim_end_matches('\n')
                    .trim_end_matches('\r')
                    .to_string();
                line_buf.clear();
                if let Some((progress, info)) = parse_progress_line(&text) {
                    // Remember what the worker was doing, so an exit
                    // that carries no ERROR line can still name the
                    // stage it died in.
                    if !info.is_empty() {
                        last_stage = Some(info.clone());
                    }
                    last_progress = progress;
                    let info = match hang_notice_due(cancel_sent_at, &child, name, &mut hang_notice) {
                        Some(notice) => notice,
                        None => info,
                    };
                    dispatch_re_entrant(
                        engine,
                        Event::BuildProgress { progress, info },
                    )
                    .await;
                } else if let Some(total_frames) = parse_meta_frames_line(&text) {
                    dispatch_re_entrant(
                        engine,
                        Event::BuildMetadata { total_frames },
                    )
                    .await;
                } else if let Some(msg) = parse_error_line(&text) {
                    // Last ERROR wins; the worker may print
                    // several before exiting. Real builds
                    // print a single line then exit non-zero.
                    // Detail lines follow their own headline, so a
                    // new headline discards the previous one's.
                    error_reason = Some(msg);
                    error_detail.clear();
                    error_detail_bytes = 0;
                } else if let Some(detail) = parse_error_detail_line(&text) {
                    if error_detail_bytes < MAX_ERROR_DETAIL_BYTES {
                        error_detail_bytes += detail.len();
                        error_detail.push(detail);
                        if error_detail_bytes >= MAX_ERROR_DETAIL_BYTES {
                            error_detail.push(format!(
                                "<error detail truncated at \
                                 {MAX_ERROR_DETAIL_BYTES} bytes; full \
                                 traceback in server.log>"
                            ));
                        }
                    }
                } else if !text.is_empty() {
                    log::debug!(target: "ppf::build", "[BUILD stdout] {name}: {text}");
                }
            }
            _ = tokio::time::sleep(WORKER_EXIT_POLL_INTERVAL) => {
                // Reached only while the stream is quiet, since the read
                // arm above is polled first and this loop is biased.
                if worker_exit.is_none() {
                    match child.try_wait() {
                        Ok(Some(status)) => worker_exit = Some(status),
                        Ok(None) => {
                            let first = hang_notice.is_none();
                            let due = hang_notice_due(cancel_sent_at, &child, name, &mut hang_notice);
                            if let Some(info) = due.filter(|_| first) {
                                dispatch_re_entrant(
                                    engine,
                                    Event::BuildProgress { progress: last_progress, info },
                                )
                                .await;
                            }
                        }
                        Err(e) => {
                            let stopped = stop_worker_note(&mut child);
                            return BuildOutcome::Failed(format!(
                                "could not poll the build worker's exit: {e}{stopped}"
                            ));
                        }
                    }
                } else {
                    quiet_polls_after_exit += 1;
                    if quiet_polls_after_exit >= post_exit_quiet_polls {
                        log::warn!(
                            target: "ppf::build",
                            "[BUILD] {name}: worker exited but its stdout is still \
                             held open after {}ms of silence, so a descendant \
                             inherited it; ending the drain",
                            POST_EXIT_DRAIN_GRACE.as_millis(),
                        );
                        break;
                    }
                }
            }
        }
    }

    // Wait for the exit
    // status so we can distinguish cancel (130) from crash (non-zero
    // without our SIGTERM) from clean completion (0).
    let status = match worker_exit {
        Some(s) => s,
        None => match child.wait().await {
            Ok(s) => s,
            Err(e) => return BuildOutcome::Failed(format!("worker wait failed: {e}")),
        },
    };
    // Join the drain so the tail read below cannot race the last lines
    // the worker wrote on its way out. Bounded, because the write end of
    // that pipe belongs to every process that inherited it and not to the
    // worker alone: a descendant the worker leaves behind holds it open,
    // the drain's `read_until` then has no EOF to reach, and an unbounded
    // join would strand the build in BUILDING with the cancel select loop
    // already exited, so cancel could not reach it either. Cancel on
    // Windows terminates the worker alone, which is one way to be left
    // with such a descendant. A timeout drops the handle, which detaches
    // the drain rather than aborting it, so its lines still reach the
    // server log; what the bound spends is their place in this failure's
    // stderr tail.
    if let Some(task) = stderr_task {
        match tokio::time::timeout(STDERR_DRAIN_JOIN_TIMEOUT, task).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                *drain_issue.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(format!("its reader stopped: {e}"));
            }
            Err(_) => {
                *drain_issue.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!(
                    "a process the worker left behind still holds it open after {}s",
                    STDERR_DRAIN_JOIN_TIMEOUT.as_secs()
                ));
            }
        }
    }

    if sigterm_sent || cancel.is_cancelled() {
        return BuildOutcome::Cancelled;
    }
    if status.success() {
        return BuildOutcome::Completed;
    }
    let had_error_line = error_reason.is_some();
    let mut reason = error_reason.unwrap_or_else(|| {
        let exit = match status.code() {
            Some(code) => format!("build worker exited with code {code}"),
            None => "build worker terminated by signal".to_string(),
        };
        match last_stage.as_deref().filter(|s| !s.is_empty()) {
            Some(stage) => format!("{exit} (last stage: {stage})"),
            None => exit,
        }
    });
    if !error_detail.is_empty() {
        reason.push('\n');
        reason.push_str(&error_detail.join("\n"));
    } else if !had_error_line {
        // No structured report at all, which is what a native crash looks
        // like: the interpreter dies without raising, so `faulthandler`'s
        // stderr dump is the only diagnostic. Gated on the no-ERROR case
        // deliberately: the tetrahedralizer's C++ chatter reaches stderr
        // unredirected on Windows, so an always-on tail would bury a real
        // message under it.
        // Prefer the latched dump when the worker left one: it starts at
        // the banner, so it names the fault even when the tail has rolled
        // past it. Fall back to the tail for a death that printed no
        // banner at all (a signal from outside, an abort in a library
        // that never reached the interpreter's handler).
        let dump = {
            let held = crash_dump.lock().unwrap_or_else(|e| e.into_inner());
            held.join("\n")
        };
        if !dump.is_empty() {
            reason.push_str(&format!(
                "\n--- Build Worker native crash (from the {} banner, up to {CRASH_DUMP_MAX_LINES} lines) ---\n{dump}",
                "faulthandler",
            ));
        }
        let issue = drain_issue.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(issue) = issue {
            reason.push_str(&format!("\n--- Build Worker stderr is incomplete: {issue} ---"));
        }
        let tail = {
            let kept = stderr_tail.lock().unwrap_or_else(|e| e.into_inner());
            kept.iter().cloned().collect::<Vec<_>>().join("\n")
        };
        if !tail.is_empty() {
            reason.push_str(&format!(
                "\n--- Build Worker stderr (last {STDERR_TAIL_LINES} lines) ---\n{tail}"
            ));
        }
    }
    BuildOutcome::Failed(reason)
}

/// Parse `PROGRESS percent=<float> info=<text>`. Returns `None` if
/// the line isn't a progress marker. Tolerates info strings that
/// contain `=` (we only split once on the percent boundary) and any
/// run of whitespace between fields.
fn parse_progress_line(line: &str) -> Option<(f64, String)> {
    let rest = line.strip_prefix("PROGRESS ")?.trim_start();
    let pct_rest = rest.strip_prefix("percent=")?;
    // Stop at the first whitespace; everything after is the info
    // payload (possibly empty, possibly with `info=` prefix).
    let split = pct_rest.find(char::is_whitespace);
    let (pct_str, after) = match split {
        Some(idx) => (&pct_rest[..idx], pct_rest[idx..].trim_start()),
        None => (pct_rest, ""),
    };
    let pct: f64 = pct_str.parse().ok()?;
    let info = after.strip_prefix("info=").unwrap_or(after).to_string();
    Some((pct.clamp(0.0, 1.0), info))
}

fn parse_error_line(line: &str) -> Option<String> {
    line.strip_prefix("ERROR ").map(|m| m.trim().to_string())
}

/// Parse `ERRORDETAIL <text>`: one traceback line belonging to the most
/// recent `ERROR`. Unlike `parse_error_line` this does NOT trim, because
/// the leading indentation is what makes a traceback readable and the
/// marker already delimits the payload. The two prefixes cannot collide:
/// `"ERROR "` requires a space where `ERRORDETAIL` has a `D`.
fn parse_error_detail_line(line: &str) -> Option<String> {
    line.strip_prefix("ERRORDETAIL ").map(|m| m.to_string())
}

/// Parse `META frames=<int>`. Returns the parsed count or `None` for
/// malformed / non-META lines. Negative values are rejected; the
/// response builder treats `total_frames <= 0` as "unknown".
fn parse_meta_frames_line(line: &str) -> Option<i32> {
    let rest = line.strip_prefix("META ")?.trim_start();
    let val_str = rest.strip_prefix("frames=")?.trim();
    let n: i32 = val_str.parse().ok()?;
    if n > 0 { Some(n) } else { None }
}

/// How `python_executable` picked the interpreter, kept so a build
/// failure can explain which Python ran and why it was chosen.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PythonSource {
    /// `PPF_CTS_BUILD_PYTHON` env override.
    Explicit,
    /// `VIRTUAL_ENV`'s interpreter (the addon launcher activates it).
    Venv,
    /// Bare `python3` / `python.exe` from PATH: neither the override nor
    /// `VIRTUAL_ENV` was set. The likely cause of a missing
    /// frontend dependency, since the project deps live in the venv.
    PathDefault,
}

impl PythonSource {
    fn describe(self) -> &'static str {
        match self {
            PythonSource::Explicit => "PPF_CTS_BUILD_PYTHON",
            PythonSource::Venv => "the active VIRTUAL_ENV",
            PythonSource::PathDefault => {
                "PATH (neither PPF_CTS_BUILD_PYTHON nor VIRTUAL_ENV was set)"
            }
        }
    }
}

/// Resolve the python interpreter the worker should run under, plus how
/// it was resolved (for diagnostics). Resolution order:
///   1. `PPF_CTS_BUILD_PYTHON` env var (explicit deployment/override;
///      honored first when non-empty).
///   2. `VIRTUAL_ENV`'s `bin/python` (Unix) or `Scripts/python.exe`
///      (Windows). The launcher script in
///      `blender_addon/core/effect_runner.py` activates the project
///      venv before exec'ing the Rust binary, so this keeps the worker
///      on the same interpreter the addon expects. A `VIRTUAL_ENV` that
///      is set but whose interpreter is missing is an ERROR naming it:
///      the launcher named an environment and it is broken, so running
///      some other interpreter would build against the wrong packages.
///   3. Only when neither selector is set (a server started by hand,
///      outside the launcher): the configured default `python3` /
///      `python.exe`, resolved by the OS through PATH.
pub(crate) fn python_executable() -> Result<(PathBuf, PythonSource), String> {
    resolve_python(
        std::env::var_os("PPF_CTS_BUILD_PYTHON"),
        std::env::var_os("VIRTUAL_ENV"),
    )
}

fn resolve_python(
    explicit: Option<std::ffi::OsString>,
    venv: Option<std::ffi::OsString>,
) -> Result<(PathBuf, PythonSource), String> {
    if let Some(p) = explicit.filter(|p| !p.is_empty()) {
        return Ok((PathBuf::from(p), PythonSource::Explicit));
    }
    if let Some(venv) = venv.filter(|v| !v.is_empty()) {
        #[cfg(target_os = "windows")]
        let candidate = PathBuf::from(&venv).join("Scripts").join("python.exe");
        #[cfg(not(target_os = "windows"))]
        let candidate = PathBuf::from(&venv).join("bin").join("python");
        if candidate.disk_exists() {
            return Ok((candidate, PythonSource::Venv));
        }
        return Err(format!(
            "VIRTUAL_ENV={} is set but its interpreter {} does not exist; repair or \
             unset that environment, or point PPF_CTS_BUILD_PYTHON at a Python",
            PathBuf::from(&venv).display(),
            candidate.display(),
        ));
    }
    #[cfg(target_os = "windows")]
    let default = PathBuf::from("python.exe");
    #[cfg(not(target_os = "windows"))]
    let default = PathBuf::from("python3");
    Ok((default, PythonSource::PathDefault))
}

/// Detect a Python import failure in a worker's error text.
fn is_missing_dependency_error(reason: &str) -> bool {
    reason.contains("ModuleNotFoundError")
        || reason.contains("No module named")
        || reason.contains("ImportError")
}

/// The part of a worker headline that identifies the failure: everything
/// before the first ` | `.
///
/// `build_worker.py` writes its headline as `<Type>: <message>` followed
/// by ` | `-separated context fields (`caused by ...`, the OS errno set,
/// the frontend frame, the stage, the interpreter). Only that first
/// segment names the exception the worker raised. `caused by` names a
/// SECOND exception, the root of the cause chain, and a
/// `ModuleNotFoundError` swallowed by an optional-dependency probe
/// (`try: import scipy` / `except ImportError:`) lands there whenever the
/// real failure is raised inside the handler.
///
/// A headline carrying no ` | ` comes from another producer (the usage
/// line, a `SystemExit` payload, a reason this file synthesized) and
/// identifies itself in full.
fn failure_identity(headline: &str) -> &str {
    match headline.split_once(" | ") {
        Some((identity, _)) => identity,
        None => headline,
    }
}

/// The package name out of `No module named 'x.y'`, or `None`.
///
/// The remedy below has to name something installable, and the import
/// name is what the worker reports. They coincide for every dependency
/// this project installs (`warmup.py`'s list is `pytetwild`, `tetgen`,
/// `scipy`, `psutil`, ... each spelled the same on PyPI), which is why
/// the remedy also names `warmup.py` itself: that list is authoritative
/// where a mechanically derived name is only a good guess.
///
/// A SUBMODULE YIELDS ITS TOP-LEVEL PACKAGE. `No module named
/// 'scipy.sparse'` is raised by an installed-but-partial scipy as well
/// as by an absent one, and `pip install scipy.sparse` is not a command;
/// the distribution is what a reader can act on either way.
fn missing_module_name(headline: &str) -> Option<String> {
    let rest = headline.split_once("No module named ")?.1;
    let mut chars = rest.chars();
    let quote = chars.next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let name: String = chars.take_while(|c| *c != quote).collect();
    let root = name.split('.').next().unwrap_or_default();
    if root.is_empty() {
        None
    } else {
        Some(root.to_string())
    }
}

/// Turn a cryptic `ModuleNotFoundError: No module named 'pythreejs'`
/// into an actionable message that names the interpreter, how it was
/// chosen, and what to do about it. Non-import failures pass through
/// unchanged.
///
/// THE REMEDY DEPENDS ON WHETHER THE INTERPRETER WAS CHOSEN OR FALLEN
/// BACK TO, and getting that wrong costs the reader the whole message.
/// `PathDefault` means no venv was in play, so the fix is to put the
/// build on the project venv and the message says how. `Explicit` and
/// `Venv` mean the build is ALREADY running the interpreter it was
/// pointed at, and telling that reader to point `PPF_CTS_BUILD_PYTHON`
/// at the venv is telling them to do what they have done: the message
/// then describes their situation correctly and prescribes a no-op,
/// which reads as the diagnosis being wrong about everything else too.
/// What is actually wrong there is the ENVIRONMENT, not the selection,
/// so the remedy installs the missing package into that interpreter.
///
/// Classification reads the first line's identity segment only
/// (`failure_identity`), which is the exception the worker raised.
/// Everything around it names some OTHER exception: the lines below the
/// headline are the traceback, which routinely mentions an unrelated
/// `ImportError` through the "During handling of the above exception"
/// chain, and the fields after the first ` | ` carry the root of that
/// chain by name. Matching over either would rewrite an unrelated failure
/// into venv boilerplate and state a confidently wrong diagnosis. The
/// whole headline and the traceback are both re-attached unchanged, so
/// narrowing the match costs the reader no context.
fn enrich_build_failure(reason: String, python: &Path, source: PythonSource) -> String {
    let (headline, detail) = match reason.split_once('\n') {
        Some((head, rest)) => (head, rest),
        None => (reason.as_str(), ""),
    };
    if !is_missing_dependency_error(failure_identity(headline)) {
        return reason;
    }
    let module = missing_module_name(headline);
    let remedy = match source {
        // Nothing selected this interpreter; it is whatever PATH had.
        // The project deps live in the venv, so the fix is to get the
        // build onto it.
        PythonSource::PathDefault => "The frontend deps (numpy, scipy, pytetwild, ...) live \
             in the ppf-cts venv, and this interpreter is not it: it came off PATH because \
             nothing named one. Point PPF_CTS_BUILD_PYTHON at that venv's interpreter (e.g. \
             <data-root>/venv/bin/python) or launch the server with the venv activated so \
             VIRTUAL_ENV is set, then rebuild."
            .to_string(),
        // The build is already on the interpreter it was pointed at.
        // Repointing it is a no-op; that interpreter is short a package.
        PythonSource::Explicit | PythonSource::Venv => {
            let install = match &module {
                Some(name) => format!(
                    "Install it there with `{} -m pip install {name}`. ",
                    python.display()
                ),
                None => String::new(),
            };
            format!(
                "That is the interpreter this build was pointed at, so repointing it is not the \
                 fix: the environment itself is short a package. {install}Or re-provision the \
                 whole dependency set, which is what warmup.py lists and installs \
                 (macOS: build-mac-native/warmup.sh, otherwise python3 warmup.py). If this is \
                 the WRONG environment rather than an incomplete one, point \
                 PPF_CTS_BUILD_PYTHON at the ppf-cts venv's interpreter instead."
            )
        }
    };
    let mut enriched = format!(
        "build worker's Python ({}, resolved from {}) is missing a required frontend \
         dependency: {headline}. {remedy}",
        python.display(),
        source.describe(),
    );
    if !detail.is_empty() {
        enriched.push('\n');
        enriched.push_str(detail);
    }
    enriched
}

/// Locate `frontend/build_worker.py`. Order:
///   1. `PPF_CTS_BUILD_WORKER` env var (deployment override).
///   2. `<cwd>/frontend/build_worker.py` (the launcher in
///      `blender_addon/core/effect_runner.py` cd's into the repo root
///      before exec).
///   3. Walk up from `current_exe()` looking for
///      `frontend/build_worker.py`.
///
/// We intentionally prefer the cwd path over `current_exe()`: the
/// release binary lives at `<repo>/target/release/ppf-cts-server`
/// where the ancestor walk also succeeds, but a developer running
/// from a separate worktree may have a different frontend they want
/// to test, and they'll be in that worktree's cwd, not the install
/// root.
pub(crate) fn locate_build_worker() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PPF_CTS_BUILD_WORKER") {
        let path = PathBuf::from(p);
        if path.disk_is_file() {
            return Some(path);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let p = cwd.join("frontend").join("build_worker.py");
        if p.disk_is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            let p = ancestor.join("frontend").join("build_worker.py");
            if p.disk_is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Which build this server's runs use: the cargo target directory the build
/// worker takes the solver from, and what that solver says it is.
///
/// THE SOLVER A RUN EXECUTES IS DECIDED BY THIS PROCESS'S ENVIRONMENT, NOT BY
/// WHERE THIS BINARY SITS. The build worker's `frontend` loads its cdylib out
/// of `CARGO_TARGET_DIR` when that is set and out of its own tree's `target`
/// otherwise, and `frontend.artifact_dir` names the solver beside that cdylib
/// in the session launcher. So an add-on that attaches to a server it did not
/// start has no way to learn which solver its runs will get unless the server
/// says, and it refuses one that is not the build its device selection names.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SolverBuild {
    /// Absolute target directory, or empty when the build worker cannot be
    /// located, in which case no run on this server can build at all.
    pub target_dir: String,
    /// What the solver in that directory printed for `--backend`, or empty
    /// when there is none or it could not be asked.
    ///
    /// ASKED OF THE BINARY, NOT READ OFF THE `.ppf-backend` MARKER. A bundler
    /// writes the marker, so it states what the bundler believed it copied;
    /// the binary states what it is.
    pub backend: String,
}

/// Resolve [`SolverBuild`] for this process, once, at startup.
///
/// An EMPTY `backend` means exactly one thing: there is no solver binary in
/// the target directory (nothing to ask). A solver that is there and cannot
/// be asked (it does not start, does not answer, exits non-zero, prints
/// nothing) is an `Err` naming the cause, and the server does not start.
pub fn solver_build() -> Result<SolverBuild, String> {
    let Some(worker) = locate_build_worker() else {
        return Ok(SolverBuild::default());
    };
    // `<tree>/frontend/build_worker.py`: the worker puts `<tree>` on the
    // interpreter's path, so that tree's `frontend` is the one that decides.
    let Some(tree) = worker.parent().and_then(Path::parent) else {
        return Err(format!("{} has no repository root", worker.display()));
    };
    let tree = if tree.is_absolute() {
        tree.to_path_buf()
    } else {
        match std::env::current_dir() {
            Ok(cwd) => cwd.join(tree),
            Err(e) => {
                return Err(format!(
                    "the working directory is unreadable, so {} cannot be made absolute: {e}",
                    tree.display()
                ))
            }
        }
    };
    let target = target_dir_for(&tree, std::env::var_os("CARGO_TARGET_DIR").as_deref());
    let asked = ask_solver_backend(&target, &tree).map_err(|reason| {
        format!(
            "could not ask the solver under {} which backend it is: {reason}",
            target.display()
        )
    })?;
    let backend = match asked {
        Some(backend) => backend,
        // No solver binary there: the documented empty answer.
        None => String::new(),
    };
    Ok(SolverBuild {
        target_dir: target.to_string_lossy().into_owned(),
        backend,
    })
}

/// The rule `frontend._target_dirs` applies, restated for the one caller that
/// cannot import it: `CARGO_TARGET_DIR` when it is set, relative to the tree
/// root when relative (as Cargo reads it), and the tree's own `target`
/// otherwise. The frontend searches ONLY that directory, so there is no
/// fallback here to mirror.
fn target_dir_for(tree: &Path, cargo_target_dir: Option<&std::ffi::OsStr>) -> PathBuf {
    match cargo_target_dir {
        Some(value) if !value.is_empty() => {
            let path = PathBuf::from(value);
            if path.is_absolute() {
                path
            } else {
                tree.join(path)
            }
        }
        _ => tree.join("target"),
    }
}

const SOLVER_EXE: &str = if cfg!(windows) {
    "ppf-contact-solver.exe"
} else {
    "ppf-contact-solver"
};

/// Ask the solver under *target_dir* which backend it links.
///
/// The profile order is `frontend._find_cdylib`'s, release before debug.
/// BOUNDED, because this runs before the server accepts a connection, and a
/// binary that does not exit would hold startup with it.
///
/// `Ok(None)` is the one defined empty answer: no solver binary exists in
/// either profile directory. Every other failure to ask is an `Err`.
fn ask_solver_backend(target_dir: &Path, tree: &Path) -> Result<Option<String>, String> {
    use std::io::Read;
    let Some(solver) = ["release", "debug"]
        .iter()
        .map(|profile| target_dir.join(profile).join(SOLVER_EXE))
        .find(|path| path.disk_is_file())
    else {
        return Ok(None);
    };
    let mut command = std::process::Command::new(&solver);
    command
        .arg("--backend")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    // THIS IS THE ONE PLACE THE SERVER RUNS THE SOLVER ITSELF; every solve
    // goes through the session launcher. On Windows the solver imports its
    // backend DLL and does not start without that DLL's directory on PATH,
    // which the launcher sets and a server's own PATH need not carry. So the
    // child gets the launcher's search order, `%LIB_PATH_DEV%;
    // %LIB_PATH_BUNDLE%;%CUDA_PATH%\bin;%PATH%`, from the same list.
    if cfg!(windows) {
        let mut search: Vec<PathBuf> =
            ppf_cts_core::datamodel::session::scripts::windows_library_dirs(tree).into();
        if let Some(cuda) = std::env::var_os("CUDA_PATH") {
            search.push(PathBuf::from(cuda).join("bin"));
        }
        if let Some(existing) = std::env::var_os("PATH") {
            search.extend(std::env::split_paths(&existing));
        }
        let joined = std::env::join_paths(search)
            .map_err(|e| format!("the solver's library search path cannot be joined: {e}"))?;
        command.env("PATH", joined);
    }
    let mut child = command
        .spawn()
        .map_err(|e| format!("{} did not start: {e}", solver.display()))?;
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{} did not answer within 10 s", solver.display()));
            }
            Err(e) => return Err(format!("waiting on {} failed: {e}", solver.display())),
        }
    };
    let mut answer = String::new();
    if let Some(mut stdout) = child.stdout.take() {
        stdout
            .read_to_string(&mut answer)
            .map_err(|e| format!("reading the answer of {} failed: {e}", solver.display()))?;
    }
    if !status.success() {
        return Err(format!("{} exited with {status}", solver.display()));
    }
    let answer = answer.trim();
    if answer.is_empty() {
        return Err(format!("{} printed nothing", solver.display()));
    }
    Ok(Some(answer.to_string()))
}

/// Deliver a cancel signal to the build worker.
///
/// On Unix this sends SIGTERM, which the worker's signal handler
/// translates into `KeyboardInterrupt` so Python frames unwind
/// cleanly (finally blocks run, partially-written outputs get flushed,
/// exit code lands at 130). The cooperative path is the contract the
/// worker relies on for save-on-cancel semantics.
///
/// On Windows there is no SIGTERM. We route to `Child::start_kill`,
/// which calls `TerminateProcess`. The worker cannot catch it: Python
/// frames do not unwind, no `KeyboardInterrupt`, no finally blocks. The
/// process does exit, which is the contract `BuildOutcome::Cancelled`
/// requires from the caller's perspective. Operators on win_native
/// should expect that a cancel mid-build leaves no half-written
/// artifacts for the next launch to scrub. Manual smoke path: launch
/// a build on a Windows host, click Cancel, verify the addon
/// transitions out of Building (engine emits `BuildCancelledEvent`).
#[cfg(unix)]
async fn send_cancel_signal(child: &mut Child) -> Result<(), String> {
    cancel_signal_unix(child.id())
}

/// SIGTERM to *pid*. A child whose pid is gone, or a kill(2) the OS refuses,
/// is an error naming it: a cancel that did not reach the worker must not
/// read as one that did.
#[cfg(unix)]
fn cancel_signal_unix(pid: Option<u32>) -> Result<(), String> {
    let Some(pid) = pid else {
        return Err("the worker has no process id (it already exited)".to_string());
    };
    // SAFETY: kill(2) with SIGTERM only signals the pid we name.
    let rc = unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) };
    if rc != 0 {
        return Err(format!(
            "kill({pid}, SIGTERM) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
async fn send_cancel_signal(child: &mut Child) -> Result<(), String> {
    // `start_kill` issues TerminateProcess on Windows. The worker
    // cannot intercept it, so Python frames do not unwind, but the
    // process exits and `child.wait()` returns. That is enough for
    // the caller to surface `BuildOutcome::Cancelled`.
    child
        .start_kill()
        .map_err(|e| format!("TerminateProcess failed: {e}"))
}

#[cfg(test)]
mod tests {
    // A build task that panics: the project leaves Building, failed with the
    // panic's message, and its cancel handle is cleared. A task that ends
    // normally is left to its own verdict.
    #[tokio::test]
    async fn a_build_task_that_panics_fails_the_build() {
        use ppf_cts_core::state::Build;
        let engine = crate::engine::ServerEngine::new(crate::config::EngineConfig::default());
        engine
            .land_upload("p", "/tmp/p", ppf_cts_core::events::Event::upload_landed("uid"), || Ok(()))
            .unwrap();
        engine.dispatch(ppf_cts_core::events::Event::BuildRequested { preserve_output: false });
        let (_h, ticket) = engine.install_build_cancel();
        let task = tokio::spawn(async { panic!("rig: the pipeline panicked") });
        super::supervise_build(engine.clone(), ticket, task);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while engine.state().build == Build::Building && std::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let s = engine.state();
        assert_eq!(s.build, Build::Failed, "{s:?}");
        assert!(s.error.contains("rig: the pipeline panicked"), "{}", s.error);

        // Built again, a task that ends on its own adds nothing.
        engine.dispatch(ppf_cts_core::events::Event::BuildRequested { preserve_output: false });
        let (_h, ticket) = engine.install_build_cancel();
        let quiet = engine.clone();
        let task = tokio::spawn(async move {
            quiet.dispatch(ppf_cts_core::events::Event::BuildCompleted { exemptions: vec![] });
        });
        super::supervise_build(engine.clone(), ticket, task);
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert_eq!(engine.state().build, Build::Built);
        assert!(engine.state().error.is_empty());
    }

    #[tokio::test]
    async fn a_build_that_ends_without_its_exit_stops_its_worker() {
        // Windows has no `sleep` of its own; pinging itself takes as long.
        let (program, args): (&str, &[&str]) = if cfg!(windows) {
            ("ping", &["-n", "31", "127.0.0.1"])
        } else {
            ("sleep", &["30"])
        };
        let mut child = tokio::process::Command::new(program)
            .args(args)
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        assert_eq!(stop_worker_note(&mut child), "");
        let status = tokio::time::timeout(std::time::Duration::from_secs(5), child.wait())
            .await
            .expect("the worker was left running")
            .unwrap();
        assert!(!status.success());
    }

    /// A Cancel must not wait for a slow step before the worker exists, on any
    /// host: the step here outlasts the whole test unless it is abandoned.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_cancel_does_not_wait_for_a_blocking_step() {
        let engine = crate::engine::ServerEngine::new(crate::config::EngineConfig::default());
        engine
            .land_upload("p", "/tmp/p", ppf_cts_core::events::Event::upload_landed("uid"), || Ok(()))
            .unwrap();
        engine.dispatch(ppf_cts_core::events::Event::BuildRequested { preserve_output: false });
        let cancel = engine.install_cancel_handle();
        let (release, held) = std::sync::mpsc::channel::<()>();
        let step = super::unless_cancelled(&cancel, move || held.recv().is_ok());
        engine.cancel_active_build();
        let answer = tokio::time::timeout(std::time::Duration::from_secs(10), step)
            .await
            .expect("the cancel waited for the blocking step");
        assert!(answer.is_none(), "a cancelled step reported an answer");
        drop(release);
    }

    /// A stale status record or terminate request that cannot be removed is an
    /// error the build refuses on; one that is not there is nothing to do.
    #[test]
    fn clearing_stale_status_reports_what_it_cannot_remove() {
        use ppf_cts_formats::files::{session_output_dir, STATUS_RECORD, TERMINATE_REQUEST};
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        clear_stale_status(root).unwrap();
        ppf_cts_disk::write(out.join(STATUS_RECORD), b"x").unwrap();
        ppf_cts_disk::write(out.join(TERMINATE_REQUEST), b"").unwrap();
        clear_stale_status(root).unwrap();
        assert!(!out.join(STATUS_RECORD).disk_exists() && !out.join(TERMINATE_REQUEST).disk_exists());
        ppf_cts_disk::create_dir_all(out.join(STATUS_RECORD).join("inner")).unwrap();
        assert!(clear_stale_status(root).is_err());
    }

    use super::*;

    #[test]
    fn enrich_build_failure_rewrites_missing_module() {
        let msg = enrich_build_failure(
            "ModuleNotFoundError: No module named 'pythreejs'".to_string(),
            Path::new("/usr/bin/python3"),
            PythonSource::PathDefault,
        );
        // Names the interpreter, the resolution source, the missing dep,
        // and the venv remedy.
        assert!(msg.contains("/usr/bin/python3"));
        assert!(msg.contains("PPF_CTS_BUILD_PYTHON"));
        assert!(msg.contains("pythreejs"));
        assert!(msg.contains("venv"));
    }

    #[test]
    fn enrich_build_failure_does_not_prescribe_a_no_op_to_a_venv_build() {
        // THE FAILURE THIS PINS. A build already running the ppf-cts venv's
        // interpreter was told to "Point PPF_CTS_BUILD_PYTHON at that venv's
        // interpreter", which is what it was doing. The reader is left with a
        // message that names their setup exactly and asks for it again, and
        // the real fault (that venv is short a package) goes unstated.
        for source in [PythonSource::Venv, PythonSource::Explicit] {
            let msg = enrich_build_failure(
                "ModuleNotFoundError: No module named 'pytetwild'".to_string(),
                Path::new("/Users/x/.local/share/ppf-cts/venv/bin/python"),
                source,
            );
            assert!(
                msg.contains("pip install pytetwild"),
                "no installable remedy: {msg:?}"
            );
            // The remedy must name the interpreter that is actually short the
            // package, so a reader with several venvs installs into the right
            // one.
            assert!(
                msg.contains("/Users/x/.local/share/ppf-cts/venv/bin/python -m pip install"),
                "the install names the wrong interpreter: {msg:?}"
            );
            assert!(msg.contains("warmup.py"), "no re-provision route: {msg:?}");
            assert!(
                !msg.contains("Point PPF_CTS_BUILD_PYTHON at that venv's interpreter"),
                "still prescribes the no-op: {msg:?}"
            );
        }
    }

    #[test]
    fn enrich_build_failure_keeps_the_repoint_remedy_for_a_path_fallback() {
        // The mirror case, and the one where repointing IS the fix: nothing
        // named an interpreter, so the build is on whatever PATH had.
        let msg = enrich_build_failure(
            "ModuleNotFoundError: No module named 'pytetwild'".to_string(),
            Path::new("/usr/bin/python3"),
            PythonSource::PathDefault,
        );
        assert!(msg.contains("PPF_CTS_BUILD_PYTHON"), "{msg:?}");
        assert!(msg.contains("VIRTUAL_ENV"), "{msg:?}");
    }

    #[test]
    fn enrich_build_failure_stays_on_one_line_above_the_traceback() {
        // The traceback is attached after a newline and readers split on it:
        // `_crash_detail_line` in the panel draws the first line only. A
        // remedy carrying its own newline would be cut off mid-sentence.
        let msg = enrich_build_failure(
            "ModuleNotFoundError: No module named 'pytetwild'".to_string(),
            Path::new("/x/venv/bin/python"),
            PythonSource::Venv,
        );
        assert!(!msg.contains('\n'), "remedy broke onto a second line: {msg:?}");
    }

    #[test]
    fn missing_module_name_reads_the_package_a_reader_can_install() {
        assert_eq!(
            missing_module_name("ModuleNotFoundError: No module named 'pytetwild'").as_deref(),
            Some("pytetwild")
        );
        // A submodule yields its distribution, because that is what pip takes.
        assert_eq!(
            missing_module_name("No module named 'scipy.sparse'").as_deref(),
            Some("scipy")
        );
        assert_eq!(
            missing_module_name("No module named \"tetgen\"").as_deref(),
            Some("tetgen")
        );
        // Nothing to name: the remedy drops the install line rather than
        // printing a command with an empty argument.
        assert!(missing_module_name("ImportError: cannot import name 'x'").is_none());
        assert!(missing_module_name("No module named ").is_none());
        assert!(missing_module_name("No module named ''").is_none());
    }

    #[test]
    fn enrich_build_failure_without_a_module_name_still_carries_a_remedy() {
        // A bare ImportError has no module to install, and the message must
        // still say what to do rather than trailing off.
        let msg = enrich_build_failure(
            "ImportError: cannot import name 'tetrahedralize' from 'pytetwild'".to_string(),
            Path::new("/x/venv/bin/python"),
            PythonSource::Venv,
        );
        assert!(!msg.contains("pip install ."), "empty package name: {msg:?}");
        assert!(msg.contains("warmup.py"), "{msg:?}");
    }

    #[test]
    fn enrich_build_failure_passes_through_non_import_errors() {
        let original = "tetwild failed: self-intersecting input".to_string();
        let msg = enrich_build_failure(
            original.clone(),
            Path::new("/x/venv/bin/python"),
            PythonSource::Venv,
        );
        assert_eq!(msg, original);
    }

    #[test]
    fn parse_progress_line_extracts_percent_and_info() {
        let (p, info) = parse_progress_line("PROGRESS percent=0.42 info=Decoding scene")
            .expect("parses");
        assert!((p - 0.42).abs() < 1e-9);
        assert_eq!(info, "Decoding scene");
    }

    #[test]
    fn parse_progress_line_clamps_out_of_range_values() {
        let (p, _) = parse_progress_line("PROGRESS percent=1.5 info=overshoot").unwrap();
        assert_eq!(p, 1.0);
        let (p, _) = parse_progress_line("PROGRESS percent=-0.1 info=undershoot").unwrap();
        assert_eq!(p, 0.0);
    }

    #[test]
    fn parse_progress_line_accepts_empty_info() {
        let (p, info) = parse_progress_line("PROGRESS percent=0.5").unwrap();
        assert_eq!(p, 0.5);
        assert_eq!(info, "");
    }

    #[test]
    fn parse_progress_line_rejects_non_progress_lines() {
        assert!(parse_progress_line("ERROR boom").is_none());
        assert!(parse_progress_line("random log").is_none());
        assert!(parse_progress_line("PROGRESS bogus").is_none());
    }

    #[test]
    fn parse_meta_frames_line_extracts_count() {
        assert_eq!(parse_meta_frames_line("META frames=180"), Some(180));
        assert_eq!(parse_meta_frames_line("META frames=1"), Some(1));
    }

    #[test]
    fn parse_meta_frames_line_rejects_non_meta_or_zero() {
        assert!(parse_meta_frames_line("META frames=0").is_none());
        assert!(parse_meta_frames_line("META frames=-5").is_none());
        assert!(parse_meta_frames_line("META frames=abc").is_none());
        assert!(parse_meta_frames_line("PROGRESS percent=1.0").is_none());
        assert!(parse_meta_frames_line("META other=180").is_none());
    }

    #[test]
    fn parse_error_line_strips_prefix_and_trims() {
        assert_eq!(parse_error_line("ERROR boom").unwrap(), "boom");
        assert_eq!(
            parse_error_line("ERROR   tetwild crashed  ").unwrap(),
            "tetwild crashed"
        );
        assert!(parse_error_line("PROGRESS percent=1.0").is_none());
    }

    #[test]
    fn parse_error_detail_line_keeps_indentation() {
        // Traceback indentation is the structure of the dump, so unlike
        // the headline this payload must survive byte for byte.
        assert_eq!(
            parse_error_detail_line("ERRORDETAIL   File \"x.py\", line 3").unwrap(),
            "  File \"x.py\", line 3"
        );
        assert_eq!(parse_error_detail_line("ERRORDETAIL ").unwrap(), "");
        assert!(parse_error_detail_line("PROGRESS percent=1.0").is_none());
    }

    #[test]
    fn error_and_error_detail_prefixes_are_disjoint() {
        // Neither marker may consume the other: a detail line read as the
        // headline would replace the verdict with a traceback fragment.
        assert!(parse_error_line("ERRORDETAIL   File \"x.py\"").is_none());
        assert!(parse_error_detail_line("ERROR boom").is_none());
    }

    #[test]
    fn enrich_build_failure_classifies_on_headline_only() {
        // A traceback that merely mentions ImportError must not turn an
        // unrelated OSError into missing-dependency guidance.
        let original = concat!(
            "OSError: [Errno 22] Invalid argument | errno=22 winerror=None\n",
            "Traceback (most recent call last):\n",
            "  File \"frontend/_mesh_.py\", line 899, in _run_ftetwild_subprocess\n",
            "During handling of the above exception, another exception occurred:\n",
            "ImportError: cannot import name 'x'",
        )
        .to_string();
        let msg = enrich_build_failure(
            original.clone(),
            Path::new("/x/venv/bin/python"),
            PythonSource::Venv,
        );
        assert_eq!(msg, original);
    }

    #[test]
    fn enrich_build_failure_classifies_on_identity_segment_only() {
        // Verbatim worker headline for an `OSError` raised inside an
        // `except ImportError:` handler, so the swallowed probe becomes the
        // root of the cause chain and its type name lands in a context
        // field. The failure has nothing to do with a missing dependency.
        let original = concat!(
            "OSError: [Errno 22] Invalid argument ",
            "| caused by ModuleNotFoundError: No module named 'pytetwild' ",
            "| errno=22 winerror=None strerror='Invalid argument' ",
            "filename=None filename2=None ",
            "| at frontend/_mesh_.py:899 in _run_ftetwild_subprocess ",
            "| while: Tetrahedralizing Rock (1/1, new)... ",
            "| python 3.11.9 win32 at C:\\Python311\\python.exe",
        )
        .to_string();
        let msg = enrich_build_failure(
            original.clone(),
            Path::new("/x/venv/bin/python"),
            PythonSource::Venv,
        );
        assert_eq!(msg, original);
    }

    #[test]
    fn enrich_build_failure_still_rewrites_a_headline_carrying_context() {
        // The narrowing must not cost a genuine import failure its
        // guidance: the identity segment still carries the type name when
        // the context fields follow it.
        let msg = enrich_build_failure(
            concat!(
                "ModuleNotFoundError: No module named 'pytetwild' ",
                "| at frontend/_mesh_.py:820 in tetrahedralize ",
                "| python 3.11.9 win32 at C:\\Python311\\python.exe",
            )
            .to_string(),
            Path::new("/usr/bin/python3"),
            PythonSource::PathDefault,
        );
        assert!(msg.contains("pytetwild"), "lost the module: {msg:?}");
        assert!(msg.contains("venv"), "lost the remedy: {msg:?}");
        // The context fields survive; only the classifier ignores them.
        assert!(
            msg.contains("at frontend/_mesh_.py:820 in tetrahedralize"),
            "lost the context fields: {msg:?}"
        );
    }

    #[test]
    fn enrich_build_failure_preserves_detail_block() {
        let original = concat!(
            "ModuleNotFoundError: No module named 'pytetwild'\n",
            "Traceback (most recent call last):\n",
            "  File \"frontend/_mesh_.py\", line 850, in _run_ftetwild_subprocess",
        )
        .to_string();
        let msg = enrich_build_failure(
            original,
            Path::new("/usr/bin/python3"),
            PythonSource::PathDefault,
        );
        let mut lines = msg.split('\n');
        let head = lines.next().unwrap();
        assert!(head.contains("pytetwild"), "head lost the module: {head:?}");
        assert!(head.contains("venv"), "head lost the remedy: {head:?}");
        assert_eq!(
            lines.collect::<Vec<_>>(),
            vec![
                "Traceback (most recent call last):",
                "  File \"frontend/_mesh_.py\", line 850, in _run_ftetwild_subprocess",
            ],
        );
    }

    #[test]
    fn read_build_violations_parses_sidecar_into_json_strings() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().into_owned();
        ppf_cts_disk::write(
            dir.path().join("build_violations.json"),
            r#"{"violations":[{"type":"self_intersection","count":2,"tris":[[[0,0,0],[1,0,0],[0,1,0]],[[0,0,1],[1,0,1],[0,1,1]]]}]}"#,
        )
        .unwrap();

        let out = read_build_violations(&root).unwrap();
        assert_eq!(out.len(), 1);
        // Each entry round-trips back into a violation dict the response
        // builder can re-parse and the add-on overlay can draw.
        let v: serde_json::Value = serde_json::from_str(&out[0]).unwrap();
        assert_eq!(v["type"], "self_intersection");
        assert_eq!(v["count"], 2);
        assert!(v["tris"].as_array().is_some());
    }

    #[test]
    fn read_build_violations_absent_is_empty_and_unusable_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().into_owned();
        // No file: a build that failed without structured violations.
        assert!(read_build_violations(&root).unwrap().is_empty());
        // Malformed JSON, a file with no list and an unreadable file are
        // errors, not an empty list.
        ppf_cts_disk::write(dir.path().join("build_violations.json"), "{not json").unwrap();
        assert!(read_build_violations(&root).is_err());
        ppf_cts_disk::write(dir.path().join("build_violations.json"), "{}").unwrap();
        assert!(read_build_violations(&root).is_err());
        ppf_cts_disk::remove_file(dir.path().join("build_violations.json")).unwrap();
        ppf_cts_disk::create_dir_all(dir.path().join("build_violations.json")).unwrap();
        assert!(read_build_violations(&root).is_err());
        // Empty root short-circuits.
        assert!(read_build_violations("").unwrap().is_empty());
    }

    // A sidecar or marker of the earlier build that cannot be removed is an
    // error the build refuses on.
    #[test]
    fn clearing_the_earlier_builds_records_reports_what_it_cannot_remove() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().into_owned();
        clear_sidecar(&root, BUILD_EXEMPTIONS).unwrap();
        ppf_cts_disk::create_dir_all(dir.path().join(BUILD_EXEMPTIONS).join("inner")).unwrap();
        assert!(clear_sidecar(&root, BUILD_EXEMPTIONS).is_err());
        clear_file(&dir.path().join("absent")).unwrap();
    }

    /// A build that did not complete leaves no marker, which a later
    /// selection of the project would read as built.
    #[test]
    fn a_discarded_build_leaves_no_marker() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let marker = build_marker(dir.path());
        ppf_cts_disk::create_dir_all(marker.parent().unwrap()).unwrap();
        ppf_cts_disk::write(&marker, b"x").unwrap();
        assert_eq!(discard_build(&root, "worker failed".into()), "worker failed");
        assert!(!ppf_cts_disk::exists(&marker));
        ppf_cts_disk::create_dir_all(marker.join("inner")).unwrap();
        assert!(discard_build(&root, String::new()).contains("could not be removed"));
    }

    #[test]
    fn read_build_exemptions_reads_its_own_sidecar_and_key() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().into_owned();
        assert!(read_build_exemptions(&root).unwrap().is_empty());
        ppf_cts_disk::write(
            dir.path().join(BUILD_EXEMPTIONS),
            r#"{"exemptions":[{"type":"existing_intersection","count":3,"pairs":[{"a":[[0,0,0],[1,0,0],[0,1,0]],"b":[[0,0,1],[1,0,1]]}]}]}"#,
        )
        .unwrap();
        let out = read_build_exemptions(&root).unwrap();
        assert_eq!(out.len(), 1);
        let v: serde_json::Value = serde_json::from_str(&out[0]).unwrap();
        assert_eq!(v["type"], "existing_intersection");
        assert_eq!(v["count"], 3);
        // The violations reader does not see it, and clearing removes it.
        assert!(read_build_violations(&root).unwrap().is_empty());
        clear_sidecar(&root, BUILD_EXEMPTIONS).unwrap();
        assert!(read_build_exemptions(&root).unwrap().is_empty());
    }

    #[test]
    fn a_marker_that_cannot_be_removed_leaves_the_sidecars_of_its_build() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().into_owned();
        // A marker that cannot be removed: a directory where the file is.
        let marker = build_marker(dir.path());
        ppf_cts_disk::create_dir_all(&marker).unwrap();
        ppf_cts_disk::write(marker.join("keep"), "x").unwrap();
        let exemptions = dir.path().join(BUILD_EXEMPTIONS);
        ppf_cts_disk::write(&exemptions, "[]").unwrap();
        assert!(clear_earlier_build(&root).is_err());
        assert!(exemptions.disk_exists(), "a sidecar went before the marker whose removal failed");
    }

    #[test]
    fn clear_build_violations_removes_stale_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().into_owned();
        let path = dir.path().join("build_violations.json");
        ppf_cts_disk::write(&path, r#"{"violations":[]}"#).unwrap();
        assert!(path.disk_exists());
        clear_build_violations(&root).unwrap();
        assert!(!path.disk_exists());
        // Idempotent: clearing an already-absent file is a no-op.
        clear_build_violations(&root).unwrap();
    }

    #[test]
    fn the_target_dir_is_the_trees_own_when_nothing_names_another() {
        let tree = Path::new("/srv/tree");
        assert_eq!(target_dir_for(tree, None), tree.join("target"));
        // An empty value names nothing, which is how `frontend` reads it too.
        assert_eq!(
            target_dir_for(tree, Some(std::ffi::OsStr::new(""))),
            tree.join("target")
        );
    }

    #[test]
    fn a_named_target_dir_is_the_only_answer() {
        let tree = Path::new("/srv/tree");
        // Relative to the tree root, as Cargo and `frontend` both read it.
        assert_eq!(
            target_dir_for(tree, Some(std::ffi::OsStr::new("target/cpu"))),
            tree.join("target").join("cpu")
        );
        let elsewhere = ppf_cts_disk::temp_dir().join("elsewhere");
        assert_eq!(
            target_dir_for(tree, Some(elsewhere.as_os_str())),
            elsewhere
        );
    }

    #[test]
    fn a_set_virtual_env_without_its_interpreter_is_an_error_naming_it() {
        let dir = tempfile::tempdir().unwrap();
        let venv = dir.path().as_os_str().to_owned();
        let err = resolve_python(None, Some(venv.clone())).unwrap_err();
        assert!(err.contains("VIRTUAL_ENV") && err.contains(&*dir.path().to_string_lossy()), "{err}");
        // The explicit override still wins, and neither selector set is the
        // documented default.
        assert_eq!(
            resolve_python(Some("/x/python".into()), Some(venv)).unwrap().1,
            PythonSource::Explicit
        );
        assert_eq!(resolve_python(None, None).unwrap().1, PythonSource::PathDefault);
    }

    #[cfg(unix)]
    #[test]
    fn a_cancel_signal_that_fails_is_an_error() {
        assert!(cancel_signal_unix(None).is_err());
        // pid 0x7ffffffe is far above any pid_max: kill(2) answers ESRCH.
        let err = cancel_signal_unix(Some(0x7fff_fffe)).unwrap_err();
        assert!(err.contains("SIGTERM"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn a_solver_that_cannot_be_asked_is_an_error_not_an_empty_backend() {
        let dir = tempfile::tempdir().unwrap();
        let release = dir.path().join("release");
        ppf_cts_disk::create_dir_all(&release).unwrap();
        // A directory where the binary should be is not a solver; a file that
        // is not executable cannot start.
        let solver = release.join(SOLVER_EXE);
        let written = std::process::Command::new("sh")
            .arg("-c")
            .arg("printf 'x' > \"$0\" && chmod 644 \"$0\"")
            .arg(&solver)
            .status()
            .unwrap();
        assert!(written.success());
        let err = ask_solver_backend(dir.path(), dir.path()).unwrap_err();
        assert!(err.contains("did not start"), "{err}");
    }

    #[test]
    fn a_target_dir_with_no_solver_cannot_say_its_backend() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(ask_solver_backend(dir.path(), dir.path()).unwrap(), None);
    }

    #[cfg(unix)]
    #[test]
    fn the_backend_is_what_the_solver_answers() {
        let dir = tempfile::tempdir().unwrap();
        // A release build beside a debug one: release is asked, as
        // `frontend._find_cdylib` prefers it.
        //
        // THE FAKE SOLVER IS WRITTEN BY A CHILD `sh`, NOT BY THIS PROCESS. A
        // file this process holds open for writing is inherited by any child
        // another test forks in that instant, and exec'ing the file while that
        // child still holds it fails with ETXTBSY ("Text file busy"), about one
        // run in fifty. Written by a child that exits first, no descriptor to
        // it ever exists in this process to be inherited.
        for (profile, word) in [("release", "cpu"), ("debug", "cuda")] {
            let profile_dir = dir.path().join(profile);
            ppf_cts_disk::create_dir_all(&profile_dir).unwrap();
            let solver = profile_dir.join(SOLVER_EXE);
            let written = std::process::Command::new("sh")
                .arg("-c")
                .arg(format!("printf '#!/bin/sh\\necho {word}\\n' > \"$0\" && chmod 755 \"$0\""))
                .arg(&solver)
                .status()
                .unwrap();
            assert!(written.success(), "writing the fake solver failed: {written}");
        }
        assert_eq!(
            ask_solver_backend(dir.path(), dir.path()).unwrap().as_deref(),
            Some("cpu")
        );
    }

    #[test]
    fn locate_build_worker_honors_env_override() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("custom_worker.py");
        ppf_cts_disk::write(&p, "# stub").unwrap();

        // Save + restore so we don't leak into other tests.
        let prior = std::env::var_os("PPF_CTS_BUILD_WORKER");
        std::env::set_var("PPF_CTS_BUILD_WORKER", &p);
        let found = locate_build_worker();
        match prior {
            Some(v) => std::env::set_var("PPF_CTS_BUILD_WORKER", v),
            None => std::env::remove_var("PPF_CTS_BUILD_WORKER"),
        }
        assert_eq!(found.as_deref(), Some(p.as_path()));
    }

    // The other solvers are every solver but the one whose command line
    // names the project's session output. That is the whole rule: a solver
    // naming another directory, or none, is one of the others.
    #[cfg(unix)]
    #[test]
    fn other_solvers_are_all_but_the_projects_own() {
        let _slot = super::super::solver::exit_watch::TEST_LOCK.blocking_lock();
        use super::super::solver::other_solvers;
        use ppf_cts_formats::files::session_output_dir;
        use std::os::unix::fs::PermissionsExt;
        use std::process::{Command, Stdio};

        // A solver-named process that keeps its arguments: a script, which
        // runs under its own name and waits on its input.
        let bin_dir = tempfile::tempdir().unwrap();
        let bin = bin_dir.path().join("ppf-contact-other");
        let written = Command::new("sh")
            .arg("-c")
            .arg(format!("printf '#!/bin/sh\\nread line\\n' > '{}'", bin.display()))
            .status();
        if !written.is_ok_and(|s| s.success()) {
            return;
        }
        ppf_cts_disk::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let p = tempfile::tempdir().unwrap();
        let q = tempfile::tempdir().unwrap();
        let r = tempfile::tempdir().unwrap();
        for d in [&p, &q] {
            ppf_cts_disk::create_dir_all(session_output_dir(d.path())).unwrap();
        }
        let spawn = |output: Option<std::path::PathBuf>| {
            let mut cmd = Command::new(&bin);
            if let Some(output) = output {
                cmd.arg("--output").arg(output);
            }
            cmd.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()
        };
        let (Ok(mut own), Ok(mut stale), Ok(mut unnamed)) = (
            spawn(Some(session_output_dir(p.path()))),
            spawn(Some(session_output_dir(q.path()))),
            spawn(None),
        ) else {
            return;
        };
        std::thread::sleep(std::time::Duration::from_millis(300));

        let pids = |root: &std::path::Path| -> Vec<u32> {
            other_solvers(root.to_str().unwrap()).iter().map(|s| s.pid).collect()
        };
        let from_p = pids(p.path());
        let from_r = pids(r.path());
        let ids = [own.id(), stale.id(), unnamed.id()];
        for c in [&mut own, &mut stale, &mut unnamed] {
            let _ = c.kill();
            let _ = c.wait();
        }
        if !ids.iter().all(|id| from_r.contains(id)) {
            // This host does not report a script under its own name.
            return;
        }
        assert!(!from_p.contains(&ids[0]), "the project's own solver was listed: {from_p:?}");
        assert!(from_p.contains(&ids[1]) && from_p.contains(&ids[2]), "{from_p:?}");
    }

    // A run of this project the monitor has not adopted yet holds the
    // session's lock: the build refuses, and leaves the run's status record.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_build_refuses_a_live_run_of_its_project() {
        use crate::config::EngineConfig;
        use ppf_cts_core::state::Build;
        use ppf_cts_formats::files::{session_output_dir, STATUS_RECORD};

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        ppf_cts_disk::write(out.join(STATUS_RECORD), b"live run").unwrap();
        let _held = ppf_cts_formats::status::lock::acquire(&out).unwrap();

        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(crate::engine::select_project("p", &root));
        engine.dispatch(Event::UploadLanded {
            upload_id: "u1".into(),
            data_hash: "h".into(),
            param_hash: "h".into(),
            has_data: true,
            has_param: true,
        });
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        assert_eq!(engine.state().build, Build::Building);

        spawn_build_task(&engine, false);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while engine.state().build == Build::Building {
            assert!(std::time::Instant::now() < deadline, "the build never ended");
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        let s = engine.state();
        assert_eq!(s.build, Build::Failed);
        assert!(s.error.contains("A run of this project is in progress"), "{}", s.error);
        assert!(out.join(STATUS_RECORD).disk_exists(), "the build cleared the live run's record");
    }

    // The crashed run's solver still holds the session's lock while it exits:
    // the build is refused, and the refusal names Terminate. A Terminate
    // ends that solver, and the refusal goes with it.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_terminate_ends_the_refusal_over_an_exiting_solver() {
        use crate::config::EngineConfig;
        use ppf_cts_core::state::Build;
        use ppf_cts_formats::files::session_output_dir;
        use ppf_cts_formats::status;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let crashed = status::RunStatus {
            phase: status::Phase::Ended,
            frame: 3,
            sim_time: 0.0,
            resumable: false,
            outcome: Some(status::Outcome::Crashed {
                sub_kind: status::CrashKind::Ccd,
                detail: "the crash".into(),
            }),
            seq: 4,
            pid: std::process::id(),
            launch_id: "crashed00000".into(),
            start_frame: Some(0),
            parent_launch_id: String::new(),
        };
        status::write_terminal(&out, &crashed).unwrap();
        let held = status::lock::acquire(&out).unwrap();

        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(crate::engine::select_project("p", &root));
        engine.dispatch(Event::UploadLanded {
            upload_id: "u1".into(),
            data_hash: "h".into(),
            param_hash: "h".into(),
            has_data: true,
            has_param: true,
        });
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        spawn_build_task(&engine, false);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while engine.state().build == Build::Building {
            assert!(std::time::Instant::now() < deadline, "the build never ended");
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        let refused = engine.state();
        engine.dispatch(Event::TerminateRequested);
        drop(held);
        let after = engine.state();
        assert_eq!(refused.error, status::EXITING_RUN_REFUSAL);
        assert!(after.error.is_empty(), "the refusal outlived the Terminate: {}", after.error);
    }

    // A build ends by dispatching its verdict, which frees the state for the
    // next build; another connection can request one at once. The build that
    // ended must not then take the new build's cancel away.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_build_that_ended_keeps_its_hands_off_the_next_builds_cancel() {
        use crate::config::EngineConfig;
        use crate::executor::{DefaultExecutor, EffectExecutor};
        use async_trait::async_trait;
        use ppf_cts_core::cancel::CancelHandle;
        use ppf_cts_core::effects::Effect;
        use ppf_cts_core::state::Build;
        use ppf_cts_formats::files::session_output_dir;
        use std::sync::Arc;

        type Next = Arc<parking_lot::Mutex<Option<CancelHandle>>>;
        /// When the first build's verdict is logged, a second client asks for
        /// a build, and that build starts (its cancel handle is installed).
        struct SecondBuildOnVerdict {
            next: Next,
        }
        #[async_trait]
        impl EffectExecutor for SecondBuildOnVerdict {
            async fn execute(&self, effect: Effect, engine: &ServerEngine) {
                let verdict = matches!(&effect, Effect::DoLog { message }
                    if message.starts_with("Build failed"));
                if verdict && self.next.lock().is_none() {
                    let fx = engine.dispatch(Event::BuildRequested { preserve_output: false });
                    assert!(fx.iter().any(|e| matches!(e, Effect::DoSpawnBuild { .. })));
                    *self.next.lock() = Some(engine.install_cancel_handle());
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        // The first build is refused (a run holds the session), which is the
        // quickest way to a verdict; every verdict is followed the same way.
        let _held = ppf_cts_formats::status::lock::acquire(&out).unwrap();

        let engine = ServerEngine::new(EngineConfig::default());
        let next: Next = Arc::new(parking_lot::Mutex::new(None));
        let exec: Arc<dyn EffectExecutor> = Arc::new(SecondBuildOnVerdict { next: next.clone() });
        engine.attach_executor(&exec);
        engine.land_upload("p", &root, Event::upload_landed("u1"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        spawn_build_task(&engine, false);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while next.lock().is_none() {
            assert!(std::time::Instant::now() < deadline, "the first build never ended");
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        // The first build's task has finished with it.
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert_eq!(engine.state().build, Build::Building);

        // The artist cancels the second build.
        for fx in engine.dispatch(Event::CancelBuildRequested) {
            DefaultExecutor::new().execute(fx, &engine).await;
        }
        let second = next.lock().clone().unwrap();
        assert!(second.is_cancelled(), "the cancel of the second build was lost");
    }

    /// A cancel that lands after the worker has exited, while a descendant
    /// still holds its stdout open, ends the build cancelled, not failed with
    /// "the cancel could not be delivered".
    #[cfg(unix)]
    #[tokio::test]
    async fn a_cancel_after_the_worker_exited_ends_cancelled() {
        use crate::config::EngineConfig;
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("mock_exited_worker.sh");
        ppf_cts_disk::write(&script, "#!/bin/sh\nsleep 3 &\nexit 0\n").unwrap();
        let engine = ServerEngine::new(EngineConfig::default());
        engine
            .land_upload("demo", "/tmp/demo", ppf_cts_core::events::Event::upload_landed("uid"), || Ok(()))
            .unwrap();
        engine.dispatch(ppf_cts_core::events::Event::BuildRequested { preserve_output: false });
        let cancel = engine.install_cancel_handle();
        let canceller = engine.clone();
        tokio::spawn(async move {
            tokio::time::sleep(WORKER_EXIT_POLL_INTERVAL * 2).await;
            canceller.cancel_active_build();
        });
        let outcome = tokio::time::timeout(
            Duration::from_secs(20),
            drive_build_worker(&engine, cancel, Path::new("/bin/sh"), &script, "demo", "/tmp/demo", false),
        )
        .await
        .expect("the build never returned");
        assert!(matches!(outcome, BuildOutcome::Cancelled), "the cancel after the exit did not end cancelled");
    }

    /// A worker that does not stop when cancelled is not killed, and the
    /// build's status says so, naming its pid, once it has gone on past the
    /// grace: before, the build sat in BUILDING with no word of why.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_worker_that_ignores_its_cancel_is_told() {
        use crate::config::EngineConfig;
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("mock_deaf_worker.sh");
        ppf_cts_disk::write(
            &script,
            "#!/bin/sh\n\
             trap '' TERM\n\
             echo 'PROGRESS percent=40 info=Decoding'\n\
             i=0; while [ $i -lt 30 ]; do sleep 0.1; i=$((i+1)); \
             [ $i -eq 15 ] && echo 'PROGRESS percent=60 info=Tetrahedralizing'; done\n\
             exit 0\n",
        )
        .unwrap();
        let engine = ServerEngine::new(EngineConfig::default());
        engine
            .land_upload("demo", "/tmp/demo", ppf_cts_core::events::Event::upload_landed("uid"), || Ok(()))
            .unwrap();
        engine.dispatch(ppf_cts_core::events::Event::BuildRequested { preserve_output: false });
        let cancel = engine.install_cancel_handle();
        let canceller = engine.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            canceller.cancel_active_build();
        });
        let outcome = tokio::time::timeout(
            Duration::from_secs(20),
            drive_build_worker(&engine, cancel, Path::new("/bin/sh"), &script, "demo", "/tmp/demo", false),
        )
        .await
        .expect("the deaf worker's build never returned");
        assert!(matches!(outcome, BuildOutcome::Cancelled), "the deaf worker's build did not end cancelled");
        // The worker's PROGRESS line after the notice does not replace it.
        let info = engine.state().build_info;
        assert!(info.contains("has not stopped") && info.contains("pid"), "{info}");
    }

    /// A descendant that inherited the worker's stderr holds the write
    /// end of that pipe open after the worker itself exits, so the drain
    /// never reaches EOF. The join over it is bounded, so the build still
    /// reports its outcome; an unbounded one returns only when the
    /// descendant does, and the engine sits in BUILDING until then with
    /// the cancel select loop already exited.
    #[cfg(unix)]
    #[tokio::test]
    async fn stderr_drain_join_survives_a_lingering_descendant() {
        use crate::config::EngineConfig;
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("mock_lingering_child.sh");
        // The descendant keeps stderr and gives up stdout, so the stdout
        // loop still reaches EOF and the run gets as far as the join. It
        // outlives the bound below by enough that the join cannot be the
        // thing that ends it.
        ppf_cts_disk::write(
            &script,
            "#!/bin/sh\n\
             sleep 20 >/dev/null &\n\
             echo 'ERROR ValueError: Plane: no enclosed volume'\n\
             exit 1\n",
        )
        .unwrap();
        let mut perms = ppf_cts_disk::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        ppf_cts_disk::set_permissions(&script, perms).unwrap();

        let engine = ServerEngine::new(EngineConfig::default());
        let cancel = engine.install_cancel_handle();
        let outcome = tokio::time::timeout(
            STDERR_DRAIN_JOIN_TIMEOUT * 3,
            drive_build_worker(
                &engine,
                cancel,
                Path::new("/bin/sh"),
                &script,
                "demo",
                "/tmp/demo",
                false,
            ),
        )
        .await
        .expect("drive_build_worker never returned: the stderr drain join is unbounded");
        match outcome {
            // The worker's own report survives the bounded join.
            BuildOutcome::Failed(msg) => {
                assert_eq!(msg, "ValueError: Plane: no enclosed volume");
            }
            _ => panic!("expected Failed"),
        }
    }

    /// A failure with no ERROR line quotes the stderr tail; when a descendant
    /// held the pipe past the join bound, the report says the tail is not
    /// complete instead of passing it off as the whole.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_unfinished_stderr_drain_is_named_in_the_failure() {
        use crate::config::EngineConfig;
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("mock_silent_exit.sh");
        ppf_cts_disk::write(
            &script,
            "#!/bin/sh\n\
             sleep 20 >/dev/null &\n\
             echo 'late words' >&2\n\
             exit 1\n",
        )
        .unwrap();
        let mut perms = ppf_cts_disk::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        ppf_cts_disk::set_permissions(&script, perms).unwrap();

        let engine = ServerEngine::new(EngineConfig::default());
        let cancel = engine.install_cancel_handle();
        let outcome = drive_build_worker(
            &engine,
            cancel,
            Path::new("/bin/sh"),
            &script,
            "demo",
            "/tmp/demo",
            false,
        )
        .await;
        match outcome {
            BuildOutcome::Failed(msg) => {
                assert!(msg.contains("stderr is incomplete"), "{msg}");
                assert!(msg.contains("late words"), "{msg}");
            }
            _ => panic!("expected Failed"),
        }
    }

    /// Windows-only smoke for the TerminateProcess path. Spawns a
    /// long-running native command and verifies `send_cancel_signal`
    /// causes it to exit. Cannot share the `/bin/sh` mock harness
    /// in mod.rs's tests because Windows runners don't ship with it.
    /// The full `drive_build_worker` cancel flow on Windows is
    /// exercised manually on a Windows host (see `send_cancel_signal`
    /// doc comment).
    #[cfg(windows)]
    #[tokio::test]
    async fn send_cancel_signal_terminates_child_on_windows() {
        use std::time::Duration;
        // `ping -n 30 127.0.0.1` runs ~30s if left alone; we cancel
        // within ms to keep the test budget tight.
        let mut child = Command::new("cmd")
            .args(["/C", "ping", "-n", "30", "127.0.0.1"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("cmd ping must spawn on Windows");

        send_cancel_signal(&mut child).await.unwrap();
        // wait() must return; if TerminateProcess didn't take, the
        // test would hang and CI would flag it.
        let status = tokio::time::timeout(Duration::from_secs(5), child.wait())
            .await
            .expect("child did not exit within 5s of TerminateProcess")
            .expect("wait failed");
        assert!(!status.success(), "TerminateProcess'd child reported success");
    }
}

