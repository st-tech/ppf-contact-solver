// File: crates/ppf-cts-server/src/executor/solver.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Solver-launch plumbing for `DoLaunchSolver`. Mirrors
// `frontend/_session_.py` session.start: build a shell command from
// the per-project run script, run it detached with cwd pinned to the
// project root, redirect stdout/stderr to log files inside the
// session dir.

use ppf_cts_disk::PathExt as _;
use std::path::PathBuf;

use ppf_cts_core::events::Event;
use ppf_cts_core::state::Solver;
use ppf_cts_formats::files::{
    session_dir as session_dir_for, session_output_dir, CRASH_SIGNAL, ERROR_LOG, FINISHED,
    HELD, HOLD_AT_FRAME, INPUTS_UPDATED, INTERSECTION_RECORDS_JSON, SAVE_AND_QUIT, STATUS_RECORD,
    STDOUT_LOG, TERMINATE_REQUEST,
};

use super::solver_busy_for_check;
use crate::engine::{LaunchOutcome, ServerEngine};

/// The reaped exit status of the launcher process, kept for the monitor.
///
/// The direct child is `bash` (or `cmd`), not the solver, so this is
/// corroborating evidence and never the lifecycle source: the monitor's
/// reading of `status.cbor` stays authoritative. What it adds is the ONLY
/// witness to an uncatchable kill. A `SIGKILL`ed solver writes nothing, and
/// its launcher reports `128 + 9`, which is the whole reason the status is
/// retained rather than dropped with the `Child`.
pub(crate) mod exit_watch {
    use std::process::ExitStatus;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;
    use std::time::SystemTime;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct SolverExit {
        pub code: Option<i32>,
        pub signal: Option<i32>,
        /// When the launcher's status was observed.
        ///
        /// `SystemTime` rather than a monotonic `Instant` because the only
        /// thing this is ever compared against is the modification time of
        /// the solver's own `status.cbor`, which is a `SystemTime` from the
        /// same host clock. A backward clock step between the two makes a
        /// contemporaneous status read as older than the record, and the
        /// monitor then declines to quote it, which is the safe direction.
        pub reaped_at: SystemTime,
    }

    /// Identity of ONE launch: the project root plus a monotonic generation.
    ///
    /// The root alone cannot identify a launch, because every launch of a
    /// project carries the same one and the server holds one project at a
    /// time. Terminate-then-Run produces two launches under that same root
    /// with their waits overlapping, so a root-keyed write lets the first
    /// launcher's status land in the second launch's slot. The generation is
    /// what [`record`] and [`release`] check, so a stale launcher can only
    /// write to a slot that is still its own.
    ///
    /// Named for the launcher process, not for the solver's own `launch_id`
    /// (the 12-hex stamp in `RunStatus`), which is a different identity with
    /// a different lifetime.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct LaunchToken {
        pub root: String,
        generation: u64,
    }

    struct Slot {
        launch: LaunchToken,
        exit: Option<SolverExit>,
        /// The launcher's pid, set when it is spawned. On Unix it leads a
        /// process group of its own (`process_group(0)`), which holds the
        /// solver it starts.
        pid: Option<u32>,
    }

    /// Holds at most one entry: [`arm`] claims the slot for the launch about
    /// to be spawned, which clears whatever the previous launch left, and
    /// [`disarm`] / [`release`] free it when there is no launcher of ours
    /// left to wait for. Without that second half the slot outlives its
    /// launch, and either a later externally-started run reads the previous
    /// run's exit status as its own, or the slot stays armed with nothing to
    /// record and pins the monitor's liveness witness at "still starting".
    static SLOT: Mutex<Option<Slot>> = Mutex::new(None);

    /// THE SLOT IS PROCESS-WIDE AND HOLDS ONE LAUNCH, so every test that arms
    /// it, directly or through a real `launch_solver`, holds this while it
    /// does. Two such tests at once each observe the other's arm, and a
    /// monitor test then reads its own launch as unarmed and reports a launch
    /// failure over a solver that is still starting. A tokio mutex because
    /// several of them await while holding it; a `std` guard across an await
    /// is what `clippy::await_holding_lock` is for.
    #[cfg(test)]
    pub(crate) static TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    /// Never reused within a process, so a token from a launch that has been
    /// superseded can never match the slot again.
    static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

    fn slot() -> std::sync::MutexGuard<'static, Option<Slot>> {
        SLOT.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Claim the slot for a launch of `root`, so a stale status from an
    /// earlier launch is never attributed to this one. The returned token is
    /// this launch's identity; the task that reaps its launcher must carry it.
    fn arm_in(g: &mut Option<Slot>, root: &str) -> LaunchToken {
        let launch = LaunchToken {
            root: root.to_string(),
            generation: NEXT_GENERATION.fetch_add(1, Ordering::Relaxed),
        };
        *g = Some(Slot {
            launch: launch.clone(),
            exit: None,
            pid: None,
        });
        launch
    }

    /// [`arm_in`] alone, for a test that stands in for a launch.
    #[cfg(any(test, feature = "replay"))]
    pub(crate) fn arm(root: &str) -> LaunchToken {
        arm_in(&mut slot(), root)
    }

    /// Free the slot, whichever launch holds it, for the replay of the state
    /// machine's spec, which sets the slot each check reads.
    #[cfg(feature = "replay")]
    pub(crate) fn clear() {
        *slot() = None;
    }

    /// Claim the slot for a launch of `root` and spawn its launcher, under one
    /// hold of the slot, so whoever reads the slot next finds the launch armed
    /// with its launcher's pid, or not armed at all. A spawn that fails
    /// leaves the slot free: no status will ever be recorded against it.
    ///
    /// `current` says whether the run the launch is for is still the one the
    /// state tracks, and is asked under that hold: `None` (nothing spawned)
    /// when it is not. A request that ends the run moves the state first and
    /// reads the slot after, so it either keeps this launch from spawning or
    /// finds its launcher here to end.
    pub(crate) fn spawn(
        root: &str,
        cmd: &mut tokio::process::Command,
        current: impl FnOnce() -> bool,
    ) -> Option<(LaunchToken, std::io::Result<tokio::process::Child>)> {
        let mut g = slot();
        if !current() {
            return None;
        }
        let launch = arm_in(&mut g, root);
        let child = cmd.spawn();
        match &child {
            Ok(c) => {
                if let Some(s) = g.as_mut() {
                    s.pid = c.id();
                }
            }
            Err(_) => *g = None,
        }
        Some((launch, child))
    }

    /// The pid of the launcher this server spawned for `root`, while it is
    /// not reaped: the launch is armed for `root` and has no status.
    pub(crate) fn unreaped_launcher(root: &str) -> Option<u32> {
        match slot().as_ref() {
            Some(s) if s.launch.root == root && s.exit.is_none() => s.pid,
            _ => None,
        }
    }

    /// The launch the slot holds for `root`, if it holds one. The monitor
    /// reads it before it adopts a run this server did not spawn, and
    /// releases that launch alone ([`release`]) once the adoption is
    /// accepted: whatever status the slot holds then belongs to an earlier
    /// launch of that same project, and it must not be offered as evidence
    /// about the run now in progress. An adoption refused because the state
    /// moved on releases nothing, and a launch spawned since holds the slot
    /// under another token, which this one cannot release.
    pub(crate) fn armed_launch(root: &str) -> Option<LaunchToken> {
        match slot().as_ref() {
            Some(s) if s.launch.root == root => Some(s.launch.clone()),
            _ => None,
        }
    }

    /// Release the slot for `root`, whichever launch holds it.
    #[cfg(test)]
    pub(crate) fn disarm(root: &str) {
        let mut g = slot();
        if g.as_ref().is_some_and(|s| s.launch.root == root) {
            *g = None;
        }
    }

    /// Release the slot held by `launch`, and only by `launch`.
    ///
    /// Called when a launch will never produce a status: its spawn failed, or
    /// its launcher could not be reaped. Leaving it armed keeps [`snapshot`]
    /// answering "armed, nothing recorded", which the monitor reads as a
    /// solver that is still starting, for the rest of the process's life.
    /// Generation-scoped, so a launch that has already been superseded cannot
    /// release its successor's slot.
    pub(crate) fn release(launch: &LaunchToken) {
        let mut g = slot();
        if g.as_ref().is_some_and(|s| s.launch == *launch) {
            *g = None;
        }
    }

    /// Release the slot for `root` when the launch it holds has been reaped:
    /// a run of the project now followed is not that launch's, and its exit
    /// is not this run's (the monitor's [`adopt`](crate::monitor) does the
    /// same for a run it adopts). A launcher not reaped is left armed.
    pub(crate) fn release_reaped(root: &str) {
        let mut g = slot();
        if g.as_ref().is_some_and(|s| s.launch.root == root && s.exit.is_some()) {
            *g = None;
        }
    }

    /// Record the launcher's reaped status, if the slot still belongs to this
    /// exact launch. A relaunch during the wait re-armed it for a later one.
    pub(crate) fn record(launch: &LaunchToken, status: ExitStatus) {
        let mut g = slot();
        if let Some(s) = g.as_mut() {
            if s.launch == *launch {
                #[cfg(unix)]
                let signal = {
                    use std::os::unix::process::ExitStatusExt as _;
                    status.signal()
                };
                #[cfg(not(unix))]
                let signal = None;
                s.exit = Some(SolverExit {
                    code: status.code(),
                    signal,
                    reaped_at: SystemTime::now(),
                });
            }
        }
    }

    /// The slot's whole state for `root` from ONE read: `(status, armed)`.
    ///
    /// Reading without consuming, so a monitor tick that runs twice before the
    /// state settles sees the same evidence.
    ///
    /// A caller that needs both must take them together. Read separately, a
    /// status landing between the two calls reports a launcher that has been
    /// reaped alongside the `None` that says it has not, and the monitor then
    /// opens a verdict on a witness it cannot quote.
    ///
    /// `armed` is what separates the two readings of a `None` status. Armed
    /// means this server spawned a launcher for that project and it has not
    /// been reaped yet, so the run is still going; unarmed means there is no
    /// launcher of ours to wait for, and liveness has to come from somewhere
    /// else.
    pub(crate) fn snapshot(root: &str) -> (Option<SolverExit>, bool) {
        match slot().as_ref() {
            Some(s) if s.launch.root == root => (s.exit.clone(), true),
            _ => (None, false),
        }
    }
}

/// The solvers running that are not the one of the project at `root`: a run
/// an earlier session left behind, another project's, or one started outside
/// the server. A solver is this project's when its command line names the
/// project's session output, and only then.
pub(crate) fn other_solvers(root: &str) -> Vec<ppf_cts_core::utils::LiveSolver> {
    let out = session_output_dir(std::path::Path::new(root));
    ppf_cts_core::utils::other_solvers(&out)
}

/// The pids of the solvers running that are the project's at `root`, by the
/// rule [`other_solvers`] lists the rest by: the command line names the
/// project's session output. Read on the whole host, also when the scan is
/// narrowed to this server's descendants: a run of the project started
/// outside the server is the project's all the same
/// ([`ppf_cts_core::utils::project_solvers`]).
pub(crate) fn own_solvers(root: &str) -> Vec<u32> {
    ppf_cts_core::utils::project_solvers(&session_output_dir(std::path::Path::new(root)))
}

/// Whether a solver this server may take for one of the project at `root`
/// runs: any its scan sees, or one of the project's own that the scan,
/// narrowed to this server's descendants, does not.
pub(crate) fn solver_seen(root: &str) -> bool {
    solver_busy_for_check() || !own_solvers(root).is_empty()
}

/// What [`terminate_project_run`] signalled.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Ended {
    /// The project's solvers, by pid.
    Solvers(Vec<u32>),
    /// The launcher this server spawned for the project, with what it started.
    Launcher(u32),
    /// Nothing: no solver of the project runs.
    Nothing,
}

/// End the run of the project at `root`, and no other: the solvers whose
/// command line names the project's session output ([`own_solvers`]).
///
/// When none does, and the launcher this server spawned for the project is
/// not reaped yet, the launcher is ended with everything it started. That
/// window holds a launch whose solver has not started yet (the launcher
/// still reads its script), or whose solver runs and cannot be read, or has
/// exited while its launcher finishes. A solver that starts in it scrubs
/// the terminate request from its session, so sparing the launcher would
/// let the run go on after this request ended it. The launcher leads a
/// process group of its own from its spawn, which holds it and what it
/// started, so the signal reaches nothing another launch started: another
/// project's solver runs under a launcher of its own, or outside the server.
pub(crate) fn terminate_project_run(root: &str) -> Ended {
    if root.is_empty() {
        return Ended::Nothing;
    }
    let own = ppf_cts_core::utils::terminate_project_solvers(&session_output_dir(
        std::path::Path::new(root),
    ));
    if !own.is_empty() {
        return Ended::Solvers(own);
    }
    match exit_watch::unreaped_launcher(root) {
        Some(pid) => {
            terminate_launcher(pid);
            Ended::Launcher(pid)
        }
        None => Ended::Nothing,
    }
}

/// Signal the launcher `pid` and what it started: on Unix its process group,
/// which it leads, with SIGTERM, as a solver is signalled.
#[cfg(unix)]
fn terminate_launcher(pid: u32) {
    // SAFETY: killpg(2) only sends a signal. A group that no longer exists
    // answers ESRCH, which needs nothing done.
    unsafe {
        libc::killpg(pid as libc::pid_t, libc::SIGTERM);
    }
}

/// Signal the launcher `pid` and what it started: on Windows, which has no
/// process groups, the launcher and its descendants by their parent links
/// from one scan, ended as a solver is ended there.
#[cfg(not(unix))]
fn terminate_launcher(pid: u32) {
    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, RefreshKind, System};
    let mut sys =
        System::new_with_specifics(RefreshKind::new().with_processes(ProcessRefreshKind::new()));
    sys.refresh_processes(ProcessesToUpdate::All, true);
    let mut tree = vec![Pid::from_u32(pid)];
    let mut i = 0;
    while i < tree.len() {
        let parent = tree[i];
        tree.extend(
            sys.processes()
                .iter()
                .filter(|(_, p)| p.parent() == Some(parent))
                .map(|(child, _)| *child),
        );
        i += 1;
    }
    for p in tree {
        if let Some(proc) = sys.process(p) {
            let _ = proc.kill();
        }
    }
}

/// What runs on the host when a launch begins.
enum Running {
    /// No solver.
    Nothing,
    /// A solver holds this project's lock, this server did not ask it to
    /// stop, and its status record names no outcome: a live run, started
    /// outside the server.
    ThisProject,
    /// A solver of this project that is ending is still there after the
    /// grace: one runs whose command line names this project's session, or
    /// its launcher, which this server spawned, is not reaped.
    Dying,
    /// A solver runs on the host, and nothing ties it to this project.
    Elsewhere,
}

/// How long a launch waits for a solver that is ending to exit.
const ENDING_SOLVER_GRACE: std::time::Duration = std::time::Duration::from_secs(3);

/// Whether this project's status record names an outcome: the run that
/// wrote it has ended, or is ending.
///
/// A record that is absent or cannot be read names no outcome: the launch
/// then goes by the lock and the processes, which do not depend on it.
fn record_ended(output_dir: &std::path::Path) -> bool {
    match ppf_cts_formats::status::read(output_dir) {
        Ok(Some(rec)) => rec.outcome.is_some(),
        Ok(None) | Err(_) => false,
    }
}

/// Wait until no process holds the liveness lock of the session whose output
/// is `output_dir`, after its solver was told to stop: true once released,
/// false when the run the launch is for was ended meanwhile (`in_run` no
/// longer holds of the engine's state), which ends the wait.
///
/// A solver takes the session's liveness lock as it starts, and refuses to
/// start while another holds it (status_writer::take_session), so the new
/// run is launched only once the ending one has let go. One that has not
/// exited a grace after it was told to is killed, which releases its lock.
/// A holder still there a grace after the kill (one this server cannot see
/// or end) is an error naming the session: the wait no longer runs on until
/// a Terminate, with the Start unanswered all that while.
async fn session_released(
    engine: &ServerEngine,
    root: &str,
    output_dir: &std::path::Path,
    in_run: impl Fn(&ppf_cts_core::state::ServerState, u64) -> bool,
) -> Result<bool, String> {
    use ppf_cts_formats::status::lock;
    let mut deadline = tokio::time::Instant::now() + ENDING_SOLVER_GRACE;
    let mut killed = false;
    loop {
        let held = lock::is_held_by_other(output_dir).map_err(|e| {
            format!(
                "the session {} cannot be examined ({e}); whether the earlier run let go is \
                 not known, so this run was not started",
                output_dir.display()
            )
        })?;
        let (now, epoch) = engine.state_and_epoch();
        // The run this launch is for, before the lock: a solver that let go
        // just as a Terminate and a newer Start moved the state on found the
        // lock free, and this launch went on to scrub the newer run's save and
        // terminate requests and its status record.
        if !in_run(&now, epoch) {
            return Ok(false);
        }
        if !held {
            return Ok(true);
        }
        if tokio::time::Instant::now() >= deadline {
            if killed {
                return Err(format!(
                    "a process still holds the session {} after its solver was killed; \
                     this run was not started",
                    output_dir.display()
                ));
            }
            kill_project_solvers(root);
            killed = true;
            deadline = tokio::time::Instant::now() + ENDING_SOLVER_GRACE;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
}

/// Wait, for a Delete, until no solver of the project at `root` runs and none
/// holds its session's liveness lock: one told to stop is still writing its
/// last status record and holds its logs (on Windows a held file cannot be
/// removed), and a folder removed under it fails half-removed. One that has
/// not exited a grace after the kill is killed outright; one still there a
/// grace after that is named in the error, and the folder is left alone.
pub(crate) async fn project_solvers_gone(root: &str) -> Result<(), String> {
    use ppf_cts_formats::status::lock;
    let output_dir = session_output_dir(std::path::Path::new(root));
    let mut killed = false;
    let mut deadline = tokio::time::Instant::now() + ENDING_SOLVER_GRACE;
    loop {
        let held = lock::is_held_by_other(&output_dir).map_err(|e| {
            format!("whether a solver still holds the session {} is not known: {e}", output_dir.display())
        })?;
        let solvers = own_solvers(root);
        // The launcher this server spawned runs in the project folder and
        // holds its logs: on Windows a folder that is a process's working
        // directory, or holds an open file, cannot be removed.
        let launcher = exit_watch::unreaped_launcher(root);
        if !held && solvers.is_empty() && launcher.is_none() {
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            if killed {
                return Err(format!(
                    "a solver of this project (pids {solvers:?}, launcher {launcher:?}) is still running, \
                     or still holds its session, after it was killed"
                ));
            }
            kill_project_solvers(root);
            killed = true;
            deadline = tokio::time::Instant::now() + ENDING_SOLVER_GRACE;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
}

/// Kill the solvers of the project at `root` outright: on Unix with SIGKILL,
/// which a solver cannot hold off; on Windows a terminate already is one.
fn kill_project_solvers(root: &str) {
    for pid in own_solvers(root) {
        log::info!(target: "ppf::solver", "killing solver {pid} of {root}, which did not exit when told to");
        #[cfg(unix)]
        // SAFETY: kill(2) only sends a signal; a pid gone since the scan
        // answers ESRCH, which needs nothing done.
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGKILL);
        }
    }
    // The launcher and what it started, which a solver kill leaves running.
    terminate_project_run(root);
}

/// Classify what runs on the host, giving a solver that is ending (a
/// terminate sends SIGTERM without waiting, and a finished run takes a
/// moment to exit) [`ENDING_SOLVER_GRACE`] to go. `ending`: the project's
/// solvers when the launch began, if its record named an outcome then (the
/// launch removed that record since).
async fn running_solver(
    root: &str,
    output_dir: &std::path::Path,
    ending: Option<&[u32]>,
) -> std::io::Result<Running> {
    use ppf_cts_formats::status::lock;
    let asked_to_stop = || output_dir.join(TERMINATE_REQUEST).disk_try_exists();
    // A run that wrote its outcome is ending, whoever holds the lock now. One
    // whose record the launch removed stays the ending one until a solver of
    // the project that the launch did not see appears: that one is a run
    // started outside since, and following it kills nothing. That the seen
    // solver is gone from the scan shows nothing of the kind: an exiting
    // process stops being named as the project's (on Windows its command line
    // can no longer be read) while it still holds the lock, and read as a
    // live run it was followed, so a resume sent right after Save and Quit
    // started no solver and reported that run's exit as a crash.
    let ended = || {
        record_ended(output_dir)
            || ending.is_some_and(|seen| own_solvers(root).iter().all(|p| seen.contains(p)))
    };
    let deadline = tokio::time::Instant::now() + ENDING_SOLVER_GRACE;
    loop {
        if !solver_seen(root) {
            return Ok(Running::Nothing);
        }
        let held = lock::is_held_by_other(output_dir)?;
        if held && !asked_to_stop()? && !ended() {
            return Ok(Running::ThisProject);
        }
        if tokio::time::Instant::now() >= deadline {
            // Which solver runs decides it, never this project's files: a
            // terminate request or an ended record says this project's run
            // was asked to stop or did, and the solver still running may be
            // another project's, which is not this launch's to end.
            let (exit, armed) = exit_watch::snapshot(root);
            let ours = held || (armed && exit.is_none()) || !own_solvers(root).is_empty();
            return Ok(if ours { Running::Dying } else { Running::Elsewhere });
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
}

/// Remove a file an earlier run left: nothing to do when it is not there, an
/// error when it is and cannot be removed.
fn remove_sentinel(path: &std::path::Path) -> std::io::Result<()> {
    match ppf_cts_disk::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// The environment variable cmd.exe reads the run script's path from.
#[cfg(target_os = "windows")]
#[cfg(target_os = "windows")]
use ppf_cts_formats::files::LAUNCHER_ENV;

/// Spawn the solver subprocess. Build a shell command from the
/// per-project `command.sh` (or `command.bat` on Windows), run it
/// detached with cwd pinned to the project root, redirect
/// stdout/stderr to log files inside the session dir.
///
/// `resume_from` maps to the `--load N` argument:
///   * None        -> --load 0       (fresh start, scrub export dir)
///   * Some(-1)    -> --load -1      (resume from latest checkpoint)
///   * Some(n)     -> --load n       (resume from specific frame)
///
/// `state` and `epoch` are the state the launch is for, read together
/// ([`ServerEngine::state_and_epoch`]): the solver is spawned, and what the
/// launch reports is told, only while the state tracks that run. A request
/// handled meanwhile (a Terminate, a Delete) ends it; the launch then still
/// clears the previous run's files, which the request superseded, and
/// starts nothing. Returns what the launch came to, which the answer to the
/// request that asked for it tells.
pub(super) async fn launch_solver(
    engine: &ServerEngine,
    state: &ppf_cts_core::state::ServerState,
    epoch: u64,
    resume_from: Option<i32>,
) -> LaunchOutcome {
    let root = state.root.clone();
    let in_run = |s: &ppf_cts_core::state::ServerState, e: u64| {
        e == epoch && matches!(s.solver, Solver::Running | Solver::Saving)
    };
    // The run is ended only while the state still tracks it: read now, not
    // as the launch found it. A Terminate handled meanwhile left the state at
    // rest in the same epoch, and the launch's refusal then reported an error
    // and a finished run over it.
    let end = |error: String| async {
        let (now, now_epoch) = engine.state_and_epoch();
        if in_run(&now, now_epoch) {
            end_unlaunched_run(engine, &root, epoch, state.resumable, error).await;
        }
    };
    if root.is_empty() {
        end("no project root set".into()).await;
        return LaunchOutcome::NotStarted;
    }

    let root_path = PathBuf::from(&root);
    let output_dir = session_output_dir(&root_path);

    // A resume keeps the session's frames up to the one it loads, which are
    // the ones the session held under the run of its status record: the
    // solver names that run in its own records, and this launch scrubs the
    // record before the solver can read it, so it passes the run on.
    let resumed_from = match resume_from {
        // The run the session's record names. A record that is absent or
        // cannot be read names none: the solver then names no parent, as for
        // a session whose record was scrubbed (status_writer::Parent).
        Some(_) => match ppf_cts_formats::status::read(&output_dir) {
            Ok(Some(rec)) => rec.launch_id,
            Ok(None) | Err(_) => String::new(),
        },
        None => String::new(),
    };

    // An ended record is the previous run's, and this request superseded
    // its verdict: it goes now, before the wait below. A Terminate handled
    // during that wait leaves the state at rest, where the monitor reports
    // an ended record nobody has reported there, and it would report this
    // one, the earlier run's crash, over the Terminate. A record with no
    // outcome is a live run's, started outside, and stays.
    let ended_before = record_ended(&output_dir);
    let ending = ended_before.then(|| own_solvers(&root));
    if ended_before {
        if let Err(e) = remove_sentinel(&output_dir.join(STATUS_RECORD)) {
            end(format!("the earlier run's status record could not be removed: {e}; this run was not started")).await;
            return LaunchOutcome::NotStarted;
        }
    }
    // What already runs on the host decides whether this launch starts a
    // solver, and it is read before the sentinels below are scrubbed (the
    // terminate request among them is part of the reading).
    let running = match running_solver(&root, &output_dir, ending.as_deref()).await {
        Ok(running) => running,
        Err(e) => {
            end(format!(
                "the session {} cannot be examined ({e}); whether a run holds it is not known, \
                 so this run was not started",
                output_dir.display()
            ))
            .await;
            return LaunchOutcome::NotStarted;
        }
    };
    match running {
        Running::Nothing => {}
        Running::Dying => {
            // A solver of this project that is ending is still there past
            // the grace: stop it again, and launch once it has released the
            // session. Only it: a solver of another project may run beside it.
            // Only while this launch still owns the run: one the run was ended
            // for during the grace (and the monitor may have adopted a run
            // started outside since) has nothing here to stop. The wait below
            // then ends on that, as it does for a run ended during it.
            // Read as the state is now, epoch and all: the launch's own epoch
            // checked against itself left only "a run is live", and the run
            // adopted since (started outside after a Terminate) was killed.
            let (now, now_epoch) = engine.state_and_epoch();
            if in_run(&now, now_epoch) {
                log::info!(target: "ppf::solver", "DoLaunchSolver: terminating prior solver before relaunch");
                terminate_project_run(&root);
            }
            let released = match session_released(engine, &root, &output_dir, |s, e| in_run(s, e)).await {
                Ok(released) => released,
                Err(error) => {
                    end(error).await;
                    return LaunchOutcome::NotStarted;
                }
            };
            if !released {
                log::info!(target: "ppf::solver", "DoLaunchSolver: the run was ended while the prior solver exited; nothing launched");
                return LaunchOutcome::NotStarted;
            }
        }
        Running::ThisProject => {
            // A run of this project the monitor has not adopted yet (started
            // outside the server). Killing it would end a run nobody asked to
            // end; the state is already Running, so the monitor follows it.
            // Only while this launch still owns the run: one ended during the
            // grace (a Terminate) is followed by nobody, and answered so.
            let (now, now_epoch) = engine.state_and_epoch();
            if !in_run(&now, now_epoch) {
                log::info!(target: "ppf::solver", "DoLaunchSolver: the run was ended before a live run was found; nothing followed");
                return LaunchOutcome::NotStarted;
            }
            // An earlier launch of this server the slot still holds, reaped,
            // is not the run followed: left armed, its exit read as this
            // run's launcher gone, and the live run was reported crashed.
            exit_watch::release_reaped(&root);
            log::info!(target: "ppf::solver", "DoLaunchSolver: a run of this project is already live; following it");
            return LaunchOutcome::Followed;
        }
        Running::Elsewhere => {
            // Another solver runs on the host, not in this project. It is
            // not this server's to kill, and a second run beside it is not
            // started: the launch is refused and the state returns to rest.
            let error = "Another solver is running on this host; it was left running \
                         and this run was not started. If an earlier session left it \
                         behind, stop the other solvers, then start again."
                .to_string();
            // The previous run's record goes, as a launch scrubs it: this
            // Start superseded its verdict. Left on disk, the monitor reads
            // it at rest as news of a run it has not reported, and reports
            // that run's outcome again in place of this refusal.
            let error = match remove_sentinel(&output_dir.join(STATUS_RECORD)) {
                Ok(()) => error,
                Err(e) => format!("{error} The earlier run's status record could not be removed either: {e}."),
            };
            end(error).await;
            return LaunchOutcome::NotStarted;
        }
    }

    // Make sure no leftover sentinel from a previous run trips the
    // monitor before the new solver has a chance to write a frame.
    // The chain scenarios (run → fetch → run) hit exactly this: a
    // terminal ``status.cbor`` from run #1 is still on disk when run #2's
    // first monitor tick fires, and we'd dispatch SolverFinished a
    // few ms after spawn.
    let session_dir = session_dir_for(&root_path);
    // From the scrub to the spawn the launch changes the project's files,
    // under the lock a kill and a delete of them take. A kill of the run
    // before writes its terminate request, signals, and writes it again: a
    // scrub landing between the two left that request beside the new run,
    // whose launch failure was then never reported and whose crash read as a
    // clean stop. A kill or a delete that comes later waits for the spawn,
    // and finds what the launch made. The lock is let go before the run is
    // ended (`end`), whose dispatch may carry out effects of its own.
    let files = engine.lock_project_files().await;
    // STATUS_RECORD / TERMINATE_REQUEST / CRASH_SIGNAL are scrubbed for the
    // same reason: a stale status.cbor, terminate_request or crash_signal from
    // a prior run must not be read by the monitor before the fresh solver
    // writes its own. STATUS_LOCK is deliberately NOT scrubbed: the
    // about-to-spawn solver owns it, and an advisory lock left by a dead prior
    // run is already released by the OS.
    for sentinel in [
        SAVE_AND_QUIT,
        FINISHED,
        STATUS_RECORD,
        TERMINATE_REQUEST,
        CRASH_SIGNAL,
        // A frame-step hold left by a frontend caller would stop a run the
        // add-on launched at that frame and wait an hour for a release.
        HOLD_AT_FRAME,
        HELD,
        INPUTS_UPDATED,
        // The intersections a crashed run left. The monitor reads them with
        // any crash it reports, and neither a resume (which keeps the output)
        // nor a launch that dies before the solver wipes its output removes
        // them, so that crash would carry the earlier run's positions.
        INTERSECTION_RECORDS_JSON,
        // A resumed run that still eases writes its own report again.
        ppf_cts_formats::files::REST_EASING,
        // So does a run with stitches.
        ppf_cts_formats::files::STITCH_GAP,
        // And one resumed from after its stitches joined.
        ppf_cts_formats::files::STITCH_JOIN,
    ] {
        // One that cannot be removed stays for the monitor to read as this
        // run's: the launch is refused instead.
        if let Err(e) = remove_sentinel(&output_dir.join(sentinel)) {
            drop(files);
            end(format!("the earlier run's {sentinel} could not be removed: {e}; this run was not started")).await;
            return LaunchOutcome::NotStarted;
        }
    }

    // A fresh start's live summary is this run's from its first number: the
    // earlier run's channel logs stay until the solver wipes its output at
    // setup, and the summary read them as this run's beside frame 0 (its
    // time per step, Newton steps, contact count). A resume continues the
    // same run, whose numbers they are.
    if resume_from.is_none() {
        let data_dir = ppf_cts_formats::files::session_data_dir(&root_path);
        for (_, file) in crate::response::summary::LIVE_SUMMARY_CHANNELS {
            if let Err(e) = remove_sentinel(&data_dir.join(file)) {
                drop(files);
                end(format!("the earlier run's {file} could not be removed: {e}; this run was not started")).await;
                return LaunchOutcome::NotStarted;
            }
        }
    }

    let load = resume_from.unwrap_or(0);
    let log_path = session_dir.join(STDOUT_LOG);
    let err_path = session_dir.join(ERROR_LOG);
    // A request handled while the launch was on its way (a Delete, which
    // removed the session, or a Terminate) ended the run it was for: the
    // launch makes nothing, neither the session nor its logs. Made first, a
    // Delete's project came back as an empty session with this launch's
    // logs in it. The check is made again under the slot's lock at the
    // spawn, for a request handled from here on.
    {
        let (now, now_epoch) = engine.state_and_epoch();
        if !in_run(&now, now_epoch) {
            log::info!(target: "ppf::solver", "DoLaunchSolver: the run was ended before its launch; nothing made");
            return LaunchOutcome::NotStarted;
        }
    }
    if let Err(e) = ppf_cts_disk::create_dir_all(&session_dir) {
        drop(files);
        end(format!("session dir create failed: {e}")).await;
        return LaunchOutcome::NotStarted;
    }

    // Build the command. On Windows the run script is a .bat file that cmd.exe
    // takes from the environment variable `LAUNCHER_ENV`, so no part of the
    // user's path is on its command line. A full path there is read again by
    // cmd, which drops the quotes around one holding `&`, `(`, `)` or `^`
    // (`C:\Program Files (x86)\...`, a folder named `ppf (1)`), and the
    // standard library refuses to start a batch file whose path holds `%` or
    // `^`. A name relative to the working directory does not work either: cmd
    // cannot have a network (`\\server\share`) working directory and moves to
    // the Windows folder. The variable is expanded once, inside quotes, and
    // `/s` keeps those quotes; `raw_args` below is that part. The switches are
    // the ones the standard library starts a batch file with: extensions on,
    // delayed expansion off (a `!` stays a `!`), no AutoRun. The script itself
    // names everything by full path. On Unix the script goes to bash, so it
    // doesn't need its execute bit set.
    #[cfg(target_os = "windows")]
    let (program, args, cmd_path): (std::ffi::OsString, Vec<String>, PathBuf) = {
        let cmd_path = session_dir.join(ppf_cts_formats::files::COMMAND_BAT);
        (
            "cmd.exe".into(),
            ["/e:ON", "/v:OFF", "/d", "/s", "/c"].map(String::from).into(),
            cmd_path,
        )
    };
    #[cfg(not(target_os = "windows"))]
    let (program, args, cmd_path): (std::ffi::OsString, Vec<String>, PathBuf) = {
        let cmd_path = session_dir.join(ppf_cts_formats::files::COMMAND_SH);
        (
            "bash".into(),
            vec![
                cmd_path.to_string_lossy().to_string(),
                // Use ``--load=N`` (single token) instead of two
                // separate args: the solver's clap parser treats a
                // bare ``-1`` as a flag and rejects it ("Found
                // argument '-1' which wasn't expected").
                format!("--load={}", load),
            ],
            cmd_path,
        )
    };

    if !cmd_path.disk_exists() {
        drop(files);
        end(format!("solver run script not found: {}", cmd_path.display())).await;
        return LaunchOutcome::NotStarted;
    }

    let stdout_file = match ppf_cts_disk::File::create(&log_path) {
        Ok(f) => f,
        Err(e) => {
            drop(files);
            end(format!("stdout open: {e}")).await;
            return LaunchOutcome::NotStarted;
        }
    };
    let stderr_file = match ppf_cts_disk::File::create(&err_path) {
        Ok(f) => f,
        Err(e) => {
            drop(files);
            end(format!("stderr open: {e}")).await;
            return LaunchOutcome::NotStarted;
        }
    };

    let mut cmd = tokio::process::Command::new(&program);
    if resumed_from.is_empty() {
        cmd.env_remove(ppf_cts_formats::status::RESUMED_FROM_ENV);
    } else {
        cmd.env(ppf_cts_formats::status::RESUMED_FROM_ENV, &resumed_from);
    }
    cmd.args(&args);
    // Use ``--load=N`` (single token) here as on Unix above.
    #[cfg(target_os = "windows")]
    cmd.env(LAUNCHER_ENV, &cmd_path)
        .raw_arg(format!("\"\"%{LAUNCHER_ENV}%\" --load={load}\""));
    cmd.current_dir(&root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::from(stdout_file))
        .stderr(std::process::Stdio::from(stderr_file));

    // Detach so a server shutdown doesn't tear down the long-running
    // solver. On Unix, start_new_session(true) puts the child in its
    // own session group so a Ctrl-C on the server doesn't propagate.
    #[cfg(unix)]
    {
        // tokio::process::Command re-exports the std builder; this
        // is the same flag used by frontend/_session_.py's
        // start_new_session=True branch.
        cmd.process_group(0);
    }

    // A Save and Quit asked of this run while its launch was on its way put
    // its request in the session before the scrub above may have removed
    // it, and the state says Saving: the request goes back, after the scrub,
    // for the solver to find (its setup keeps it). One asked after this look
    // is written after the scrub by its own effect.
    let (now, now_epoch) = engine.state_and_epoch();
    if in_run(&now, now_epoch) && now.solver == Solver::Saving {
        // The launch holds the project's files already.
        super::session::write_save_request(engine, &root).await;
    }

    log::info!(
        target: "ppf::solver",
        "DoLaunchSolver: spawning {} {args:?} (cwd={root}, load={load})",
        program.to_string_lossy()
    );
    let current = || {
        let (s, e) = engine.state_and_epoch();
        in_run(&s, e)
    };
    let spawned_at = exit_watch::spawn(&root, &mut cmd, current);
    drop(files);
    let Some((launch, spawned)) = spawned_at else {
        // A request handled meanwhile (a Terminate, a Delete) ended the run
        // this launch was for.
        log::info!(target: "ppf::solver", "DoLaunchSolver: the run was ended before its launch; nothing started");
        return LaunchOutcome::NotStarted;
    };
    match spawned {
        Ok(mut child) => {
            log::info!(target: "ppf::solver", "DoLaunchSolver: solver pid={:?}", child.id());
            // Reap the launcher in the background and keep its exit status.
            // The monitor stays the authoritative lifecycle source (it reads
            // the solver-authored status.cbor); this status is corroborating
            // evidence, and the only witness left when the solver is killed by
            // a signal it cannot catch. Awaiting does not kill the child
            // (`kill_on_drop` is false) and `process_group(0)` above already
            // provides the signal isolation the detach is for, so the solver
            // still outlives a server shutdown.
            tokio::spawn(async move {
                let root = &launch.root;
                match child.wait().await {
                    Ok(status) => {
                        log::info!(
                            target: "ppf::solver",
                            "solver launcher for {root} exited: {status}"
                        );
                        exit_watch::record(&launch, status);
                    }
                    Err(e) => {
                        log::warn!(
                            target: "ppf::solver",
                            "could not reap the solver launcher for {root}: {e}"
                        );
                        // No status will ever arrive for this launch. Hand the
                        // slot back so the monitor's liveness witness falls
                        // through to the process scan; an armed slot with
                        // nothing to record reads as "still starting" forever.
                        exit_watch::release(&launch);
                    }
                }
            });
            LaunchOutcome::Spawned
        }
        Err(e) => {
            // Nothing was spawned, and `exit_watch::spawn` has freed the slot.
            end(format!("spawn: {e}")).await;
            LaunchOutcome::NotStarted
        }
    }
}

/// End the run a Start or Resume began when its launch starts no solver:
/// the error says why, and the state returns to rest. Left Running, the
/// server would report a run that does not exist and refuse every other
/// project while it waits on it, and the monitor would in time replace the
/// cause with a report of a solver that exited before it started. Only
/// while the state still tracks that run (`epoch`): a run begun since is
/// not this launch's to end.
/// [`launch_solver`], watched: a launch that panics gives no outcome, and
/// the run it was for stayed starting for good, with no solver and no
/// `SolverLaunched` for the monitor to judge it by. Its run is ended with
/// the panic's message, as a launch that fails is, and nothing was started.
pub(super) async fn launch_solver_supervised(
    engine: &ServerEngine,
    state: &ppf_cts_core::state::ServerState,
    epoch: u64,
    resume_from: Option<i32>,
) -> LaunchOutcome {
    let task = {
        let engine = engine.clone();
        let state = state.clone();
        tokio::spawn(async move { launch_solver(&engine, &state, epoch, resume_from).await })
    };
    supervised_outcome(engine, &state.root, epoch, state.resumable, task).await
}

/// The outcome of the launch `task`, or, for one that ended without one,
/// its run ended with why.
async fn supervised_outcome(
    engine: &ServerEngine,
    root: &str,
    epoch: u64,
    resumable: bool,
    task: tokio::task::JoinHandle<LaunchOutcome>,
) -> LaunchOutcome {
    let e = match task.await {
        Ok(outcome) => return outcome,
        Err(e) => e,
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
    end_unlaunched_run(
        engine,
        root,
        epoch,
        resumable,
        format!("The solver's launch stopped without an outcome ({why}); start again."),
    )
    .await;
    LaunchOutcome::NotStarted
}

async fn end_unlaunched_run(engine: &ServerEngine, root: &str, epoch: u64, resumable: bool, error: String) {
    log::error!(target: "ppf::solver", "DoLaunchSolver: {error}");
    // The error and the end of the run, as one step: dispatched apart, a
    // Terminate between them ended the run first, the end was then dropped
    // with its epoch, and the launch's error stood over the Terminate.
    let effects = engine
        .dispatch_all_in_epoch(vec![Event::ErrorOccurred { error }, Event::SolverFinished { resumable }], epoch)
        .unwrap_or_default();
    super::execute_re_entrant(engine, effects).await;
    // A Save and Quit taken for this run has no run to read it, and would stay
    // for the next one started outside. Left where a solver holds the session:
    // the request may be that run's.
    let output = ppf_cts_formats::files::session_output_dir(std::path::Path::new(root));
    match ppf_cts_formats::status::lock::is_held_by_other(&output) {
        Ok(false) => super::session::forget_save_request(engine, std::path::Path::new(root)).await,
        Ok(true) => {}
        Err(e) => log::error!(
            target: "ppf::solver",
            "whether a run holds {} is not known, so its save request is left: {e}",
            output.display()
        ),
    }
}

/// Copy the shell to `bin`, a solver's name, and say whether it can be run.
///
/// A program and not a script, because macOS reports a script as its
/// interpreter. There `/bin/sh` runs another shell in its place, so bash is
/// copied, and the copy is signed again: macOS kills a copy of one of its own
/// programs at once. Copied by a child, so this process never holds the file
/// open for writing when another test forks.
#[cfg(all(test, unix))]
fn copy_shell_as_solver(bin: &std::path::Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    let mac = cfg!(target_os = "macos");
    let ran = |program: &str, args: &[&std::ffi::OsStr]| {
        std::process::Command::new(program).args(args).status().is_ok_and(|s| s.success())
    };
    let shell = if mac { "/bin/bash" } else { "/bin/sh" };
    ran("cp", &[shell.as_ref(), bin.as_ref()])
        && ppf_cts_disk::set_permissions(bin, std::fs::Permissions::from_mode(0o755)).is_ok()
        && (!mac
            || ran(
                "/usr/bin/codesign",
                &["--force".as_ref(), "--sign".as_ref(), "-".as_ref(), bin.as_ref()],
            ))
}

/// A process the solver scan takes for a running solver of the project whose
/// session output is `output`: it carries a solver's name and that `--output`
/// on its command line, and waits on its input. `None` where the host cannot
/// make one, or does not report it under that name. Hold
/// [`exit_watch::TEST_LOCK`] while it runs: every test that scans for solvers
/// or ends them takes it.
#[cfg(all(test, unix))]
pub(crate) fn test_solver(
    output: &std::path::Path,
) -> Option<(tempfile::TempDir, std::process::Child)> {
    use std::process::{Command, Stdio};
    crate::engine::keep_test_scans_in_their_process_tree();
    let dir = tempfile::tempdir().ok()?;
    let bin = dir.path().join("ppf-contact-test");
    if !copy_shell_as_solver(&bin) {
        return None;
    }
    let mut child = Command::new(&bin)
        .args(["-c", "read line", "solver"])
        .arg("--output")
        .arg(output)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !solver_busy_for_check() {
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    Some((dir, child))
}

/// A [`test_solver`] started outside this process's tree, as a notebook or a
/// session's run script starts one: its starter exits at once, so it is no
/// descendant of this process. Its pid, or `None` where the host cannot make
/// one or does not report it under a solver's name. The caller ends it
/// ([`kill_test_process`]).
#[cfg(all(test, unix))]
pub(crate) fn outside_test_solver(output: &std::path::Path) -> Option<(tempfile::TempDir, u32)> {
    use std::process::Command;
    let dir = tempfile::tempdir().ok()?;
    let bin = dir.path().join("ppf-contact-test");
    if !copy_shell_as_solver(&bin) {
        return None;
    }
    let started = Command::new("sh")
        .arg("-c")
        .arg(r#""$0" -c 'i=0; while [ $i -lt 120 ]; do sleep 1; i=$((i+1)); done' solver --output "$1" </dev/null >/dev/null 2>&1 & echo $!"#)
        .arg(&bin)
        .arg(output)
        .output()
        .ok()?;
    let pid: u32 = String::from_utf8_lossy(&started.stdout).trim().parse().ok()?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        let mut sys = sysinfo::System::new();
        let p = sysinfo::Pid::from_u32(pid);
        sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[p]), true);
        if sys.process(p).is_some_and(|q| q.name().to_string_lossy().contains("ppf-contact")) {
            return Some((dir, pid));
        }
        if std::time::Instant::now() >= deadline {
            kill_test_process(pid);
            return None;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// End the test process `pid` ([`outside_test_solver`]).
#[cfg(all(test, unix))]
pub(crate) fn kill_test_process(pid: u32) {
    // SAFETY: kill(2) only sends a signal.
    unsafe {
        libc::kill(pid as libc::pid_t, libc::SIGKILL);
    }
}

/// Whether the process `pid` is up and not a zombie.
#[cfg(all(test, unix))]
pub(crate) fn test_process_alive(pid: u32) -> bool {
    let mut sys = sysinfo::System::new();
    let p = sysinfo::Pid::from_u32(pid);
    sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[p]), true);
    sys.process(p).is_some_and(|q| !matches!(q.status(), sysinfo::ProcessStatus::Zombie))
}

#[cfg(test)]
mod tests {
    /// A file an earlier run left: nothing to do when it is not there, an
    /// error when it is and cannot be removed; a record that cannot be read
    /// does not count as ended, and a lock that cannot be examined is an
    /// error the launch refuses on.
    #[test]
    fn launch_leftovers_that_cannot_be_dealt_with_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("status.cbor");
        remove_sentinel(&p).unwrap();
        ppf_cts_disk::write(&p, b"x").unwrap();
        remove_sentinel(&p).unwrap();
        assert!(!p.disk_exists());
        ppf_cts_disk::create_dir_all(p.join("inner")).unwrap();
        assert!(remove_sentinel(&p).is_err());
        assert!(!record_ended(dir.path()));
        ppf_cts_disk::create_dir_all(dir.path().join(ppf_cts_formats::files::STATUS_LOCK)).unwrap();
        // The lock's own examination, not `running_solver`: that reads the lock
        // only when a solver is seen, and the scan is process-wide, so a solver
        // another test has up at that moment decides it.
        assert!(ppf_cts_formats::status::lock::is_held_by_other(dir.path()).is_err());
    }
    use super::*;
    use ppf_cts_core::events::Event;
    use ppf_cts_formats::status::lock;

    /// A Running state of project p at `root`, its launch on its way.
    fn launching_engine(root: &std::path::Path) -> ServerEngine {
        let engine = ServerEngine::new(crate::config::EngineConfig::default());
        engine.land_upload("p", root.to_str().unwrap(), Event::upload_landed("uid"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        engine.dispatch(Event::StartRequested);
        assert_eq!(engine.state().solver, Solver::Running);
        engine
    }

    fn running(s: &ppf_cts_core::state::ServerState, _: u64) -> bool {
        matches!(s.solver, Solver::Running | Solver::Saving)
    }

    // A relaunch over a solver of the project that is ending: the launch goes
    // on only once that solver has released the session's liveness lock,
    // since the new solver refuses to start beside it.
    #[tokio::test]
    async fn a_relaunch_waits_for_the_ending_solver_to_release_the_session() {
        let dir = tempfile::tempdir().unwrap();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let engine = launching_engine(dir.path());
        let ending = lock::acquire(&out).unwrap();
        let released = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r = released.clone();
        let exits = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            r.store(true, std::sync::atomic::Ordering::SeqCst);
            drop(ending);
        });
        let root = dir.path().to_str().unwrap().to_string();
        assert!(session_released(&engine, &root, &out, running).await.unwrap());
        assert!(released.load(std::sync::atomic::Ordering::SeqCst), "launched while the ending solver held the session");
        exits.join().unwrap();
    }

    // A Delete over a run removes the folder only once the solver told to
    // stop has let go of the session: removed under it, the folder was left
    // half removed by the files the ending solver still wrote.
    #[tokio::test]
    async fn a_delete_waits_for_the_ending_solver_to_let_go() {
        let dir = tempfile::tempdir().unwrap();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let ending = lock::acquire(&out).unwrap();
        let released = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r = released.clone();
        let exits = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            r.store(true, std::sync::atomic::Ordering::SeqCst);
            drop(ending);
        });
        let root = dir.path().to_str().unwrap().to_string();
        project_solvers_gone(&root).await.unwrap();
        assert!(released.load(std::sync::atomic::Ordering::SeqCst), "the delete went ahead while the solver held the session");
        exits.join().unwrap();
        assert!(project_solvers_gone(&root).await.is_ok(), "a session nobody holds");
    }

    // The run the launch is for is ended (a Terminate) while the ending solver
    // still holds the session: the wait ends, and nothing is launched.
    #[tokio::test]
    async fn a_relaunch_ended_while_waiting_launches_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let engine = launching_engine(dir.path());
        let _ending = lock::acquire(&out).unwrap();
        engine.dispatch(Event::TerminateRequested);
        let root = dir.path().to_str().unwrap().to_string();
        assert!(!session_released(&engine, &root, &out, running).await.unwrap());
    }

    // The run the launch is for is ended while the ending solver lets go: the
    // lock is free, and the launch still goes no further.
    #[tokio::test]
    async fn a_relaunch_ended_as_the_session_is_released_launches_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let engine = launching_engine(dir.path());
        engine.dispatch(Event::TerminateRequested);
        let root = dir.path().to_str().unwrap().to_string();
        assert!(!session_released(&engine, &root, &out, running).await.unwrap());
    }

    // A holder of the session the kill does not reach (not a solver this
    // server can see): the wait ends in an error a grace after the kill,
    // where before it ran on until a Terminate, the Start unanswered.
    #[tokio::test(start_paused = true)]
    async fn a_relaunch_over_a_holder_the_kill_misses_is_refused() {
        let _slot = super::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let engine = launching_engine(dir.path());
        let _held = lock::acquire(&out).unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let waited = tokio::time::timeout(
            ENDING_SOLVER_GRACE * 4,
            session_released(&engine, &root, &out, running),
        )
        .await
        .expect("the wait never ended");
        assert!(waited.unwrap_err().contains("still holds the session"));
    }

    // A launch that panics ends its run with the panic's message, so the run
    // does not stay starting with no solver; one with an outcome is left to it.
    #[tokio::test]
    async fn a_launch_that_panics_ends_its_run() {
        let dir = tempfile::tempdir().unwrap();
        let engine = launching_engine(dir.path());
        let (_, epoch) = engine.state_and_epoch();
        // A save taken for the run that never started goes with it.
        let output = ppf_cts_formats::files::session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&output).unwrap();
        let request = output.join(ppf_cts_formats::files::SAVE_AND_QUIT);
        ppf_cts_disk::write(&request, "").unwrap();
        let task = tokio::spawn(async { panic!("rig: the launch panicked") });
        let outcome = super::supervised_outcome(&engine, dir.path().to_str().unwrap(), epoch, false, task).await;
        assert_eq!(outcome, LaunchOutcome::NotStarted);
        let s = engine.state();
        assert!(!running(&s, 0), "{s:?}");
        assert!(s.error.contains("rig: the launch panicked"), "{}", s.error);
        assert!(!request.disk_exists(), "the save request of a run that never started stayed");

        let engine = launching_engine(dir.path());
        let (_, epoch) = engine.state_and_epoch();
        let task = tokio::spawn(async { LaunchOutcome::Spawned });
        let outcome = super::supervised_outcome(&engine, dir.path().to_str().unwrap(), epoch, false, task).await;
        assert_eq!(outcome, LaunchOutcome::Spawned);
        assert!(running(&engine.state(), 0));
    }

    // A relaunch over an ending solver of the project stops it only while the
    // run it is for is the one the state tracks: a run taken up since (the
    // monitor adopting one started outside after a Terminate) is live at
    // another epoch, and is left running.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_relaunch_kills_no_run_taken_up_after_its_own_ended() {
        use ppf_cts_formats::status::{self, lock, Outcome, Phase, RunStatus};
        let _slot = super::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let out = super::session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let Some((_bin, pid)) = super::outside_test_solver(&out) else { return };
        let ended = RunStatus {
            phase: Phase::Ended, frame: 3, sim_time: 0.0, resumable: false,
            outcome: Some(Outcome::Finished), seq: 4, pid: 0,
            launch_id: "earlier00000".into(), start_frame: Some(0),
            parent_launch_id: String::new(),
        };
        status::write_terminal(&out, &ended).unwrap();
        let held = lock::acquire(&out).unwrap();
        let engine = launching_engine(dir.path());
        let (state, epoch) = engine.state_and_epoch();
        engine.dispatch(Event::TerminateRequested);
        engine.dispatch(Event::StartRequested);
        let (now, now_epoch) = engine.state_and_epoch();
        let outcome = super::launch_solver(&engine, &state, epoch, None).await;
        let alive = ppf_cts_disk::exists(format!("/proc/{pid}"));
        drop(held);
        super::kill_test_process(pid);
        assert!(running(&now, 0) && now_epoch != epoch, "{now:?}");
        assert_eq!(outcome, LaunchOutcome::NotStarted);
        assert!(alive, "the run taken up since was killed");
    }

    // A launch that finds a live run of the project follows it only while the
    // run it is for is current, and lets go of an earlier launch's reaped
    // exit; one whose run was ended (a Terminate) follows nothing.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_launch_follows_a_live_run_only_for_its_own_run() {
        use ppf_cts_formats::status::lock;
        let _slot = super::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let out = super::session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let Some((_bin, pid)) = super::outside_test_solver(&out) else { return };
        let held = lock::acquire(&out).unwrap();

        let earlier = super::exit_watch::arm(&root);
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt as _;
            super::exit_watch::record(&earlier, std::process::ExitStatus::from_raw(0));
        }
        let engine = launching_engine(dir.path());
        let (state, epoch) = engine.state_and_epoch();
        let followed = super::launch_solver(&engine, &state, epoch, None).await;
        let slot_after = super::exit_watch::snapshot(&root).1;

        let ended = launching_engine(dir.path());
        let (state, epoch) = ended.state_and_epoch();
        ended.dispatch(Event::TerminateRequested);
        let error_before = ended.state().error.clone();
        let refused = super::launch_solver(&ended, &state, epoch, None).await;
        let error_after = ended.state().error.clone();

        drop(held);
        super::kill_test_process(pid);
        super::exit_watch::disarm(&root);
        assert_eq!(followed, LaunchOutcome::Followed);
        assert!(!slot_after, "the earlier launch's reaped exit stayed armed");
        assert_eq!(refused, LaunchOutcome::NotStarted);
        assert_eq!(error_after, error_before, "a refusal was reported over the Terminate");
    }

    // A launch removes an ended record, then waits out the grace. A run of the
    // project started outside after the ending solver exited is followed, not
    // read as the ending one (which the launch kills); while a solver the
    // launch saw ending still runs, the session is still the ending one's.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_run_started_outside_during_the_grace_is_followed() {
        use ppf_cts_formats::status::lock;
        let _slot = super::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let out = super::session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let Some((_bin, pid)) = super::outside_test_solver(&out) else { return };
        let held = lock::acquire(&out).unwrap();
        let gone = [u32::MAX - 7];
        let after_exit = super::running_solver(&root, &out, Some(&gone)).await.unwrap();
        let still_ending = super::running_solver(&root, &out, Some(&[pid])).await.unwrap();
        drop(held);
        super::kill_test_process(pid);
        assert!(matches!(after_exit, super::Running::ThisProject), "the outside run was read as ending");
        assert!(matches!(still_ending, super::Running::Dying));
    }

    // The ending solver is no longer named as the project's while it still
    // holds the session (an exiting process), and the scan still sees it, a
    // child of this server: the session is still the ending one's, not a live
    // run to follow. Here a child solver that names another session stands in
    // for the one the scan can no longer attribute.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_ending_solver_gone_from_the_scan_is_not_followed() {
        use ppf_cts_formats::status::lock;
        let _slot = super::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let out = super::session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let bin = dir.path().join("ppf-contact-test");
        if !super::copy_shell_as_solver(&bin) {
            return;
        }
        let mut child = std::process::Command::new(&bin)
            .arg("-c")
            .arg("i=0; while [ $i -lt 120 ]; do sleep 1; i=$((i+1)); done")
            .spawn()
            .unwrap();
        let held = lock::acquire(&out).unwrap();
        let exiting = [u32::MAX - 7];
        let running = super::running_solver(&root, &out, Some(&exiting)).await.unwrap();
        drop(held);
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(matches!(running, super::Running::Dying), "an exiting solver was read as a live run");
    }
}
