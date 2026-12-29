// File: crates/ppf-cts-server/src/monitor.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Background tokio task that polls the project and dispatches
// solver-monitor events into the engine. Classification reads the
// solver-authored `status.cbor` record (`ppf_cts_formats::status`) as the
// single source of truth: phase + terminal Outcome drive
// frame/initialized/saving/finished/crashed, and a missing terminal
// Outcome with the owning process confirmed dead (the liveness lock is
// free AND the owning pid is gone, via `status::lock`) is an abrupt crash
// by construction. Liveness is judged from this project's own `status.lock`
// and the owning pid, never from the global `solver_busy` scan, because that
// scan matches any host process named "ppf-contact" and a neighboring
// checkout's solver would otherwise suppress this project's verdict. The one
// window those two cannot cover is the stretch between exec and
// `status_writer::init`, where neither a record nor a lock file exists yet;
// there the witness is `exit_watch`, the reaped status of the launcher this
// server spawned. For a run this server did not spawn, which has no launcher
// of ours to wait for, the fallback is a scan for a solver whose command line
// names this project's session.
// `project_resumable` reports whether a `state_<N>.bin.gz` checkpoint exists.
//
// When a run dies without a terminal outcome, `classify_abrupt` names the
// cause from a closed set of witnesses (the solver's own signal record and
// the launcher's exit status) and reports "unknown, here are the raw facts"
// for anything else. It deliberately cannot read the logs.

use ppf_cts_disk::PathExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ppf_cts_core::datamodel::project_resumable;
use ppf_cts_core::events::Event;
use ppf_cts_core::state::{Build, Data, Solver};
use ppf_cts_formats::files::{
    session_dir as session_dir_for, session_output_dir, DATA_PICKLE, ERROR_LOG,
    INTERSECTION_RECORDS_JSON, PARAM_PICKLE, STDOUT_LOG, TERMINATE_REQUEST,
};
use ppf_cts_formats::status::{self, lock, signal_name, signal_sidecar, CrashKind, Outcome, Phase};
use ppf_cts_formats::FormatError;
use serde::Deserialize;

use crate::engine::ServerEngine;
use crate::executor::EffectExecutor;

/// Spawn the monitor task. Returns a `JoinHandle` so the caller can
/// await it on shutdown. The task runs forever; drop the handle
/// (or call `abort`) to tear it down.
///
/// The loop runs as a task of its own under this one: a panic inside a tick
/// ends only that task, which is logged and started again. Unwatched, it
/// ended the monitor for good, and no frame, finish, crash or adoption was
/// reported again until the server restarted.
pub fn spawn_monitor(
    engine: ServerEngine,
    executor: Arc<dyn EffectExecutor>,
) -> tokio::task::JoinHandle<()> {
    supervise(move || tokio::spawn(monitor_loop(engine.clone(), executor.clone())))
}

/// Run the task `start` makes, and start it again when it panics.
fn supervise<F>(start: F) -> tokio::task::JoinHandle<()>
where
    F: Fn() -> tokio::task::JoinHandle<()> + Send + 'static,
{
    tokio::spawn(async move {
        loop {
            let mut inner = AbortOnDrop(start());
            // The loop never returns: it ends only by a panic, or by the
            // runtime shutting it down (the supervisor goes with it).
            match (&mut inner.0).await {
                Err(e) if e.is_panic() => {
                    log::error!(target: "ppf::monitor", "the monitor task panicked ({e}); starting it again");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
                _ => return,
            }
        }
    })
}

/// A task that is ended when its owner is: aborting the supervisor must not
/// leave the loop under it running.
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

async fn monitor_loop(engine: ServerEngine, executor: Arc<dyn EffectExecutor>) {
    let interval_ms = engine.config().monitor_interval_ms;
    let grace_ms = engine.config().solver_startup_grace_ms;
    let mut ticker = tokio::time::interval(Duration::from_millis(interval_ms));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut ctx = MonitorContext::default();
    loop {
        ticker.tick().await;
        if let Err(e) = tick(&engine, executor.as_ref(), &mut ctx, grace_ms).await {
            log::error!(target: "ppf::monitor", "monitor tick failed: {e}");
        }
    }
}

#[derive(Default)]
struct MonitorContext {
    last_solver_state: Solver,
    /// `tokio::time::Instant` is monotonic and avoids wall-clock
    /// jumps. None until the solver enters Running for the first
    /// time.
    solver_started_at: Option<tokio::time::Instant>,
    /// The engine's epoch when this tick read the state it decides on
    /// (`ServerEngine::state_and_epoch`). Every event the tick dispatches
    /// carries it, and is dropped if the state has moved on since.
    epoch: u64,
    /// The refusal this monitor put in the state's error because a session
    /// could not be examined, held until a tick examines it again.
    unexamined: Option<String>,
    /// Whether this tick's own examination failed.
    unexamined_now: bool,
    /// The events the tick dispatched, for the replay of the state machine's
    /// spec.
    #[cfg(feature = "replay")]
    told: Vec<Event>,
}

async fn tick(
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    ctx: &mut MonitorContext,
    grace_ms: u64,
) -> Result<(), MonitorError> {
    ctx.unexamined_now = false;
    follow(engine, executor, ctx, grace_ms).await?;
    // Nothing failed this time, so the refusal no longer holds: it was left
    // standing over a run followed again, until another error replaced it.
    if !ctx.unexamined_now {
        if let Some(error) = ctx.unexamined.take() {
            ctx.epoch = engine.state_and_epoch().1;
            dispatch_in_epoch(engine, executor, ctx, Event::ErrorWithdrawn { error }).await;
        }
    }
    Ok(())
}

/// One look at the run, and what it says dispatched.
async fn follow(
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    ctx: &mut MonitorContext,
    grace_ms: u64,
) -> Result<(), MonitorError> {
    let (mut s, epoch) = engine.state_and_epoch();
    ctx.epoch = epoch;

    // External-solver adoption. If the engine thinks the solver is
    // idle but a `ppf-contact` process is live under our project
    // root, JupyterLab (or any other notebook) launched a run that
    // didn't go through our effect pipeline. The run must be THIS
    // project's: the solver scan sees any solver on the host, and adopting
    // another project's run would poll this project's status record, find
    // none, and report a crash for a run that is fine. The liveness lock in
    // this project's session is the project-scoped witness; a run that has
    // not taken it yet is adopted on a later tick. Promote state to
    // `Running` so the rest of this tick drives frame / finish /
    // crash transitions normally; otherwise the addon's status panel
    // would stay frozen at "Ready to Run" for the entire run. The
    // build-pipeline guard skips adoption while we're already running
    // a build (the build subprocess can briefly look like a busy
    // ppf-contact descendant on some platforms).
    //
    // A crash is over too: a run resumed from a notebook after it is
    // adopted from Failed as from Idle, and the crash's report goes with the
    // adoption.
    //
    // Not a run that wrote its outcome and is still exiting, a crashed one
    // included: it holds its lock until it is gone, and the tick that read
    // its outcome already ended it. Adopting it would report it running
    // again until the same tick read the outcome once more, on every tick of
    // its exit. A run started since scrubbed that record before it took the
    // lock. The record is read before the lock: a writer up when its outcome
    // was read is passed over, and one already gone then holds no lock
    // later, so a lock seen held after that is a run started since. Read the
    // other way round, a writer that exited between the two reads was
    // adopted.
    //
    // The process scan comes last, after the lock that already ties the run
    // to this project, and sees the project's own solvers on the whole host:
    // a scan narrowed to this server's descendants would never see a run of
    // the project started outside, which is the run this branch is for.
    if matches!(s.solver, Solver::Idle | Solver::Failed)
        && s.build != Build::Building
        && !s.root.is_empty()
        && !ended_run_exiting(&output_dir(Path::new(&s.root)))
        // Not a run asked to stop that is still on its way out: followed
        // again, it reads as running after its Terminate. A run started
        // since scrubbed the request as it took the session.
        && !match terminate_requested(&output_dir(Path::new(&s.root))) {
            Ok(asked) => asked,
            Err(e) => return refuse_unprobed(engine, executor, ctx, &output_dir(Path::new(&s.root)), &e).await,
        }
        && match lock::is_held_by_other(&output_dir(Path::new(&s.root))) {
            Ok(held) => held,
            Err(e) => return refuse_unprobed(engine, executor, ctx, &output_dir(Path::new(&s.root)), &e).await,
        }
        && crate::executor::solver::solver_seen(&s.root)
    {
        let root = PathBuf::from(&s.root);
        let has_data_on_disk = root.join(DATA_PICKLE).disk_exists()
            && root.join(PARAM_PICKLE).disk_exists();
        let has_app_on_disk = crate::executor::build_marker(&root).disk_exists();
        #[cfg(test)]
        tests::before_verdict(&root, engine);
        // The run in progress was not spawned here, so any launcher status
        // still in the slot belongs to an earlier launch of this same
        // project. Release it: an absent witness reports "no exit status was
        // captured", which is the honest answer, while a stale one would be
        // quoted as this run's exit code.
        //
        // That launch alone, and only once the adoption is accepted. A Start
        // accepted since the state was read moves the epoch, and the launch
        // it spawns holds the slot under a token of its own: released here,
        // its launcher's status would never be recorded, and a Terminate
        // before its solver starts would find no launcher to end.
        let adopted = Event::ExternalSolverAdopted { has_data_on_disk, has_app_on_disk };
        let accepted = adopt(engine, executor, ctx, &s.root, adopted).await;
        (s, ctx.epoch) = engine.state_and_epoch();
        // Only for the run adopted. A dropped adoption (a Start landed since
        // the state was read) leaves the run that Start began to the edge
        // below, which gives it its own grace: past-dated here, a launch
        // with no armed launcher was judged with none.
        if accepted {
            // Past-date the start instant so the grace check below treats
            // the long-running external solver as already past its window.
            ctx.solver_started_at = Some(
                tokio::time::Instant::now()
                    .checked_sub(Duration::from_millis(grace_ms.saturating_add(1000)))
                    .unwrap_or_else(tokio::time::Instant::now),
            );
            ctx.last_solver_state = s.solver;
        }
    }

    // Post-mortem external adoption. Mirror of the live-adoption block
    // above for the case where an external run (typically command.sh /
    // a JupyterLab notebook) has already reached a terminal outcome by
    // the time the engine first sees the root: the process is gone so
    // solver_busy() is false, but its terminal status.cbor is on disk.
    // Reading the record (instead of finished.txt) also reports a
    // crashed external run as Failed instead of silently finished.
    // Only while the state reports the project built: a build clears the
    // record as it begins, so a record beside a Built is of a run of that
    // build, while beside a payload not built (an upload replaced the one
    // whose session it ran on) it is a run of another payload's, and its
    // crash told over NO_BUILD reads as this payload's build having failed.
    // A selection does not reconstruct such a crash either.
    //
    // The record is news when its launch is not the one the state was told
    // of (`run_id`), whatever the state's frame and verdict: a selection
    // that rebuilt no crash cleared it, and a run that started and ended
    // between two ticks (a notebook resuming after a crash, from a frame
    // below it) wrote one over the record the state speaks of, and left no
    // other trace. It is told once: its frame names its launch. A record
    // naming no outcome whose run is dead is told as the crash a selection
    // rebuilds from it. A record naming no launch is a torn one the server
    // sealed itself, over a crash it reported as it sealed it.
    //
    // The ended record of the state's own run, over a state at frame 0, is
    // told the frame the run reached, and nothing else: a crash a selection
    // rebuilt from it (Failed, frame 0, the record's launch) is the record's
    // already, and one a Terminate dismissed since (Idle) stays dismissed.
    //
    // Nothing is told while a launch for the project is on its way: the Start
    // or Resume that asked for it superseded the record, which the launch
    // removes as it begins, and a Terminate before the launch leaves the
    // state at rest beside it for that moment. Told then, the earlier run's
    // verdict would stand in place of the Terminate. Read before the record.
    if matches!(s.solver, Solver::Idle | Solver::Failed)
        && s.build == Build::Built
        && !s.root.is_empty()
        && s.data == Data::Uploaded
        && !engine.supersedes(&s.root)
    {
        let root = PathBuf::from(&s.root);
        let out = output_dir(&root);
        // At rest a record that is absent or cannot be read is no news: a
        // torn or dead-run record is the crash a selection reports
        // (reconcile_project_from_disk), and a run that ends torn while it is
        // followed is told by the active branch below.
        let at_rest = status::read(&out);
        if let Ok(Some(rec)) = at_rest {
            let frame_of_its_run = Event::SolverFrameUpdated {
                frame: rec.frame,
                run_id: rec.launch_id.clone(),
                run_start_frame: rec.start_frame,
                run_parent_id: rec.parent_launch_id.clone(),
            };
            if rec.launch_id == s.run_id {
                let ended = rec.outcome.is_some()
                    || match record_of_dead_run(&out, &rec) {
                        Ok(dead) => dead,
                        Err(e) => return refuse_unprobed(engine, executor, ctx, &out, &e).await,
                    };
                if s.frame == 0 && rec.frame > 0 && ended {
                    dispatch_in_epoch(engine, executor, ctx, frame_of_its_run).await;
                    (s, ctx.epoch) = engine.state_and_epoch();
                }
            } else if let Some(outcome) = if rec.launch_id.is_empty() {
                None
            } else {
                match ended_outcome(&out, &rec) {
                    Ok(outcome) => outcome,
                    Err(e) => return refuse_unprobed(engine, executor, ctx, &out, &e).await,
                }
            } {
                dispatch_in_epoch(engine, executor, ctx, frame_of_its_run).await;
                match outcome {
                    Outcome::Crashed { sub_kind, detail } => {
                        report_crash_kind(engine, executor, ctx, &root, sub_kind, &detail).await?;
                    }
                    _ => {
                        let resumable = rec.resumable || project_resumable(&root);
                        dispatch_in_epoch(
                            engine,
                            executor,
                            ctx,
                            Event::SolverFinished { resumable },
                        )
                        .await;
                    }
                }
                (s, ctx.epoch) = engine.state_and_epoch();
                ctx.last_solver_state = s.solver;
            }
        }
    }

    // Track the running edge so we can apply the startup grace
    // period before declaring a solver dead. A run starts from FAILED as
    // well as from Idle, so the edge is any state with no run in it: without
    // the timer, a run that dies with no outcome is reported busy for good.
    if matches!(s.solver, Solver::Running | Solver::Saving)
        && !matches!(ctx.last_solver_state, Solver::Running | Solver::Saving)
    {
        ctx.solver_started_at = Some(tokio::time::Instant::now());
    }
    ctx.last_solver_state = s.solver;

    // Only poll when the engine thinks the solver is active.
    if !matches!(s.solver, Solver::Running | Solver::Saving) {
        // Clear the grace timer so the NEXT launch (e.g. the second
        // run in a chain scenario) gets a fresh window. Without this,
        // a Running → Idle → Running cycle that completes between
        // two monitor ticks loses the Idle observation, and the new
        // Running keeps the stale solver_started_at from the prior
        // run -- which is already past the grace window, so the busy
        // check below trips on the still-spawning solver and
        // dispatches SolverFinished instantly.
        ctx.solver_started_at = None;
        return Ok(());
    }
    if s.root.is_empty() {
        return Ok(());
    }
    // A Start or Resume says Running in the transition, and the executor
    // carries the launch out after it: it deals with what runs on the
    // host, scrubs the previous run's files, spawns. A tick in between
    // would read the PREVIOUS run's status record (a resume right after a
    // save and quit finds its SavedAndQuit outcome) and end the new run
    // before it started. The record is this run's only once it launched.
    if !s.launched {
        return Ok(());
    }
    let root = PathBuf::from(&s.root);
    let out_dir = output_dir(&root);
    let elapsed_ok = ctx
        .solver_started_at
        .map(|t| t.elapsed() >= Duration::from_millis(grace_ms))
        .unwrap_or(false);

    // Everything this server knows about the launcher it spawned for this
    // project, if it spawned one, plus whether the launched process is
    // provably gone. Evaluated lazily at each use, and never before the
    // cheaper conditions beside it: the fallback inside [`launcher_witness`]
    // walks every process on the host.
    let read_launcher = || launcher_witness(&s.root);

    // The solver-authored status record (status.cbor) is the single source
    // of truth. A clean exit ALWAYS writes a terminal Outcome, so a missing
    // terminal plus the owning process confirmed dead (the liveness lock is
    // free AND the owning pid is gone) is an abrupt crash by construction.
    // No log scraping, no sentinel files, no substring tables.
    match status::read(&out_dir) {
        Ok(Some(rec)) => {
            // Progress + the in-process initialize() finish come straight
            // from the record the solver updates as it runs.
            // The run's launch goes with its frame: the state speaks of
            // this record from here on.
            if rec.frame != s.frame || rec.launch_id != s.run_id {
                dispatch_in_epoch(
                    engine,
                    executor,
                    ctx,
                    Event::SolverFrameUpdated {
                        frame: rec.frame,
                        run_id: rec.launch_id.clone(),
                        run_start_frame: rec.start_frame,
                        run_parent_id: rec.parent_launch_id.clone(),
                    },
                )
                .await;
            }
            // The record exists, so the program has loaded; it is past
            // initialize() once the record says more than Starting.
            if rec.phase != Phase::Starting {
                if !s.initialized {
                    dispatch_in_epoch(engine, executor, ctx, Event::SolverInitialized).await;
                }
            } else if !s.loaded {
                dispatch_in_epoch(engine, executor, ctx, Event::SolverLoaded).await;
            }
            match rec.outcome {
                Some(Outcome::Finished) => {
                    finish_solver(engine, executor, ctx, &root, false).await;
                }
                Some(Outcome::SavedAndQuit) => {
                    finish_solver(engine, executor, ctx, &root, true).await;
                }
                // Intentional terminate, or an opaque-but-clean terminal
                // stop written by a newer solver this build does not
                // recognize: never a crash.
                Some(Outcome::Terminated { .. }) => {
                    finish_solver(engine, executor, ctx, &root, false).await;
                }
                Some(Outcome::Unknown { ref raw_kind }) => {
                    // A terminal outcome a newer solver wrote and this build
                    // does not recognize. Treated as a clean stop, but named
                    // rather than accepted in silence: an unrecognized
                    // terminal outcome means the two halves are out of sync.
                    log::warn!(
                        target: "ppf::monitor",
                        "status.cbor carries terminal outcome '{raw_kind}', which this \
                         build does not recognize; treating it as a clean stop"
                    );
                    finish_solver(engine, executor, ctx, &root, false).await;
                }
                Some(Outcome::Crashed { sub_kind, detail }) => {
                    report_crash_kind(engine, executor, ctx, &root, sub_kind, &detail).await?;
                }
                None => {
                    // No terminal outcome yet: live, or died abruptly. The
                    // lock and the owning PID are the crux, and the check is
                    // PID-scoped so a second unrelated solver (e.g. another
                    // run sharing the same host) cannot suppress it.
                    //
                    // The pid is the one witness here that goes stale on its
                    // own: pids recycle (32768 by default on Linux) and a run
                    // here is routinely longer than the wrap, so a record can
                    // name a pid that now belongs to something else entirely.
                    // Left as a bare disjunct it outvotes both fresh witnesses
                    // and the run never reaches any verdict. So a reaped
                    // launcher of ours overrides it.
                    //
                    // Only that witness, never the `gone` half of
                    // `launcher_witness`: its process-scan fallback is a weak
                    // NEGATIVE that misses a live solver this server did not
                    // spawn, and overriding a live pid with it would report a
                    // crash on a running solver, which is far worse than the
                    // stale reading it fixes. A run with no launcher of ours
                    // keeps the pid as its witness.
                    let held = match lock::is_held_by_other(&out_dir) {
                        Ok(held) => held,
                        Err(e) => return refuse_unprobed(engine, executor, ctx, &out_dir, &e).await,
                    };
                    let alive = held || (lock::pid_alive(rec.pid) && !our_launcher_was_reaped(&s.root));
                    if alive {
                        if rec.phase == Phase::Saving && s.solver == Solver::Running {
                            dispatch_in_epoch(engine, executor, ctx, Event::SolverSaving).await;
                        }
                    } else if elapsed_ok {
                        let (launcher, launcher_gone) = read_launcher();
                        if !launcher_gone {
                            // The launcher this server spawned has not been
                            // reaped, and that is the window in which an
                            // uncatchable kill has no witness at all: the
                            // solver releases its lock and vacates its pid the
                            // instant it dies, while the launcher's `137` still
                            // has to travel through bash, tokio's reaper and
                            // `exit_watch::record`. Sealing here would write
                            // "the cause is not recorded" as the run's terminal
                            // outcome milliseconds before the cause arrives,
                            // and the verdict is never revisited.
                        } else if match terminate_intended(&out_dir, engine) {
                            Ok(intended) => intended,
                            Err(e) => return refuse_unprobed(engine, executor, ctx, &out_dir, &e).await,
                        } {
                            // `terminate_request` is the only evidence of
                            // intent there is, and this server writes it itself
                            // before killing. A recorded SIGTERM is NOT
                            // evidence of intent: it is the default kill of
                            // every supervisor, admin script and batch
                            // scheduler, so reporting one as a finish would
                            // tell the user a run completed at whatever frame
                            // an outside kill stopped it at.
                            //
                            // With the request, an intentional stop whose host
                            // left no terminal record: a hard kill, a Windows
                            // uncatchable terminate, or the mid-tick race the
                            // in-memory Idle covers. Clean, never a crash.
                            finish_solver(engine, executor, ctx, &root, false).await;
                        } else {
                            // Without the request the stop is classified like
                            // any other abrupt death, which names SIGTERM and
                            // the frame it reached.
                            let witness = launcher
                                .as_ref()
                                .filter(|e| launcher_witnessed_this_death(&out_dir, e));
                            let sidecar = signal_sidecar::read(&out_dir, &rec.launch_id);
                            let evidence = AbruptEvidence {
                                signal: sidecar.signal(),
                                launcher_code: witness.and_then(|e| e.code),
                                launcher_signal: witness.and_then(|e| e.signal),
                                pid: Some(rec.pid),
                                frame: Some(rec.frame),
                            };
                            let (kind, detail) = classify_abrupt(&evidence);
                            let detail = with_signal_fault(detail, &sidecar);
                            #[cfg(test)]
                            tests::before_verdict(&root, engine);
                            // A Terminate that landed since the decision
                            // above ended this run on purpose: no crash is
                            // sealed over its record, none is reported.
                            // Nor a crash for a run that ended on its own
                            // between the read and the probe: it left its
                            // outcome in the record, which the next tick
                            // reports as it is. (A run started since is
                            // another's record, and this one's crash is still
                            // told.)
                            if matches!(status::read(&out_dir),
                                        Ok(Some(ref now)) if now.launch_id == rec.launch_id && now.outcome.is_some())
                            {
                                return Ok(());
                            }
                            match terminate_intended(&out_dir, engine) {
                                Ok(false) => {}
                                Ok(true) => {
                                    finish_solver(engine, executor, ctx, &root, false).await;
                                    return Ok(());
                                }
                                Err(e) => return refuse_unprobed(engine, executor, ctx, &out_dir, &e).await,
                            }
                            seal_abrupt_crash(&out_dir, &rec, kind, &detail);
                            report_crash_kind(engine, executor, ctx, &root, kind, &detail)
                                .await?;
                        }
                    }
                    // else: still live, or the grace has not elapsed.
                }
            }
        }
        Ok(None) => {
            // No record yet: the solver process is spawned but has not
            // reached status_writer::init. Claiming a launch failure needs a
            // witness that the launched process is GONE, and this project's
            // own lock is not one before init: the lock file is created
            // inside init, and `is_held_by_other` reads a missing file as
            // free, so the whole exec-to-init window would read as dead. That
            // window is the entire subject of this branch, and it is not
            // short: it covers the shell launcher, the dynamic load of the
            // CUDA runtime and libsimbackend_cuda, and `setup()`'s wipe of a
            // prior run's output directory. `launcher_witness` supplies the
            // missing witness, and it is read last because it is the only
            // condition here that can walk the host's process table.
            //
            // The lock stays in the condition as the project-scoped half: the
            // process scan matches any host process named "ppf-contact", so a
            // neighboring checkout's solver would otherwise suppress this
            // project's launch failure.
            if elapsed_ok
                && !match lock::is_held_by_other(&out_dir) {
                    Ok(held) => held,
                    Err(e) => return refuse_unprobed(engine, executor, ctx, &out_dir, &e).await,
                }
                && !match terminate_intended(&out_dir, engine) {
                    Ok(intended) => intended,
                    Err(e) => return refuse_unprobed(engine, executor, ctx, &out_dir, &e).await,
                }
            {
                let (launcher, launcher_gone) = read_launcher();
                if launcher_gone {
                    let (kind, detail) = launch_failure_verdict(launcher.as_ref());
                    report_crash_kind(engine, executor, ctx, &root, kind, &detail).await?;
                }
            }
        }
        // The record exists and cannot be used. Torn (empty, cut, undecodable):
        // a writer that died inside `write_progress`'s in-place write leaves
        // it, and a live writer rewrites it a moment later. Anything else
        // (another format version, another payload kind, a read that failed):
        // what the file holds is unknown, so nothing is written over it.
        //
        // No pid is available from a failed read, so the liveness verdict
        // comes from this project's own lock rather than the global process
        // scan, which a neighboring checkout's solver would trip. Held: a
        // torn record is the writer mid-write and is waited for; one that
        // cannot be read is named in the state's error, once, since the run
        // cannot be followed through it. Free: the run is dead, and with the
        // launcher's status as the second witness (read last, as in the
        // branches above) it is a clean stop when a terminate was asked for,
        // else a crash that names the record.
        Err(fault) => {
            let torn = matches!(fault, FormatError::CborDe(_) | FormatError::CborSer(_));
            let held = match lock::is_held_by_other(&out_dir) {
                Ok(held) => held,
                Err(e) => return refuse_unprobed(engine, executor, ctx, &out_dir, &e).await,
            };
            if held {
                if !torn {
                    return refuse_unreadable(engine, executor, ctx, &out_dir, &fault).await;
                }
            } else if elapsed_ok {
                let (launcher, launcher_gone) = read_launcher();
                if !launcher_gone {
                    // Same window as the branch above: wait for the witness.
                } else if match terminate_intended(&out_dir, engine) {
                    Ok(intended) => intended,
                    Err(e) => return refuse_unprobed(engine, executor, ctx, &out_dir, &e).await,
                } {
                    finish_solver(engine, executor, ctx, &root, false).await;
                } else {
                    // The launcher's status names the cause of the very death
                    // that tore the record. The sidecar is out of reach:
                    // matching it needs the launch id, which only a readable
                    // record carries.
                    let witness = launcher
                        .as_ref()
                        .filter(|e| launcher_witnessed_this_death(&out_dir, e));
                    let evidence = AbruptEvidence {
                        signal: None,
                        launcher_code: witness.and_then(|e| e.code),
                        launcher_signal: witness.and_then(|e| e.signal),
                        pid: None,
                        frame: None,
                    };
                    let (kind, detail) = unreadable_verdict(&evidence, &fault);
                    #[cfg(test)]
                    tests::before_verdict(&root, engine);
                    // A record that is not torn is left as it is: what it holds
                    // is unknown, and the seal's own check of the record it is
                    // about to replace refuses anything but a torn one.
                    seal_torn_record_crash(&out_dir, kind, &detail);
                    report_crash_kind(engine, executor, ctx, &root, kind, &detail).await?;
                }
            }
        }
    }

    Ok(())
}

/// Dispatch the adoption `adopted` of a run of the project at `root` this
/// server did not spawn, and release the launch the slot held for `root`
/// (read just before), once the adoption is accepted. Whether it was.
async fn adopt(
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    ctx: &mut MonitorContext,
    root: &str,
    adopted: Event,
) -> bool {
    let earlier = crate::executor::solver::exit_watch::armed_launch(root);
    let accepted = dispatch_in_epoch(engine, executor, ctx, adopted).await;
    if accepted {
        if let Some(launch) = earlier {
            crate::executor::solver::exit_watch::release(&launch);
        }
    }
    accepted
}

/// Dispatch an event of this tick, unless the state no longer speaks of the
/// run the tick decided on ([`MonitorContext::epoch`]): the verdict of a run
/// that a Terminate ended and a Start replaced, or one read for a project
/// another request has since moved the server off, is about nothing the
/// state now holds. Whether it was dispatched.
async fn dispatch_in_epoch(
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    ctx: &mut MonitorContext,
    event: Event,
) -> bool {
    #[cfg(feature = "replay")]
    let told = event.clone();
    let Some(effects) = engine.dispatch_in_epoch(event, ctx.epoch) else {
        return false;
    };
    #[cfg(feature = "replay")]
    ctx.told.push(told);
    for fx in effects {
        executor.execute(fx, engine).await;
    }
    true
}

/// The monitor's decisions, for the replay of the state machine's spec
/// (`crate::replay`): each runs the monitor's own code.
#[cfg(feature = "replay")]
pub(crate) mod replay {
    use super::*;

    struct Inert;

    #[async_trait::async_trait]
    impl EffectExecutor for Inert {
        async fn execute(&self, _: ppf_cts_core::effects::Effect, _: &ServerEngine) {}
    }

    /// One tick over `engine`, with no grace: the events it dispatched, in
    /// order. Their effects are not carried out.
    pub(crate) async fn tick_once(engine: &ServerEngine) -> Vec<Event> {
        let mut ctx = MonitorContext::default();
        tick(engine, &Inert, &mut ctx, 0).await.expect("the replayed tick");
        ctx.told
    }

    /// The adoption `adopted` of a run of the project at `root`, decided on
    /// the state of `epoch`: whether it was accepted.
    pub(crate) async fn adopt_in(engine: &ServerEngine, epoch: u64, root: &str, adopted: Event) -> bool {
        let mut ctx = MonitorContext { epoch, ..Default::default() };
        adopt(engine, &Inert, &mut ctx, root, adopted).await
    }

    /// The seal of an abrupt crash of the run whose record `read` the tick
    /// read in the session output `out_dir`.
    pub(crate) fn seal(out_dir: &Path, read: &status::RunStatus) {
        seal_abrupt_crash(out_dir, read, CrashKind::UnknownAbrupt, "replayed");
    }

    /// Whether the session's seal lock was held (by the seal's own handle,
    /// as another open sees it) while the last seal wrote; `None` when no
    /// seal got to its write.
    static SEALING: parking_lot::Mutex<Option<bool>> = parking_lot::Mutex::new(None);

    pub(super) fn note_sealing(out_dir: &Path) {
        let seal = ppf_cts_disk::OpenOptions::new()
            .read(true)
            .write(true)
            .open(out_dir.parent().expect("a session above the output").join(SEAL_LOCK))
            .expect("the seal lock a seal took");
        let held = match seal.try_lock() {
            Ok(()) => false,
            Err(std::fs::TryLockError::WouldBlock) => true,
            Err(e) => panic!("the seal lock: {e}"),
        };
        *SEALING.lock() = Some(held);
    }

    /// The check of the seal of `read` in `out_dir` and, when it passes, the
    /// write: `None` when the check refused, else whether the lock was held
    /// over the write.
    pub(crate) fn seal_checked(out_dir: &Path, read: &status::RunStatus) -> Option<bool> {
        *SEALING.lock() = None;
        seal(out_dir, read);
        SEALING.lock().take()
    }

    /// The write of the seal of `read` alone, as made under the lock.
    pub(crate) fn seal_write(out_dir: &Path, read: &status::RunStatus) {
        write_abrupt_seal(out_dir, read, CrashKind::UnknownAbrupt, "replayed");
    }

    /// [`seal_checked`] of a torn record.
    pub(crate) fn torn_seal_checked(out_dir: &Path) -> Option<bool> {
        *SEALING.lock() = None;
        seal_torn_record_crash(out_dir, CrashKind::UnknownAbrupt, "replayed");
        SEALING.lock().take()
    }

    /// [`seal_write`] of a torn record.
    pub(crate) fn torn_seal_write(out_dir: &Path) {
        write_torn_seal(out_dir, CrashKind::UnknownAbrupt, "replayed");
    }
}

/// Finish the active solver run: decide resumability (the saving path
/// always produces a resumable checkpoint by construction; otherwise
/// consult the on-disk `state_<N>.bin.gz` files via `project_resumable`),
/// dispatch `SolverFinished`, then snap the local state mirror back to
/// Idle so the next Idle → Running edge (e.g. the second run in a chain
/// scenario) fires the grace-timer reset. Both the terminal-outcome branch
/// (from the status.cbor record) and the liveness-exit branch share this
/// rule, so it lives in one
/// place. The post-mortem external-adoption block intentionally does
/// not call this: it always treats the run as resumable and skips the
/// edge-state reset.
async fn finish_solver(
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    ctx: &mut MonitorContext,
    root: &Path,
    saving: bool,
) {
    let resumable = if saving {
        true
    } else {
        project_resumable(root)
    };
    #[cfg(test)]
    tests::before_verdict(root, engine);
    // Only a verdict this monitor's own epoch gave: after another request
    // moved the engine on, the request on disk may be a new run's.
    if dispatch_in_epoch(engine, executor, ctx, Event::SolverFinished { resumable }).await {
        crate::executor::forget_save_request_unwaited(engine, root);
    }
    ctx.last_solver_state = Solver::Idle;
    ctx.solver_started_at = None;
}

/// Report an abnormal solver exit: read any intersection violations,
/// dispatch `SolverCrashed`, then snap the local edge-state mirror back to
/// Idle (like `finish_solver`) so the next Idle -> Running edge re-arms the
/// grace timer. The durable crash record is the terminal `Crashed` in
/// `status.cbor`, written by the solver when it can and by
/// [`seal_abrupt_crash`] when it died before it could; reconnect reads that,
/// so there is no separate crash marker to write here.
async fn report_crash(
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    ctx: &mut MonitorContext,
    root: &Path,
    kind_tag: String,
    error: String,
) -> Result<(), MonitorError> {
    let (violations, error) = crash_records(root, error);
    #[cfg(test)]
    tests::before_verdict(root, engine);
    let told = dispatch_in_epoch(
        engine,
        executor,
        ctx,
        Event::SolverCrashed {
            error,
            kind_tag,
            violations,
        },
    )
    .await;
    if told {
        crate::executor::forget_save_request_unwaited(engine, root);
    }
    ctx.last_solver_state = Solver::Idle;
    ctx.solver_started_at = None;
    Ok(())
}

/// Render and report a crash from a structured kind. Every crash branch goes
/// through here so the addon always receives both the stable tag and the same
/// rendered report, whatever produced the verdict.
async fn report_crash_kind(
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    ctx: &mut MonitorContext,
    root: &Path,
    kind: CrashKind,
    detail: &str,
) -> Result<(), MonitorError> {
    let error = render_crash(kind, detail, root);
    // Mirror the solver's stderr into the server log so an operator reading
    // server.log sees what the addon sees. It belongs here rather than in
    // `render_crash`: this is the live-crash path and it runs once per crash,
    // whereas rendering also happens on the reconnect path, which a connected
    // addon drives several times a second.
    for line in read_log_tail(root, ERROR_LOG).lines() {
        log::warn!(target: "ppf::monitor", "[SOLVER stderr] {line}");
    }
    report_crash(engine, executor, ctx, root, kind.tag().to_string(), error).await
}

/// Write the server's own verdict into `status.cbor` as the run's terminal
/// outcome.
///
/// The solver owns the record while it lives, and this runs only once the
/// monitor has established that it does not: the liveness lock is free and
/// the owning pid is gone. [`status::write_terminal`] is first-writer-wins,
/// so a terminal outcome the solver did manage to write is never
/// overwritten.
///
/// What it buys is that a reconnect reads back the SAME cause. The launcher's
/// exit status lives only in this process's memory, so a server that has to
/// re-derive the verdict from disk alone can name strictly less than the live
/// report did: a `SIGKILL`, whose only witness is that exit status, would
/// come back as "no cause recorded". Every field but the outcome is copied
/// from the record the solver left, so the frame, pid and launch id are its
/// own and nothing here is invented.
///
/// Only over the record the verdict was read from, and under the session's
/// liveness lock, held from that check through the write
/// ([`still_the_dead_run`]).
fn seal_abrupt_crash(
    out_dir: &Path,
    rec: &status::RunStatus,
    kind: CrashKind,
    detail: &str,
) {
    // Not over a run a Terminate ended (its request is on disk before the
    // kill); a request that cannot be read is not a licence to seal either.
    let Some(held) = seal_lock_for(out_dir, |now| {
        matches!(now, Ok(Some(r)) if r == rec) && terminate_requested(out_dir).is_ok_and(|asked| !asked)
    }) else {
        return;
    };
    #[cfg(any(test, feature = "replay"))]
    while_sealing(out_dir);
    write_abrupt_seal(out_dir, rec, kind, detail);
    drop(held);
}

/// The write of [`seal_abrupt_crash`], made while it holds the lock.
fn write_abrupt_seal(out_dir: &Path, rec: &status::RunStatus, kind: CrashKind, detail: &str) {
    let sealed = status::RunStatus {
        phase: Phase::Ended,
        outcome: Some(Outcome::Crashed {
            sub_kind: kind,
            detail: detail.to_string(),
        }),
        seq: rec.seq.saturating_add(1),
        ..rec.clone()
    };
    // Unwritten, the record stays the dead run's, naming no outcome, and
    // every selection reads the same crash from it (ended_outcome): the
    // verdict is reported now and is not lost.
    if let Err(e) = status::write_terminal(out_dir, &sealed) {
        log::error!(
            target: "ppf::monitor",
            "could not seal the crash verdict into status.cbor: {e}; every \
             selection re-derives it from the dead run's record"
        );
    }
}

/// Seal a verdict over a TORN record, which leaves nothing to copy from.
///
/// The reconnect path routes a failed read to "no crash" (there is no record
/// to reconstruct one from), so without this a run that died mid-checkpoint
/// reads as Failed until the server restarts and as a healthy project
/// afterwards, with the truncated run free to be treated as complete.
///
/// Every field except the outcome states what the torn record established:
/// the frame, pid and launch id are unknown, so they are written as the zero
/// that means unknown, which is exactly what the detail already says.
///
/// Not over a run a Terminate ended, as with [`seal_abrupt_crash`]: its kill
/// may be what tore the record.
///
/// Only over the torn record the verdict was read from, and under the
/// session's liveness lock, held from that check through the write
/// ([`still_the_dead_run`]).
fn seal_torn_record_crash(out_dir: &Path, kind: CrashKind, detail: &str) {
    let torn = |now: &Result<Option<status::RunStatus>, FormatError>| {
        matches!(now, Err(FormatError::CborDe(_) | FormatError::CborSer(_)))
            && terminate_requested(out_dir).is_ok_and(|asked| !asked)
    };
    let Some(held) = seal_lock_for(out_dir, torn) else {
        return;
    };
    #[cfg(any(test, feature = "replay"))]
    while_sealing(out_dir);
    write_torn_seal(out_dir, kind, detail);
    drop(held);
}

/// The write of the seal over a torn record: a record naming no run, no
/// frame and the crash. Unwritten, the record stays torn, and every selection
/// reads the same crash from it (unreadable_outcome): the verdict is reported
/// now and is not lost.
fn write_torn_seal(out_dir: &Path, kind: CrashKind, detail: &str) {
    let sealed = status::RunStatus {
        phase: Phase::Ended,
        frame: 0,
        sim_time: 0.0,
        resumable: false,
        outcome: Some(Outcome::Crashed {
            sub_kind: kind,
            detail: detail.to_string(),
        }),
        seq: 0,
        pid: 0,
        launch_id: String::new(),
        start_frame: None,
        parent_launch_id: String::new(),
    };
    if let Err(e) = status::write_terminal(out_dir, &sealed) {
        log::error!(
            target: "ppf::monitor",
            "could not seal the torn-record crash verdict into status.cbor: {e}; \
             every selection re-derives it from the torn record"
        );
    }
}

/// The session's seal lock, `seal.lock` in the session directory (the
/// output directory's parent, which a run's setup never wipes). A seal holds
/// it from its check through its write; a starting solver holds it while it
/// takes the session (status_writer::take_session, which names the same
/// file): its liveness lock, then the scrub of the earlier run's files.
pub(crate) const SEAL_LOCK: &str = "seal.lock";

/// The session's seal lock, taken for a seal (waited for: its holders hold
/// it for a few file operations), when no solver holds the session and it
/// still holds the record a crash verdict was read from (`read_it`, over a
/// fresh read): `Ok(None)`, and no seal, otherwise. An error when the lock
/// cannot be opened or taken.
///
/// The verdict is decided after the read, and a run of the project started
/// meanwhile (a notebook, the run script, a launch of ours after a Terminate
/// and a Start) takes the session and writes its own record as it starts.
/// Sealed over it, the new run's record names the dead run's crash: the next
/// tick reads the new run as crashed while it runs, and a run started outside
/// is adopted and failed again on every tick until it writes its next record.
/// Under the seal lock, a solver has either taken the session (its liveness
/// lock is held, and the record is its own) or has not begun to, and does
/// not until the seal is written: the record a seal checks is the one it
/// writes over. A session a live solver holds is that run's, and is left as
/// it is; the dead run's crash is still reported.
fn still_the_dead_run(
    out_dir: &Path,
    read_it: impl FnOnce(&Result<Option<status::RunStatus>, FormatError>) -> bool,
) -> Result<Option<lock::Lock>, String> {
    let path = out_dir
        .parent()
        .ok_or_else(|| format!("the output directory {} has no session directory above it", out_dir.display()))?
        .join(SEAL_LOCK);
    let held = ppf_cts_disk::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&path)
        .map_err(|e| format!("the session's seal lock {} could not be opened: {e}", path.display()))?;
    held.lock()
        .map_err(|e| format!("the session's seal lock {} could not be taken: {e}", path.display()))?;
    let held = lock::Lock::holding(held);
    let free = !lock::is_held_by_other(out_dir)
        .map_err(|e| format!("the session's liveness lock in {} could not be read: {e}", out_dir.display()))?;
    Ok((free && read_it(&status::read(out_dir))).then_some(held))
}

/// The seal lock [`still_the_dead_run`] took, or `None` when it refused or
/// failed: a failure is logged, and the crash is reported without its seal.
fn seal_lock_for(
    out_dir: &Path,
    read_it: impl FnOnce(&Result<Option<status::RunStatus>, FormatError>) -> bool,
) -> Option<lock::Lock> {
    match still_the_dead_run(out_dir, read_it) {
        Ok(held) => held,
        Err(e) => {
            log::error!(
                target: "ppf::monitor",
                "{e}: the crash is reported but not sealed into status.cbor; every \
                 selection re-derives it from the record it was read from"
            );
            None
        }
    }
}

/// What a test or the replay set to happen while a seal holds the lock,
/// between its check and its write.
#[cfg(any(test, feature = "replay"))]
fn while_sealing(out_dir: &Path) {
    #[cfg(test)]
    tests::while_sealing(out_dir);
    #[cfg(feature = "replay")]
    replay::note_sealing(out_dir);
}

/// Kind and detail for a run whose solver wrote no status record.
///
/// The absence of a record establishes exactly one thing: the process never
/// reached `status_writer::init`. It does not name WHAT stopped it, and the
/// launcher's exit status, which the server already holds, is the only witness
/// that can. So the status is decoded first, through the same ladder
/// [`classify_abrupt`] runs, and the report falls back to naming the absence
/// itself only for a status that names nothing.
///
/// The kind therefore varies with the evidence: a `128 + N` code or a signalled
/// launcher is a kill, a Windows loader status is a loader failure, and only a
/// status this build cannot decode is reported as a bare
/// [`CrashKind::LaunchFailed`]. An externally-adopted run has no launcher of
/// ours, and the report says so rather than naming a status it does not have.
fn launch_failure_verdict(
    launcher: Option<&crate::executor::solver::exit_watch::SolverExit>,
) -> (CrashKind, String) {
    /// What the branch's own precondition establishes, and nothing more. It
    /// does NOT name the run script, the interpreter or the loader: any of
    /// them can be the culprit, and so can the solver itself exiting before
    /// `status_writer::init` (a bad argument, a `--load` with no checkpoint).
    const NO_RECORD: &str =
        "the solver wrote no status record, so it stopped before it reached its own \
         reporting";
    let code = launcher.and_then(|e| e.code);
    let signal = launcher.and_then(|e| e.signal);

    if let Some(name) = launcher_signal_name(code, signal) {
        let how = match code {
            Some(c) => format!("the run script exited {c}"),
            None => "the run script itself carried the signal".to_string(),
        };
        return (
            CrashKind::KilledBySignal,
            format!("killed by {name} ({how}); {NO_RECORD}"),
        );
    }

    if let Some(code) = code {
        if let Some((class, name, status)) = windows_exception(code) {
            return (
                class.crash_kind(),
                format!("{status} ({name}); {NO_RECORD}"),
            );
        }
        // POSIX shell conventions for "I could not run it at all". `cmd.exe`
        // has no equivalent (it reports 9009 for a missing command), so this
        // decode is unix-only, like the signal table backing `signal_name`.
        #[cfg(unix)]
        {
            let shell = match code {
                127 => Some(
                    "the shell's code for a command, or a shared library it needs, \
                     not being found",
                ),
                126 => Some(
                    "the shell's code for a command that was found but could not be \
                     executed",
                ),
                _ => None,
            };
            if let Some(convention) = shell {
                return (
                    CrashKind::LaunchFailed,
                    format!("the run script exited {code}, {convention}"),
                );
            }
        }
        return (
            CrashKind::LaunchFailed,
            format!(
                "the run script exited 0x{code:08X} ({code}), which names no cause \
                 this build recognizes; {NO_RECORD}"
            ),
        );
    }

    (
        CrashKind::LaunchFailed,
        format!("no exit status was captured for the run script; {NO_RECORD}"),
    )
}

/// The launcher's status and whether the process launched for `root` is
/// provably gone, from ONE read of the slot: `(status, gone)`.
///
/// The two belong together. Every branch that acts on `gone` then quotes that
/// status as the cause, and the verdict it seals is never revisited, so a
/// status landing between two separate reads would open the branch on a
/// witness the report goes on to say it does not have.
///
/// For a run this server spawned, `gone` is exactly "the launcher has been
/// reaped": `exit_watch` is armed at spawn and carries a status only once
/// `wait` returned. It is precise and project-scoped. A run adopted from
/// outside never armed the slot, so there the process scan is the only
/// liveness signal available: gone when no solver runs whose command line
/// names this project's session. Scoped to the project, like everything else
/// the monitor reads: a solver of another project says nothing about this
/// one, and read as this one's it held a dead run at Running until that
/// other run ended.
///
/// This witness exists because the two the rest of the monitor relies on, the
/// status record and the liveness lock, do not exist during the stretch
/// between exec and `status_writer::init`: the lock file is created inside
/// init, and `lock::is_held_by_other` reads a missing file as free. Without
/// this, that whole window reads as a solver that already died.
fn launcher_witness(
    root: &str,
) -> (Option<crate::executor::solver::exit_watch::SolverExit>, bool) {
    let (exit, armed) = crate::executor::solver::exit_watch::snapshot(root);
    let gone = if armed {
        exit.is_some()
    } else {
        crate::executor::solver::own_solvers(root).is_empty()
    };
    (exit, gone)
}

/// Whether the launcher this server spawned for `root` has been reaped.
///
/// A positive, project-scoped witness with NO fallback: false both while the
/// launcher is still running and for a run this server never spawned. That is
/// what separates it from the `gone` half of [`launcher_witness`], whose
/// process-scan fallback is a weak negative (it matches on a process NAME, so
/// it misses a live solver whenever the scan is narrowed or the name does not
/// match).
///
/// Used where a false positive would report a crash over a running solver, so
/// only a witness that cannot produce one is admissible.
fn our_launcher_was_reaped(root: &str) -> bool {
    let (exit, armed) = crate::executor::solver::exit_watch::snapshot(root);
    armed && exit.is_some()
}

/// The crash of a run that tore its status record, from `evidence`: its kind
/// and the detail the addon draws. The addon draws it on one clipped label,
/// so whichever fact discriminates has to lead. When the launcher named the
/// cause that is the cause; when nothing did, the truncation is the only fact
/// there is.
fn unreadable_verdict(evidence: &AbruptEvidence, fault: &FormatError) -> (CrashKind, String) {
    match fault {
        FormatError::CborDe(_) | FormatError::CborSer(_) => torn_verdict(evidence),
        other => {
            let (kind, cause) = classify_abrupt(evidence);
            (
                kind,
                format!(
                    "{cause} The status record cannot be read ({other}), so it names neither \
                     the frame the run reached nor a cause."
                ),
            )
        }
    }
}

fn torn_verdict(evidence: &AbruptEvidence) -> (CrashKind, String) {
    let (kind, cause) = classify_abrupt(evidence);
    let detail = if kind == CrashKind::UnknownAbrupt {
        format!(
            "the status record is truncated, so it names neither \
             the frame the run reached nor a cause. {cause}"
        )
    } else {
        format!(
            "{cause} The status record was torn mid-write, so it \
             names neither the frame the run reached nor a cause."
        )
    };
    (kind, detail)
}

/// The outcome a selection reads from a session whose status record cannot
/// be read (`read`, the fault of the read): the crash of the run that left it,
/// when no solver holds the session and no terminate was asked for,
/// classified from the session alone as the tick classifies it with no
/// launcher behind it; `None` otherwise. Torn, of another format version or
/// kind, or failing to read are all a record the run left that names nothing,
/// and the crash names which.
///
/// The tick seals that crash over a torn record; one it did not seal (a
/// record of another version or one that fails to read is never written
/// over), a seal that could not be written, or a server restarted before its
/// tick, leaves the record, and every selection reads the same crash from it.
/// An error when the lock or the terminate request cannot be read.
pub(crate) fn unreadable_outcome(out_dir: &Path, read: &FormatError) -> std::io::Result<Option<Outcome>> {
    if lock::is_held_by_other(out_dir)? || terminate_requested(out_dir)? {
        return Ok(None);
    }
    let evidence = AbruptEvidence { signal: None, launcher_code: None, launcher_signal: None, pid: None, frame: None };
    let (sub_kind, detail) = unreadable_verdict(&evidence, read);
    Ok(Some(Outcome::Crashed { sub_kind, detail }))
}

/// The outcome the record `rec` in `out_dir` ends with as a selection reads
/// it: the one it names, or, naming none, the crash of a run that died
/// abruptly ([`record_of_dead_run`]), classified from what the run left on
/// disk alone, as `reconcile_project_from_disk` classifies it (no launcher of
/// this server stands behind a run the state did not follow); `None` for a
/// run that is up or was terminated on purpose.
/// An error when the lock or the terminate request cannot be read.
pub(crate) fn ended_outcome(out_dir: &Path, rec: &status::RunStatus) -> std::io::Result<Option<Outcome>> {
    if let Some(outcome) = &rec.outcome {
        return Ok(Some(outcome.clone()));
    }
    if !record_of_dead_run(out_dir, rec)? {
        return Ok(None);
    }
    let sidecar = signal_sidecar::read(out_dir, &rec.launch_id);
    let evidence = AbruptEvidence {
        signal: sidecar.signal(),
        launcher_code: None,
        launcher_signal: None,
        pid: Some(rec.pid),
        frame: Some(rec.frame),
    };
    let (sub_kind, detail) = classify_abrupt(&evidence);
    Ok(Some(Outcome::Crashed { sub_kind, detail: with_signal_fault(detail, &sidecar) }))
}

/// The crash detail with the reason its signal record could not be used, when
/// it could not: a torn, unrecognized or unreadable record is named in the
/// report, not read as no signal.
fn with_signal_fault(detail: String, sidecar: &signal_sidecar::Read) -> String {
    match sidecar.unusable() {
        Some(why) => format!("{detail} ({why}.)"),
        None => detail,
    }
}

/// Whether the record in `out_dir` names an outcome and the process that
/// wrote it is still up: a run that is over, exiting.
///
/// A record that is absent or cannot be read names no outcome, so it is not
/// an ended run: the lock decides whether a run holds the session.
fn ended_run_exiting(out_dir: &Path) -> bool {
    match status::read(out_dir) {
        Ok(Some(rec)) => rec.outcome.is_some() && lock::pid_alive(rec.pid),
        Ok(None) | Err(_) => false,
    }
}

/// Whether the record `rec` in `out_dir`, which names no outcome, is of a run
/// that died abruptly as a selection judges it: its liveness lock is free,
/// its pid is gone, and no terminate was asked for.
/// An error when the lock or the terminate request cannot be read.
pub(crate) fn record_of_dead_run(out_dir: &Path, rec: &status::RunStatus) -> std::io::Result<bool> {
    Ok(!lock::is_held_by_other(out_dir)? && !lock::pid_alive(rec.pid) && !terminate_requested(out_dir)?)
}

/// Whether the server's durable terminate request is in the session: an
/// error when it cannot be told (a path that cannot be searched), never
/// "absent".
fn terminate_requested(out_dir: &Path) -> std::io::Result<bool> {
    out_dir.join(TERMINATE_REQUEST).disk_try_exists()
}

/// True iff the run was intentionally stopped, so a non-terminal record
/// must not be reclassified as a crash. Two signals: the server wrote a
/// `terminate_request` before killing (durable, survives a reconnect), or
/// a Terminate already moved the engine to Idle. `dispatch` commits the
/// Running -> Idle transition before its DoKillSolver effect runs, so the
/// engine state is already Idle here even for a terminate that landed
/// mid-tick (the mid-tick race the interim fix handled).
fn terminate_intended(out_dir: &Path, engine: &ServerEngine) -> std::io::Result<bool> {
    Ok(terminate_requested(out_dir)? || engine.state().solver == Solver::Idle)
}

/// The tick's refusal when the session's lock or terminate request cannot be
/// read: the run's state is not known, so no verdict is reached and none is
/// written. The state's error says so, once (a repeated tick finds an error
/// set and leaves it).
async fn refuse_unprobed(
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    ctx: &mut MonitorContext,
    out_dir: &Path,
    why: &std::io::Error,
) -> Result<(), MonitorError> {
    let error = format!(
        "The solver session {} cannot be examined ({why}); whether a run holds it is not \
         known, so the run's state cannot be followed until it can.",
        out_dir.display()
    );
    ctx.unexamined_now = true;
    tell_error_once(engine, executor, ctx, error.clone()).await;
    if engine.state().error == error {
        ctx.unexamined = Some(error);
    }
    Ok(())
}

/// The tick's refusal when a solver holds the session and its status record
/// cannot be read (another format version, another payload kind, a failed
/// read): the run cannot be followed through it.
async fn refuse_unreadable(
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    ctx: &mut MonitorContext,
    out_dir: &Path,
    fault: &FormatError,
) -> Result<(), MonitorError> {
    let error = format!(
        "The status record in {} cannot be read ({fault}); the run holding the session \
         cannot be followed through it.",
        out_dir.display()
    );
    tell_error_once(engine, executor, ctx, error).await;
    Ok(())
}

async fn tell_error_once(engine: &ServerEngine, executor: &dyn EffectExecutor, ctx: &mut MonitorContext, error: String) {
    if engine.state().error.is_empty() {
        dispatch_in_epoch(engine, executor, ctx, Event::ErrorOccurred { error }).await;
    }
}

/// Everything the supervisor can witness about a solver that died without
/// writing a terminal outcome.
///
/// The log tails are deliberately NOT fields here. `classify_abrupt` takes
/// only this struct, so it CANNOT reach the logs, which is what structurally
/// prevents a substring table from ever creeping back into the
/// classification. The caller appends the tails after the kind is chosen, as
/// evidence for a human rather than as input to a verdict.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct AbruptEvidence {
    /// Signal name the solver's own handler recorded, when it got that far.
    pub signal: Option<&'static str>,
    /// Exit code of the launcher process (`bash` / `cmd`), when reaped AND
    /// established to describe the same death (see
    /// [`launcher_witnessed_this_death`]).
    pub launcher_code: Option<i32>,
    /// Signal that killed the LAUNCHER itself, under the same condition.
    pub launcher_signal: Option<i32>,
    /// Owning pid and last emitted frame, when the record named them. A torn
    /// record names neither, and the report then omits the clause instead of
    /// printing the zeroes that stand in for "not known".
    pub pid: Option<u32>,
    pub frame: Option<i32>,
}

/// Name the crash from the evidence, or say it cannot be named.
///
/// The one rule: never guess. Every arm either has a witness that names the
/// cause or falls through to [`CrashKind::UnknownAbrupt`] with the raw facts
/// quoted verbatim. In particular a `128 + 9` launcher code is reported as
/// "killed by SIGKILL", never as "out of memory": an OOM-kill and a
/// `kill -9` are indistinguishable from here, and naming the wrong one is
/// worse than naming none.
///
/// Every arm leads with the fact that DISCRIMINATES (a signal name, an
/// `NTSTATUS`, an exit code) and follows with where that fact came from. The
/// addon panel draws this on one label, which renders a single clipped line,
/// so a detail that opens with shared boilerplate spends the whole visible
/// budget saying nothing; the full report reaches the Console either way.
pub(crate) fn classify_abrupt(e: &AbruptEvidence) -> (CrashKind, String) {
    // Empty when the record named neither, which is what a torn record leaves.
    // Both halves come from the same record, so they are known together.
    let stopped = match (e.pid, e.frame) {
        (Some(pid), Some(frame)) => format!("; pid {pid} stopped after frame {frame}"),
        _ => String::new(),
    };

    if let Some(name) = e.signal {
        return (
            CrashKind::KilledBySignal,
            format!(
                "killed by {name}{stopped}. The solver recorded the signal on \
                 its way out but could not write a terminal outcome."
            ),
        );
    }

    // No signal record. The solver installs a handler for every fatal signal
    // it CAN catch, so an uncaught one is uncatchable, and the launcher's
    // status is the only remaining witness. This is an elimination, not an
    // inference about WHY the signal was sent.
    if let Some(name) = launcher_signal_name(e.launcher_code, e.launcher_signal) {
        // `wait` reports a signalled child as a signal with no code, and a
        // POSIX shell reports a signalled child of its own as `128 + N`. The
        // two encodings carry the same fact, so the report names which
        // encoding it read and stops there: WHO the signal reached besides the
        // launcher is not observable from a single `wait` status (a group kill
        // and a targeted `pkill` on the run script produce the identical one).
        let how = match e.launcher_code {
            Some(code) => format!("the run script exited {code}"),
            None => "the run script itself carried the signal".to_string(),
        };
        return (
            CrashKind::KilledBySignal,
            format!(
                "killed by {name} ({how}){stopped}. No signal record was \
                 written; who sent it is not recorded anywhere the server can \
                 read."
            ),
        );
    }

    if let Some(code) = e.launcher_code {
        if let Some((class, name, status)) = windows_exception(code) {
            return (
                class.crash_kind(),
                format!(
                    "{status} ({name}){stopped}. No signal record was written \
                     and the run script exited with that status."
                ),
            );
        }
        return (
            CrashKind::UnknownAbrupt,
            format!(
                "the run script exited 0x{code:08X} ({code}), which names no \
                 cause this build recognizes{stopped}. No terminal outcome and \
                 no signal record were written."
            ),
        );
    }

    if let Some(n) = e.launcher_signal {
        return (
            CrashKind::UnknownAbrupt,
            format!(
                "the run script itself was killed by signal {n}, which names no \
                 cause this build recognizes{stopped}. No terminal outcome and \
                 no signal record were written."
            ),
        );
    }

    (
        CrashKind::UnknownAbrupt,
        format!(
            "No signal record was written and no exit status was captured, so \
             the cause is not recorded{stopped}."
        ),
    )
}

/// The signal a launcher status names, in either of the two encodings a
/// launcher can carry it in: `128 + N` in an exit code, the POSIX shell's
/// convention for a child it saw die of a signal, or a signalled `wait` status
/// with no code at all, which is the launcher itself dying of one.
///
/// One function so the two branches that read a launcher status cannot decode
/// it differently, which is exactly what let the same `137` read as `SIGKILL`
/// in one report and as a broken dynamic loader in another.
///
/// `signal_name`'s table is empty off unix, so a Windows exit code can never
/// be read as `128 + N`.
fn launcher_signal_name(code: Option<i32>, signal: Option<i32>) -> Option<&'static str> {
    if let Some(code) = code {
        if (128..192).contains(&code) {
            return signal_name(code - 128);
        }
        return None;
    }
    signal.and_then(signal_name)
}

/// Whether a Windows `NTSTATUS` names a fault in an image that was already
/// running, or the loader failing to bring one in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowsStatusClass {
    Fault,
    Loader,
}

impl WindowsStatusClass {
    /// The kind each class implies. Both are valid under either caller's
    /// precondition, which is why the class carries no assumption about
    /// whether the solver had started: a fault ends a running image, and a
    /// loader status names a library that could not be resolved, whether that
    /// happened at start-up or at a delay-loaded module's first use.
    fn crash_kind(self) -> CrashKind {
        match self {
            WindowsStatusClass::Fault => CrashKind::KilledBySignal,
            WindowsStatusClass::Loader => CrashKind::LibraryLoadFailed,
        }
    }
}

/// The Windows `NTSTATUS` values this build names, with what each one is.
///
/// This is a chosen SUBSET of the status space, not an enumeration of it. An
/// unlisted status falls through to the caller's unknown arm carrying its raw
/// number, and that fallback is what makes an omission safe rather than a
/// misattribution; the entries here are the ones a CUDA application on
/// Windows actually reaches.
fn windows_exception(code: i32) -> Option<(WindowsStatusClass, &'static str, &'static str)> {
    use WindowsStatusClass::{Fault, Loader};
    let named = match code as u32 {
        0xC000_0005 => (Fault, "access violation", "0xC0000005"),
        0xC000_0006 => (Fault, "in-page error", "0xC0000006"),
        0xC000_001D => (Fault, "illegal instruction", "0xC000001D"),
        0xC000_0094 => (Fault, "integer divide by zero", "0xC0000094"),
        0xC000_00FD => (Fault, "stack overflow", "0xC00000FD"),
        0xC000_0135 => (Loader, "a required DLL was not found", "0xC0000135"),
        0xC000_0139 => (Loader, "a DLL entry point was not found", "0xC0000139"),
        0xC000_0142 => (Loader, "DLL initialization failed", "0xC0000142"),
        0xC000_0374 => (Fault, "heap corruption", "0xC0000374"),
        0xC000_0409 => (Fault, "stack buffer overrun", "0xC0000409"),
        _ => return None,
    };
    Some(named)
}

/// Whether the launcher's exit status describes the same death as the solver's.
///
/// The launcher is `bash` (or `cmd`) running the solver as its child, and its
/// status is the only witness to an uncatchable kill. It is evidence about the
/// SOLVER only when the solver stopped writing first: a launcher that died
/// while the solver kept running (a `kill` aimed at the shell, or a script
/// that backgrounded the solver) names a signal that never touched the solver.
///
/// The comparison is the record's modification time against the moment the
/// status was reaped. A solver run as a foreground child cannot write after
/// its own launcher has been reaped, so the ordinary case is never refused;
/// a solver still writing afterwards proves the two are separate events.
///
/// A record whose modification time cannot be read is accepted: this filters a
/// status that is provably stale, and provides no proof either way for one it
/// cannot time.
fn launcher_witnessed_this_death(
    out_dir: &Path,
    exit: &crate::executor::solver::exit_watch::SolverExit,
) -> bool {
    let written = ppf_cts_disk::metadata(out_dir.join(ppf_cts_formats::files::STATUS_RECORD))
        .and_then(|m| m.modified());
    match written {
        Ok(t) => t <= exit.reaped_at,
        Err(_) => true,
    }
}

/// Human-readable crash string for a structured `Crashed{kind, detail}`:
/// the kind summary (the single message table, replacing the two drifted
/// substring tables), the solver's own detail, and excerpts of `stdout.log`
/// and `error.log` as supplementary context (never as the classifier).
///
/// Pure: it reads files and returns a string, with no side effect a caller
/// pays for. Both the live-crash path and the reconnect path call it, and the
/// reconnect path runs on a request an addon repeats several times a second.
///
/// The stderr tail needs no anchoring: whatever a dying solver reported is by
/// construction the last thing it wrote there. `stdout.log` needs both ends,
/// see [`read_log_head_and_tail`].
pub(crate) fn render_crash(kind: CrashKind, detail: &str, root: &Path) -> String {
    let mut out = format!("{}: {detail}", kind.summary());
    let (stdout_head, stdout_tail) = read_log_head_and_tail(root, STDOUT_LOG);
    if !stdout_head.is_empty() {
        out.push_str(&format!(
            "\n--- Solver Log (first {CRASH_HEAD_LINES} lines) ---\n{stdout_head}"
        ));
    }
    if !stdout_tail.is_empty() {
        out.push_str(&format!(
            "\n--- Solver Log (last {CRASH_TAIL_LINES} lines) ---\n{stdout_tail}"
        ));
    }
    let stderr_tail = read_log_tail(root, ERROR_LOG);
    if !stderr_tail.is_empty() {
        out.push_str(&format!(
            "\n--- Solver Errors (last {CRASH_TAIL_LINES} lines) ---\n{stderr_tail}"
        ));
    }
    out
}

/// Last `CRASH_TAIL_LINES` lines of a session log, or empty if absent.
fn read_log_tail(root: &Path, filename: &str) -> String {
    let path = session_dir(root).join(filename);
    let lines = log_lines(&path);
    let start = lines.len().saturating_sub(CRASH_TAIL_LINES);
    lines[start..].join("\n")
}

/// Leading and trailing excerpts of a session log, as `(head, tail)`.
///
/// The solver states the environment it is about to run in before it runs
/// anything: the device it selected, its compute capability, whether it is
/// driving a display, and whether the operating system's kernel-execution
/// watchdog is armed on it. Those lines are at the HEAD of `stdout.log` by
/// construction, so a tail-only excerpt structurally cannot carry them, and
/// on every run long enough to matter it does not. The tail carries the
/// failure neighborhood. Both are needed to read a crash report.
///
/// The two slices never overlap, so a log shorter than the two budgets is
/// quoted once rather than twice.
fn read_log_head_and_tail(root: &Path, filename: &str) -> (String, String) {
    let path = session_dir(root).join(filename);
    let lines = log_lines(&path);
    let head_end = lines.len().min(CRASH_HEAD_LINES);
    let tail_start = lines
        .len()
        .saturating_sub(CRASH_TAIL_LINES)
        .max(head_end);
    (
        lines[..head_end].join("\n"),
        lines[tail_start..].join("\n"),
    )
}

#[derive(Debug, thiserror::Error)]
pub enum MonitorError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

// ---------------------------------------------------------------------------
// Filesystem helpers.

/// `<root>/session`, the per-project session directory.
fn session_dir(root: &Path) -> PathBuf {
    session_dir_for(root)
}

/// `<root>/session/output`, the canonical location this module keys off
/// (frame files, finished.txt, error markers, intersection records).
fn output_dir(root: &Path) -> PathBuf {
    session_output_dir(root)
}

/// How many trailing `stdout.log` lines are folded into a crash report as
/// supplementary context (never as the classifier). The crash string
/// interpolates this same const so the prose can't desync from the slice.
const CRASH_TAIL_LINES: usize = 32;

/// How many LEADING `stdout.log` lines are folded in as well. Sized to cover
/// the solver's start-of-run environment record (the CUDA device, its compute
/// capability, and the state of the operating system's kernel-execution
/// watchdog), which `initialize()` prints before any solve and which no tail
/// can reach. See [`read_log_head_and_tail`].
const CRASH_HEAD_LINES: usize = 24;

/// The intersection records a crash of the project at `root` carries, with
/// the report `error`: when the records file exists and cannot be read (torn,
/// not JSON of the shape, a read error), the crash is reported all the same,
/// without records, and the report says they could not be read. The crash is
/// the verdict; a file that cannot be read may not withhold it.
pub(crate) fn crash_records(root: &Path, error: String) -> (Vec<String>, String) {
    match read_intersection_violations(root) {
        Ok(violations) => (violations, error),
        Err(e) => (vec![], format!("{error}\n(The intersection records of the crash could not be read: {e}.)")),
    }
}

/// Read intersection records from `intersection_records.json`.
pub(crate) fn read_intersection_violations(root: &Path) -> Result<Vec<String>, MonitorError> {
    let path = output_dir(root).join(INTERSECTION_RECORDS_JSON);
    let body = match ppf_cts_disk::read_to_string(&path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(e.into()),
    };
    let parsed: IntersectionFile = serde_json::from_str(&body)?;
    if parsed.records.is_empty() {
        return Ok(vec![]);
    }
    // The Python source returns a list-of-dicts shape that the
    // response builder hands straight to JSON. The Rust state machine
    // models violations as `Vec<String>` (opaque payload), so we
    // shove the JSON-encoded record string per entry. The wire-format
    // response builder re-parses or passes through.
    let mut out: Vec<String> = Vec::with_capacity(parsed.records.len());
    for rec in parsed.records {
        out.push(serde_json::to_string(&rec)?);
    }
    Ok(out)
}

#[derive(Debug, Deserialize)]
struct IntersectionFile {
    // The on-disk JSON also carries a redundant `count`; serde ignores
    // unknown keys by default, so we only model what we read.
    #[serde(default)]
    records: Vec<serde_json::Value>,
}

/// The lines of a session log for a crash report: none when it is absent, the
/// bytes it holds read lossily (a solver on a Japanese Windows prints cp932,
/// and one such byte made `read_to_string` fail, so the whole log read as
/// empty and the report went out with no log at all), and one line saying
/// so when it cannot be read.
fn log_lines(path: &Path) -> Vec<String> {
    match ppf_cts_disk::read(path) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).lines().map(str::to_owned).collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => vec![],
        Err(e) => vec![format!("(the log {} could not be read: {e})", path.display())],
    }
}

#[cfg(test)]
mod tests {
    // One byte that is not UTF-8 (cp932 from a solver on Japanese Windows)
    // made the whole log read as empty, and the crash report went out without
    // it. The log is read lossily; an unreadable one says so.
    #[test]
    fn a_log_with_a_byte_that_is_not_utf8_still_reaches_the_crash_report() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        ppf_cts_disk::create_dir_all(session_dir(root)).unwrap();
        let mut bytes = b"before\n".to_vec();
        bytes.extend_from_slice(&[0x83, 0x65]);
        bytes.extend_from_slice(b"\nafter\n");
        ppf_cts_disk::write(session_dir(root).join(ERROR_LOG), bytes).unwrap();
        let tail = read_log_tail(root, ERROR_LOG);
        assert!(tail.contains("before") && tail.contains("after"), "{tail:?}");
        // A directory where the log should be cannot be read: said, not empty.
        ppf_cts_disk::create_dir_all(session_dir(root).join("stdout.log")).unwrap();
        let (head, _tail) = read_log_head_and_tail(root, "stdout.log");
        assert!(head.contains("could not be read"), "{head:?}");
    }

    // A panic ends only the task it was in: the supervisor starts it again.
    #[tokio::test(start_paused = true)]
    async fn a_panic_in_the_monitor_task_starts_it_again() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let starts = Arc::new(AtomicUsize::new(0));
        let seen = starts.clone();
        let _supervisor = supervise(move || {
            let n = seen.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                if n == 0 {
                    panic!("the first run panics");
                }
                std::future::pending::<()>().await;
            })
        });
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert_eq!(starts.load(Ordering::SeqCst), 2, "started again once, and kept");
    }

    use super::*;

    // A save request that landed after the solver's last look for it, while
    // the run was still alive, is the ended run's: left on disk, a run
    // started outside the server later (a notebook) saves and quits at its
    // first frame.
    #[tokio::test]
    async fn a_save_request_a_run_ended_without_reading_is_taken_away() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        let out = ppf_cts_formats::files::session_output_dir(project);
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let sentinel = out.join(ppf_cts_formats::files::SAVE_AND_QUIT);
        let engine = ServerEngine::new(Default::default());
        engine.dispatch(crate::engine::select_project("p", &project.to_string_lossy()));
        let ex = crate::executor::DefaultExecutor::new();

        ppf_cts_disk::write(&sentinel, b"").unwrap();
        let mut ctx = MonitorContext { epoch: engine.state_and_epoch().1, ..Default::default() };
        finish_solver(&engine, &ex, &mut ctx, project, false).await;
        assert!(!sentinel.disk_exists(), "the finished run left its save request");

        ppf_cts_disk::write(&sentinel, b"").unwrap();
        let mut ctx = MonitorContext { epoch: engine.state_and_epoch().1, ..Default::default() };
        report_crash(&engine, &ex, &mut ctx, project, "k".into(), "boom".into()).await.unwrap();
        assert!(!sentinel.disk_exists(), "the crashed run left its save request");

        // A verdict another request has moved the engine past is not this
        // run's: the request on disk may be a new run's.
        ppf_cts_disk::write(&sentinel, b"").unwrap();
        let mut ctx = MonitorContext { epoch: engine.state_and_epoch().1.wrapping_sub(1), ..Default::default() };
        finish_solver(&engine, &ex, &mut ctx, project, false).await;
        assert!(sentinel.disk_exists(), "a stale verdict took a new run's save request");
    }

    fn evidence() -> AbruptEvidence {
        AbruptEvidence {
            pid: Some(4242),
            frame: Some(17),
            ..Default::default()
        }
    }

    #[test]
    fn abrupt_sidecar_names_the_signal() {
        let e = AbruptEvidence {
            signal: Some("SIGSEGV"),
            ..evidence()
        };
        let (kind, detail) = classify_abrupt(&e);
        assert_eq!(kind, CrashKind::KilledBySignal);
        assert!(detail.contains("SIGSEGV"), "detail was: {detail}");
        assert!(detail.contains("pid 4242"), "detail was: {detail}");
    }

    // POSIX semantics: `launcher_signal` comes from `ExitStatus::signal()`,
    // which does not exist off unix, and the `128 + N` code is a shell
    // convention that is deliberately inert on Windows so an exit of 137
    // there is not read as a signal. Both inputs are unreachable on
    // Windows, where the same call correctly answers UnknownAbrupt.
    #[cfg(unix)]
    #[test]
    fn abrupt_launcher_signal_code_is_decoded_without_naming_a_reason() {
        // 137 = 128 + 9 = SIGKILL. It is named, but WHY it was sent is not
        // recorded anywhere the server can read: an OOM-kill and a `kill -9`
        // produce exactly this, so claiming either would be a guess.
        let e = AbruptEvidence {
            launcher_code: Some(137),
            ..evidence()
        };
        let (kind, detail) = classify_abrupt(&e);
        assert_eq!(kind, CrashKind::KilledBySignal);
        assert!(detail.contains("SIGKILL"), "detail was: {detail}");
        assert!(
            !detail.to_lowercase().contains("memory"),
            "must not name a reason it cannot know: {detail}"
        );
    }

    /// The mirror of the unix test above, asserting the behavior that
    /// makes gating it correct rather than merely convenient.
    ///
    /// `128 + N` is a POSIX shell convention. A Windows process can exit
    /// 137 for its own reasons, so decoding it as SIGKILL there would name
    /// a cause that did not happen. The classifier reports unknown and
    /// carries the raw code, which is the rule the whole classifier is
    /// held to.
    #[cfg(not(unix))]
    #[test]
    fn abrupt_shell_signal_code_is_not_decoded_off_unix() {
        let e = AbruptEvidence {
            launcher_code: Some(137),
            ..evidence()
        };
        let (kind, detail) = classify_abrupt(&e);
        assert_eq!(kind, CrashKind::UnknownAbrupt);
        assert!(
            !detail.contains("SIGKILL"),
            "named a signal that has no meaning here: {detail}"
        );
        assert!(detail.contains("137"), "lost the raw code: {detail}");
    }

    #[test]
    fn abrupt_windows_exception_code_is_named() {
        let e = AbruptEvidence {
            launcher_code: Some(0xC000_0005u32 as i32),
            ..evidence()
        };
        let (kind, detail) = classify_abrupt(&e);
        assert_eq!(kind, CrashKind::KilledBySignal);
        assert!(detail.contains("0xC0000005"), "detail was: {detail}");
        assert!(detail.contains("access violation"), "detail was: {detail}");
    }

    #[test]
    fn abrupt_windows_loader_status_names_the_library_not_the_launch() {
        // This branch runs only where a status record exists, which means
        // `status_writer::init` ran and the solver DID start. Reporting a
        // launch failure there contradicts the frame the same line quotes:
        // a run cannot both have failed to start and have stopped after
        // frame 17. A delay-loaded module failing mid-run has this shape.
        let e = AbruptEvidence {
            launcher_code: Some(0xC000_0135u32 as i32),
            ..evidence()
        };
        let (kind, detail) = classify_abrupt(&e);
        assert_eq!(kind, CrashKind::LibraryLoadFailed);
        assert!(detail.contains("0xC0000135"), "detail was: {detail}");
        assert!(detail.contains("DLL"), "detail was: {detail}");
        assert!(
            !kind.summary().contains("before it started"),
            "the summary must not contradict the frame the detail quotes: {detail}"
        );
    }

    // POSIX semantics: `launcher_signal` comes from `ExitStatus::signal()`,
    // which does not exist off unix, and the `128 + N` code is a shell
    // convention that is deliberately inert on Windows so an exit of 137
    // there is not read as a signal. Both inputs are unreachable on
    // Windows, where the same call correctly answers UnknownAbrupt.
    #[cfg(unix)]
    #[test]
    fn abrupt_launcher_signal_is_named_like_a_launcher_code() {
        // `wait` reports a signalled child as a signal with no code, which is
        // the shape a kill that reached the launcher itself takes. That is the
        // same fact as `128 + N` in the other encoding, and it must not read
        // as "no exit status was captured".
        let e = AbruptEvidence {
            launcher_signal: Some(9),
            ..evidence()
        };
        let (kind, detail) = classify_abrupt(&e);
        assert_eq!(kind, CrashKind::KilledBySignal);
        assert!(detail.contains("SIGKILL"), "detail was: {detail}");
        assert!(
            !detail.contains("the cause is not recorded"),
            "must not claim ignorance of the fact it just named: {detail}"
        );
    }

    // POSIX semantics: `launcher_signal` comes from `ExitStatus::signal()`,
    // which does not exist off unix, and the `128 + N` code is a shell
    // convention that is deliberately inert on Windows so an exit of 137
    // there is not read as a signal. Both inputs are unreachable on
    // Windows, where the same call correctly answers UnknownAbrupt.
    #[cfg(unix)]
    #[test]
    fn abrupt_details_lead_with_what_discriminates() {
        // The addon panel draws this on one clipped label, so the fact that
        // names the cause has to survive the cut. 96 characters is the panel's
        // budget; assert against a stricter prefix so a rewording that buries
        // the discriminator fails here rather than in a screenshot.
        for e in [
            AbruptEvidence {
                signal: Some("SIGSEGV"),
                ..evidence()
            },
            AbruptEvidence {
                launcher_code: Some(137),
                ..evidence()
            },
            AbruptEvidence {
                launcher_signal: Some(9),
                ..evidence()
            },
        ] {
            let (_, detail) = classify_abrupt(&e);
            let head: String = detail.chars().take(40).collect();
            assert!(
                head.contains("SIGSEGV") || head.contains("SIGKILL"),
                "the signal name must be in the first 40 characters: {detail}"
            );
        }
        let (_, detail) = classify_abrupt(&AbruptEvidence {
            launcher_code: Some(0xC000_0005u32 as i32),
            ..evidence()
        });
        assert!(
            detail.starts_with("0xC0000005"),
            "the NTSTATUS must lead: {detail}"
        );
    }

    fn exit(code: Option<i32>, signal: Option<i32>)
        -> crate::executor::solver::exit_watch::SolverExit {
        crate::executor::solver::exit_watch::SolverExit {
            code,
            signal,
            reaped_at: std::time::SystemTime::now(),
        }
    }

    #[test]
    fn launch_failure_decodes_the_launcher_status_before_naming_a_culprit() {
        // The absence of a record proves only that the solver never reached
        // `status_writer::init`. What stopped it is in the launcher's status,
        // and each shape gets the kind its own evidence supports.
        #[cfg(unix)]
        {
            let (kind, d) = launch_failure_verdict(Some(&exit(Some(127), None)));
            assert_eq!(kind, CrashKind::LaunchFailed);
            assert!(d.contains("127"), "detail was: {d}");
            let (kind, d) = launch_failure_verdict(Some(&exit(Some(126), None)));
            assert_eq!(kind, CrashKind::LaunchFailed);
            assert!(d.contains("126"), "detail was: {d}");
        }
        // A loader status names the library, not the run script.
        let (kind, d) = launch_failure_verdict(Some(&exit(Some(0xC000_0135u32 as i32), None)));
        assert_eq!(kind, CrashKind::LibraryLoadFailed);
        assert!(d.contains("0xC0000135"), "detail was: {d}");
        // A status that names nothing keeps the bare launch failure, and says
        // only what the missing record establishes.
        let (kind, d) = launch_failure_verdict(Some(&exit(Some(42), None)));
        assert_eq!(kind, CrashKind::LaunchFailed);
        assert!(d.contains("names no cause"), "detail was: {d}");
        // An adopted run has no launcher of ours, and the report says that
        // rather than naming a status it does not have.
        let (kind, d) = launch_failure_verdict(None);
        assert_eq!(kind, CrashKind::LaunchFailed);
        assert!(d.contains("no exit status was captured"), "detail was: {d}");
    }

    #[cfg(unix)]
    #[test]
    fn launch_failure_names_a_kill_instead_of_blaming_the_loader() {
        // 137 is 128 + 9. The same byte is decoded to SIGKILL on the abrupt
        // branch, and a cgroup OOM kill during the multi-second window before
        // `status_writer::init` (the output wipe, the dynamic load of the CUDA
        // runtime) lands here instead. Naming the loader there sends the user
        // to check an installation that is fine.
        for e in [exit(Some(137), None), exit(None, Some(9))] {
            let (kind, d) = launch_failure_verdict(Some(&e));
            assert_eq!(kind, CrashKind::KilledBySignal, "detail was: {d}");
            assert!(d.contains("SIGKILL"), "detail was: {d}");
            assert!(
                !d.contains("loader") && !d.contains("interpreter"),
                "a kill must not be reported as a loader failure: {d}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_launcher_status_and_the_abrupt_branch_decode_the_same_byte_alike() {
        // The two branches differ only in whether a record exists, which
        // changes what the FALLBACK may claim but never what the evidence
        // names. A byte that names a signal must name the same signal in both,
        // or one death gets two different causes depending on how far the
        // solver got before it died.
        for (code, name) in [
            (128 + libc::SIGABRT, "SIGABRT"),
            (128 + libc::SIGSEGV, "SIGSEGV"),
            (128 + libc::SIGKILL, "SIGKILL"),
            (128 + libc::SIGTERM, "SIGTERM"),
        ] {
            let (a, da) = classify_abrupt(&AbruptEvidence {
                launcher_code: Some(code),
                ..evidence()
            });
            let (b, db) = launch_failure_verdict(Some(&exit(Some(code), None)));
            assert_eq!(a, CrashKind::KilledBySignal, "detail was: {da}");
            assert_eq!(b, CrashKind::KilledBySignal, "detail was: {db}");
            assert!(da.contains(name), "detail was: {da}");
            assert!(db.contains(name), "detail was: {db}");
        }
    }

    // POSIX semantics: `launcher_signal` comes from `ExitStatus::signal()`,
    // which does not exist off unix, and the `128 + N` code is a shell
    // convention that is deliberately inert on Windows so an exit of 137
    // there is not read as a signal. Both inputs are unreachable on
    // Windows, where the same call correctly answers UnknownAbrupt.
    #[cfg(unix)]
    #[test]
    fn a_torn_record_report_states_no_pid_and_no_frame() {
        // A torn record names neither, and 0 is not a pid or a frame the run
        // reached: printing them would state as fact what the same sentence
        // says is unknown.
        let (kind, detail) = classify_abrupt(&AbruptEvidence {
            launcher_code: Some(137),
            ..Default::default()
        });
        assert_eq!(kind, CrashKind::KilledBySignal);
        assert!(detail.contains("SIGKILL"), "detail was: {detail}");
        assert!(!detail.contains("pid 0"), "detail was: {detail}");
        assert!(!detail.contains("frame 0"), "detail was: {detail}");
    }

    #[test]
    fn abrupt_unrecognized_code_reports_unknown_with_the_raw_number() {
        let e = AbruptEvidence {
            launcher_code: Some(42),
            ..evidence()
        };
        let (kind, detail) = classify_abrupt(&e);
        assert_eq!(kind, CrashKind::UnknownAbrupt);
        assert!(detail.contains("42"), "detail was: {detail}");
        assert!(
            detail.contains("names no cause"),
            "an unrecognized code must say so: {detail}"
        );
    }

    #[test]
    fn abrupt_without_any_evidence_reports_unknown_with_raw_facts() {
        let (kind, detail) = classify_abrupt(&evidence());
        assert_eq!(kind, CrashKind::UnknownAbrupt);
        assert!(detail.contains("pid 4242"), "detail was: {detail}");
        assert!(detail.contains("frame 17"), "detail was: {detail}");
        assert!(
            detail.contains("No signal record was written"),
            "detail was: {detail}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_launched_solver_is_not_gone_until_its_launcher_is_reaped() {
        use crate::executor::solver::exit_watch;
        use std::os::unix::process::ExitStatusExt as _;
        // A distinct root, because the slot is process-wide and holds one
        // entry.
        let _g = EXIT_WATCH_SLOT.blocking_lock();
        let root = "/nonexistent/ppf-launched-process-is-gone";
        let launch = exit_watch::arm(root);
        // Armed with no status yet: the launcher this server spawned has not
        // been reaped, so the solver is still starting. This is the entire
        // exec-to-init window, which on a cold host covers the dynamic load
        // of the CUDA runtime and the wipe of a prior run's output directory.
        // Reading it as gone reports a launch failure over a live solver, and
        // the monitor never revisits that verdict.
        assert!(!launcher_witness(root).1);
        exit_watch::record(&launch, std::process::ExitStatus::from_raw(0));
        assert!(launcher_witness(root).1);
        // Adopting an external run releases the slot, so a previous launch's
        // status is never offered as evidence about the run now in progress.
        exit_watch::disarm(root);
        assert!(!exit_watch::snapshot(root).1);
        assert_eq!(exit_watch::snapshot(root).0, None);
    }

    #[test]
    fn a_crash_report_quotes_both_ends_of_the_solver_log() {
        // The solver states the device it is about to run on, and whether the
        // operating system's kernel-execution watchdog is armed on it, before
        // any solve. Those lines sit at the head of the log by construction,
        // so a tail-only excerpt structurally cannot carry them.
        let dir = tempfile::tempdir().unwrap();
        let session = dir.path().join("session");
        ppf_cts_disk::create_dir_all(&session).unwrap();
        let mut body = String::from(
            "cuda: device 0 is NVIDIA GeForce RTX 5090, kernelExecTimeoutEnabled 1\n",
        );
        for n in 0..400 {
            body.push_str(&format!("step {n}\n"));
        }
        ppf_cts_disk::write(session.join(STDOUT_LOG), &body).unwrap();
        let report = render_crash(CrashKind::UnknownAbrupt, "detail", dir.path());
        assert!(
            report.contains("kernelExecTimeoutEnabled 1"),
            "the environment record must survive: {report}"
        );
        assert!(
            report.contains("step 399"),
            "the failure neighborhood must survive: {report}"
        );
    }

    #[test]
    fn a_short_solver_log_is_quoted_once() {
        // Head and tail must not overlap, or a short log is printed twice.
        let dir = tempfile::tempdir().unwrap();
        let session = dir.path().join("session");
        ppf_cts_disk::create_dir_all(&session).unwrap();
        ppf_cts_disk::write(session.join(STDOUT_LOG), "only line\n").unwrap();
        let report = render_crash(CrashKind::UnknownAbrupt, "detail", dir.path());
        assert_eq!(
            report.matches("only line").count(),
            1,
            "log quoted more than once: {report}"
        );
    }

    // ---- Whole-tick tests over the `exit_watch` slot -----------------------
    //
    // The slot is process-wide and holds one entry, so these run one at a
    // time, and with every other test that arms it (`exit_watch::TEST_LOCK`).
    use crate::executor::solver::exit_watch::TEST_LOCK as EXIT_WATCH_SLOT;

    /// An engine already in `Solver::Running` for `root`, with no grace
    /// period, so one `tick` reaches a verdict with no sleeping.
    fn running_engine(root: &Path) -> (crate::engine::ServerEngine, Arc<dyn EffectExecutor>) {
        use crate::config::EngineConfig;
        let cfg = EngineConfig {
            monitor_interval_ms: 10,
            solver_startup_grace_ms: 0,
            ..Default::default()
        };
        let engine = crate::engine::ServerEngine::new(cfg);
        engine.land_upload("p", root.to_str().unwrap(), Event::upload_landed("uid"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        engine.dispatch(Event::StartRequested);
        // As the executor does once it has carried the launch out.
        carried_out(&engine);
        engine.dispatch(Event::SolverLaunched);
        assert_eq!(engine.state().solver, Solver::Running);
        (
            engine,
            Arc::new(crate::executor::DefaultExecutor::new()) as Arc<dyn EffectExecutor>,
        )
    }

    /// The launch on its way taken and carried out, as a `DoLaunchSolver`
    /// does (with nothing spawned).
    fn carried_out(engine: &crate::engine::ServerEngine) {
        if let Some(launch) = engine.take_launch() {
            engine.launch_done(launch.seq);
        }
    }

    /// A run started from FAILED gets the startup grace like any other, so
    /// one that dies with no record is reported too. One monitor context
    /// across the ticks: the timer is state carried between them.
    #[tokio::test]
    async fn a_run_started_after_a_crash_is_still_judged() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        make_out_dir(dir.path());
        let mut ctx = MonitorContext::default();
        for run in 0..2 {
            if run > 0 {
                engine.dispatch(Event::StartRequested);
                carried_out(&engine);
                engine.dispatch(Event::SolverLaunched);
                assert_eq!(engine.state().solver, Solver::Running);
            }
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            assert_eq!(engine.state().solver, Solver::Failed, "run {run}");
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        }
    }

    fn make_out_dir(root: &Path) -> PathBuf {
        let out = output_dir(root);
        ppf_cts_disk::create_dir_all(&out).unwrap();
        out
    }

    fn progress_record(frame: i32, pid: u32) -> status::RunStatus {
        status::RunStatus {
            phase: Phase::Running,
            frame,
            sim_time: 0.0,
            resumable: false,
            outcome: None,
            seq: 3,
            pid,
            launch_id: "testlaunch00".into(),
            start_frame: Some(0),
            parent_launch_id: String::new(),
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_relaunch_does_not_inherit_the_previous_launcher_status() {
        use crate::executor::solver::exit_watch;
        use std::os::unix::process::ExitStatusExt as _;
        // Terminate then Run: both launches carry the same project root, and
        // launcher #1 is still being awaited when launch #2 arms the slot.
        // Keyed by root alone, #1's status lands in #2's slot and the monitor
        // reads a solver that is still loading its libraries as already gone.
        let _g = EXIT_WATCH_SLOT.blocking_lock();
        let root = "/nonexistent/ppf-relaunch-generation";
        let first = exit_watch::arm(root);
        let second = exit_watch::arm(root);
        exit_watch::record(&first, std::process::ExitStatus::from_raw(15));
        assert_eq!(exit_watch::snapshot(root).0, None);
        assert!(
            !launcher_witness(root).1,
            "launch #2 has not been reaped, so it is still starting"
        );
        // The launch that owns the slot still records normally.
        exit_watch::record(&second, std::process::ExitStatus::from_raw(15));
        assert!(exit_watch::snapshot(root).0.is_some());
        assert!(launcher_witness(root).1);
        exit_watch::disarm(root);
    }

    #[test]
    fn a_launch_that_will_never_report_hands_the_slot_back() {
        use crate::executor::solver::exit_watch;
        // A failed spawn, or a launcher that cannot be reaped, produces no
        // status ever. Left armed, the slot answers "still starting" for the
        // rest of the process's life and no launch failure is ever declared.
        let _g = EXIT_WATCH_SLOT.blocking_lock();
        let root = "/nonexistent/ppf-released-launch";
        let launch = exit_watch::arm(root);
        assert!(exit_watch::snapshot(root).1);
        exit_watch::release(&launch);
        assert!(!exit_watch::snapshot(root).1);
        // A superseded launch cannot release its successor's slot.
        let stale = exit_watch::arm(root);
        let current = exit_watch::arm(root);
        exit_watch::release(&stale);
        assert!(exit_watch::snapshot(root).1);
        exit_watch::release(&current);
        assert!(!exit_watch::snapshot(root).1);
    }

    #[tokio::test]
    async fn a_released_slot_lets_the_launch_failure_branch_fire_again() {
        use crate::executor::solver::exit_watch;
        // The consequence of the test above, end to end: with the slot handed
        // back, the liveness witness falls through to the process scan and the
        // launch failure is declared, instead of the panel sitting at
        // "Running" with the Run button disabled forever.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let root = engine.state().root;
        make_out_dir(dir.path());
        let launch = exit_watch::arm(&root);
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        assert_eq!(
            engine.state().solver,
            Solver::Running,
            "while the launcher is armed and unreaped the solver is starting"
        );
        exit_watch::release(&launch);
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        exit_watch::disarm(&root);
        assert_eq!(s.solver, Solver::Failed);
        assert_eq!(s.crash_kind, "launch_failed");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn no_verdict_is_sealed_before_the_launcher_is_reaped() {
        use crate::executor::solver::exit_watch;
        use std::os::unix::process::ExitStatusExt as _;
        // A SIGKILLed solver writes no sidecar by construction, so the
        // launcher's `137` is the only witness. The solver releases its lock
        // and vacates its pid at the instant of death, while that `137` still
        // has to travel through bash, tokio's reaper and `exit_watch::record`.
        // A tick landing in between must wait, not seal "cause not recorded"
        // as the run's terminal outcome.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let root = engine.state().root;
        let out = make_out_dir(dir.path());
        status::write_progress(&out, &progress_record(7, 0)).unwrap();
        let launch = exit_watch::arm(&root);
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        assert_eq!(
            engine.state().solver,
            Solver::Running,
            "the only witness that can name an uncatchable kill is still in flight"
        );

        exit_watch::record(&launch, std::process::ExitStatus::from_raw(137 << 8));
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        exit_watch::disarm(&root);
        assert_eq!(s.crash_kind, "killed_by_signal");
        assert!(s.error.contains("SIGKILL"), "unexpected error: {}", s.error);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_launcher_that_died_first_is_not_quoted_as_the_solver_cause() {
        use crate::executor::solver::exit_watch;
        use std::os::unix::process::ExitStatusExt as _;
        // The shell was killed with SIGTERM and the solver outlived it, kept
        // writing, and died of something else. The launcher's status names a
        // signal that never reached the solver, and quoting it sends the user
        // looking for whoever sent a SIGTERM.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let root = engine.state().root;
        let launch = exit_watch::arm(&root);
        exit_watch::record(&launch, std::process::ExitStatus::from_raw(15));
        std::thread::sleep(Duration::from_millis(20));
        status::write_progress(&make_out_dir(dir.path()), &progress_record(7, 0)).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        exit_watch::disarm(&root);
        assert_eq!(s.solver, Solver::Failed);
        assert_eq!(
            s.crash_kind, "unknown_abrupt",
            "a launcher status older than the solver's own last write is not \
             evidence about the solver's death: {}",
            s.error
        );
        assert!(
            !s.error.contains("SIGTERM"),
            "the wrong signal must not be named: {}",
            s.error
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_torn_record_reads_the_launcher_status_and_is_sealed() {
        use crate::executor::solver::exit_watch;
        use std::os::unix::process::ExitStatusExt as _;
        // Dying mid-write tears the record, and a torn record names nothing.
        // The launcher's status names the same death, and it is the same
        // binding the branch above reads on the same tick. Without it a run
        // that died a millisecond into a checkpoint gets strictly less
        // diagnosis than one that died a millisecond earlier.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let root = engine.state().root;
        let out = make_out_dir(dir.path());
        status::write_progress(&out, &progress_record(7, 0)).unwrap();
        let path = out.join(ppf_cts_formats::files::STATUS_RECORD);
        let full = ppf_cts_disk::read(&path).unwrap();
        ppf_cts_disk::write(&path, &full[..full.len() / 2]).unwrap();
        let launch = exit_watch::arm(&root);
        exit_watch::record(&launch, std::process::ExitStatus::from_raw(137 << 8));
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        exit_watch::disarm(&root);
        assert_eq!(s.crash_kind, "killed_by_signal");
        assert!(s.error.contains("SIGKILL"), "unexpected error: {}", s.error);
        assert!(
            s.error.contains("torn mid-write"),
            "the truncation is still stated: {}",
            s.error
        );
        // The panel draws one clipped line, so the fact that discriminates
        // leads and the truncation follows it.
        assert!(
            s.error.find("SIGKILL") < s.error.find("torn mid-write"),
            "the cause must lead: {}",
            s.error
        );
        // Sealed, or the crash exists only in this process's memory: the
        // reconnect path routes a failed read to "no crash", so a restart
        // would present the truncated run as a healthy project.
        match status::read(&out) {
            Ok(Some(rec)) => match rec.outcome {
                Some(Outcome::Crashed { sub_kind, .. }) => {
                    assert_eq!(sub_kind, CrashKind::KilledBySignal);
                }
                other => panic!("expected a sealed Crashed outcome, got {other:?}"),
            },
            other => panic!("the torn record was never sealed: {other:?}"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_torn_record_waits_for_the_launcher_status() {
        use crate::executor::solver::exit_watch;
        // The run is dead (nothing holds the lock) and its record is torn, but
        // the launcher this server spawned has not been reaped: its status is
        // the second witness, still on its way, so no verdict is reached and
        // the record is not sealed.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let root = engine.state().root;
        let out = make_out_dir(dir.path());
        put_status_case(&out, "torn");
        let launch = exit_watch::arm(&root);
        let _ = launch;
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        exit_watch::disarm(&root);
        let s = engine.state();
        assert_eq!(s.solver, Solver::Running, "no verdict before the launcher's status: {}", s.error);
        assert!(matches!(status::read(&out), Err(FormatError::CborDe(_))), "the record is left as it was");
    }

    /// The status record in each state a reader can meet it in, written into
    /// `out`: the case names the file, and the fault `read` answers.
    fn put_status_case(out: &Path, case: &str) {
        let path = out.join(ppf_cts_formats::files::STATUS_RECORD);
        match case {
            "empty" => ppf_cts_disk::write(&path, b"").unwrap(),
            "torn" => {
                status::write_progress(out, &progress_record(7, 0)).unwrap();
                let full = ppf_cts_disk::read(&path).unwrap();
                ppf_cts_disk::write(&path, &full[..full.len() / 2]).unwrap();
            }
            "version" => {
                let bytes = ppf_cts_formats::envelope::to_cbor_with_version(
                    status::STATUS_VERSION + 1,
                    status::KIND_RUN_STATUS,
                    &progress_record(7, 0),
                )
                .unwrap();
                ppf_cts_disk::write(&path, &bytes).unwrap();
            }
            "kind" => {
                let bytes = ppf_cts_formats::envelope::to_cbor_with_version(
                    status::STATUS_VERSION,
                    "Other",
                    &progress_record(7, 0),
                )
                .unwrap();
                ppf_cts_disk::write(&path, &bytes).unwrap();
            }
            "unreadable" => ppf_cts_disk::create_dir_all(&path).unwrap(),
            other => panic!("no status case {other}"),
        }
    }

    /// A run that died leaving a record the tick cannot use: the crash is
    /// reported naming the record, and a record that is not torn is never
    /// written over (what it holds is unknown), while a torn one is sealed.
    #[tokio::test]
    async fn a_dead_run_with_an_unusable_record_is_a_crash_naming_it() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        for (case, sealed, says) in [
            ("empty", true, "truncated"),
            ("torn", true, "truncated"),
            ("version", false, "cannot be read"),
            ("kind", false, "cannot be read"),
            ("unreadable", false, "cannot be read"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let (engine, ex) = running_engine(dir.path());
            let out = make_out_dir(dir.path());
            put_status_case(&out, case);
            let before = ppf_cts_disk::read(out.join(ppf_cts_formats::files::STATUS_RECORD)).ok();
            let mut ctx = MonitorContext::default();
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            let s = engine.state();
            assert_eq!(s.solver, Solver::Failed, "{case}: {}", s.error);
            assert!(s.error.contains(says), "{case}: the report does not say why: {}", s.error);
            let after = ppf_cts_disk::read(out.join(ppf_cts_formats::files::STATUS_RECORD)).ok();
            assert_eq!(after != before, sealed, "{case}: sealed={sealed}, record left as it was={}", after == before);
        }
    }

    /// A run that holds the session: a torn record is the writer mid-write
    /// and is waited for; one that cannot be read is named in the state's
    /// error, once, and the run is not declared dead.
    #[tokio::test]
    async fn a_live_run_with_an_unusable_record_waits_or_names_it() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        for (case, error) in [("torn", false), ("empty", false), ("version", true), ("kind", true), ("unreadable", true)] {
            let dir = tempfile::tempdir().unwrap();
            let (engine, ex) = running_engine(dir.path());
            let out = make_out_dir(dir.path());
            let _held = lock::acquire(&out).unwrap();
            put_status_case(&out, case);
            let mut ctx = MonitorContext::default();
            for _ in 0..2 {
                tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            }
            let s = engine.state();
            assert_eq!(s.solver, Solver::Running, "{case}: a live run is not declared dead");
            assert_eq!(s.error.contains("cannot be read"), error, "{case}: {}", s.error);
        }
    }

    /// A session whose liveness lock cannot be examined is not read as free:
    /// no verdict, and the state's error says so.
    #[tokio::test]
    async fn an_unexaminable_lock_gives_no_verdict() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let out = make_out_dir(dir.path());
        status::write_progress(&out, &progress_record(7, 0)).unwrap();
        ppf_cts_disk::create_dir_all(out.join(ppf_cts_formats::files::STATUS_LOCK)).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        assert_eq!(s.solver, Solver::Running);
        assert!(s.error.contains("cannot be examined"), "{}", s.error);
        // The refusal stands while the lock cannot be examined, and goes when
        // it can again.
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        assert!(engine.state().error.contains("cannot be examined"));
        ppf_cts_disk::remove_dir_all(out.join(ppf_cts_formats::files::STATUS_LOCK)).unwrap();
        let _held = lock::acquire(&out).unwrap();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        assert_eq!(engine.state().error, "");
        drop(_held);
        ppf_cts_disk::remove_file(out.join(ppf_cts_formats::files::STATUS_LOCK)).unwrap();
        ppf_cts_disk::create_dir_all(out.join(ppf_cts_formats::files::STATUS_LOCK)).unwrap();
        // and the same for the selection: refused, not answered from a guess
        let rec = status::read(&out).unwrap().unwrap();
        assert!(ended_outcome(&out, &rec).is_err());
        assert!(unreadable_outcome(&out, &FormatError::CborDe("x".into())).is_err());
        assert!(record_of_dead_run(&out, &rec).is_err());
    }

    /// The terminate request is told present, absent, or an error: a path that
    /// cannot be examined is never "absent".
    #[cfg(unix)]
    #[test]
    fn a_terminate_request_that_cannot_be_examined_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let out = make_out_dir(dir.path());
        assert!(!terminate_requested(&out).unwrap());
        let p = out.join(TERMINATE_REQUEST);
        ppf_cts_disk::write(&p, b"").unwrap();
        assert!(terminate_requested(&out).unwrap());
        ppf_cts_disk::remove_file(&p).unwrap();
        // a link to itself: examining it fails with ELOOP, which is not "absent"
        ppf_cts_disk::symlink(&p, &p).unwrap();
        assert!(terminate_requested(&out).is_err());
        let rec = progress_record(7, 0);
        assert!(record_of_dead_run(&out, &rec).is_err());
        assert!(unreadable_outcome(&out, &FormatError::CborDe("x".into())).is_err());
    }

    /// What a selection reads of a session whose record cannot be used, for
    /// each fault: the crash of a dead run, none while a solver holds the
    /// session or a terminate was asked for.
    #[test]
    fn a_selection_reads_a_crash_of_each_unusable_record_of_a_dead_run() {
        let faults = [
            FormatError::CborDe("x".into()),
            FormatError::VersionMismatch { found: 9, expected: 2 },
            FormatError::KindMismatch { expected: "a".into(), found: "b".into() },
            FormatError::Unreadable("denied".into()),
        ];
        for fault in &faults {
            let dir = tempfile::tempdir().unwrap();
            let out = make_out_dir(dir.path());
            match unreadable_outcome(&out, fault).unwrap() {
                Some(Outcome::Crashed { sub_kind, detail }) => {
                    assert_eq!(sub_kind, CrashKind::UnknownAbrupt);
                    assert!(detail.contains("status record"), "{detail}");
                }
                other => panic!("{fault:?}: {other:?}"),
            }
            let held = lock::acquire(&out).unwrap();
            assert_eq!(unreadable_outcome(&out, fault).unwrap(), None, "{fault:?} held");
            drop(held);
            ppf_cts_disk::write(out.join(TERMINATE_REQUEST), b"").unwrap();
            assert_eq!(unreadable_outcome(&out, fault).unwrap(), None, "{fault:?} terminated");
        }
    }

    // A Terminate asked for between the tick's read and the seal: neither the
    // record it read nor a torn one is then sealed as a crash.
    #[test]
    fn no_crash_is_sealed_over_a_terminated_run() {
        let dir = tempfile::tempdir().unwrap();
        let out = make_out_dir(dir.path());
        ppf_cts_disk::write(out.join(ppf_cts_formats::files::STATUS_RECORD), b"\xa5torn").unwrap();
        ppf_cts_disk::write(out.join(TERMINATE_REQUEST), b"").unwrap();
        seal_torn_record_crash(&out, CrashKind::UnknownAbrupt, "torn");
        assert!(status::read(&out).is_err(), "a crash was sealed over a terminated run");
        ppf_cts_disk::remove_file(out.join(TERMINATE_REQUEST)).unwrap();
        seal_torn_record_crash(&out, CrashKind::UnknownAbrupt, "torn");
        assert!(status::read(&out).unwrap().unwrap().outcome.is_some());
    }

    /// A signal record of the dead run that is torn, unrecognized or
    /// unreadable is named in the crash report; one that is absent or another
    /// launch's adds nothing, and one that names a signal names it.
    #[test]
    fn a_crash_report_names_a_signal_record_it_could_not_use() {
        let dir = tempfile::tempdir().unwrap();
        let out = make_out_dir(dir.path());
        let rec = progress_record(7, 0);
        let side = out.join(ppf_cts_formats::files::CRASH_SIGNAL);
        let detail = |out: &Path| match ended_outcome(out, &rec).unwrap() {
            Some(Outcome::Crashed { detail, .. }) => detail,
            other => panic!("{other:?}"),
        };
        assert!(!detail(&out).contains("(the signal record"), "absent");
        ppf_cts_disk::write(&side, b"SIGSEGV otherlaunch\n").unwrap();
        assert!(!detail(&out).contains("(the signal record"), "foreign");
        ppf_cts_disk::write(&side, b"SIGSEGV testlaunch00\n").unwrap();
        assert!(detail(&out).contains("SIGSEGV"), "named");
        ppf_cts_disk::write(&side, b"SIGSEGV testla").unwrap();
        assert!(detail(&out).contains("the signal record is incomplete"), "torn");
        ppf_cts_disk::write(&side, b"NOPE testlaunch00\n").unwrap();
        assert!(detail(&out).contains("names a signal this build does not handle"), "unrecognized");
        ppf_cts_disk::remove_file(&side).unwrap();
        ppf_cts_disk::create_dir_all(&side).unwrap();
        assert!(detail(&out).contains("the signal record cannot be read"), "unreadable");
    }

    /// A crash whose intersection records cannot be read is reported all the
    /// same, without records, and the report says why.
    #[test]
    fn a_crash_is_reported_over_intersection_records_it_cannot_read() {
        let dir = tempfile::tempdir().unwrap();
        let out = make_out_dir(dir.path());
        let path = out.join(INTERSECTION_RECORDS_JSON);
        let (v, e) = crash_records(dir.path(), "crashed".into());
        assert_eq!((v.len(), e.as_str()), (0, "crashed"), "absent");
        ppf_cts_disk::write(&path, br#"{"count":1,"records":[{"type":"face_edge"}]}"#).unwrap();
        let (v, e) = crash_records(dir.path(), "crashed".into());
        assert_eq!((v.len(), e.as_str()), (1, "crashed"), "readable");
        ppf_cts_disk::write(&path, b"{\"count\":1,\"reco").unwrap();
        let (v, e) = crash_records(dir.path(), "crashed".into());
        assert!(v.is_empty() && e.contains("could not be read"), "torn: {e}");
        ppf_cts_disk::remove_file(&path).unwrap();
        ppf_cts_disk::create_dir_all(&path).unwrap();
        let (v, e) = crash_records(dir.path(), "crashed".into());
        assert!(v.is_empty() && e.contains("could not be read"), "unreadable: {e}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_recycled_pid_does_not_outvote_two_fresh_witnesses() {
        use crate::executor::solver::exit_watch;
        use std::os::unix::process::ExitStatusExt as _;
        // Pids recycle and a run here is routinely longer than the wrap, so a
        // record can name a pid that now belongs to something else. Read as a
        // bare disjunct it suppresses every verdict and the panel shows a run
        // in progress that ended minutes ago; there is no other watchdog.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let root = engine.state().root;
        // This process stands in for the unrelated process that took the pid.
        status::write_progress(
            &make_out_dir(dir.path()),
            &progress_record(7, std::process::id()),
        )
        .unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let launch = exit_watch::arm(&root);
        exit_watch::record(&launch, std::process::ExitStatus::from_raw(0));
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        exit_watch::disarm(&root);
        assert_eq!(
            s.solver,
            Solver::Failed,
            "a free lock plus a reaped launcher outrank a recycled pid"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_live_run_whose_launcher_is_armed_keeps_its_recycled_pid_reading() {
        use crate::executor::solver::exit_watch;
        // The corroboration above must not fire while the launcher is still
        // running: that is the ordinary case, and reading a live solver as
        // dead would end every run at its first tick.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let root = engine.state().root;
        status::write_progress(
            &make_out_dir(dir.path()),
            &progress_record(7, std::process::id()),
        )
        .unwrap();
        let launch = exit_watch::arm(&root);
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        exit_watch::release(&launch);
        assert_eq!(s.solver, Solver::Running);
        assert_eq!(s.frame, 7, "progress is still reported");
    }

    // ---- A verdict and the requests that land while it is being made ------
    //
    // A tick decides on a snapshot of the state, then reads files (the crash
    // report quotes the logs, the violations are parsed) before it dispatches
    // the verdict. The wire handles requests on other threads meanwhile.

    type VerdictHook = (PathBuf, Box<dyn FnOnce(&crate::engine::ServerEngine) + Send>);
    static BEFORE_VERDICT: parking_lot::Mutex<Option<VerdictHook>> =
        parking_lot::Mutex::new(None);

    /// Runs, once, what a test set to happen between a tick's decision about
    /// `root` and the dispatch of its verdict.
    pub(super) fn before_verdict(root: &Path, engine: &crate::engine::ServerEngine) {
        let hook = {
            let mut g = BEFORE_VERDICT.lock();
            match g.take() {
                Some((r, f)) if r == root => Some(f),
                other => {
                    *g = other;
                    None
                }
            }
        };
        if let Some(f) = hook {
            f(engine);
        }
    }

    type SealHook = (PathBuf, Box<dyn FnOnce() + Send>);
    static WHILE_SEALING: parking_lot::Mutex<Option<SealHook>> = parking_lot::Mutex::new(None);

    /// Runs, once, what a test set to happen while a seal in `out_dir` holds
    /// the lock, between its check and its write.
    pub(super) fn while_sealing(out_dir: &Path) {
        let hook = {
            let mut g = WHILE_SEALING.lock();
            match g.take() {
                Some((d, f)) if d == out_dir => Some(f),
                other => {
                    *g = other;
                    None
                }
            }
        };
        if let Some(f) = hook {
            f();
        }
    }

    fn set_while_sealing(out_dir: &Path, f: impl FnOnce() + Send + 'static) {
        *WHILE_SEALING.lock() = Some((out_dir.to_path_buf(), Box::new(f)));
    }

    /// A solver of the session starting as status_writer::take_session does:
    /// under the session's seal lock, waited for, it takes the liveness lock,
    /// scrubs the earlier run's record and writes its own (`launch`). `tried`
    /// is told once its first try for the seal lock is decided: taken (and
    /// the start made), or found held (the start then waits for it). The
    /// liveness lock is returned held, as the solver holds it while it runs.
    fn solver_start(out: PathBuf, launch: &'static str, tried: std::sync::mpsc::Sender<()>) -> std::thread::JoinHandle<status::Lock> {
        std::thread::spawn(move || {
            let seal = ppf_cts_disk::OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(out.parent().unwrap().join(SEAL_LOCK))
                .unwrap();
            let start = || {
                let held = lock::acquire(&out).unwrap();
                ppf_cts_disk::remove_file(out.join(ppf_cts_formats::files::STATUS_RECORD)).unwrap();
                let rec = status::RunStatus { launch_id: launch.into(), ..progress_record(0, std::process::id()) };
                status::write_progress(&out, &rec).unwrap();
                held
            };
            match seal.try_lock() {
                Ok(()) => {
                    let held = start();
                    tried.send(()).unwrap();
                    held
                }
                Err(std::fs::TryLockError::WouldBlock) => {
                    tried.send(()).unwrap();
                    seal.lock().unwrap();
                    start()
                }
                Err(e) => panic!("the seal lock: {e}"),
            }
        })
    }

    fn set_before_verdict(
        root: &Path,
        f: impl FnOnce(&crate::engine::ServerEngine) + Send + 'static,
    ) {
        *BEFORE_VERDICT.lock() = Some((root.to_path_buf(), Box::new(f)));
    }

    fn crashed_record() -> status::RunStatus {
        status::RunStatus {
            phase: Phase::Ended,
            outcome: Some(Outcome::Crashed {
                sub_kind: CrashKind::Ccd,
                detail: "the earlier run's failure".into(),
            }),
            ..progress_record(4, 0)
        }
    }

    fn selection(name: &str, root: &Path) -> Event {
        Event::ProjectSelected {
            name: name.into(),
            root: root.to_str().unwrap().into(),
            has_data: true,
            has_param: true,
            has_app: true,
            is_resumable: false,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: "u2".into(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        }
    }

    #[tokio::test]
    async fn a_verdict_does_not_land_on_the_project_selected_meanwhile() {
        // The run of project p crashed. While the tick renders the report, a
        // client of project q ends it (kill_other_solvers terminates the run
        // the server tracks for another project) and selects q.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        status::write_terminal(&make_out_dir(dir.path()), &crashed_record()).unwrap();
        let q = other.path().to_path_buf();
        set_before_verdict(dir.path(), move |e| {
            e.dispatch(Event::TerminateRequested);
            e.dispatch(selection("q", &q));
        });
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        assert_eq!(s.name, "q");
        assert_eq!(
            (s.solver, s.error.as_str(), s.crash_kind.as_str()),
            (Solver::Idle, "", ""),
            "project q is reported with the crash of project p's run"
        );
    }

    #[tokio::test]
    async fn a_verdict_does_not_end_the_run_started_meanwhile() {
        // Terminate, then Run again, while the tick decided on the old run.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        status::write_terminal(&make_out_dir(dir.path()), &crashed_record()).unwrap();
        set_before_verdict(dir.path(), |e| {
            e.dispatch(Event::TerminateRequested);
            e.dispatch(Event::StartRequested);
        });
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        assert_eq!(
            s.solver,
            Solver::Running,
            "the new run was ended by the old run's verdict: {}",
            s.error
        );
        assert!(!s.launched && s.error.is_empty());
    }

    #[tokio::test]
    async fn a_verdict_on_a_finished_run_does_not_end_the_run_started_meanwhile() {
        // At rest, the tick reads a record nothing has reported yet (a run
        // that ended outside) and reports it. A Run lands in between.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        engine.dispatch(Event::TerminateRequested);
        assert_eq!(engine.state().frame, 0);
        status::write_terminal(&make_out_dir(dir.path()), &crashed_record()).unwrap();
        set_before_verdict(dir.path(), |e| {
            e.dispatch(Event::StartRequested);
        });
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        assert_eq!(s.solver, Solver::Running, "{}", s.error);
    }

    #[tokio::test]
    async fn a_verdict_at_rest_does_not_land_on_a_build_started_meanwhile() {
        // At rest, the tick reads the crash record of a run nothing has
        // reported yet (one that ended outside) and reports it. A build of
        // the project lands in between: it clears that record, and what the
        // state reports after it is about the build, not the run.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        engine.dispatch(Event::TerminateRequested);
        status::write_terminal(&make_out_dir(dir.path()), &crashed_record()).unwrap();
        set_before_verdict(dir.path(), |e| {
            e.dispatch(Event::BuildRequested { preserve_output: false });
        });
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        let s = engine.state();
        assert_eq!(
            (s.status_string(), s.error.as_str(), s.crash_kind.as_str()),
            ("READY", "", ""),
            "the build reports the crash of the run it replaced"
        );
    }

    // A Delete holds the project files lock while its solver exits: a run
    // ending meanwhile is still told at once, and the save request it did not
    // read goes when the lock is free, unless a new run has begun.
    #[tokio::test]
    async fn a_held_files_lock_does_not_stall_a_verdict() {
        for started_again in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().to_str().unwrap().to_string();
            let engine = ServerEngine::new(Default::default());
            engine.land_upload("p", &root, Event::upload_landed("uid"), || Ok(())).unwrap();
            engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
            engine.dispatch(Event::StartRequested);
            let output = ppf_cts_formats::files::session_output_dir(dir.path());
            ppf_cts_disk::create_dir_all(&output).unwrap();
            let sentinel = output.join(ppf_cts_formats::files::SAVE_AND_QUIT);
            ppf_cts_disk::write(&sentinel, "").unwrap();
            let held = engine.project_files().lock().await;
            let mut ctx = MonitorContext { epoch: engine.state_and_epoch().1, ..Default::default() };
            let exec = crate::executor::DefaultExecutor::new();
            tokio::time::timeout(Duration::from_secs(5), finish_solver(&engine, &exec, &mut ctx, dir.path(), false))
                .await
                .expect("the monitor waited on the project files lock");
            assert_eq!(engine.state().solver, Solver::Idle);
            if started_again {
                engine.dispatch(Event::StartRequested);
            }
            drop(held);
            // Queued behind the removal (the lock is first come, first served).
            tokio::task::yield_now().await;
            drop(engine.project_files().lock().await);
            assert_eq!(ppf_cts_disk::exists(&sentinel), started_again);
        }
    }

    #[tokio::test]
    async fn a_verdict_at_rest_does_not_land_on_an_upload_landed_meanwhile() {
        // At rest, the tick reads the crash record of a run nothing has
        // reported yet (one that ended outside) and reports it. An upload of
        // a new payload lands in between: the record is of a run of the
        // build that payload replaced, and a crash told over the new payload,
        // not built, reads as its build having failed before it began.
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        engine.dispatch(Event::TerminateRequested);
        status::write_terminal(&make_out_dir(dir.path()), &crashed_record()).unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        set_before_verdict(dir.path(), move |e| {
            e.land_upload("p", &root, Event::upload_landed("u2"), || Ok(())).unwrap();
        });
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        assert_eq!(
            (s.status_string(), s.solver, s.error.as_str(), s.crash_kind.as_str()),
            ("NO_BUILD", Solver::Idle, "", ""),
            "an earlier build's run's crash is told over the payload uploaded since"
        );
    }

    // Project p's last run crashed, long ago, and its record is on disk. An
    // upload moves the server to p: the payload is new and not built, which
    // the state reports as NO_BUILD. The record is of a run of a session no
    // build of this payload made, and a crash told over NO_BUILD reads as
    // this payload's build having failed before it began. A selection of p
    // reads the same record and does not report it (a crash is reconstructed
    // only beside a build); the tick at rest must not report it either.
    #[tokio::test]
    async fn a_verdict_at_rest_is_told_only_of_a_built_project() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        status::write_terminal(&make_out_dir(dir.path()), &crashed_record()).unwrap();
        let engine = crate::engine::ServerEngine::new(crate::config::EngineConfig {
            monitor_interval_ms: 10,
            solver_startup_grace_ms: 0,
            ..Default::default()
        });
        let ex: Arc<dyn EffectExecutor> = Arc::new(crate::executor::DefaultExecutor::new());
        engine.dispatch(crate::engine::select_project("a", "/nonexistent/a"));
        engine.land_upload("p", dir.path().to_str().unwrap(), Event::upload_landed("u"), || Ok(())).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        assert_eq!(
            (s.status_string(), s.solver, s.error.as_str(), s.crash_kind.as_str()),
            ("NO_BUILD", Solver::Idle, "", ""),
            "an old run's crash is told over a payload not built"
        );
    }

    // ---- Beside a solver of another project --------------------------------

    /// A run of project p ended in a crash the server reported; another
    /// project's solver runs on the host; Run is pressed on p. The launch is
    /// refused, and the refusal is what the state says, not the old crash.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_refused_launch_is_not_reported_as_the_earlier_runs_crash() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        status::write_terminal(&make_out_dir(dir.path()), &crashed_record()).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        assert_eq!(engine.state().solver, Solver::Failed);

        let Some((_bin, mut q)) =
            crate::executor::solver::test_solver(&output_dir(other.path()))
        else {
            return;
        };
        crate::executor::dispatch_with_executor(&engine, ex.as_ref(), Event::StartRequested).await;
        let refused = engine.state();
        for _ in 0..3 {
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        }
        let s = engine.state();
        let _ = q.kill();
        let _ = q.wait();
        assert!(
            refused.error.contains("Another solver is running"),
            "the launch was not refused: {}",
            refused.error
        );
        assert_eq!((s.solver, &s.error), (Solver::Idle, &refused.error));
    }

    /// A run of project p crashed and the server reported it; another
    /// project's solver runs on the host; Run is pressed on p, and while its
    /// launch waits for the host's solver to end, p is terminated. At rest
    /// the state is the Terminate's, not the earlier run's crash again.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_terminate_during_a_launch_is_not_reported_as_the_earlier_runs_crash() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        status::write_terminal(&make_out_dir(dir.path()), &crashed_record()).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        assert_eq!(engine.state().solver, Solver::Failed);

        let Some((_bin, mut q)) =
            crate::executor::solver::test_solver(&output_dir(other.path()))
        else {
            return;
        };
        let launch = tokio::spawn({
            let (engine, ex) = (engine.clone(), ex.clone());
            async move {
                crate::executor::dispatch_with_executor(&engine, ex.as_ref(), Event::StartRequested)
                    .await
            }
        });
        tokio::time::sleep(Duration::from_millis(300)).await;
        crate::executor::dispatch_with_executor(&engine, ex.as_ref(), Event::TerminateRequested)
            .await;
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        launch.abort();
        let _ = launch.await;
        let _ = q.kill();
        let _ = q.wait();
        assert_eq!(s.solver, Solver::Idle, "{}", s.error);
    }

    /// A run started outside the server (so no launcher of ours stands
    /// behind it) dies without a word: its lock is free and its pid gone.
    /// Another project's solver runs on the host meanwhile. The death is
    /// established, and the verdict does not wait for that other run to end.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_adopted_run_that_died_is_judged_beside_another_projects_solver() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let cfg = crate::config::EngineConfig {
            solver_startup_grace_ms: 0,
            ..Default::default()
        };
        let engine = crate::engine::ServerEngine::new(cfg);
        let ex: Arc<dyn EffectExecutor> = Arc::new(crate::executor::DefaultExecutor::new());
        engine.land_upload("p", dir.path().to_str().unwrap(), Event::upload_landed("uid"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        engine.dispatch(Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true });
        crate::executor::solver::exit_watch::disarm(&engine.state().root);
        status::write_progress(&make_out_dir(dir.path()), &progress_record(7, 0)).unwrap();

        let Some((_bin, mut q)) =
            crate::executor::solver::test_solver(&output_dir(other.path()))
        else {
            return;
        };
        let mut ctx = MonitorContext::default();
        for _ in 0..3 {
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        }
        let s = engine.state();
        let _ = q.kill();
        let _ = q.wait();
        assert_eq!(s.solver, Solver::Failed, "the dead run is still reported running");
        assert_eq!(s.crash_kind, "unknown_abrupt");
    }

    /// A run of project p crashed over intersections and the server reported
    /// them; Run is pressed again and that launch dies before its solver
    /// writes anything. The crash of this launch carries no violation: the
    /// records on disk are the earlier run's, positions of a run that is over.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_launch_that_died_does_not_report_the_earlier_runs_violations() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let out = make_out_dir(dir.path());
        status::write_terminal(&out, &crashed_record()).unwrap();
        let records = serde_json::json!({"records": [{"type": "face_edge", "elem0": 1, "elem1": 2}], "count": 1});
        ppf_cts_disk::write(out.join(INTERSECTION_RECORDS_JSON), records.to_string()).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        assert_eq!(engine.state().violations.len(), 1, "the earlier run's crash");

        ppf_cts_disk::write(session_dir(dir.path()).join(ppf_cts_formats::files::COMMAND_SH), "exit 1\n")
            .unwrap();
        crate::executor::dispatch_with_executor(&engine, ex.as_ref(), Event::StartRequested).await;
        assert!(engine.state().launched, "{}", engine.state().error);
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while engine.state().solver == Solver::Running && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        }
        let s = engine.state();
        crate::executor::solver::exit_watch::disarm(&s.root);
        assert_eq!((s.solver, s.crash_kind.as_str()), (Solver::Failed, "launch_failed"), "{}", s.error);
        assert!(s.violations.is_empty(), "the earlier run's violations: {:?}", s.violations);
    }

    /// A record left by a run that ended at frame 0 is reported once, not on
    /// every tick for as long as the project stays selected.
    #[tokio::test]
    async fn an_ended_record_at_frame_zero_is_reported_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct CountFinished(Arc<AtomicUsize>);
        #[async_trait::async_trait]
        impl EffectExecutor for CountFinished {
            async fn execute(&self, effect: ppf_cts_core::effects::Effect, _: &crate::engine::ServerEngine) {
                if matches!(&effect, ppf_cts_core::effects::Effect::DoLog { message }
                    if message.starts_with("Solver finished"))
                {
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, _) = running_engine(dir.path());
        engine.dispatch(Event::TerminateRequested);
        let ended = status::RunStatus {
            phase: Phase::Ended,
            outcome: Some(Outcome::Terminated { source: status::TermSource::AddonTerminate }),
            ..progress_record(0, 0)
        };
        status::write_terminal(&make_out_dir(dir.path()), &ended).unwrap();
        let n = Arc::new(AtomicUsize::new(0));
        let ex = CountFinished(n.clone());
        let mut ctx = MonitorContext::default();
        for _ in 0..8 {
            tick(&engine, &ex, &mut ctx, 0).await.unwrap();
        }
        assert_eq!(n.load(Ordering::SeqCst), 1, "reported on every tick");
    }

    /// A run of p finished at frame 5. A client's connect pings the server
    /// with another project's name and then polls p, which resets the state
    /// to frame 0; the record is told again, each time, and not only the
    /// first, so the frame a client reads is the run's.
    #[tokio::test]
    async fn an_ended_record_is_told_again_after_each_reselection() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let finished = status::RunStatus {
            phase: Phase::Ended,
            outcome: Some(Outcome::Finished),
            ..progress_record(5, 0)
        };
        status::write_terminal(&make_out_dir(dir.path()), &finished).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        assert_eq!((engine.state().solver, engine.state().frame), (Solver::Idle, 5));
        for round in 0..3 {
            engine.dispatch(crate::engine::select_project("__probe__", "/nonexistent/__probe__"));
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            engine.dispatch(selection("p", dir.path()));
            assert_eq!(engine.state().frame, 0);
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            assert_eq!(engine.state().frame, 5, "reselection {round} left the finished run at frame 0");
        }
    }

    /// A run of p crashed at frame 4. A reselection rebuilds the crash from
    /// the record (Failed, its report) with the frame reset to 0; the record
    /// tells the frame again, as it does for a run that finished, so a client
    /// reads the frame the crashed run reached, and the crash stays the one
    /// reported.
    #[tokio::test]
    async fn a_crashed_record_is_told_again_after_each_reselection() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        status::write_terminal(&make_out_dir(dir.path()), &crashed_record()).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let live = engine.state();
        assert_eq!((live.solver, live.frame), (Solver::Failed, 4));
        for round in 0..3 {
            engine.dispatch(crate::engine::select_project("__probe__", "/nonexistent/__probe__"));
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            // As `reconcile_project_from_disk` reads it from the record.
            let crash = ppf_cts_core::events::ReconciledCrash {
                kind_tag: live.crash_kind.clone(),
                rendered: live.error.clone(),
                violations: vec![],
            };
            let reselect = match selection("p", dir.path()) {
                Event::ProjectSelected {
                    name, root, has_data, has_param, has_app, is_resumable, upload_id,
                    data_hash, param_hash, total_frames, exemptions, ..
                } => Event::ProjectSelected {
                    name, root, has_data, has_param, has_app, is_resumable,
                    crash: Some(crash), run_id: "testlaunch00".into(), run_start_frame: None, run_parent_id: String::new(), upload_id, data_hash,
                    param_hash, total_frames, exemptions,
                },
                _ => unreachable!(),
            };
            engine.dispatch(reselect);
            assert_eq!((engine.state().solver, engine.state().frame), (Solver::Failed, 0));
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            let s = engine.state();
            assert_eq!(s.frame, 4, "reselection {round} left the crashed run at frame 0");
            assert_eq!((s.solver, &s.crash_kind, &s.error), (Solver::Failed, &live.crash_kind, &live.error));
        }
    }

    /// A crash a reselection rebuilt (Failed, frame 0, the record's launch)
    /// is dismissed by a Terminate before the monitor looks: the state is
    /// Idle at frame 0 over its own run's record, which reached frame 4. The
    /// look tells it that frame, and only that: the crash stays dismissed.
    #[tokio::test]
    async fn a_rebuilt_crash_dismissed_before_a_look_is_told_its_frame() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        status::write_terminal(&make_out_dir(dir.path()), &crashed_record()).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let live = engine.state();
        assert_eq!((live.solver, live.frame), (Solver::Failed, 4));
        engine.dispatch(crate::engine::select_project("__probe__", "/nonexistent/__probe__"));
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let crash = ppf_cts_core::events::ReconciledCrash {
            kind_tag: live.crash_kind.clone(),
            rendered: live.error.clone(),
            violations: vec![],
        };
        let reselect = match selection("p", dir.path()) {
            Event::ProjectSelected {
                name, root, has_data, has_param, has_app, is_resumable, upload_id,
                data_hash, param_hash, total_frames, exemptions, ..
            } => Event::ProjectSelected {
                name, root, has_data, has_param, has_app, is_resumable,
                crash: Some(crash), run_id: "testlaunch00".into(), run_start_frame: None, run_parent_id: String::new(), upload_id, data_hash,
                param_hash, total_frames, exemptions,
            },
            _ => unreachable!(),
        };
        engine.dispatch(reselect);
        engine.dispatch(Event::TerminateRequested);
        assert_eq!((engine.state().solver, engine.state().frame), (Solver::Idle, 0));
        for _ in 0..3 {
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        }
        let s = engine.state();
        assert_eq!(
            (s.solver, s.frame, s.crash_kind.as_str(), s.error.as_str()),
            (Solver::Idle, 4, "", ""),
            "the dismissed crash's run is left at frame 0, or its crash is told again"
        );
    }

    /// A run of p wrote its Finished record and is still exiting: its
    /// process is up and holds its lock a moment longer. The run is over, and
    /// no tick in that moment adopts it as a run started outside (which a
    /// client polling then reads as a run again, until the tick ends it).
    #[cfg(unix)]
    #[tokio::test]
    async fn a_run_still_exiting_after_its_end_is_not_adopted() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct CountAdoptions(Arc<AtomicUsize>);
        #[async_trait::async_trait]
        impl EffectExecutor for CountAdoptions {
            async fn execute(&self, effect: ppf_cts_core::effects::Effect, _: &crate::engine::ServerEngine) {
                if matches!(&effect, ppf_cts_core::effects::Effect::DoLog { message }
                    if message.starts_with("Adopting"))
                {
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, _) = running_engine(dir.path());
        let out = make_out_dir(dir.path());
        let Some((_bin, mut solver)) = crate::executor::solver::test_solver(&out) else {
            return;
        };
        let held = lock::acquire(&out).unwrap();
        let finished = status::RunStatus {
            phase: Phase::Ended,
            outcome: Some(Outcome::Finished),
            ..progress_record(5, solver.id())
        };
        status::write_terminal(&out, &finished).unwrap();
        let n = Arc::new(AtomicUsize::new(0));
        let ex = CountAdoptions(n.clone());
        let mut ctx = MonitorContext::default();
        for _ in 0..4 {
            tick(&engine, &ex, &mut ctx, 0).await.unwrap();
        }
        let adopted = n.load(Ordering::SeqCst);
        // A run started outside once this one is gone is adopted as before:
        // its solver scrubs the ended record as it starts.
        status::write_progress(&out, &progress_record(1, solver.id())).unwrap();
        tick(&engine, &ex, &mut ctx, 0).await.unwrap();
        let next = engine.state().solver;
        drop(held);
        let _ = solver.kill();
        let _ = solver.wait();
        assert_eq!(adopted, 0, "the ended run was adopted on {adopted} ticks");
        assert_eq!(next, Solver::Running);
    }

    /// The run of p crashed and was told. A Start of p is accepted, and its
    /// launch is still on its way (the record of the crash is still on disk,
    /// superseded) when a Terminate ends the run it began. A tick at rest in
    /// that moment tells nothing of the superseded record: told, the run the
    /// Start took back (its frame, its crash) would stand in place of the
    /// Terminate.
    #[tokio::test]
    async fn a_record_a_launch_on_its_way_superseded_is_not_told_at_rest() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        status::write_terminal(&make_out_dir(dir.path()), &crashed_record()).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        assert_eq!(engine.state().solver, Solver::Failed);
        assert!(!engine.dispatch(Event::StartRequested).is_empty());
        engine.dispatch(Event::TerminateRequested);
        assert!(engine.supersedes(&engine.state().root), "the launch is on its way");
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        assert_eq!(
            (s.solver, s.frame, s.error.as_str(), s.crash_kind.as_str()),
            (Solver::Idle, 0, "", ""),
            "the run the Start superseded was told over the Terminate: {s:?}"
        );
    }

    /// The run of p is read with no outcome, and ends on its own (its
    /// terminal record is written) before the tick's verdict: that is no
    /// crash, and nothing is reported over it.
    #[tokio::test]
    async fn a_run_that_finishes_before_the_verdict_is_not_reported_crashed() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let out = make_out_dir(dir.path());
        status::write_progress(&out, &progress_record(4, 0)).unwrap();
        let o2 = out.clone();
        set_before_verdict(dir.path(), move |_| {
            let fin = status::RunStatus {
                phase: Phase::Ended,
                outcome: Some(Outcome::Finished),
                seq: 9,
                ..progress_record(9, 0)
            };
            status::write_terminal(&o2, &fin).unwrap();
        });
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        assert_eq!(
            (s.solver, s.crash_kind.as_str()),
            (Solver::Running, ""),
            "a run that finished was reported crashed: {}",
            s.error
        );
    }

    /// The run of p died with no outcome, and the tick decides to seal its
    /// crash into the record. A Terminate lands before the seal: the run was
    /// ended on purpose, so no crash is sealed over its record (a later
    /// selection would read it back as a crash the user chose) and none is
    /// reported.
    #[tokio::test]
    async fn a_terminate_before_the_seal_leaves_the_record_unsealed() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let out = make_out_dir(dir.path());
        status::write_progress(&out, &progress_record(4, 0)).unwrap();
        set_before_verdict(dir.path(), |e| {
            e.dispatch(Event::TerminateRequested);
        });
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let rec = status::read(&out).unwrap().unwrap();
        assert!(rec.outcome.is_none(), "a crash was sealed over a terminated run: {rec:?}");
        let s = engine.state();
        assert_eq!((s.solver, s.error.as_str(), s.crash_kind.as_str()), (Solver::Idle, "", ""));
    }

    /// The run of p died with no outcome, and the tick decides to seal its
    /// crash into the record. Before the seal, a run of p is started outside
    /// (a notebook): its solver scrubs the record and writes its own. The seal
    /// lands on the record of the run it read, or on none: not over the new
    /// run's, which the next tick would then read as crashed while it runs.
    #[tokio::test]
    async fn a_seal_does_not_land_on_the_record_of_a_run_started_meanwhile() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let out = make_out_dir(dir.path());
        status::write_progress(&out, &progress_record(4, 0)).unwrap();
        let o = out.clone();
        set_before_verdict(dir.path(), move |_| {
            let started = status::RunStatus {
                launch_id: "outside00001".into(),
                ..progress_record(0, std::process::id())
            };
            status::write_progress(&o, &started).unwrap();
        });
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let rec = status::read(&out).unwrap().unwrap();
        assert_eq!(engine.state().solver, Solver::Failed, "the dead run's crash is reported");
        assert_eq!(
            (rec.launch_id.as_str(), rec.outcome.is_none()),
            ("outside00001", true),
            "the dead run's crash was sealed over the record of the run started since: {rec:?}"
        );
    }

    /// The run of p died with no outcome, and the tick seals its crash. The
    /// seal finds the session still holds the dead run's record, and between
    /// that check and its write a solver of p starts (a notebook): it takes
    /// the session, scrubs the record and writes its own. The seal holds the
    /// session's seal lock from its check through its write, so the solver's
    /// start waits for it and scrubs the seal, and its record is the one left:
    /// not the dead run's crash, which the next tick would read as the new
    /// run's while it runs.
    #[tokio::test]
    async fn a_solver_starting_during_a_seal_keeps_its_record() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let out = make_out_dir(dir.path());
        status::write_progress(&out, &progress_record(4, 0)).unwrap();
        let start = std::sync::Arc::new(parking_lot::Mutex::new(None));
        let (o, slot) = (out.clone(), start.clone());
        set_while_sealing(&out, move || {
            let (tx, rx) = std::sync::mpsc::channel();
            *slot.lock() = Some(solver_start(o, "outside00001", tx));
            rx.recv().unwrap();
        });
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        assert_eq!(engine.state().solver, Solver::Failed, "the dead run's crash is reported");
        let started = start.lock().take().expect("the seal got to its write");
        let _held = started.join().unwrap();
        let rec = status::read(&out).unwrap().unwrap();
        assert_eq!(
            (rec.launch_id.as_str(), rec.outcome.is_none()),
            ("outside00001", true),
            "the dead run's crash was sealed over the record of the solver started during the seal: {rec:?}"
        );
    }

    /// A seal finds a live solver holding the session: the session is that
    /// run's, whatever its record reads (here a record the seal's check would
    /// take for the dead run's), and the seal is not made.
    #[test]
    fn a_seal_leaves_a_session_a_live_solver_holds() {
        let dir = tempfile::tempdir().unwrap();
        let out = make_out_dir(dir.path());
        let _live = lock::acquire(&out).unwrap();
        let held = still_the_dead_run(&out, |_| true).unwrap();
        assert!(held.is_none(), "a seal was made in a session a live solver holds");
        drop(_live);
        assert!(still_the_dead_run(&out, |_| true).unwrap().is_some(), "a free session is refused");
    }

    /// The record of p's run is torn and the run is dead. Before the tick
    /// seals the crash, a run of p started outside writes its record: the
    /// seal does not land on it.
    #[tokio::test]
    async fn a_torn_record_seal_does_not_land_on_a_run_started_meanwhile() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let out = make_out_dir(dir.path());
        ppf_cts_disk::write(out.join(ppf_cts_formats::files::STATUS_RECORD), b"").unwrap();
        let o = out.clone();
        set_before_verdict(dir.path(), move |_| {
            let started = status::RunStatus {
                launch_id: "outside00001".into(),
                ..progress_record(0, std::process::id())
            };
            status::write_progress(&o, &started).unwrap();
        });
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let rec = status::read(&out).unwrap().unwrap();
        assert_eq!(
            (rec.launch_id.as_str(), rec.outcome.is_none()),
            ("outside00001", true),
            "the torn record's crash was sealed over the record of the run started since: {rec:?}"
        );
    }

    /// A tick reads p at rest and finds a run of p holding its lock. Before it
    /// adopts the run, a Start of p is accepted and its launch spawns (the
    /// slot is armed for it). The adoption is dropped, the state having moved
    /// on, and the watch on the launch just spawned stays: without it the
    /// launcher's exit status is never recorded, and a Terminate in the
    /// moment before its solver starts finds no launcher to end.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_dropped_adoption_keeps_the_watch_on_the_launch_spawned_meanwhile() {
        use crate::executor::solver::exit_watch;
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        engine.dispatch(Event::TerminateRequested);
        let out = make_out_dir(dir.path());
        let Some((_bin, mut solver)) = crate::executor::solver::test_solver(&out) else {
            return;
        };
        let held = lock::acquire(&out).unwrap();
        status::write_progress(&out, &progress_record(1, solver.id())).unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let launch = Arc::new(parking_lot::Mutex::new(None));
        let armed = launch.clone();
        let r = root.clone();
        set_before_verdict(dir.path(), move |e| {
            e.dispatch(Event::StartRequested);
            *armed.lock() = Some(exit_watch::arm(&r));
        });
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        let (_, kept) = exit_watch::snapshot(&root);
        if let Some(l) = launch.lock().take() {
            exit_watch::release(&l);
        }
        drop(held);
        let _ = solver.kill();
        let _ = solver.wait();
        assert_eq!((s.solver, s.launched), (Solver::Running, false), "{s:?}");
        assert!(kept, "the dropped adoption released the watch on the launch spawned meanwhile");
        // The run that Start began is timed from now, not from before its grace.
        let started = ctx.solver_started_at.expect("the new run's start instant");
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "the dropped adoption past-dated the start instant of the run started meanwhile"
        );
    }

    /// A run of p crashed, and its solver is still exiting a moment after it
    /// wrote its Crashed record: the server reports the crash, and no tick
    /// of that exit adopts it. Then a notebook resumes p: that run is a new
    /// one, and the server follows it, the crash's report gone, instead of
    /// reporting the crash until the next Start or selection.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_run_started_after_a_crash_is_followed() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let out = make_out_dir(dir.path());
        let Some((_bin, mut solver)) = crate::executor::solver::test_solver(&out) else {
            return;
        };
        let held = lock::acquire(&out).unwrap();
        let crashed = status::RunStatus { pid: solver.id(), ..crashed_record() };
        status::write_terminal(&out, &crashed).unwrap();
        let mut ctx = MonitorContext::default();
        let mut during_exit = Vec::new();
        for _ in 0..4 {
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            during_exit.push(engine.state().solver);
        }
        // The notebook's solver scrubs the record and takes the lock as it
        // starts, then writes its first record at the checkpoint it loads.
        status::write_progress(&out, &progress_record(2, solver.id())).unwrap();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let resumed = engine.state();
        drop(held);
        let _ = solver.kill();
        let _ = solver.wait();
        assert!(during_exit.iter().all(|s| *s == Solver::Failed), "{during_exit:?}");
        assert_eq!((resumed.solver, resumed.frame), (Solver::Running, 2), "{resumed:?}");
        assert!(resumed.error.is_empty() && resumed.crash_kind.is_empty(), "{resumed:?}");
    }

    /// A run of p crashed, and the session's run script resumes it: its
    /// solver is no descendant of the server, which a scan narrowed to the
    /// server's own descendants does not see. It is p's run (it holds p's
    /// lock and names p's session on its command line), and the server
    /// follows it as it follows one a host-wide scan sees.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_run_of_the_project_started_outside_the_servers_tree_is_followed() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let out = make_out_dir(dir.path());
        status::write_terminal(&out, &crashed_record()).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        assert_eq!(engine.state().solver, Solver::Failed);

        let Some((_bin, pid)) = crate::executor::solver::outside_test_solver(&out) else {
            return;
        };
        let held = lock::acquire(&out).unwrap();
        status::write_progress(&out, &progress_record(2, pid)).unwrap();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let resumed = engine.state();
        drop(held);
        crate::executor::solver::kill_test_process(pid);
        assert_eq!((resumed.solver, resumed.frame), (Solver::Running, 2), "{resumed:?}");
        assert!(resumed.error.is_empty() && resumed.crash_kind.is_empty(), "{resumed:?}");
    }

    /// A run that died with no terminal record (a server restart missed it)
    /// is rebuilt as a crash by a selection; its frame is told too.
    #[tokio::test]
    async fn an_unsealed_dead_record_is_told_its_frame_after_a_selection() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        engine.dispatch(Event::TerminateRequested);
        engine.dispatch(crate::engine::select_project("__probe__", "/nonexistent/__probe__"));
        let out = make_out_dir(dir.path());
        let rec = progress_record(4, 0);
        status::write_progress(&out, &rec).unwrap();
        assert!(record_of_dead_run(&out, &rec).unwrap());
        let reselect = match selection("p", dir.path()) {
            Event::ProjectSelected {
                name, root, has_data, has_param, has_app, is_resumable, upload_id,
                data_hash, param_hash, total_frames, exemptions, ..
            } => Event::ProjectSelected {
                name, root, has_data, has_param, has_app, is_resumable,
                crash: Some(ppf_cts_core::events::ReconciledCrash {
                    kind_tag: "unknown_abrupt".into(),
                    rendered: "died".into(),
                    violations: vec![],
                }),
                run_id: "testlaunch00".into(),
                run_start_frame: None,
                run_parent_id: String::new(),
                upload_id, data_hash, param_hash, total_frames, exemptions,
            },
            _ => unreachable!(),
        };
        engine.dispatch(reselect);
        assert_eq!((engine.state().solver, engine.state().frame), (Solver::Failed, 0));
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        assert_eq!((s.solver, s.frame, s.error.as_str()), (Solver::Failed, 4, "died"));
    }

    /// A run of p crashed at frame 4 and the server reported it. A notebook
    /// then resumes p, and that run ends between two ticks: no tick sees it
    /// running. Its ended record is news to the state, which speaks of the
    /// crashed run, and is told: at frame 4, at frame 0, or at rest after a
    /// finish, alike.
    #[tokio::test]
    async fn a_run_that_ended_between_two_ticks_is_told() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let finished = |frame| status::RunStatus {
            phase: Phase::Ended,
            outcome: Some(Outcome::Finished),
            launch_id: "outside00001".into(),
            ..progress_record(frame, 0)
        };
        let crashed_next = status::RunStatus {
            launch_id: "outside00002".into(),
            seq: 9,
            ..crashed_record()
        };
        for earlier_frame in [4, 0] {
            let dir = tempfile::tempdir().unwrap();
            let (engine, ex) = running_engine(dir.path());
            let out = make_out_dir(dir.path());
            let earlier = status::RunStatus { frame: earlier_frame, ..crashed_record() };
            status::write_terminal(&out, &earlier).unwrap();
            let mut ctx = MonitorContext::default();
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            assert_eq!((engine.state().solver, engine.state().frame), (Solver::Failed, earlier_frame));

            // The outside run scrubs the record as it starts and writes its
            // own as it ends.
            ppf_cts_disk::remove_file(out.join(ppf_cts_formats::files::STATUS_RECORD)).unwrap();
            status::write_terminal(&out, &finished(9)).unwrap();
            for _ in 0..3 {
                tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            }
            let s = engine.state();
            assert_eq!(
                (s.solver, s.frame, s.error.as_str(), s.crash_kind.as_str()),
                (Solver::Idle, 9, "", ""),
                "after a crash at frame {earlier_frame}, the run that finished outside is untold"
            );

            // Another one, which crashes, over the finish told at rest.
            ppf_cts_disk::remove_file(out.join(ppf_cts_formats::files::STATUS_RECORD)).unwrap();
            status::write_terminal(&out, &crashed_next).unwrap();
            for _ in 0..3 {
                tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            }
            let s = engine.state();
            assert_eq!(
                (s.solver, s.frame, s.crash_kind.as_str()),
                (Solver::Failed, 4, "ccd"),
                "the crash of the next run outside is untold"
            );

            // A third one dies without an outcome, after the Finished told
            // of a fourth: it is told as the crash a selection rebuilds.
            ppf_cts_disk::remove_file(out.join(ppf_cts_formats::files::STATUS_RECORD)).unwrap();
            status::write_terminal(&out, &status::RunStatus { launch_id: "outside00003".into(), ..finished(6) })
                .unwrap();
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            assert_eq!((engine.state().solver, engine.state().frame), (Solver::Idle, 6));
            ppf_cts_disk::remove_file(out.join(ppf_cts_formats::files::STATUS_RECORD)).unwrap();
            let died = status::RunStatus { launch_id: "outside00004".into(), ..progress_record(7, 0) };
            status::write_progress(&out, &died).unwrap();
            assert!(record_of_dead_run(&out, &died).unwrap());
            for _ in 0..3 {
                tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
            }
            let s = engine.state();
            assert_eq!(
                (s.solver, s.frame, s.crash_kind.as_str()),
                (Solver::Failed, 7, "unknown_abrupt"),
                "the run that died outside is untold"
            );
        }
    }

    /// The state tells the frame a run started from with the run: the
    /// server's own fresh run at 0, then a run resumed outside from frame 3
    /// that ended between two ticks, at its own start, never the earlier
    /// run's. A client keeps the frames at or below it.
    #[tokio::test]
    async fn a_run_is_told_with_the_frame_it_started_from() {
        let _g = EXIT_WATCH_SLOT.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let (engine, ex) = running_engine(dir.path());
        let out = make_out_dir(dir.path());
        status::write_terminal(&out, &crashed_record()).unwrap();
        let mut ctx = MonitorContext::default();
        tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        let s = engine.state();
        assert_eq!(
            (s.solver, s.frame, s.run_id.as_str(), s.run_start_frame),
            (Solver::Failed, 4, "testlaunch00", Some(0))
        );

        ppf_cts_disk::remove_file(out.join(ppf_cts_formats::files::STATUS_RECORD)).unwrap();
        let resumed = status::RunStatus {
            phase: Phase::Ended,
            outcome: Some(Outcome::Finished),
            launch_id: "outside00001".into(),
            start_frame: Some(3),
            parent_launch_id: "testlaunch00".into(),
            ..progress_record(8, 0)
        };
        status::write_terminal(&out, &resumed).unwrap();
        for _ in 0..3 {
            tick(&engine, ex.as_ref(), &mut ctx, 0).await.unwrap();
        }
        let s = engine.state();
        assert_eq!(
            (s.solver, s.frame, s.run_id.as_str(), s.run_start_frame),
            (Solver::Idle, 8, "outside00001", Some(3)),
            "the run resumed outside is told without the frame it resumed from"
        );
        let answer = crate::response::build_response(&s, &crate::config::EngineConfig::default());
        assert_eq!((&answer["run_id"], &answer["run_start_frame"]), (&serde_json::json!("outside00001"), &serde_json::json!(3)));
        // It names the run it resumed from, the crashed run, with it; the
        // crashed run started at frame 0 and named none.
        assert_eq!((s.run_parent_id.as_str(), &answer["run_parent_id"]), ("testlaunch00", &serde_json::json!("testlaunch00")));
    }




    #[test]
    fn read_intersection_violations_parses() {
        let dir = tempfile::tempdir().unwrap();
        ppf_cts_disk::create_dir_all(dir.path().join("session/output")).unwrap();
        let body = serde_json::json!({
            "records": [
                {"type": "tri-tri", "elem0": 1, "elem1": 2}
            ],
            "count": 1
        })
        .to_string();
        ppf_cts_disk::write(
            dir.path()
                .join("session/output/intersection_records.json"),
            body,
        )
        .unwrap();
        let v = read_intersection_violations(dir.path()).unwrap();
        assert_eq!(v.len(), 1);
        assert!(v[0].contains("tri-tri"));
    }

    /// A run that takes a while to exit after its Terminate holds its lock
    /// meanwhile, and is not followed again.
    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_terminated_run_on_its_way_out_is_not_adopted_again() {
        use std::os::unix::fs::PermissionsExt;
        let _slot = crate::executor::solver::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("p");
        let out = output_dir(&root);
        ppf_cts_disk::create_dir_all(&out).unwrap();
        // Ends by itself within 4 s whatever happens: the scan sees the host.
        let stub = dir.path().join("ppf-contact-stub");
        ppf_cts_disk::write(
            &stub,
            "#!/bin/bash\nexec 9>\"$2/status.lock\"\nflock -x 9\n\
             trap 'sleep 1 9>&-; exit 143' TERM\n\
             for i in $(seq 40); do sleep 0.1 9>&-; done\n",
        )
        .unwrap();
        ppf_cts_disk::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut child = loop {
            match std::process::Command::new(&stub).arg("--output").arg(&out).spawn() {
                Ok(child) => break child,
                // Another test's fork may still hold the script open for writing.
                Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                    std::thread::sleep(Duration::from_millis(20))
                }
                Err(e) => panic!("{e}"),
            }
        };
        for _ in 0..100 {
            if lock::is_held_by_other(&out).unwrap() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let engine = ServerEngine::new(Default::default());
        let exec = crate::executor::DefaultExecutor::new();
        engine
            .land_upload("p", root.to_str().unwrap(), Event::upload_landed("u"), || Ok(()))
            .unwrap();
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        let mut ctx = MonitorContext::default();
        tick(&engine, &exec, &mut ctx, 0).await.unwrap();
        assert_eq!(engine.state().solver, Solver::Running);
        for fx in engine.dispatch(Event::TerminateRequested) {
            exec.execute(fx, &engine).await;
        }
        assert!(lock::is_held_by_other(&out).unwrap(), "the stub exited too soon");
        tick(&engine, &exec, &mut ctx, 0).await.unwrap();
        assert_eq!(engine.state().solver, Solver::Idle);
        child.wait().unwrap();
    }
}
