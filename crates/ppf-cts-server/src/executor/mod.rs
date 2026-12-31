// File: crates/ppf-cts-server/src/executor/mod.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// `EffectExecutor`: handles the side-effects emitted by the engine.
// Direct port of server/engine.py's `EffectExecutor`.
//
// The build pipeline runs in a Python subprocess
// (`frontend/build_worker.py`). The Rust side does not link libpython:
// it spawns the worker, parses line-oriented progress and error
// markers from its stdout, and forwards a SIGTERM on cooperative
// cancel. The remaining frontend-dependent effects (sentinel writes,
// project-dir creation, solver launch) stay native.
//
// The trait is intentionally minimal so wire-protocol handlers,
// debug runners, and tests can compose their own executor
// (`CountingExecutor` below is one).

#[cfg(test)]
use ppf_cts_disk::PathExt as _;
use async_trait::async_trait;
use ppf_cts_core::effects::Effect;
use ppf_cts_core::events::Event;

use crate::engine::ServerEngine;

pub(crate) mod build;
mod session;
pub(crate) use session::save_refusal;
pub(crate) use session::forget_save_request_unwaited;
pub(crate) mod solver;

pub use build::{solver_build, SolverBuild};
pub(crate) use build::{build_marker, read_build_exemptions};
pub(crate) use solver::other_solvers;

use ppf_cts_core::utils::solver_busy as solver_busy_for_check;

/// Trait for processing one effect. Stateless from the trait's
/// perspective; impls hold whatever state they need internally.
///
/// `execute` is `async fn` so implementations can `.await` directly
/// (e.g. `tokio::process::Command::status().await`) without
/// fabricating a runtime handle. The `async-trait` desugaring keeps
/// the trait object-safe so we can keep using `Arc<dyn EffectExecutor>`.
#[async_trait]
pub trait EffectExecutor: Send + Sync {
    async fn execute(&self, effect: Effect, engine: &ServerEngine);
}

/// A launch taken off the slot, until its outcome is told. Dropped untold (a
/// panic anywhere between the two, the launch watcher's own cleanup included),
/// it is told as not started and its run ended: left untold, the request
/// waiting on it was never answered, the run stayed starting with no solver,
/// and the record it superseded was never news again.
struct TakenLaunch<'a> {
    engine: &'a ServerEngine,
    seq: u64,
    epoch: u64,
    resumable: bool,
    told: bool,
}

impl TakenLaunch<'_> {
    fn tell(&mut self, outcome: crate::engine::LaunchOutcome) {
        self.told = true;
        self.engine.launch_carried_out(self.seq, outcome);
    }
}

impl Drop for TakenLaunch<'_> {
    fn drop(&mut self) {
        if self.told {
            return;
        }
        let error = "The solver's launch stopped without an outcome; start again.".to_string();
        log::error!(target: "ppf::solver", "DoLaunchSolver: {error}");
        // These two ask for nothing but their log lines.
        self.engine.dispatch_all_in_epoch(
            vec![Event::ErrorOccurred { error }, Event::SolverFinished { resumable: self.resumable }],
            self.epoch,
        );
        self.engine.launch_done(self.seq);
        self.tell(crate::engine::LaunchOutcome::NotStarted);
    }
}

/// A delete on its way, ended when dropped: a removal that panics would
/// otherwise leave the project "still being deleted" for good, refusing every
/// later request and upload of it.
struct DeleteEnds<'a> {
    engine: &'a ServerEngine,
    root: &'a str,
}

impl Drop for DeleteEnds<'_> {
    fn drop(&mut self) {
        self.engine.delete_done(self.root);
    }
}

/// Default Rust-native implementation. Frontend-dependent effects
/// dispatch through tokio tasks; the build effect spawns the Python
/// build worker and forwards its stdout protocol as engine events
/// (see `executor::build`).
pub struct DefaultExecutor;

impl DefaultExecutor {
    pub fn new() -> Self {
        Self
    }
}

impl Default for DefaultExecutor {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl EffectExecutor for DefaultExecutor {
    async fn execute(&self, effect: Effect, engine: &ServerEngine) {
        match effect {
            Effect::DoLog { message } => {
                log::info!(target: "ppf::executor", "{message}");
            }
            Effect::DoDeleteProjectData { root } => {
                if root.is_empty() {
                    return;
                }
                let _ends = DeleteEnds { engine, root: &root };
                // After a launch on its way has made what it makes.
                let _files = engine.lock_project_files().await;
                // The kill before this one only told the run to stop: the
                // folder is removed once its solver has let it go.
                let removed = match solver::project_solvers_gone(&root).await {
                    Ok(()) => ppf_cts_disk::remove_dir_all(std::path::Path::new(&root)),
                    Err(why) => Err(std::io::Error::other(why)),
                };
                match &removed {
                    Ok(()) => log::info!(target: "ppf::executor", "Deleted project data at {root}"),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        log::debug!(target: "ppf::executor", "Project dir already absent: {root}");
                    }
                    Err(e) => {
                        // What remains is read back by the next selection, so
                        // the answer says so. The delete emptied the state's
                        // root, which is the state this is about. Told before
                        // the project is open to requests again: a selection
                        // landing first would move the root, and the error
                        // would be dropped as another project's.
                        dispatch_re_entrant_on_root(
                            engine,
                            Event::ErrorOccurred {
                                error: format!(
                                    "The project data at {root} could not be deleted: {e}; \
                                     what is left is still there. Delete again."
                                ),
                            },
                            "",
                        )
                        .await;
                    }
                }
            }
            Effect::DoCancelBuild => {
                engine.cancel_requested_build();
            }
            Effect::DoKillSolver { root } => {
                // After a launch on its way has spawned what it spawns.
                let _files = engine.lock_project_files().await;
                // Stamp a durable record of intent before the kill: a
                // reconnecting server has no in-memory Idle, so it reads
                // terminate_request to report a clean Terminated instead of
                // synthesizing a crash from the lock-free + dead-pid crux.
                // The next launch scrubs it. Best-effort; the in-memory Idle
                // remains the primary classifier for the live monitor. The
                // root comes with the effect: a delete has already emptied
                // the state's.
                // A project with no session was never launched: there is no
                // stop to record, and nothing is created for it.
                let project = std::path::Path::new(&root);
                let session = ppf_cts_formats::files::session_dir(project);
                let mut request_path = None;
                if !root.is_empty() && ppf_cts_disk::PathExt::disk_exists(session.as_path()) {
                    let out = ppf_cts_formats::files::session_output_dir(project);
                    let p = out.join(ppf_cts_formats::files::TERMINATE_REQUEST);
                    request_path = Some((out.clone(), p.clone()));
                    // The solver makes the output directory as it takes the
                    // session, which a run still loading has not done.
                    // A request that cannot be written leaves a terminate nobody
                    // can tell from a crash after a reconnect: the state says
                    // so, and the kill is carried out all the same.
                    if let Err(e) = write_terminate_request(&out, &p) {
                        dispatch_re_entrant_on_root(
                            engine,
                            Event::ErrorOccurred {
                                error: format!(
                                    "The terminate request {} could not be written: {e}; a server \
                                     that reconnects will report this stop as a crash.",
                                    p.display()
                                ),
                            },
                            &root,
                        )
                        .await;
                    }
                }
                // The kill reaches this project's run alone: a run of another
                // project is not this request's to end.
                match solver::terminate_project_run(&root) {
                    solver::Ended::Solvers(pids) => log::info!(
                        target: "ppf::solver",
                        "DoKillSolver: terminating this project's solver(s) {pids:?}"
                    ),
                    solver::Ended::Launcher(pid) => log::info!(
                        target: "ppf::solver",
                        "DoKillSolver: terminating this project's launcher {pid}, \
                         whose solver has not been seen"
                    ),
                    solver::Ended::Nothing => {
                        log::debug!(target: "ppf::solver", "DoKillSolver: no solver of this project runs")
                    }
                }
                // A solver still loading scrubs the request as it takes the
                // session, which can come after it was written and before the
                // signal lands: it then dies of the signal with no outcome and
                // reads as a crash. Written again, the request outlives the
                // signal; the next launch scrubs it.
                if let Some((out, p)) = request_path {
                    if let Err(e) = write_terminate_request(&out, &p) {
                        log::error!(
                            target: "ppf::solver",
                            "the terminate request {} could not be written again after the kill: {e}",
                            p.display()
                        );
                    }
                }
                // A save request the run did not get to read is not the next
                // run's: a run started outside the server (a notebook) scrubs
                // nothing of the sort and would save and quit at its first
                // frame. A launch of the server's own scrubs it, so only the
                // run just ended is meant here.
                if !root.is_empty() {
                    let sentinel = ppf_cts_formats::files::session_output_dir(project)
                        .join(ppf_cts_formats::files::SAVE_AND_QUIT);
                    match ppf_cts_disk::remove_file(&sentinel) {
                        Ok(()) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => log::error!(
                            target: "ppf::solver",
                            "the save request {} of the run just ended could not be removed: {e}; \
                             a run started outside the server will obey it",
                            sentinel.display()
                        ),
                    }
                }
            }
            Effect::DoKillOtherSolvers { root } => {
                let others: Vec<u32> =
                    solver::other_solvers(&root).iter().map(|s| s.pid).collect();
                let n = ppf_cts_core::utils::terminate_solver_pids(&others);
                log::info!(
                    target: "ppf::solver",
                    "DoKillOtherSolvers: terminated {n} solver(s) not of this project \
                     (a run this server tracked for another project was ended before this, \
                     by its own terminate)"
                );
            }
            Effect::DoSpawnBuild { preserve_output } => {
                build::spawn_build_task(engine, preserve_output);
            }
            Effect::DoLaunchSolver { .. } => {
                // The launch the last Start or Resume asked for, for the run
                // it began: read at the state it left, not at whatever the
                // state is by now, which may be a later run asked for by
                // another connection, with its own launch on the way. Taken
                // by an earlier DoLaunchSolver, it is not made twice.
                let Some(launch) = engine.take_launch() else {
                    return;
                };
                let mut taken = TakenLaunch {
                    engine,
                    seq: launch.seq,
                    epoch: launch.epoch,
                    resumable: launch.state.resumable,
                    told: false,
                };
                let outcome =
                    solver::launch_solver_supervised(engine, &launch.state, launch.epoch, launch.resume_from)
                        .await;
                engine.launch_done(launch.seq);
                // The previous run's files are gone and the solver is
                // spawned (or the launch was refused and the run ended):
                // from here the monitor may judge this run.
                engine.dispatch_in_epoch(Event::SolverLaunched, launch.epoch);
                // Told after it, so the answer waiting on it reads the state
                // the launch left.
                taken.tell(outcome);
            }
            Effect::DoRefuseLaunch { reason } => {
                log::info!(target: "ppf::solver", "{reason}");
            }
            Effect::DoRequestSaveAndQuit { root } => {
                session::request_save_and_quit(engine, &root).await;
            }
            Effect::DoLoadApp { name, root } => {
                session::load_app(engine, &name, &root).await;
            }
        }
    }
}

/// Convenience: dispatch an event through `engine.dispatch` then
/// drain the resulting effects through `executor`.
pub(crate) async fn dispatch_with_executor(
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    event: Event,
) {
    let effects = engine.dispatch(event);
    for fx in effects {
        executor.execute(fx, engine).await;
    }
}

/// [`dispatch_re_entrant`] of an event about the project at `root`
/// ([`ServerEngine::dispatch_on_root`]): nothing once the state is on
/// another project.
pub(crate) async fn dispatch_re_entrant_on_root(engine: &ServerEngine, event: Event, root: &str) {
    let effects = engine.dispatch_on_root(event, root).unwrap_or_default();
    execute_re_entrant(engine, effects).await;
}

pub(crate) async fn execute_re_entrant(engine: &ServerEngine, effects: Vec<Effect>) {
    let attached = engine.executor();
    let exec: &dyn EffectExecutor = attached.as_deref().unwrap_or(&DefaultExecutor);
    for fx in effects {
        exec.execute(fx, engine).await;
    }
}

/// Dispatch an event using whichever executor the engine has been
/// attached to via `ServerEngine::attach_executor`, falling back to
/// a fresh `DefaultExecutor` if no executor is bound (test paths
/// that drive the engine in isolation). Used by re-entrant effect
/// handlers (the build pipeline) that need to surface
/// follow-up events without owning a reference to the outer
/// executor; the attached executor is required so test harnesses
/// (e.g. counting wrappers) observe the re-dispatched effects.
pub(crate) async fn dispatch_re_entrant(engine: &ServerEngine, event: Event) {
    if let Some(exec) = engine.executor() {
        dispatch_with_executor(engine, exec.as_ref(), event).await;
    } else {
        let exec = DefaultExecutor::new();
        dispatch_with_executor(engine, &exec, event).await;
    }
}

/// Record that this project's run was told to stop: the output directory
/// (a run still loading has not made it) and the request file in it.
fn write_terminate_request(out: &std::path::Path, p: &std::path::Path) -> std::io::Result<()> {
    ppf_cts_disk::create_dir_all(out).and_then(|()| ppf_cts_disk::write(p, b""))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Terminate while the solver still loads, before it has made its
    /// output directory, records the stop; one of a project never launched
    /// creates nothing. Neither is an error.
    #[tokio::test]
    async fn a_terminate_before_the_output_directory_is_no_error() {
        use ppf_cts_formats::files::{session_dir, session_output_dir, TERMINATE_REQUEST};
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let engine = ServerEngine::new(Default::default());
        engine.land_upload("p", &root, Event::upload_landed("uid"), || Ok(())).unwrap();
        let kill = Effect::DoKillSolver { root: root.clone() };
        DefaultExecutor::new().execute(kill.clone(), &engine).await;
        assert!(!ppf_cts_disk::exists(session_dir(dir.path())));
        ppf_cts_disk::create_dir_all(session_dir(dir.path())).unwrap();
        DefaultExecutor::new().execute(kill, &engine).await;
        assert!(ppf_cts_disk::exists(session_output_dir(dir.path()).join(TERMINATE_REQUEST)));
        assert_eq!(engine.state().error, "");
    }

    /// A save request the run did not read before it was ended is not the next
    /// run's: a run started outside the server scrubs no such sentinel and
    /// would save and quit at its first frame.
    #[tokio::test]
    async fn a_kill_removes_the_save_request_of_the_run_it_ended() {
        use ppf_cts_formats::files::{session_output_dir, SAVE_AND_QUIT};
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let engine = ServerEngine::new(Default::default());
        engine.land_upload("p", &root, Event::upload_landed("uid"), || Ok(())).unwrap();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let sentinel = out.join(SAVE_AND_QUIT);
        ppf_cts_disk::write(&sentinel, b"").unwrap();
        DefaultExecutor::new().execute(Effect::DoKillSolver { root }, &engine).await;
        assert!(!ppf_cts_disk::exists(&sentinel), "the save request outlived the run it was for");
    }

    /// A delete waits for a launch making the project's session, then removes
    /// what it made: carried out in between, the folder was made again under
    /// it, logs and all. The same holds for a kill, which then finds the
    /// solver the launch spawned.
    #[tokio::test]
    async fn a_delete_waits_for_a_launch_making_the_session() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("p");
        ppf_cts_disk::create_dir_all(&project).unwrap();
        let engine = ServerEngine::new(Default::default());
        let launch = engine.project_files().lock().await;
        let deleting = {
            let engine = engine.clone();
            let root = project.to_str().unwrap().to_string();
            tokio::spawn(async move {
                DefaultExecutor::new().execute(Effect::DoDeleteProjectData { root }, &engine).await;
            })
        };
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert!(!deleting.is_finished(), "the delete went ahead of the launch");
        // What the launch makes before its spawn.
        let session = ppf_cts_formats::files::session_dir(&project);
        ppf_cts_disk::create_dir_all(&session).unwrap();
        ppf_cts_disk::write(&session.join("stdout.log"), b"").unwrap();
        drop(launch);
        tokio::time::timeout(std::time::Duration::from_secs(10), deleting).await.unwrap().unwrap();
        assert!(!ppf_cts_disk::exists(&project), "the launch's session outlived the delete");
    }

    // A Delete over a run removes the folder once the solver told to stop
    // has let go of its session, and not while it still writes there.
    #[tokio::test]
    async fn a_delete_waits_for_the_stopping_solver() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("p");
        let out = ppf_cts_formats::files::session_output_dir(&project);
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let ending = ppf_cts_formats::status::lock::acquire(&out).unwrap();
        let released = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r = released.clone();
        let exits = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            r.store(true, std::sync::atomic::Ordering::SeqCst);
            drop(ending);
        });
        let engine = ServerEngine::new(Default::default());
        DefaultExecutor::new()
            .execute(Effect::DoDeleteProjectData { root: project.to_str().unwrap().into() }, &engine)
            .await;
        assert!(released.load(std::sync::atomic::Ordering::SeqCst), "the folder was removed under the solver");
        assert!(!ppf_cts_disk::exists(&project));
        exits.join().unwrap();
    }

    /// A delete that leaves files behind says so.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_delete_that_fails_is_told() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("p");
        let held = project.join("held");
        ppf_cts_disk::create_dir_all(&held).unwrap();
        ppf_cts_disk::write(&held.join("f"), b"x").unwrap();
        let mode = |m| ppf_cts_disk::set_permissions(&held, std::fs::Permissions::from_mode(m)).unwrap();
        mode(0o500);
        let engine = ServerEngine::new(Default::default());
        DefaultExecutor::new()
            .execute(Effect::DoDeleteProjectData { root: project.to_str().unwrap().into() }, &engine)
            .await;
        mode(0o700);
        assert!(engine.state().error.contains("could not be deleted"), "{}", engine.state().error);
    }

    /// A terminate request that cannot be written is told in the state's
    /// error: a server that reconnects would report this stop as a crash.
    #[tokio::test]
    async fn a_terminate_request_that_cannot_be_written_is_told() {
        use ppf_cts_formats::files::{session_output_dir, TERMINATE_REQUEST};
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let engine = ServerEngine::new(Default::default());
        engine.land_upload("p", &root, Event::upload_landed("uid"), || Ok(())).unwrap();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(out.join(TERMINATE_REQUEST)).unwrap();
        DefaultExecutor::new().execute(Effect::DoKillSolver { root: root.clone() }, &engine).await;
        assert!(engine.state().error.contains("terminate request"), "{}", engine.state().error);
    }
    use crate::config::EngineConfig;
    use ppf_cts_core::events::Event;
    use ppf_cts_core::state::Build;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;

    /// Build an engine with the data-uploaded prerequisite met so
    /// `BuildRequested` actually advances state instead of being
    /// rejected by the transition guard. `ServerEngine` is already
    /// `Clone` (Arc inside), so callers don't need to wrap it.
    fn engine_ready_to_build() -> ServerEngine {
        let engine = ServerEngine::new(EngineConfig::default());
        engine.land_upload("p", "/tmp/p", Event::upload_landed("uid"), || Ok(())).unwrap();
        engine
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancel_build_via_executor_trips_token() {
        let engine = ServerEngine::new(EngineConfig::default());
        engine.land_upload("p", "/tmp/p", Event::upload_landed("uid"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        let exec = DefaultExecutor::new();
        let h = engine.install_cancel_handle();
        let effects = engine.dispatch(Event::CancelBuildRequested);
        assert!(effects.iter().any(|e| matches!(e, Effect::DoCancelBuild)));
        exec.execute(Effect::DoCancelBuild, &engine).await;
        assert!(h.is_cancelled());
    }

    /// Re-entrant dispatch must route through the attached executor
    /// instead of fabricating a fresh `DefaultExecutor`. We attach a
    /// counting executor, trigger a re-entrant event (the no-session
    /// save/quit path), and check the count went up.
    #[tokio::test]
    async fn dispatch_re_entrant_uses_attached_executor() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingExecutor {
            inner: DefaultExecutor,
            calls: Arc<AtomicUsize>,
        }
        #[async_trait]
        impl EffectExecutor for CountingExecutor {
            async fn execute(&self, effect: Effect, engine: &ServerEngine) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.inner.execute(effect, engine).await;
            }
        }

        let engine = ServerEngine::new(EngineConfig::default());
        let calls = Arc::new(AtomicUsize::new(0));
        let exec: Arc<dyn EffectExecutor> = Arc::new(CountingExecutor {
            inner: DefaultExecutor::new(),
            calls: calls.clone(),
        });
        engine.attach_executor(&exec);

        // No project root => DoRequestSaveAndQuit re-dispatches
        // ErrorOccurred through the attached executor. Both the original
        // DoRequestSaveAndQuit and the follow-up DoLog from the
        // ErrorOccurred transition pass through the counting executor.
        exec.execute(Effect::DoRequestSaveAndQuit { root: String::new() }, &engine).await;
        let n = calls.load(Ordering::SeqCst);
        assert!(
            n >= 2,
            "expected at least 2 routed effects (original + re-dispatch), got {n}"
        );
    }

    #[tokio::test]
    async fn delete_project_data_handles_missing_dir() {
        let engine = ServerEngine::new(EngineConfig::default());
        let exec = DefaultExecutor::new();
        exec.execute(
            Effect::DoDeleteProjectData {
                root: "/tmp/ppf-cts-test-does-not-exist-{abc}".into(),
            },
            &engine,
        )
        .await;
    }

    #[tokio::test]
    async fn delete_project_data_removes_real_dir() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("project");
        ppf_cts_disk::create_dir_all(p.join("session/output")).unwrap();
        ppf_cts_disk::write(p.join("session/output/finished.txt"), "ok").unwrap();
        assert!(p.disk_exists());

        let engine = ServerEngine::new(EngineConfig::default());
        let exec = DefaultExecutor::new();
        exec.execute(
            Effect::DoDeleteProjectData {
                root: p.to_string_lossy().to_string(),
            },
            &engine,
        )
        .await;
        assert!(!p.disk_exists(), "project dir should be gone");
    }

    /// 4.2: with `execute` async, this test now drives the full
    /// effect set including `DoSpawnBuild` (which still requires
    /// a tokio runtime, but tests get one for free under
    /// `#[tokio::test]`). The pre-4.2 version of this test had to
    /// skip `DoSpawnBuild`; the comment-out is now gone.
    #[tokio::test]
    async fn dispatch_with_executor_runs_emitted_effects() {
        let engine = ServerEngine::new(EngineConfig::default());
        let exec = DefaultExecutor::new();

        engine.land_upload("p", "/tmp/p-no-such-dir-{abc}", Event::upload_landed("uid"), || Ok(())).unwrap();
        let effects = engine.dispatch(Event::BuildRequested { preserve_output: false });
        for fx in effects {
            exec.execute(fx, &engine).await;
        }
        assert_eq!(engine.state().build, Build::Building);
    }

    // ----- DoLoadApp -----

    #[tokio::test]
    async fn load_app_creates_missing_project_dir() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("demo");
        assert!(!project.disk_exists());

        let engine = ServerEngine::new(EngineConfig::default());
        let exec = DefaultExecutor::new();
        let root = project.to_string_lossy().to_string();
        let selected = engine.dispatch(crate::engine::select_project("demo", &root));
        let before = engine.state();
        for fx in selected {
            exec.execute(fx, &engine).await;
        }
        assert!(project.disk_exists(), "project dir should be created");
        // The selection that asked for the load set the context, not the load.
        assert_eq!(engine.state(), before);
    }

    // A Delete carried out between a selection and its app load: the load
    // makes no folder, which came back after the Delete said done; a save
    // asked for before the Delete writes nothing into it either, and says so.
    #[tokio::test]
    async fn effects_behind_a_delete_do_not_remake_the_project() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("p");
        let root = project.to_string_lossy().to_string();
        let engine = ServerEngine::new(EngineConfig::default());
        let exec = DefaultExecutor::new();
        let load = engine.dispatch(crate::engine::select_project("p", &root));
        ppf_cts_disk::create_dir_all(ppf_cts_formats::files::session_dir(&project)).unwrap();
        for fx in engine.dispatch(Event::DeleteRequested) {
            exec.execute(fx, &engine).await;
        }
        assert!(!project.disk_exists());
        for fx in load {
            exec.execute(fx, &engine).await;
        }
        assert!(!project.disk_exists(), "the app load remade the deleted project");
        exec.execute(Effect::DoRequestSaveAndQuit { root: root.clone() }, &engine).await;
        assert!(!project.disk_exists(), "the save request remade the deleted project");
    }

    #[tokio::test]
    async fn load_app_existing_dir_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("preexisting");
        ppf_cts_disk::create_dir_all(&project).unwrap();

        let engine = ServerEngine::new(EngineConfig::default());
        let exec = DefaultExecutor::new();
        exec.execute(
            Effect::DoLoadApp {
                name: "preexisting".into(),
                root: project.to_string_lossy().to_string(),
            },
            &engine,
        )
        .await;
        assert!(project.disk_exists());
    }

    // Project p is selected, and before its app load is carried out another
    // client's request selects project q. The load leaves the selection on q:
    // set back to p, the state would name p while holding q's upload.
    #[tokio::test]
    async fn an_app_load_leaves_a_later_selection_alone() {
        let dir = tempfile::tempdir().unwrap();
        let root = |n: &str| dir.path().join(n).to_string_lossy().into_owned();
        let selected = |n: &str| Event::ProjectSelected {
            name: n.into(),
            root: root(n),
            has_data: true,
            has_param: true,
            has_app: false,
            is_resumable: false,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: format!("{n}-upload"),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        };
        let engine = ServerEngine::new(EngineConfig::default());
        let load_p = engine.dispatch(selected("p"));
        engine.dispatch(selected("q"));
        let exec = DefaultExecutor::new();
        for fx in load_p {
            exec.execute(fx, &engine).await;
        }
        let s = engine.state();
        assert_eq!((s.name.as_str(), s.root), ("q", root("q")));
        assert_eq!(s.upload_id, "q-upload");
    }

    // Project p's folder cannot be made (its root lies under a file) and its
    // save sentinel cannot be written, and before either effect is carried
    // out another client's request selects project q. Each failure is p's:
    // reported on q's state, it reads as q's error.
    #[tokio::test]
    async fn a_failed_effect_reports_on_its_own_project() {
        let dir = tempfile::tempdir().unwrap();
        ppf_cts_disk::write(dir.path().join("file"), b"").unwrap();
        let p = dir.path().join("file").join("p").to_string_lossy().into_owned();
        let q = dir.path().join("q").to_string_lossy().into_owned();
        let engine = ServerEngine::new(EngineConfig::default());
        let exec = DefaultExecutor::new();

        let load_p = engine.dispatch(crate::engine::select_project("p", &p));
        assert!(load_p.iter().any(|fx| matches!(fx, Effect::DoLoadApp { .. })));
        engine.dispatch(crate::engine::select_project("q", &q));
        for fx in load_p {
            exec.execute(fx, &engine).await;
        }
        assert_eq!(engine.state().error, "", "p's failed folder was reported on q");

        engine.dispatch(crate::engine::select_project("p", &p));
        let save_p = engine.dispatch(Event::SaveAndQuitRequested);
        engine.dispatch(crate::engine::select_project("q", &q));
        for fx in save_p {
            exec.execute(fx, &engine).await;
        }
        assert_eq!(engine.state().error, "", "p's failed save request was reported on q");

        // On its own project the failure is reported.
        let load_p = engine.dispatch(crate::engine::select_project("p", &p));
        for fx in load_p {
            exec.execute(fx, &engine).await;
        }
        assert!(engine.state().error.contains("project dir create"), "{:?}", engine.state().error);
    }

    // ----- DoRequestSaveAndQuit -----

    #[tokio::test]
    async fn request_save_and_quit_writes_sentinel_file() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();

        ppf_cts_disk::create_dir_all(project.join("session")).unwrap();
        // A solver of the project holds its session (a run started outside).
        let out = ppf_cts_formats::files::session_output_dir(project);
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let _held = ppf_cts_formats::status::lock::acquire(&out).unwrap();
        let engine = ServerEngine::new(EngineConfig::default());
        let exec = DefaultExecutor::new();
        let root = project.to_string_lossy().to_string();
        exec.execute(Effect::DoRequestSaveAndQuit { root }, &engine).await;

        let sentinel = project.join("session").join("output").join("save_and_quit");
        assert!(sentinel.disk_exists(), "save_and_quit sentinel should be written");
    }

    // A save asked for with no run of the project alive is refused and
    // writes nothing: left there, the sentinel made a run started outside
    // later (a notebook's, which no launch of this server scrubs for) save and
    // quit at its first frame.
    #[tokio::test]
    async fn a_save_request_with_no_run_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        ppf_cts_disk::create_dir_all(project.join("session")).unwrap();
        let engine = ServerEngine::new(EngineConfig::default());
        let root = project.to_string_lossy().to_string();
        engine.dispatch(crate::engine::select_project("p", &root));
        let exec = DefaultExecutor::new();
        exec.execute(Effect::DoRequestSaveAndQuit { root }, &engine).await;
        let sentinel = project.join("session").join("output").join("save_and_quit");
        assert!(!sentinel.disk_exists(), "a save with no run left its sentinel");
        assert!(engine.state().error.contains("no run"), "{:?}", engine.state().error);
    }

    // A Save and Quit that reaches a run already told to stop (its Terminate
    // wrote terminate_request) writes nothing: the dying solver never reads
    // the sentinel, which would stay for a run started outside to find.
    #[tokio::test]
    async fn a_save_request_after_a_terminate_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        ppf_cts_disk::create_dir_all(project.join("session")).unwrap();
        let out = ppf_cts_formats::files::session_output_dir(project);
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let _held = ppf_cts_formats::status::lock::acquire(&out).unwrap();
        ppf_cts_disk::File::create(out.join(ppf_cts_formats::files::TERMINATE_REQUEST)).unwrap();
        let engine = ServerEngine::new(EngineConfig::default());
        let exec = DefaultExecutor::new();
        let root = project.to_string_lossy().to_string();
        exec.execute(Effect::DoRequestSaveAndQuit { root }, &engine).await;
        assert!(!out.join(ppf_cts_formats::files::SAVE_AND_QUIT).disk_exists(), "a save after a terminate left its sentinel");
    }

    // A Save and Quit between a Start and its launch reaches the launch's
    // run: the terminate request on disk is the run before's.
    #[tokio::test]
    async fn a_save_request_during_a_launch_is_taken_over_an_old_terminate() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        ppf_cts_disk::create_dir_all(project.join("session")).unwrap();
        let out = ppf_cts_formats::files::session_output_dir(project);
        ppf_cts_disk::create_dir_all(&out).unwrap();
        ppf_cts_disk::File::create(out.join(ppf_cts_formats::files::TERMINATE_REQUEST)).unwrap();
        let engine = ServerEngine::new(EngineConfig::default());
        let root = project.to_string_lossy().to_string();
        engine.dispatch(crate::engine::select_project("p", &root));
        engine.dispatch(Event::UploadLanded {
            has_data: true,
            has_param: true,
            upload_id: "u".into(),
            data_hash: "d".into(),
            param_hash: "h".into(),
        });
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        // The launch is recorded and not carried out.
        engine.dispatch(Event::StartRequested);
        assert!(engine.supersedes(&root), "no launch on its way: {:?}", engine.state().error);
        let exec = DefaultExecutor::new();
        exec.execute(Effect::DoRequestSaveAndQuit { root }, &engine).await;
        assert!(out.join(ppf_cts_formats::files::SAVE_AND_QUIT).disk_exists(), "refused: {}", engine.state().error);
    }

    // A save of project p is requested, and before it is carried out another
    // client's request selects project q. The request goes to p's session:
    // in q's, it would end a run of q started outside the server.
    #[tokio::test]
    async fn a_save_request_goes_to_its_projects_session() {
        let dir = tempfile::tempdir().unwrap();
        let root = |n: &str| dir.path().join(n);
        for n in ["p", "q"] {
            ppf_cts_disk::create_dir_all(root(n).join("session")).unwrap();
        }
        // Each project has a run going, started outside.
        let held: Vec<_> = ["p", "q"].iter().map(|n| {
            let out = ppf_cts_formats::files::session_output_dir(&root(n));
            ppf_cts_disk::create_dir_all(&out).unwrap();
            ppf_cts_formats::status::lock::acquire(&out).unwrap()
        }).collect();
        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(crate::engine::select_project("p", &root("p").to_string_lossy()));
        let save = engine.dispatch(Event::SaveAndQuitRequested);
        engine.dispatch(crate::engine::select_project("q", &root("q").to_string_lossy()));
        let exec = DefaultExecutor::new();
        for fx in save {
            exec.execute(fx, &engine).await;
        }
        let sentinel = |n: &str| root(n).join("session").join("output").join("save_and_quit");
        assert!(!sentinel("q").disk_exists(), "p's save request reached q's session");
        assert!(sentinel("p").disk_exists(), "p's save request did not reach p's session");
        drop(held);
    }

    #[tokio::test]
    async fn request_save_and_quit_dispatches_error_when_no_root() {
        let engine = ServerEngine::new(EngineConfig::default());
        let exec = DefaultExecutor::new();
        exec.execute(Effect::DoRequestSaveAndQuit { root: String::new() }, &engine).await;
        // No project context -> ErrorOccurred fires; state.error
        // gets populated by the transition.
        let err = engine.state().error;
        assert!(
            err.contains("no session"),
            "expected 'no session' error, got {:?}",
            err
        );
    }

    // A launch taken and never told (a panic between the two) is told as not
    // started and its run ended, so the request waiting on it is answered; a
    // delete that panics lets its project be used again.
    #[tokio::test]
    async fn a_launch_or_delete_that_panics_is_not_left_pending() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let engine = ServerEngine::new(Default::default());
        engine.land_upload("p", &root, Event::upload_landed("uid"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        engine.dispatch(Event::StartRequested);
        let launch = engine.take_launch().unwrap();
        let (seq, epoch) = (launch.seq, launch.epoch);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _taken = super::TakenLaunch { engine: &engine, seq, epoch, resumable: false, told: false };
            panic!("rig: after the launch was taken");
        }));
        assert!(panicked.is_err());
        let told = tokio::time::timeout(std::time::Duration::from_secs(10), engine.launch_outcome(seq)).await;
        assert_eq!(told.unwrap(), Some(crate::engine::LaunchOutcome::NotStarted));
        let s = engine.state();
        assert_eq!(s.solver, ppf_cts_core::state::Solver::Idle, "{s:?}");
        assert!(s.error.contains("without an outcome"), "{}", s.error);
        assert!(!engine.supersedes(&root));

        engine.dispatch(Event::DeleteRequested);
        assert!(engine.is_deleting(&root));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ends = super::DeleteEnds { engine: &engine, root: &root };
            panic!("rig: during the removal");
        }));
        assert!(panicked.is_err());
        assert!(!engine.is_deleting(&root));
    }

    // ----- DoLaunchSolver -----

    /// Begin a run of the selected project, as a Start does, leaving its
    /// launch to the caller.
    fn start_a_run(engine: &ServerEngine) {
        engine.dispatch(Event::upload_landed("uid"));
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        engine.dispatch(Event::StartRequested);
    }

    /// Wait until what a spawned process was to do is `done`. The bound only
    /// ends a hung test (a loaded host starts a process seconds late); the
    /// caller asserts what it finds either way.
    async fn wait_for(done: impl Fn() -> bool) {
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while !done() && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Resume a run of the selected project from its latest checkpoint, as a
    /// Resume does, and return the effects that carry out its launch.
    fn resume_a_run(engine: &ServerEngine) -> Vec<Effect> {
        engine.dispatch(Event::upload_landed("uid"));
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        engine.dispatch(Event::SolverFinished { resumable: true });
        engine.dispatch(Event::ResumeRequested { from_frame: None, latest_saved: 1, frame_saved: true })
    }

    // A Delete handled while a launch was on its way removed the project's
    // data, its session among it, and ended the run the launch was for. The
    // launch carried out after it starts nothing and leaves nothing behind:
    // it made the session (and its logs) again before it looked.
    #[tokio::test]
    async fn a_launch_after_a_delete_leaves_no_session() {
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("p");
        let session = ppf_cts_formats::files::session_dir(&root);
        ppf_cts_disk::create_dir_all(&session).unwrap();
        ppf_cts_disk::write(session.join(ppf_cts_formats::files::COMMAND_SH), b"exit 0\n").unwrap();
        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(crate::engine::select_project("p", &root.to_string_lossy()));
        start_a_run(&engine);
        let exec = DefaultExecutor::new();
        for fx in engine.dispatch(Event::DeleteRequested) {
            if !matches!(fx, Effect::DoLaunchSolver { .. }) {
                exec.execute(fx, &engine).await;
            }
        }
        assert!(!session.disk_exists(), "the Delete removed the session");
        exec.execute(Effect::DoLaunchSolver { resume_from: None }, &engine).await;
        assert!(!session.disk_exists(), "the launch after the Delete made the session again");
    }

    #[tokio::test]
    async fn launch_solver_no_run_script_dispatches_error() {
        // The launch scans for solvers, which another test's may be.
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        // No command.sh / command.bat exists.

        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(crate::engine::select_project("p", &project.to_string_lossy()));
        start_a_run(&engine);
        let exec = DefaultExecutor::new();
        exec.execute(Effect::DoLaunchSolver { resume_from: None }, &engine).await;

        let err = engine.state().error;
        assert!(
            err.contains("run script not found") || err.contains("not found"),
            "expected missing-run-script error, got {:?}",
            err
        );
    }

    // A Terminate of the run before is still being carried out (it holds the
    // project files lock) as the next launch comes to scrub that run's files:
    // the launch waits, so the request the kill writes again after its signal
    // is not left beside the new run.
    #[tokio::test]
    async fn a_launch_scrubs_after_a_kill_still_being_carried_out() {
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let engine = ServerEngine::new(EngineConfig::default());
        engine.land_upload("p", &dir.path().to_string_lossy(), Event::upload_landed("uid"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        let out = ppf_cts_formats::files::session_output_dir(dir.path());
        let request = out.join(ppf_cts_formats::files::TERMINATE_REQUEST);
        let kill = engine.lock_project_files().await;
        let start = engine.dispatch(Event::StartRequested);
        let launch = tokio::spawn({
            let engine = engine.clone();
            async move {
                for fx in start {
                    DefaultExecutor::new().execute(fx, &engine).await;
                }
            }
        });
        // Longer than a launch takes to reach its scrub with nothing to wait for.
        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        super::write_terminate_request(&out, &request).unwrap();
        drop(kill);
        launch.await.unwrap();

        assert!(!request.disk_exists(), "the earlier kill's request outlived the next launch's scrub");
    }

    // A Start whose launch fails before anything is spawned ends the run it
    // began. Left Running, the server reports BUSY for a solver that does not
    // exist and refuses every other project; the monitor later reports a
    // launch crash over the real cause.
    #[tokio::test]
    async fn a_launch_that_spawns_nothing_ends_the_run() {
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let engine = ServerEngine::new(EngineConfig::default());
        engine.land_upload("p", &dir.path().to_string_lossy(), Event::upload_landed("uid"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        let exec = DefaultExecutor::new();
        dispatch_with_executor(&engine, &exec, Event::StartRequested).await;

        let s = engine.state();
        assert!(s.error.contains("run script not found"), "error: {:?}", s.error);
        assert_eq!(s.solver, ppf_cts_core::state::Solver::Idle);
        assert!(!s.launched);
        assert!(!s.is_busy());
        assert_eq!(s.status_string(), "FAILED");
    }

    // Project p ran before, so its session holds that run's ended record. A
    // run of project q is going on (left by an earlier session, or started
    // outside), and p is started: that run is not p's, and it is not this
    // request's to end.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_launch_after_an_earlier_run_leaves_another_projects_run_alone() {
        use ppf_cts_formats::files::session_output_dir;
        use ppf_cts_formats::status::{self, Outcome, Phase, RunStatus};
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let p = tempfile::tempdir().unwrap();
        let q = tempfile::tempdir().unwrap();
        let out = session_output_dir(p.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let earlier = RunStatus {
            phase: Phase::Ended,
            frame: 12,
            sim_time: 0.0,
            resumable: false,
            outcome: Some(Outcome::Finished),
            seq: 9,
            pid: 0,
            launch_id: "earlier00000".into(),
            start_frame: Some(0),
            parent_launch_id: String::new(),
        };
        status::write_terminal(&out, &earlier).unwrap();
        let Some((_bin, mut other)) = super::solver::test_solver(&session_output_dir(q.path()))
        else {
            return;
        };

        let engine = ServerEngine::new(EngineConfig::default());
        engine.land_upload("p", &p.path().to_string_lossy(), Event::upload_landed("uid"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        dispatch_with_executor(&engine, &DefaultExecutor::new(), Event::StartRequested).await;

        tokio::time::sleep(Duration::from_millis(300)).await;
        let alive = other.try_wait().unwrap().is_none();
        let _ = other.kill();
        let _ = other.wait();
        assert!(alive, "starting p ended q's run");
        let s = engine.state();
        assert!(s.error.contains("Another solver is running"), "error: {:?}", s.error);
        assert_eq!(s.solver, ppf_cts_core::state::Solver::Idle);
    }

    // Project p's run, launched by this server, and a run of project q started
    // outside it both go on. Terminating p ends p's run, and q's runs on.
    #[cfg(unix)]
    #[tokio::test]
    async fn terminate_ends_its_projects_run_and_no_other() {
        use ppf_cts_formats::files::session_output_dir;
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let p = tempfile::tempdir().unwrap();
        let q = tempfile::tempdir().unwrap();
        let Some((_pbin, mut mine)) = super::solver::test_solver(&session_output_dir(p.path()))
        else {
            return;
        };
        let Some((_qbin, mut other)) = super::solver::test_solver(&session_output_dir(q.path()))
        else {
            let _ = mine.kill();
            let _ = mine.wait();
            return;
        };
        let root = p.path().to_string_lossy().to_string();
        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(crate::engine::select_project("p", &root));
        engine.dispatch(Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true });
        // p's launcher, spawned by this server, is not reaped yet.
        let launch = super::solver::exit_watch::arm(&root);
        dispatch_with_executor(&engine, &DefaultExecutor::new(), Event::TerminateRequested).await;

        tokio::time::sleep(Duration::from_millis(300)).await;
        let mine_alive = mine.try_wait().unwrap().is_none();
        let other_alive = other.try_wait().unwrap().is_none();
        for c in [&mut mine, &mut other] {
            let _ = c.kill();
            let _ = c.wait();
        }
        super::solver::exit_watch::release(&launch);
        assert!(other_alive, "terminating p ended q's run");
        assert!(!mine_alive, "terminating p left p's run going");
    }

    // Runs of p and q, both started outside the server's process tree (a
    // notebook, a session's run script). Terminating p ends p's run, which a
    // scan narrowed to the server's own descendants does not see, and q's
    // runs on.
    #[cfg(unix)]
    #[tokio::test]
    async fn terminate_ends_its_projects_run_started_outside_and_no_other() {
        use super::solver::{kill_test_process, outside_test_solver, test_process_alive};
        use ppf_cts_formats::files::session_output_dir;
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let p = tempfile::tempdir().unwrap();
        let q = tempfile::tempdir().unwrap();
        let Some((_pbin, mine)) = outside_test_solver(&session_output_dir(p.path())) else {
            return;
        };
        let Some((_qbin, other)) = outside_test_solver(&session_output_dir(q.path())) else {
            kill_test_process(mine);
            return;
        };
        let root = p.path().to_string_lossy().to_string();
        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(crate::engine::select_project("p", &root));
        engine.dispatch(Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true });
        dispatch_with_executor(&engine, &DefaultExecutor::new(), Event::TerminateRequested).await;

        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while test_process_alive(mine) && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let mine_alive = test_process_alive(mine);
        let other_alive = test_process_alive(other);
        kill_test_process(mine);
        kill_test_process(other);
        assert!(other_alive, "terminating p ended q's run");
        assert!(!mine_alive, "terminating p left p's run going");
    }

    // A run of p started outside the server's process tree holds p's lock
    // and has written its first record when a Start of p is carried out. The
    // launch follows that run and starts no second solver over its output.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_launch_follows_its_projects_run_started_outside() {
        use super::solver::{kill_test_process, outside_test_solver};
        use ppf_cts_formats::files::session_output_dir;
        use ppf_cts_formats::status;
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let p = tempfile::tempdir().unwrap();
        let marker = p.path().join("launched");
        let (engine, root, _bin) =
            project_with_a_run_script(p.path(), &format!("touch '{}'\n", marker.display()));
        let out = session_output_dir(p.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let Some((_obin, outside)) = outside_test_solver(&out) else {
            return;
        };
        let held = status::lock::acquire(&out).unwrap();
        let record = status::RunStatus {
            phase: status::Phase::Running,
            frame: 1,
            sim_time: 0.0,
            resumable: false,
            outcome: None,
            seq: 1,
            pid: outside,
            launch_id: "outside00000".into(),
            start_frame: Some(0),
            parent_launch_id: String::new(),
        };
        status::write_progress(&out, &record).unwrap();
        dispatch_with_executor(&engine, &DefaultExecutor::new(), Event::StartRequested).await;

        tokio::time::sleep(Duration::from_millis(500)).await;
        let started = super::solver::own_solvers(&root)
            .into_iter()
            .filter(|pid| *pid != outside)
            .collect::<Vec<_>>();
        let launched = marker.disk_exists();
        drop(held);
        kill_test_process(outside);
        ppf_cts_core::utils::terminate_solver_pids(&started);
        super::solver::exit_watch::disarm(&root);
        assert!(!launched, "a second solver was launched over the outside run's output");
        assert_eq!(engine.state().solver, ppf_cts_core::state::Solver::Running);
    }

    // A resume of p, whose session's record is the run "earlier00000"'s,
    // spawns a solver that is told that run (the launch scrubs the record
    // before the solver could read it); a fresh start is told none.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_resume_launch_passes_on_the_run_it_resumes_from() {
        use ppf_cts_formats::files::session_output_dir;
        use ppf_cts_formats::status::{self, Outcome, Phase, RunStatus, RESUMED_FROM_ENV};
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let p = tempfile::tempdir().unwrap();
        let told = p.path().join("told");
        let (engine, root, _bin) = project_with_a_run_script(
            p.path(),
            // Written beside and renamed: the test reads `told` as soon as it
            // exists, and a redirection creates it before it holds anything.
            &format!(
                "printf '%s' \"${RESUMED_FROM_ENV}\" > '{t}.part' && mv '{t}.part' '{t}'\n",
                t = told.display()
            ),
        );
        let out = session_output_dir(p.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let earlier = RunStatus {
            phase: Phase::Ended,
            frame: 4,
            sim_time: 0.0,
            resumable: true,
            outcome: Some(Outcome::SavedAndQuit),
            seq: 5,
            pid: 0,
            launch_id: "earlier00000".into(),
            start_frame: Some(0),
            parent_launch_id: String::new(),
        };
        let mut seen = Vec::new();
        for resume in [true, false] {
            status::write_terminal(&out, &earlier).unwrap();
            let _ = ppf_cts_disk::remove_file(&told);
            engine.dispatch(Event::SolverFinished { resumable: true });
            let event = if resume {
                Event::ResumeRequested { from_frame: Some(2), latest_saved: 2, frame_saved: true }
            } else {
                Event::StartRequested
            };
            dispatch_with_executor(&engine, &DefaultExecutor::new(), event).await;
            wait_for(|| told.disk_exists()).await;
            seen.push(ppf_cts_disk::read_to_string(&told).unwrap_or_else(|_| "<not run>".into()));
            dispatch_with_executor(&engine, &DefaultExecutor::new(), Event::TerminateRequested).await;
            super::solver::exit_watch::disarm(&root);
        }
        assert_eq!(seen, ["earlier00000", ""]);
    }

    // The earlier run's live-summary logs are gone when a fresh start's solver
    // spawns, so the summary shows nothing of that run beside frame 0; a
    // resume, which continues that run, keeps them.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_fresh_start_leaves_no_earlier_summary_and_a_resume_keeps_it() {
        use ppf_cts_formats::files::{session_data_dir, session_output_dir};
        use ppf_cts_formats::status::{self, Outcome, Phase, RunStatus};
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let p = tempfile::tempdir().unwrap();
        let told = p.path().join("told");
        let data = session_data_dir(p.path());
        let logs: Vec<_> = crate::response::summary::LIVE_SUMMARY_CHANNELS
            .iter()
            .map(|(_, f)| data.join(f))
            .collect();
        let (engine, root, _bin) = project_with_a_run_script(
            p.path(),
            &format!(
                "if [ -e '{l}' ]; then r=kept; else r=gone; fi; printf '%s' $r > '{t}.part' && mv '{t}.part' '{t}'\n",
                l = logs[0].display(),
                t = told.display()
            ),
        );
        let out = session_output_dir(p.path());
        ppf_cts_disk::create_dir_all(&data).unwrap();
        let earlier = RunStatus {
            phase: Phase::Ended,
            frame: 4,
            sim_time: 0.0,
            resumable: true,
            outcome: Some(Outcome::SavedAndQuit),
            seq: 5,
            pid: 0,
            launch_id: "earlier00000".into(),
            start_frame: Some(0),
            parent_launch_id: String::new(),
        };
        let mut seen = Vec::new();
        for resume in [true, false] {
            for log in &logs {
                ppf_cts_disk::write(log, "1 0.5\n").unwrap();
            }
            status::write_terminal(&out, &earlier).unwrap();
            let _ = ppf_cts_disk::remove_file(&told);
            engine.dispatch(Event::SolverFinished { resumable: true });
            let event = if resume {
                Event::ResumeRequested { from_frame: Some(2), latest_saved: 2, frame_saved: true }
            } else {
                Event::StartRequested
            };
            dispatch_with_executor(&engine, &DefaultExecutor::new(), event).await;
            wait_for(|| told.disk_exists()).await;
            seen.push(ppf_cts_disk::read_to_string(&told).unwrap_or_else(|_| "<not run>".into()));
            let left = logs.iter().filter(|l| l.disk_exists()).count();
            seen.push(left.to_string());
            dispatch_with_executor(&engine, &DefaultExecutor::new(), Event::TerminateRequested).await;
            super::solver::exit_watch::disarm(&root);
        }
        assert_eq!(seen, ["kept".to_string(), logs.len().to_string(), "gone".into(), "0".into()]);
    }

    // p is started, and another client asks it to save and quit before the
    // launch is carried out: the state is Saving, and the request is in the
    // session. The solver the launch spawns finds it there, so the run saves
    // and quits as the state says, rather than running to its last frame.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_save_asked_while_the_launch_is_on_its_way_reaches_the_run() {
        use ppf_cts_formats::files::{session_output_dir, SAVE_AND_QUIT};
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let p = tempfile::tempdir().unwrap();
        let told = p.path().join("told");
        let sentinel = session_output_dir(p.path()).join(SAVE_AND_QUIT);
        let (engine, root, _bin) = project_with_a_run_script(
            p.path(),
            &format!(
                "if [ -e '{}' ]; then echo save > '{t}.part'; else echo none > '{t}.part'; fi; \
                 mv '{t}.part' '{t}'\n",
                sentinel.display(),
                t = told.display()
            ),
        );
        let exec = DefaultExecutor::new();
        let launch = engine.dispatch(Event::StartRequested);
        dispatch_with_executor(&engine, &exec, Event::SaveAndQuitRequested).await;
        assert_eq!(engine.state().solver, ppf_cts_core::state::Solver::Saving);
        for fx in launch {
            exec.execute(fx, &engine).await;
        }
        wait_for(|| told.disk_exists()).await;
        let seen = ppf_cts_disk::read_to_string(&told).unwrap_or_else(|_| "<not run>".into());
        dispatch_with_executor(&engine, &exec, Event::TerminateRequested).await;
        super::solver::exit_watch::disarm(&root);
        assert_eq!(seen.trim(), "save", "the run never saw the save asked of it");
    }

    /// A project at `dir` that is built and whose run script runs `prelude`,
    /// then a solver; the engine has it selected. The returned directory
    /// holds the solver program.
    #[cfg(unix)]
    fn project_with_a_run_script(
        dir: &Path,
        prelude: &str,
    ) -> (ServerEngine, String, tempfile::TempDir) {
        use ppf_cts_formats::files::session_output_dir;
        use std::os::unix::fs::PermissionsExt;
        let bin_dir = tempfile::tempdir().unwrap();
        let bin = bin_dir.path().join("ppf-contact-test");
        ppf_cts_disk::write(&bin, "#!/bin/sh\ni=0; while [ $i -lt 1200 ]; do sleep 0.1; i=$((i+1)); done\n").unwrap();
        ppf_cts_disk::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let session = dir.join("session");
        ppf_cts_disk::create_dir_all(&session).unwrap();
        ppf_cts_disk::write(
            session.join("command.sh"),
            format!(
                "{prelude}'{}' --output '{}'\n",
                bin.display(),
                session_output_dir(dir).display()
            ),
        )
        .unwrap();
        let root = dir.to_string_lossy().to_string();
        let engine = ServerEngine::new(EngineConfig::default());
        engine.land_upload("p", &root, Event::upload_landed("uid"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        (engine, root, bin_dir)
    }

    // p is started, and its launcher has not started p's solver yet when a
    // run of project q is started outside the server and p is terminated.
    // q's run goes on, and p's solver never starts.
    #[cfg(unix)]
    #[tokio::test]
    async fn terminate_before_the_solver_starts_ends_the_launch_alone() {
        use ppf_cts_formats::files::session_output_dir;
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let p = tempfile::tempdir().unwrap();
        let q = tempfile::tempdir().unwrap();
        let (engine, root, _bin) = project_with_a_run_script(p.path(), "sleep 1\n");
        let exec = DefaultExecutor::new();
        dispatch_with_executor(&engine, &exec, Event::StartRequested).await;
        let Some((_qbin, mut other)) = super::solver::test_solver(&session_output_dir(q.path()))
        else {
            return;
        };
        dispatch_with_executor(&engine, &exec, Event::TerminateRequested).await;

        tokio::time::sleep(Duration::from_millis(1600)).await;
        let started = super::solver::own_solvers(&root);
        let other_alive = other.try_wait().unwrap().is_none();
        let _ = other.kill();
        let _ = other.wait();
        ppf_cts_core::utils::terminate_solver_pids(&started);
        super::solver::exit_watch::disarm(&root);
        assert!(other_alive, "terminating p ended q's run");
        assert!(started.is_empty(), "p's solver started after p was terminated");
    }

    // A Start is accepted, and a Terminate (from another connection) is
    // handled before the Start's launch is carried out. The run was ended
    // before it began: no solver is started for it.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_launch_overtaken_by_a_terminate_starts_nothing() {
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let p = tempfile::tempdir().unwrap();
        let (engine, root, _bin) = project_with_a_run_script(p.path(), "");
        let exec = DefaultExecutor::new();
        let start = engine.dispatch(Event::StartRequested);
        dispatch_with_executor(&engine, &exec, Event::TerminateRequested).await;
        for fx in start {
            exec.execute(fx, &engine).await;
        }

        tokio::time::sleep(Duration::from_millis(500)).await;
        let started = super::solver::own_solvers(&root);
        ppf_cts_core::utils::terminate_solver_pids(&started);
        super::solver::exit_watch::disarm(&root);
        assert!(started.is_empty(), "a solver was started for a terminated run");
        assert_eq!(engine.state().solver, ppf_cts_core::state::Solver::Idle);
    }

    // A Start is accepted, and before its launch is carried out the run is
    // terminated (from another connection) and resumed from frame 2. One
    // launch is made, the resume's: the Start's fresh start, which would wipe
    // the checkpoints the resume loads, is never run.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_launch_overtaken_by_a_later_run_launches_that_run_once() {
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let p = tempfile::tempdir().unwrap();
        let launches = p.path().join("launches");
        let session = p.path().join("session");
        ppf_cts_disk::create_dir_all(&session).unwrap();
        ppf_cts_disk::write(
            session.join("command.sh"),
            format!("echo \"$@\" >> '{}'\n", launches.display()),
        )
        .unwrap();
        let engine = ServerEngine::new(EngineConfig::default());
        engine.land_upload("p", &p.path().to_string_lossy(), Event::upload_landed("uid"), || Ok(())).unwrap();
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });

        let exec = DefaultExecutor::new();
        let start = engine.dispatch(Event::StartRequested);
        dispatch_with_executor(&engine, &exec, Event::TerminateRequested).await;
        engine.dispatch(Event::SolverFinished { resumable: true });
        let resume = engine.dispatch(Event::ResumeRequested { from_frame: Some(2), latest_saved: 2, frame_saved: true });
        for fx in start.into_iter().chain(resume) {
            exec.execute(fx, &engine).await;
        }

        wait_for(|| ppf_cts_disk::read_to_string(&launches).is_ok_and(|l| l.ends_with('\n'))).await;
        // A second launch, the Start's, would have written by now.
        tokio::time::sleep(Duration::from_millis(500)).await;
        super::solver::exit_watch::disarm(&p.path().to_string_lossy());
        let made = ppf_cts_disk::read_to_string(&launches).unwrap_or_default();
        assert_eq!(made, "--load=2\n", "launches made");
    }

    #[tokio::test]
    #[cfg(not(target_os = "windows"))]
    async fn launch_solver_spawns_real_subprocess() {
        // A real launch arms the process-wide exit slot.
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        let session = project.join("session");
        ppf_cts_disk::create_dir_all(&session).unwrap();
        let cmd_path = session.join("command.sh");
        // A trivial script that exits cleanly so the test doesn't
        // leave a process around. We still get to verify the spawn
        // plumbing: argv, cwd, log redirection.
        ppf_cts_disk::write(
            &cmd_path,
            "#!/usr/bin/env bash\n\
             echo \"args=$*\" >&1\n\
             echo \"pwd=$(pwd)\" >&1\n\
             echo \"err sample\" >&2\n\
             exit 0\n",
        )
        .unwrap();

        let engine = ServerEngine::new(EngineConfig::default());
        engine.dispatch(crate::engine::select_project("p", &project.to_string_lossy()));
        let exec = DefaultExecutor::new();
        for fx in resume_a_run(&engine) {
            exec.execute(fx, &engine).await;
        }

        // The script's last line is the one to stderr.
        let said = session.join("error.log");
        wait_for(|| ppf_cts_disk::read_to_string(&said).is_ok_and(|e| e.contains("err sample"))).await;

        let log = ppf_cts_disk::read_to_string(session.join("stdout.log")).unwrap_or_default();
        let err = ppf_cts_disk::read_to_string(&said).unwrap_or_default();
        // The latest checkpoint at the request (frame 1), resolved there.
        assert!(log.contains("--load=1"), "expected --load=1 in stdout log, got {log:?}");
        assert!(
            log.contains(&project.to_string_lossy().to_string())
                || log.contains("pwd="),
            "expected cwd hint in stdout, got {:?}",
            log
        );
        assert!(err.contains("err sample"), "expected stderr capture, got {:?}", err);
        // ErrorOccurred should NOT have fired on success.
        assert_eq!(engine.state().error, "");
    }

    // THE WINDOWS LAUNCH, FROM A FOLDER CMD.EXE WOULD MISREAD. The session
    // launcher is a .bat, and the server used to run it as `cmd /C <path>`,
    // whose quote stripping split a path holding `(` or `&`, so a project
    // under `ppf (1)` or `C:\Program Files (x86)` never started its solver.
    // Run by a name relative to the working directory instead, it was not
    // found from a network folder, which cmd cannot work in. cmd.exe now takes
    // the path from an environment variable (`executor/solver.rs`). Both are
    // checked here, the network folder through the drive's own share.
    #[tokio::test]
    #[cfg(target_os = "windows")]
    async fn launch_solver_runs_the_bat_from_a_special_character_folder() {
        let _slot = super::solver::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let local = dir.path().join("p (1)&O'B 100%^#!$;").to_string_lossy().into_owned();
        let (drive, rest) = local.split_once(":\\").expect("a temp folder on a drive");
        let shared = format!("\\\\localhost\\{drive}$\\{rest}");

        for root in [local, shared] {
            let project = std::path::PathBuf::from(&root);
            let session = project.join("session");
            ppf_cts_disk::create_dir_all(&session).unwrap();
            ppf_cts_disk::write(
                session.join("command.bat"),
                "@echo off\r\necho args=%*\r\necho err sample 1>&2\r\nexit /b 0\r\n",
            )
            .unwrap();

            let engine = ServerEngine::new(EngineConfig::default());
            engine.dispatch(crate::engine::select_project("p", &root));
            let exec = DefaultExecutor::new();
            for fx in resume_a_run(&engine) {
                exec.execute(fx, &engine).await;
            }
            tokio::time::sleep(Duration::from_millis(1500)).await;

            let log = ppf_cts_disk::read_to_string(session.join("stdout.log")).unwrap_or_default();
            let err = ppf_cts_disk::read_to_string(session.join("error.log")).unwrap_or_default();
            // The frame `resume_a_run` resumes from.
            assert!(log.contains("--load=1"), "{root}: stdout log: {log:?}, stderr: {err:?}");
            assert!(err.contains("err sample"), "{root}: stderr log: {err:?}");
            assert_eq!(engine.state().error, "", "{root}");
        }
    }

    // ----- DoSpawnBuild -----

    #[tokio::test]
    async fn spawn_build_completes_or_fails_gracefully() {
        let engine = engine_ready_to_build();
        // BuildRequested -> DoSpawnBuild. The test runtime's
        // spawned task drives the build pipeline; we wait for the
        // engine state to settle.
        let exec = DefaultExecutor::new();
        let effects = engine.dispatch(Event::BuildRequested { preserve_output: false });
        for fx in effects {
            exec.execute(fx, &engine).await;
        }
        assert_eq!(engine.state().build, Build::Building);

        // Wait long enough for the worker spawn plus build, or for
        // the no-GPU short-circuit to GpuCheckFailed. On hosts
        // without a GPU the pipeline short-circuits to Failed; either
        // Built or Failed is an acceptable terminal state for this
        // plumbing test.
        for _ in 0..30 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let s = engine.state();
            if s.build != Build::Building {
                assert!(
                    matches!(s.build, Build::Built | Build::Failed),
                    "unexpected build state: {:?}",
                    s.build
                );
                return;
            }
        }
        panic!(
            "build pipeline never left Building state (final state: {:?})",
            engine.state().build
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn spawn_build_observes_cancellation() {
        let engine = engine_ready_to_build();
        let exec = DefaultExecutor::new();
        let effects = engine.dispatch(Event::BuildRequested { preserve_output: false });
        for fx in effects {
            exec.execute(fx, &engine).await;
        }
        // Cancel almost immediately.
        tokio::time::sleep(Duration::from_millis(20)).await;
        engine.cancel_active_build();

        // `drive_build_worker` selects on the cancel token while
        // draining worker stdout and forwards SIGTERM on cancel;
        // cancellation should land within a tick or two. On a host
        // without a GPU the build may instead exit via
        // GpuCheckFailed before the cancel is observed, which is
        // also a valid terminal state.
        for _ in 0..30 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let s = engine.state();
            if s.build != Build::Building {
                assert!(
                    matches!(s.build, Build::None | Build::Failed | Build::Built),
                    "unexpected post-cancel state: {:?}",
                    s.build
                );
                return;
            }
        }
        panic!(
            "build pipeline ignored cancel (final state: {:?})",
            engine.state().build
        );
    }

    // ----- drive_build_worker (mock script) -----

    /// Drive `drive_build_worker` against a tiny inline shell script
    /// (chmod +x) that emits the wire protocol. We use `/bin/sh` as
    /// the "interpreter" and pass the script as the worker path so
    /// the test doesn't require Python on the runner. The protocol
    /// is deliberately interpreter-agnostic, so this exercises the
    /// Rust line-parser and lifecycle without coupling to Python.
    #[cfg(unix)]
    #[tokio::test]
    async fn drive_build_worker_emits_progress_then_completes() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("mock_worker.sh");
        ppf_cts_disk::write(
            &script,
            "#!/bin/sh\n\
             echo 'PROGRESS percent=0.10 info=Loading scene data'\n\
             echo 'PROGRESS percent=0.50 info=Decoding scene'\n\
             echo 'PROGRESS percent=0.95 info=Building fixed scene'\n\
             exit 0\n",
        )
        .unwrap();
        let mut perms = ppf_cts_disk::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        ppf_cts_disk::set_permissions(&script, perms).unwrap();

        let engine = engine_ready_to_build();
        let cancel = engine.install_cancel_handle();
        // Use /bin/sh as the "python" so the script runs directly.
        let outcome = build::drive_build_worker(
            &engine,
            cancel,
            Path::new("/bin/sh"),
            &script,
            "demo",
            "/tmp/demo",
            false,
        )
        .await;
        assert!(
            matches!(outcome, build::BuildOutcome::Completed),
            "expected Completed, got {}",
            other_disc(&outcome),
        );

        // Engine should have absorbed the last progress beat (0.95
        // here; the orchestrator that owns BuildCompleted dispatch is
        // `run_build_pipeline`'s caller, so we check progress only).
        let s = engine.state();
        assert!(s.build_progress > 0.9, "got progress {}", s.build_progress);
        assert!(
            s.build_info.contains("fixed scene") || s.build_info.contains("Building"),
            "unexpected build_info {:?}",
            s.build_info
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn drive_build_worker_propagates_error_line() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("mock_err.sh");
        ppf_cts_disk::write(
            &script,
            "#!/bin/sh\n\
             echo 'PROGRESS percent=0.10 info=Loading'\n\
             echo 'ERROR tetwild segfaulted'\n\
             exit 1\n",
        )
        .unwrap();
        let mut perms = ppf_cts_disk::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        ppf_cts_disk::set_permissions(&script, perms).unwrap();

        let engine = engine_ready_to_build();
        let cancel = engine.install_cancel_handle();
        let outcome = build::drive_build_worker(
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
            build::BuildOutcome::Failed(msg) => assert!(
                msg.contains("tetwild"),
                "expected ERROR text in failure reason, got {:?}",
                msg
            ),
            other => panic!("expected Failed, got {:?}", other_disc(&other)),
        }
    }

    /// A descendant that inherits the worker's stdout must not hold the
    /// drain open after the worker itself has exited.
    ///
    /// EOF on that pipe reports that every holder of its write end has
    /// closed it, which is a different question from whether the worker
    /// finished. A build whose worker leaves a background process behind
    /// would otherwise sit in BUILDING for as long as that process lives,
    /// with the cancel select already exited so cancel could not reach it.
    ///
    /// Both halves are asserted: the drain ends promptly, AND the worker's
    /// ERROR line still arrives. A bound that truncated the report would
    /// satisfy the first on its own.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn drive_build_worker_ends_when_a_descendant_holds_stdout() {
        let dir = tempfile::tempdir().unwrap();
        // `sleep` inherits stdout and outlives the worker by far more than
        // the post-exit grace, so EOF cannot be what ends the drain.
        let script = write_mock_worker(
            dir.path(),
            "mock_lingering_child.sh",
            "sleep 30 &
             echo 'PROGRESS percent=0.10 info=Loading'
             echo 'ERROR tetwild segfaulted'
             exit 1
",
        );

        let engine = engine_ready_to_build();
        let cancel = engine.install_cancel_handle();
        let started = std::time::Instant::now();
        let outcome = build::drive_build_worker(
            &engine,
            cancel,
            Path::new("/bin/sh"),
            &script,
            "demo",
            "/tmp/demo",
            false,
        )
        .await;
        let elapsed = started.elapsed();

        match outcome {
            build::BuildOutcome::Failed(msg) => assert!(
                msg.contains("tetwild"),
                "the bound cost the worker its report: {msg:?}"
            ),
            other => panic!("expected Failed, got {:?}", other_disc(&other)),
        }
        assert!(
            elapsed < Duration::from_secs(10),
            "drive_build_worker waited on the descendant, not the worker: {elapsed:?}"
        );
    }

    /// Write an executable `/bin/sh` mock worker and return its path.
    /// The marker tests below each need several protocol lines, so they
    /// share the chmod boilerplate rather than repeating it six times.
    #[cfg(unix)]
    fn write_mock_worker(dir: &Path, name: &str, body: &str) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let script = dir.join(name);
        ppf_cts_disk::write(&script, format!("#!/bin/sh\n{body}")).unwrap();
        let mut perms = ppf_cts_disk::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        ppf_cts_disk::set_permissions(&script, perms).unwrap();
        script
    }

    /// Drive a mock worker to exit and return the failure reason it
    /// produced. Panics with the outcome tag if the worker did not fail.
    #[cfg(unix)]
    async fn failure_reason(script: &Path) -> String {
        let engine = engine_ready_to_build();
        let cancel = engine.install_cancel_handle();
        let outcome = build::drive_build_worker(
            &engine,
            cancel,
            Path::new("/bin/sh"),
            script,
            "demo",
            "/tmp/demo",
            false,
        )
        .await;
        match outcome {
            build::BuildOutcome::Failed(msg) => msg,
            other => panic!("expected Failed, got {}", other_disc(&other)),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn drive_build_worker_attaches_error_detail_lines() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_worker(
            dir.path(),
            "mock_detail.sh",
            "echo 'ERROR OSError: [Errno 22] Invalid argument'\n\
             echo 'ERRORDETAIL Traceback (most recent call last):'\n\
             echo 'ERRORDETAIL   File \"frontend/_mesh_.py\", line 899'\n\
             exit 1\n",
        );
        let reason = failure_reason(&script).await;
        assert_eq!(
            reason.split('\n').collect::<Vec<_>>(),
            vec![
                "OSError: [Errno 22] Invalid argument",
                "Traceback (most recent call last):",
                // Indentation survives; a traceback is unreadable without it.
                "  File \"frontend/_mesh_.py\", line 899",
            ],
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn drive_build_worker_detail_belongs_to_last_error() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_worker(
            dir.path(),
            "mock_two_errors.sh",
            "echo 'ERROR first failure'\n\
             echo 'ERRORDETAIL first detail'\n\
             echo 'ERROR second failure'\n\
             echo 'ERRORDETAIL second detail'\n\
             exit 1\n",
        );
        let reason = failure_reason(&script).await;
        // Last ERROR wins, so the detail under the discarded headline goes
        // with it instead of being read as the survivor's traceback.
        assert_eq!(reason, "second failure\nsecond detail");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn drive_build_worker_names_last_stage_on_bare_exit() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_worker(
            dir.path(),
            "mock_bare_exit.sh",
            "echo 'PROGRESS percent=0.17 info=Tetrahedralizing Rock (1/1, new)...'\n\
             exit 3\n",
        );
        let reason = failure_reason(&script).await;
        assert!(reason.contains("code 3"), "lost the exit code: {reason:?}");
        assert!(
            reason.contains("Tetrahedralizing Rock (1/1, new)..."),
            "lost the last stage: {reason:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn drive_build_worker_forwards_stderr_tail_when_no_error_line() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_worker(
            dir.path(),
            "mock_native_crash.sh",
            "echo 'Fatal Python error: Segmentation fault MARKER_XYZ' >&2\n\
             exit 1\n",
        );
        let reason = failure_reason(&script).await;
        assert!(
            reason.contains("Build Worker stderr"),
            "expected the stderr tail delimiter: {reason:?}"
        );
        assert!(
            reason.contains("MARKER_XYZ"),
            "expected the stderr line itself: {reason:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn drive_build_worker_omits_stderr_tail_when_error_line_present() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_worker(
            dir.path(),
            "mock_chatty.sh",
            "echo 'tetrahedralizer chatter MARKER_XYZ' >&2\n\
             echo 'ERROR ValueError: Plane: no enclosed volume'\n\
             exit 1\n",
        );
        let reason = failure_reason(&script).await;
        // The tetrahedralizer writes to stderr unredirected on Windows, so
        // a message the worker did report must not be buried under it.
        assert_eq!(reason, "ValueError: Plane: no enclosed volume");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn drive_build_worker_caps_error_detail_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_worker(
            dir.path(),
            "mock_flood.sh",
            "echo 'ERROR RuntimeError: deep recursion'\n\
             i=0\n\
             while [ $i -lt 5000 ]; do\n\
             echo \"ERRORDETAIL   File x.py, line $i, in frame$i\"\n\
             i=$((i+1))\n\
             done\n\
             exit 1\n",
        );
        let reason = failure_reason(&script).await;
        assert!(
            reason.len() < 2 * build::MAX_ERROR_DETAIL_BYTES,
            "detail block outgrew its cap: {} bytes",
            reason.len()
        );
        assert!(
            reason.ends_with("full traceback in server.log>"),
            "expected the truncation notice last, got tail {:?}",
            &reason[reason.len().saturating_sub(200)..]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn drive_build_worker_survives_non_utf8_stdout() {
        let dir = tempfile::tempdir().unwrap();
        // A native library that writes straight to fd 1 follows the console
        // code page, so on a Japanese Windows install its chatter reaches
        // this stream as cp932 bytes. Those bytes must cost one garbled
        // line, never the report that follows them.
        let script = write_mock_worker(
            dir.path(),
            "mock_bad_bytes.sh",
            "printf 'chatter \\377\\376 bad\\n'\n\
             echo 'ERROR OSError: [Errno 22] Invalid argument | while: Tetrahedralizing Rock'\n\
             echo 'ERRORDETAIL   File \"frontend/_mesh_.py\", line 899'\n\
             exit 1\n",
        );
        let reason = failure_reason(&script).await;
        assert_eq!(
            reason.split('\n').collect::<Vec<_>>(),
            vec![
                "OSError: [Errno 22] Invalid argument | while: Tetrahedralizing Rock",
                "  File \"frontend/_mesh_.py\", line 899",
            ],
        );
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn drive_build_worker_observes_sigterm_cancel() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("mock_sleep.sh");
        // Trap SIGTERM and exit 130 so the cancel path looks just
        // like the real worker's KeyboardInterrupt branch. The
        // outer sleep is 30s; we cancel within ~50ms so the test
        // budget stays small.
        ppf_cts_disk::write(
            &script,
            "#!/bin/sh\n\
             trap 'exit 130' TERM\n\
             echo 'PROGRESS percent=0.05 info=Starting'\n\
             # Background sleep + wait so trap fires immediately.\n\
             sleep 30 &\n\
             wait $!\n\
             exit 0\n",
        )
        .unwrap();
        let mut perms = ppf_cts_disk::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        ppf_cts_disk::set_permissions(&script, perms).unwrap();

        let engine = engine_ready_to_build();
        let cancel = engine.install_cancel_handle();
        let cancel_for_trip = cancel.clone();
        // Trip cancel after a short delay so the worker has a chance
        // to install its trap and emit at least one progress line.
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            cancel_for_trip.cancel();
        });

        let outcome = build::drive_build_worker(
            &engine,
            cancel,
            Path::new("/bin/sh"),
            &script,
            "demo",
            "/tmp/demo",
            false,
        )
        .await;
        assert!(
            matches!(outcome, build::BuildOutcome::Cancelled),
            "expected Cancelled, got {:?}",
            other_disc(&outcome)
        );
    }

    /// Helper for assertion messages: BuildOutcome doesn't derive
    /// Debug (Failed carries arbitrary text), so we render the
    /// variant tag only when a test panics.
    fn other_disc(o: &build::BuildOutcome) -> &'static str {
        match o {
            build::BuildOutcome::Completed => "Completed",
            build::BuildOutcome::Cancelled => "Cancelled",
            build::BuildOutcome::Failed(_) => "Failed",
            build::BuildOutcome::AlreadyDispatched => "AlreadyDispatched",
        }
    }

    // ----- non-UTF-8 on a worker stream -----
    //
    // Both drains read their pipe as UTF-8 lines. A byte sequence that is
    // not valid UTF-8 makes the read return `ErrorKind::InvalidData`, which
    // is a decode verdict about one line, not a signal that the pipe is
    // finished. A build worker's streams carry whatever the tools it shells
    // out to emit, so a stray byte in some tool's locale is ordinary input.
    //
    // Unix-only, like the three mock-driven tests above: the harness is a
    // `/bin/sh` script, which a Windows runner does not have. `build.rs`'s
    // drains therefore have no Windows coverage at all, here or elsewhere.
    //
    // Both gates are ARMED against defects that are open. Each carries
    // `#[should_panic(expected = ...)]` naming the wrong outcome the defect
    // produces, which is the Rust counterpart of the Python gates'
    // `pytest.mark.xfail(strict=True)`: the test runs in the blocking unit
    // job, passes while the defect is present, and fails with "test did not
    // panic as expected" the moment it is fixed. Answer that failure by
    // deleting the attribute, which turns the test into the permanent
    // regression gate its name describes.

    /// Write *body* as an executable `/bin/sh` script under a fresh temp
    /// directory and return the directory (which must outlive the run) and
    /// the script path.
    #[cfg(unix)]
    fn write_utf8_probe_worker(name: &str, body: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join(name);
        ppf_cts_disk::write(&script, body).unwrap();
        let mut perms = ppf_cts_disk::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        ppf_cts_disk::set_permissions(&script, perms).unwrap();
        (dir, script)
    }

    /// A failing worker's ERROR line must reach the caller even when an
    /// earlier stdout line was not valid UTF-8.
    ///
    /// The reason string is the only thing the user is shown, so losing it
    /// turns a named failure into the exit code that produced it.
    ///
    /// The drain decodes lossily and splits on newline bytes, so a byte no
    /// valid UTF-8 sequence contains costs its own line and nothing after it.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn drive_build_worker_reports_the_error_line_after_invalid_utf8() {
        // \377 is 0xFF, which no valid UTF-8 sequence contains.
        let (_dir, script) = write_utf8_probe_worker(
            "mock_bad_utf8_stdout.sh",
            "#!/bin/sh\n\
             echo 'PROGRESS percent=0.10 info=Loading'\n\
             printf '\\377\\n'\n\
             echo 'ERROR tetwild segfaulted'\n\
             exit 1\n",
        );

        let engine = engine_ready_to_build();
        let cancel = engine.install_cancel_handle();
        let outcome = build::drive_build_worker(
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
            build::BuildOutcome::Failed(msg) => assert!(
                msg.contains("tetwild"),
                "expected the worker's ERROR text in the failure reason, got {msg:?}"
            ),
            other => panic!("expected Failed, got {}", other_disc(&other)),
        }
    }

    /// A worker that emits one non-UTF-8 byte on stderr and then keeps
    /// writing must still complete.
    ///
    /// The observable is the EXIT STATUS, not a timeout. Ending the stderr
    /// drain drops its reader, which closes the parent's read end, so the
    /// worker takes SIGPIPE on its next write and dies in microseconds:
    /// there is no deadlock to time out on, and a timeout-based assertion
    /// would pass against exactly this defect. A worker killed by a signal
    /// has no exit code, which `drive_build_worker` reports as
    /// "terminated by signal".
    ///
    /// The stderr drain keeps reading past a byte no valid UTF-8 sequence
    /// contains, so its read end stays open and the worker is never
    /// SIGPIPEd by a drain that gave up early.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn drive_build_worker_survives_invalid_utf8_on_stderr() {
        // ~2 MB of stderr after the bad byte, comfortably past any pipe
        // buffer, so a closed read end is certain to be observed.
        let (_dir, script) = write_utf8_probe_worker(
            "mock_bad_utf8_stderr.sh",
            "#!/bin/sh\n\
             echo 'warning: locale not set' >&2\n\
             printf '\\377\\n' >&2\n\
             s=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\n\
             s=$s$s$s$s\n\
             s=$s$s$s$s\n\
             s=$s$s$s$s\n\
             i=0\n\
             while [ $i -lt 1000 ]; do printf '%s\\n' \"$s\" >&2; i=$((i+1)); done\n\
             echo 'PROGRESS percent=0.95 info=Finalizing'\n\
             exit 0\n",
        );

        let engine = engine_ready_to_build();
        let cancel = engine.install_cancel_handle();
        let outcome = build::drive_build_worker(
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
            build::BuildOutcome::Completed => {}
            build::BuildOutcome::Failed(msg) => {
                panic!("expected Completed, got Failed({msg:?})")
            }
            other => panic!("expected Completed, got {}", other_disc(&other)),
        }
    }
}
