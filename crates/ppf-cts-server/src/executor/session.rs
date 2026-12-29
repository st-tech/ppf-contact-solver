// File: crates/ppf-cts-server/src/executor/session.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Lifecycle plumbing for `DoRequestSaveAndQuit` and `DoLoadApp`:
// touch the save sentinel the solver polls for, and reconcile the
// engine's project context with on-disk state on app load.

use ppf_cts_disk::PathExt as _;
use std::path::{Path, PathBuf};

use ppf_cts_core::events::Event;
use ppf_cts_formats::files::{session_output_dir, SAVE_AND_QUIT};

use super::dispatch_re_entrant_on_root;
use crate::engine::ServerEngine;

/// Touch the `save_and_quit` sentinel the solver polls for, in the session
/// of the project at `root`: the one selected when the save was requested,
/// which another request may since have moved off.
pub(super) async fn request_save_and_quit(engine: &ServerEngine, root: &str) {
    if root.is_empty() {
        let msg = "no session found".to_string();
        log::error!(target: "ppf::session", "DoRequestSaveAndQuit: {msg}");
        dispatch_re_entrant_on_root(engine, Event::ErrorOccurred { error: msg }, root).await;
        return;
    }
    // Under the lock a Delete takes.
    let _files = engine.lock_project_files().await;
    // Only into a run that is alive: the one this server tracks, or a solver
    // of the project holding its session (one started outside, not yet taken
    // up). Written with no run, the sentinel stayed: a launch of this server
    // scrubs it, but a run started outside (a notebook) found it and saved
    // and quit at its first frame.
    match run_alive(engine, root) {
        Ok(true) => write_save_request(engine, root).await,
        Ok(false) => {
            let msg = NO_RUN_TO_SAVE.to_string();
            log::error!(target: "ppf::session", "DoRequestSaveAndQuit: {msg}");
            dispatch_re_entrant_on_root(engine, Event::ErrorOccurred { error: msg }, root).await;
        }
        Err(e) => {
            let msg = format!("the save was not requested: whether a run holds the session is not known: {e}");
            log::error!(target: "ppf::session", "DoRequestSaveAndQuit: {msg}");
            dispatch_re_entrant_on_root(engine, Event::ErrorOccurred { error: msg }, root).await;
        }
    }
}

/// Take away the save request a run ended without reading. A request that
/// lands in the window between the solver's last look for it and the
/// monitor's verdict is written (the run was alive when it was asked for) and
/// then stays: the next run, one started outside the server (a notebook),
/// finds it and saves and quits at its first frame. Under the lock a write
/// takes, after the verdict, so no later request is written for this run.
pub(crate) async fn forget_save_request(engine: &ServerEngine, project: &std::path::Path) {
    let _files = engine.lock_project_files().await;
    remove_save_request(project);
}

/// [`forget_save_request`] for the monitor, whose ticks must not wait on the
/// project files lock: a Delete holds it while its solver exits and its folder
/// goes, and no frame, finish or crash of any project was reported meanwhile.
/// A lock that is free is taken and the request removed at once; a held one is
/// waited for by a task of its own, which leaves the request alone once the
/// state tracks a run of this project again: it is that run's by then, or
/// about to be scrubbed by its launch.
pub(crate) fn forget_save_request_unwaited(engine: &ServerEngine, project: &std::path::Path) {
    if let Some(_files) = engine.try_lock_project_files() {
        remove_save_request(project);
        return;
    }
    let engine = engine.clone();
    let project = project.to_path_buf();
    tokio::spawn(async move {
        let _files = engine.lock_project_files().await;
        let state = engine.state();
        let runs = matches!(state.solver, ppf_cts_core::state::Solver::Running | ppf_cts_core::state::Solver::Saving);
        if !(runs && Path::new(&state.root) == project) {
            remove_save_request(&project);
        }
    });
}

/// The removal itself, by a caller that holds the project files lock.
fn remove_save_request(project: &std::path::Path) {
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

/// Why a Save and Quit of the project at `root` has no run to reach, for the
/// request's own answer: a run that ended before the client heard of it keeps
/// its verdict, where an error on the state read it as failed and replaced a
/// crash's report. None when a run is alive, and for no project, which
/// [`request_save_and_quit`] reports.
pub(crate) fn save_refusal(engine: &ServerEngine, root: &str) -> Option<String> {
    if root.is_empty() {
        return None;
    }
    match run_alive(engine, root) {
        Ok(true) => None,
        Ok(false) => Some(NO_RUN_TO_SAVE.to_string()),
        Err(e) => Some(format!("whether a run holds the session is not known: {e}")),
    }
}

const NO_RUN_TO_SAVE: &str = "no run of this project to save and quit";

/// Whether a run of the project at `root` is alive: the run this server
/// tracks for it, or a solver holding its session's lock.
fn run_alive(engine: &ServerEngine, root: &str) -> std::io::Result<bool> {
    let state = engine.state();
    let tracked = state.root == root
        && matches!(state.solver, ppf_cts_core::state::Solver::Running | ppf_cts_core::state::Solver::Saving);
    // A launch still on its way was asked for after any terminate request on
    // disk (a Terminate since would have left the run untracked): the request
    // is the run before's, which the launch removes. Read before the disk.
    if tracked && engine.supersedes(root) {
        return Ok(true);
    }
    // A run told to stop is not one to save: it may still hold its lock a
    // moment, dying of the signal without ever reading the sentinel, which
    // would stay for the next run started outside to find.
    let told_to_stop = session_output_dir(Path::new(root)).join(ppf_cts_formats::files::TERMINATE_REQUEST);
    if ppf_cts_disk::try_exists(&told_to_stop)? {
        return Ok(false);
    }
    if tracked {
        return Ok(true);
    }
    ppf_cts_formats::status::lock::is_held_by_other(&session_output_dir(Path::new(root)))
}

/// [`request_save_and_quit`]'s write, by a caller that holds
/// [`ServerEngine::project_files`] (the launch, which puts back a save asked
/// for while it was on its way). Only into a session that is there: a Delete
/// carried out since the save was asked for removed it, and made again here
/// the project's folder came back after the Delete said done.
pub(super) async fn write_save_request(engine: &ServerEngine, root: &str) {
    let project = PathBuf::from(root);
    let session = ppf_cts_formats::files::session_dir(&project);
    if engine.is_deleting(root) || !session.disk_exists() {
        let msg = format!("the save was not requested: the session {} is gone (the project was deleted)", session.display());
        log::error!(target: "ppf::session", "DoRequestSaveAndQuit: {msg}");
        dispatch_re_entrant_on_root(engine, Event::ErrorOccurred { error: msg }, root).await;
        return;
    }
    let path = session_output_dir(&project).join(SAVE_AND_QUIT);
    if let Some(parent) = path.parent() {
        if let Err(e) = ppf_cts_disk::create_dir_all(parent) {
            log::error!(target: "ppf::session", "DoRequestSaveAndQuit: mkdir {parent:?} failed: {e}");
            dispatch_re_entrant_on_root(
                engine,
                Event::ErrorOccurred {
                    error: format!("mkdir: {e}"),
                },
                root,
            )
            .await;
            return;
        }
    }
    match ppf_cts_disk::File::create(&path) {
        Ok(_) => log::info!(target: "ppf::session", "DoRequestSaveAndQuit: wrote {}", path.display()),
        Err(e) => {
            log::error!(target: "ppf::session", "DoRequestSaveAndQuit: touch failed: {e}");
            dispatch_re_entrant_on_root(
                engine,
                Event::ErrorOccurred {
                    error: format!("save_and_quit touch: {e}"),
                },
                root,
            )
            .await;
        }
    }
}

/// Ensure the project dir exists. `app_state.pickle` is owned by the
/// frontend Python addon (it carries a pickled `(asset, scene, mesh,
/// session, plot)` tuple that only the addon's interpreter can
/// rehydrate); the Rust binary has no Python and never opens it.
///
/// The Rust binary's responsibility for `DoLoadApp` is therefore
/// limited to making sure the directory exists so subsequent effects
/// (`DoLaunchSolver`, `DoRequestSaveAndQuit`, monitor I/O) can write
/// to it. The selection that asked for it has already set the
/// project's name and root; setting them again here, after other
/// requests may have selected another project, named that project's
/// state after this one. The frame counter, the `resumable` flag, and
/// the save-in-progress flag are reconciled by the monitor task
/// from on-disk artifacts (`vert_*.bin`, `state_*.bin.gz`,
/// `save_and_quit`), not from the pickle, so no additional state
/// needs to be hydrated here.
pub(super) async fn load_app(engine: &ServerEngine, name: &str, root: &str) {
    if root.is_empty() {
        log::warn!(target: "ppf::session", "DoLoadApp: empty root for project {name:?}");
        return;
    }
    // Under the lock a Delete takes, and only for the project still selected
    // at this root: a Delete carried out since the selection emptied the
    // state's root, and the folder made here came back after it said done.
    let _files = engine.lock_project_files().await;
    if engine.is_deleting(root) || engine.state().root != root {
        log::info!(target: "ppf::session", "DoLoadApp: {name:?} at {root} is no longer selected there (deleted or moved off); nothing made");
        return;
    }
    let path = Path::new(root);
    if !path.disk_exists() {
        if let Err(e) = ppf_cts_disk::create_dir_all(path) {
            log::error!(target: "ppf::session", "DoLoadApp: mkdir {root} failed: {e}");
            dispatch_re_entrant_on_root(
                engine,
                Event::ErrorOccurred {
                    error: format!("project dir create: {e}"),
                },
                root,
            )
            .await;
            return;
        }
        log::info!(target: "ppf::session", "DoLoadApp: created project dir {root}");
    } else {
        log::debug!(target: "ppf::session", "DoLoadApp: project dir already present {root}");
    }
}
