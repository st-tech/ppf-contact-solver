// File: crates/ppf-cts-core/src/transitions/mod.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Pure (state, event) -> (new_state, [effects]). Single source of
// truth for every server state change. ZERO side-effects: no I/O, no
// spawn, no log (the `DoLog` effect is *recorded*, not executed).
//
// This is the SERVER-side state machine, operating on `ServerState`
// (Build / Data / Solver as tracked by the solver host). It is
// intentionally distinct from the ADDON-side state machine in
// `blender_addon/core/transitions.py`, which operates on `AppState`
// (Phase / Activity / Server / Solver as observed from the Blender
// side). The two run on different processes, observe different
// events, and emit different effect sets; they are NOT duplicates
// and must not be merged. They share zero types. Any cross-side
// invariant (e.g. handshake order) has to be reviewed in BOTH files
// when changed.

use crate::effects::Effect;
use crate::events::Event;
use crate::state::{Build, Data, ServerState, Solver};

/// Whether the state holds no build of its project: none, or a refused
/// build's verdict once dismissed (Failed with no error), which leaves the
/// earlier build's marker on disk. A status poll takes that build up, and a
/// request's read of the project's files reads its exemptions by this.
pub fn reads_unbuilt(state: &ServerState) -> bool {
    match state.build {
        Build::None => true,
        Build::Failed => state.error.is_empty(),
        _ => false,
    }
}

/// Single entry point (formerly the Python
/// `server.transitions.server_transition`, now removed).
///
/// Returns `(new_state, effects)`. The caller (engine) is responsible
/// for replacing its held state and dispatching the effects.
pub fn transition(state: ServerState, event: Event) -> (ServerState, Vec<Effect>) {
    match event {
        // ── Project context ─────────────────────────────────────────
        Event::ProjectSelected {
            name,
            root,
            has_data,
            has_param,
            has_app,
            is_resumable,
            crash,
            run_id,
            run_start_frame,
            run_parent_id,
            upload_id,
            data_hash,
            param_hash,
            total_frames,
            exemptions,
        } => {
            let data = if has_data && has_param {
                Data::Uploaded
            } else {
                Data::Empty
            };

            // Same project: refresh data availability and upload_id;
            // preserve solver/build/frame state. Rehydrate
            // total_frames from disk only when we currently lack it
            // (e.g. the connect probe just blew it away by routing
            // through __probe__ then back). Don't clobber a fresh
            // value from an in-flight BuildMetadata with a stale
            // scene_info.json read.
            if name == state.name {
                let preserved_total = if state.total_frames > 0 {
                    state.total_frames
                } else {
                    total_frames
                };
                // A build of this payload made outside the server (a
                // notebook's): its marker is on disk while the state holds
                // none, which an upload or a build beginning would have
                // removed. Taken up, as a selection of the project from
                // another reads it; left, the project read as unbuilt for as
                // long as it stayed selected.
                // So is the build a refused build left in place, once its
                // verdict is dismissed: a Build or an Update Params the worker
                // turned away before it cleared anything (a run exiting, one
                // started outside the server) ends Failed with the earlier
                // build's marker still on disk, and a Terminate that clears
                // the refusal left the project answering NO_BUILD over it. A
                // build that fails after it began has removed its marker, and
                // a verdict still shown is held until something replaces it.
                let unbuilt = reads_unbuilt(&state);
                let built_outside = unbuilt && has_app && data == Data::Uploaded;
                let mut new = ServerState {
                    root,
                    data,
                    upload_id,
                    data_hash,
                    param_hash,
                    total_frames: preserved_total,
                    ..state
                };
                if built_outside {
                    new.build = Build::Built;
                    new.exemptions = exemptions;
                }
                if new.build == Build::Built {
                    new.resumable = is_resumable;
                }
                return (new, vec![]);
            }

            // Another project while this one builds or runs: refused. The
            // reset below would forget a build worker or solver that goes
            // on running, so a second build could start beside it, a Start
            // would kill the run, and the monitor would poll the other
            // project's record and report a crash for a run that is fine.
            // The wire answers the request with the busy project's name.
            if state.is_busy() {
                return (state, vec![]);
            }

            // Different project: reset state, optionally load app.
            // Carry the disk-derived total_frames straight through so
            // a re-select of a previously-built project (e.g. probe
            // -> real reconnect) immediately knows how many frames
            // the build set up, without waiting for another build.
            let build = if has_app {
                Build::Built
            } else {
                Build::None
            };
            // Reconstruct a crash from disk: a restarted server has no
            // in-memory Solver::Failed, but the solver-authored status.cbor
            // survives, so a reconnect after a crash still reports the
            // failure (and, with checkpoints present, "Failed (Resumable)").
            // Only when the app actually built -- status_string masks solver
            // state behind NO_BUILD otherwise, and a crash without a build
            // can't resume.
            //
            // The reason is carried through with the fact. Reporting only
            // that a run failed leaves a reconnected user with strictly less
            // than they had before they restarted Blender, which is exactly
            // when they most need the cause.
            let reconciled = has_app.then_some(crash).flatten();
            let solver = if reconciled.is_some() {
                Solver::Failed
            } else {
                Solver::Idle
            };
            // The violations go with the crash they were reported with, as
            // the error does: the ones the state holds are positions in the
            // geometry of the project it leaves, and a client draws whatever
            // a response carries over its own scene.
            let (error, crash_kind, violations, run_id, run_start_frame, run_parent_id) = match reconciled {
                Some(c) => (c.rendered, c.kind_tag, c.violations, run_id, run_start_frame, run_parent_id),
                None => (String::new(), String::new(), vec![], String::new(), None, String::new()),
            };
            let mut effects: Vec<Effect> = Vec::new();
            if !has_app {
                effects.push(Effect::DoLoadApp {
                    name: name.clone(),
                    root: root.clone(),
                });
            }
            (
                ServerState {
                    name,
                    root,
                    data,
                    build,
                    solver,
                    resumable: is_resumable,
                    frame: 0,
                    run_id,
                    run_start_frame,
                    run_parent_id,
                    initialized: false,
                    loaded: false,
                    launched: false,
                    error,
                    crash_kind,
                    exiting_refusal: false,
                    build_progress: 0.0,
                    build_info: String::new(),
                    total_frames,
                    upload_id,
                    data_hash,
                    param_hash,
                    violations,
                    exemptions: if build == Build::Built {
                        exemptions
                    } else {
                        vec![]
                    },
                },
                effects,
            )
        }

        // ── Upload landing ──────────────────────────────────────────
        Event::UploadLanded {
            upload_id,
            data_hash,
            param_hash,
            has_data,
            has_param,
        } => {
            let data = if has_data && has_param {
                Data::Uploaded
            } else {
                Data::Empty
            };
            // Replace each hash only when *this upload* carried it;
            // a param-only update sends ``data_hash=""`` while the
            // pre-existing data file (and its hash on disk) still
            // exist, so we can't key off ``has_data`` (which is just
            // a file-exists probe). The empty-hash sniff matches
            // what the addon actually emits and preserves the prior
            // hash so the next Run-button click correctly detects
            // data drift instead of seeing server_data="".
            let new_data_hash = if !data_hash.is_empty() {
                data_hash
            } else {
                state.data_hash.clone()
            };
            let new_param_hash = if !param_hash.is_empty() {
                param_hash
            } else {
                state.param_hash.clone()
            };
            // A fresh upload invalidates any prior build: the app
            // artifact was for an earlier (data, param) tuple. Reset
            // to NONE so the next BuildRequested is accepted. No upload
            // lands while a build runs or the project's run is live (the
            // server refuses it as it lands), so there is no build in flight
            // to keep and no run to leave without its build.
            //
            // THE VERDICT GOES WITH THE BUILD IT WAS ABOUT. `error`,
            // `crash_kind`, `violations` and `exemptions` describe the payload
            // this upload just replaced. The violations and the exempted pairs
            // are positions in THAT payload's geometry, and a client draws
            // whatever a response carries, so kept past this point they are
            // drawn over a scene they do not describe until the next build
            // ends.
            // Left in place they travel in the same response as the NEW
            // payload's hashes, and `status_string` reports a build that
            // was never requested as "NO_BUILD", which is also how it
            // reports one that failed: the client tells the two apart by
            // the error alone, so a stale one reads as this payload's
            // build having failed, before that build has started.
            let log = format!(
                "Upload landed (id={upload_id}, data={has_data}, param={has_param})."
            );
            (
                ServerState {
                    data,
                    upload_id,
                    data_hash: new_data_hash,
                    param_hash: new_param_hash,
                    build: Build::None,
                    error: String::new(),
                    crash_kind: String::new(),
                    exiting_refusal: false,
                    violations: vec![],
                    exemptions: vec![],
                    resumable: false,
                    ..state
                },
                vec![Effect::DoLog { message: log }],
            )
        }

        // ── Build ───────────────────────────────────────────────────
        // Never over a live run: the build clears the run's status record
        // and rewrites the app the solver is running, so the monitor would
        // read the run's progress from a record the build just removed.
        Event::BuildRequested { preserve_output }
            if state.data == Data::Uploaded
                && state.build != Build::Building
                && !matches!(state.solver, Solver::Running | Solver::Saving) =>
        {
            (
                ServerState {
                    build: Build::Building,
                    build_progress: 0.0,
                    build_info: "Preparing build...".to_string(),
                    total_frames: 0,
                    // A fresh build re-exports the session, the previous
                    // run's frames with it, so its frame names frames that
                    // are gone (a selection of the project reads 0). A build
                    // that keeps the output keeps them.
                    frame: if preserve_output { state.frame } else { 0 },
                    error: String::new(),
                    crash_kind: String::new(),
                    exiting_refusal: false,
                    // What the previous build or run reported is that
                    // verdict's, like the error beside it.
                    violations: vec![],
                    exemptions: vec![],
                    ..state
                },
                vec![Effect::DoSpawnBuild { preserve_output }],
            )
        }

        Event::CancelBuildRequested if state.build == Build::Building => (
            state,
            vec![
                Effect::DoCancelBuild,
                Effect::DoLog {
                    message: "Build cancel requested.".to_string(),
                },
            ],
        ),

        Event::BuildProgress { progress, info } => (
            ServerState {
                build_progress: progress,
                build_info: info,
                ..state
            },
            vec![],
        ),

        Event::BuildMetadata { total_frames } => (
            ServerState {
                total_frames,
                ..state
            },
            vec![],
        ),

        Event::BuildCompleted { exemptions } => (
            ServerState {
                build: Build::Built,
                build_progress: 1.0,
                build_info: "Build complete.".to_string(),
                resumable: false,
                // A successful build supersedes any prior run, so clear a
                // lingering Solver::Failed; otherwise status_string would
                // keep reporting FAILED after a clean rebuild-after-crash
                // (the on-disk crash marker is already cleared at build
                // start, so this keeps the in-memory state consistent).
                solver: Solver::Idle,
                // A request refused while the build ran (a Save and Quit with
                // no run) is not the build's verdict.
                error: String::new(),
                crash_kind: String::new(),
                exiting_refusal: false,
                violations: vec![],
                exemptions,
                ..state
            },
            vec![Effect::DoLog {
                message: "Build complete.".to_string(),
            }],
        ),

        Event::BuildFailed { error, violations, exiting_run } => {
            let log = format!("Build failed: {error}");
            (
                ServerState {
                    build: Build::Failed,
                    error,
                    // A refused build is not a solver crash: a tag left from
                    // an earlier crash would name the wrong cause beside this
                    // message (as GpuCheckFailed and ErrorOccurred clear it).
                    crash_kind: String::new(),
                    exiting_refusal: exiting_run,
                    violations,
                    exemptions: vec![],
                    build_info: "Build failed.".to_string(),
                    ..state
                },
                vec![Effect::DoLog { message: log }],
            )
        }

        Event::BuildCancelledEvent => (
            ServerState {
                build: Build::None,
                build_progress: 0.0,
                build_info: String::new(),
                error: String::new(),
                crash_kind: String::new(),
                exiting_refusal: false,
                ..state
            },
            vec![Effect::DoLog {
                message: "Build cancelled by user.".to_string(),
            }],
        ),

        Event::GpuCheckFailed { error } => {
            let log = format!("GPU check failed: {error}");
            (
                ServerState {
                    build: Build::Failed,
                    error,
                    // Not a solver crash, so no cause tag: the addon draws
                    // the raw message for these.
                    crash_kind: String::new(),
                    exiting_refusal: false,
                    ..state
                },
                vec![Effect::DoLog { message: log }],
            )
        }

        // ── Solver operations ──────────────────────────────────────
        Event::StartRequested
            if state.build == Build::Built
                && matches!(state.solver, Solver::Idle | Solver::Failed) =>
        {
            (
                ServerState {
                    solver: Solver::Running,
                    frame: 0,
                    initialized: false,
                    loaded: false,
                    launched: false,
                    error: String::new(),
                    crash_kind: String::new(),
                    exiting_refusal: false,
                    // What the crashed run reported goes with its error: they
                    // are positions of that run, and a client draws whatever
                    // a response carries over the run that replaced it.
                    violations: vec![],
                    ..state
                },
                vec![
                    Effect::DoLaunchSolver { resume_from: None },
                    Effect::DoLog {
                        message: "Solver starting.".to_string(),
                    },
                ],
            )
        }

        // Accept Solver::Failed as well as Idle: after a crash the
        // monitor sets solver=Failed but leaves the on-disk checkpoints
        // intact (a poll refreshes `resumable` from them), so resuming
        // from a saved state is valid. Mirrors StartRequested, which also
        // accepts Failed. The `resumable` guard still gates on a real
        // checkpoint existing.
        // A Resume is taken up only over a checkpoint on disk at the request
        // (`latest_saved`, read with it, -1 for none; one at frame 0 counts):
        // with none there is nothing to load, and the latest at the launch
        // could be one a run started outside saved since, past the frame the
        // state names.
        Event::ResumeRequested { from_frame, latest_saved, frame_saved }
            if state.build == Build::Built
                && matches!(state.solver, Solver::Idle | Solver::Failed)
                && state.resumable
                && latest_saved >= 0
                // A frame between two checkpoints has none to load: launched,
                // the solver failed to read it and the run read as a crash.
                && frame_saved =>
        {
            let message = match from_frame {
                Some(n) => format!("Solver resuming from frame {n}."),
                None => "Solver resuming from latest checkpoint.".to_string(),
            };
            // The frame the run resumes from: the one asked for, or the
            // latest checkpoint at the request for none. Every frame past it on disk is the earlier run's
            // until the resumed solver discards it, and a client fetches the
            // frame a response names while a run is on. A frame past the
            // latest checkpoint has none to load, and that run ends before it
            // discards anything.
            let resumed_from = match from_frame {
                Some(n) if n >= 0 => n.min(latest_saved),
                _ => latest_saved,
            };
            (
                ServerState {
                    solver: Solver::Running,
                    frame: resumed_from,
                    initialized: false,
                    loaded: false,
                    launched: false,
                    error: String::new(),
                    crash_kind: String::new(),
                    exiting_refusal: false,
                    // As a Start: the crashed run's violations go with it.
                    violations: vec![],
                    ..state
                },
                vec![
                    // The launch loads the frame the state names, resolved
                    // here: the latest checkpoint or a frame asked for past it
                    // read at the launch instead could be one saved since by
                    // a run started outside, and the state would name a frame
                    // other than the one the run loads.
                    Effect::DoLaunchSolver { resume_from: Some(resumed_from) },
                    Effect::DoLog { message },
                ],
            )
        }

        // A Start or Resume not taken up above starts nothing, and says why.
        // Over a run already at work (one found running and not yet named,
        // or another client's) its answer is otherwise BUSY, the answer of a
        // run begun, and the client takes the next run the server names, that
        // other run, for the one it asked for.
        asked @ (Event::StartRequested | Event::ResumeRequested { .. }) => {
            let resume = match asked {
                Event::ResumeRequested { from_frame, latest_saved, frame_saved } => {
                    Some((from_frame, latest_saved, frame_saved))
                }
                _ => None,
            };
            let reason = launch_refusal(&state, resume);
            (state, vec![Effect::DoRefuseLaunch { reason }])
        }

        // Always emits DoKillSolver: handles externally-started
        // solvers (e.g. from JupyterLab) where state.solver was never
        // promoted to Running. The executor kills only this project's
        // solver, and nothing when none runs.
        Event::TerminateRequested => {
            let root = state.root.clone();
            (
                ServerState {
                    solver: Solver::Idle,
                    initialized: false,
                    loaded: false,
                    launched: false,
                    ..without_exiting_refusal(without_earlier_crash(state))
                },
                vec![
                    Effect::DoKillSolver { root },
                    Effect::DoLog {
                        message: "Solver terminated.".to_string(),
                    },
                ],
            )
        }

        // A solver the artist no longer knows about: a run left behind when
        // an earlier session quit, or one started outside the server. The
        // selected project's own run is not one of them, so the state does
        // not move; the executor spares that project's solver by its root.
        Event::KillOtherSolversRequested => {
            let root = state.root.clone();
            (
                state,
                vec![
                    Effect::DoKillOtherSolvers { root },
                    Effect::DoLog {
                        message: "Other solvers terminated.".to_string(),
                    },
                ],
            )
        }

        // Same rationale as TerminateRequested: must work against
        // externally-started solvers, so the request always goes out. The
        // state moves to Saving only from a run it is tracking: Saving with
        // no solver behind it is a run the monitor then polls for, finds no
        // record of, and reports as a launch that crashed. A solver started
        // outside is adopted as Running, and its save is then seen on disk.
        Event::SaveAndQuitRequested => {
            let root = state.root.clone();
            (
                ServerState {
                    solver: if state.solver == Solver::Running {
                        Solver::Saving
                    } else {
                        state.solver
                    },
                    ..state
                },
                vec![
                    Effect::DoRequestSaveAndQuit { root },
                    Effect::DoLog {
                        message: "Save and quit requested.".to_string(),
                    },
                ],
            )
        }

        // ── Solver monitor events ──────────────────────────────────
        Event::SolverFrameUpdated { frame, run_id, run_start_frame, run_parent_id } => (
            ServerState { frame, run_id, run_start_frame, run_parent_id, ..state },
            vec![],
        ),

        // The launch has been carried out: what it found running was dealt
        // with, the previous run's files are gone, the solver is spawned (or
        // the launch was refused, which ended the run before this). Until
        // then the session still holds the PREVIOUS run's status record,
        // and nothing read from it is about this run.
        Event::SolverLaunched if matches!(state.solver, Solver::Running | Solver::Saving) => (
            ServerState {
                launched: true,
                ..state
            },
            vec![],
        ),

        // The solver program is up: it has written the first status record
        // of this launch. Until then the launch is still loading it. Only a
        // run in flight loads or initializes: the monitor's report can land
        // after a Terminate, and would otherwise mark a server at rest.
        Event::SolverLoaded if matches!(state.solver, Solver::Running | Solver::Saving) => (
            ServerState {
                loaded: true,
                ..state
            },
            vec![],
        ),

        // A solver past initialize() is one that loaded.
        Event::SolverInitialized if matches!(state.solver, Solver::Running | Solver::Saving) => (
            ServerState {
                loaded: true,
                initialized: true,
                ..state
            },
            vec![],
        ),

        Event::SolverFinished { resumable } => {
            let log = format!("Solver finished. Resumable={}", title_bool(resumable));
            (
                ServerState {
                    solver: Solver::Idle,
                    initialized: false,
                    loaded: false,
                    launched: false,
                    resumable,
                    ..without_earlier_crash(state)
                },
                vec![Effect::DoLog { message: log }],
            )
        }

        Event::SolverCrashed {
            error,
            kind_tag,
            violations,
        } => {
            let log = format!("Solver crashed: {error}");
            (
                ServerState {
                    solver: Solver::Failed,
                    initialized: false,
                    loaded: false,
                    launched: false,
                    error,
                    crash_kind: kind_tag,
                    exiting_refusal: false,
                    violations,
                    ..state
                },
                vec![Effect::DoLog { message: log }],
            )
        }

        Event::SolverSaving => (
            ServerState {
                solver: Solver::Saving,
                ..state
            },
            vec![],
        ),

        // Engine thinks no run is in flight but the monitor saw a live
        // ppf-contact-solver process under our project root: Jupyter
        // started a run that didn't go through our effect pipeline.
        // Promote `solver` to Running and, when the data files are
        // present, advance `data` accordingly so the addon's status string
        // reads BUSY instead of NO_DATA. `build` advances only when the build
        // marker is there too: the payload alone does not say that the
        // session the run reads was built from it, and an upload that
        // replaced the payload of an earlier build leaves that build's
        // session in place, which a Built would then report as the new
        // payload's.
        //
        // From Failed too: a crash is over, and a run resumed from a notebook
        // after it is a new run, which the crash's report would otherwise go
        // on hiding until the next Start or selection. The monitor never
        // offers the crashed solver itself, which is still exiting after it
        // wrote its outcome. Running or Saving means the engine is already
        // tracking a launch, and we leave it alone.
        Event::ExternalSolverAdopted {
            has_data_on_disk,
            has_app_on_disk,
        } if matches!(state.solver, Solver::Idle | Solver::Failed)
            && state.build != Build::Building =>
        {
            // A crash's report is of a run that is over once another is found
            // running, whatever the build beside it.
            let state = without_earlier_crash(state);
            let data = if has_data_on_disk {
                Data::Uploaded
            } else {
                state.data
            };
            let build = if has_data_on_disk && has_app_on_disk && state.build == Build::None {
                Build::Built
            } else {
                state.build
            };
            (
                ServerState {
                    solver: Solver::Running,
                    // It is running already, so it is past loading; whether
                    // it is past initialize() is read from its record.
                    loaded: true,
                    // Nothing of a launch is pending for a run found running.
                    launched: true,
                    data,
                    build,
                    // Over a good build, an error is what a refused request
                    // left (a failed build's is that build's verdict).
                    error: if build == Build::Built { String::new() } else { state.error.clone() },
                    crash_kind: if build == Build::Built { String::new() } else { state.crash_kind.clone() },
                    exiting_refusal: build != Build::Built && state.exiting_refusal,
                    violations: if build == Build::Built { vec![] } else { state.violations.clone() },
                    ..state
                },
                vec![Effect::DoLog {
                    message: "Adopting externally-launched solver".to_string(),
                }],
            )
        }

        // ── Delete ─────────────────────────────────────────────────
        // Not during a build: the build worker keeps writing into the root
        // being deleted, and its verdict would land on the fresh state as a
        // Built project with no data. An upload is refused then for the
        // same reason; cancel the build first.
        Event::DeleteRequested if !state.root.is_empty() && state.build != Build::Building => (
            // Fresh state with only the project name preserved. Wipes
            // upload_id so no in-flight build from any client matches
            // after this.
            ServerState {
                name: state.name.clone(),
                ..ServerState::default()
            },
            vec![
                Effect::DoKillSolver {
                    root: state.root.clone(),
                },
                Effect::DoDeleteProjectData {
                    root: state.root,
                },
                Effect::DoLog {
                    message: "Project data deleted.".to_string(),
                },
            ],
        ),

        // ── Generic error ─────────────────────────────────────────
        Event::ErrorOccurred { error } => (
            ServerState {
                error: error.clone(),
                // Not a solver crash, so no cause tag.
                crash_kind: String::new(),
                exiting_refusal: false,
                ..state
            },
            vec![Effect::DoLog { message: error }],
        ),

        Event::ErrorWithdrawn { error } => {
            if state.error != error {
                return (state, vec![]);
            }
            (ServerState { error: String::new(), ..state }, vec![])
        }

        // ── Guard-rejected or unknown ─────────────────────────────
        _ => (state, vec![]),
    }
}

/// The state an upload of project `name` at `root` lands on, before its
/// `UploadLanded`: the project context set outside the transitions
/// (`ServerEngine::land_upload`). On the selected project, its own state. On
/// another, a state of that project's own: what the server held is the
/// selected project's, its run's frame and verdict and its build's frame
/// count, and the upload's client polls next with a selection of the project
/// it names, which keeps them as that project's.
pub fn upload_context(state: ServerState, name: &str, root: &str) -> ServerState {
    if state.name == name {
        ServerState {
            root: root.to_string(),
            ..state
        }
    } else {
        ServerState {
            name: name.to_string(),
            root: root.to_string(),
            ..ServerState::default()
        }
    }
}

/// Why a Start or Resume over `state` launches nothing: the guards of the
/// arms that take one up, in the order a client can act on them.
fn launch_refusal(state: &ServerState, resume: Option<(Option<i32>, i32, bool)>) -> String {
    let unsaved_frame;
    let why = if matches!(state.solver, Solver::Running | Solver::Saving) {
        "a run of this project is already at work; wait for it to end, or terminate it"
    } else if state.build == Build::Building {
        "the project is being built; wait for the build to end"
    } else if state.build != Build::Built {
        "the project is not built; build it first"
    } else if let Some((Some(frame), latest, false)) = resume.filter(|r| r.1 >= 0) {
        unsaved_frame = format!(
            "frame {frame} has no saved state (the latest is at {latest}); resume from a frame that has one"
        );
        &unsaved_frame
    } else if resume.is_some() {
        "there is no saved state to resume from"
    } else {
        "the server could not take it up"
    };
    format!("This run was not started: {why}.")
}

/// The state without an earlier crash's report: its message, its tag and
/// the intersections it found, once a Terminate, a run's end or a run found
/// running says what the server does now. Only a crash's: an error with no
/// crash tag is the verdict of what just happened (a launch that started
/// nothing reports its error, then the run's end), and stays.
fn without_earlier_crash(state: ServerState) -> ServerState {
    if state.crash_kind.is_empty() {
        return state;
    }
    ServerState {
        error: String::new(),
        crash_kind: String::new(),
        violations: vec![],
        ..state
    }
}

/// The state without a build's refusal over the solver of an ended run that
/// is still exiting, once a Terminate ends that solver: the refusal named it
/// as the thing to stop, and nothing stands in the way of a build after it.
/// Only that refusal: any other build error is that build's verdict, and
/// stays.
fn without_exiting_refusal(state: ServerState) -> ServerState {
    if !state.exiting_refusal {
        return state;
    }
    ServerState {
        error: String::new(),
        exiting_refusal: false,
        ..state
    }
}

/// Python's `bool.__str__` is "True"/"False" (capitalized). The
/// `SolverFinished` log message format is locked in by the Python
/// reference (`f"Solver finished. Resumable={r}"`). Reproduce that
/// titlecase exactly so log parsers don't drift.
fn title_bool(b: bool) -> &'static str {
    if b {
        "True"
    } else {
        "False"
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod props;
