// File: crates/ppf-cts-core/src/transitions/props.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Properties of the server state machine over random event sequences.
//
// tests.rs pins individual transitions; these hold for EVERY sequence a
// client, the solver thread and the build thread can produce together, from
// a selected project. Each property is checked after every step, so a
// counterexample names the shortest prefix proptest can shrink it to. Each
// group of properties is its own test, so one failing group does not hide
// the others.
//
// What is held:
//   * `transition` is a function: the same state and event give the same
//     result twice;
//   * a request the state refuses changes nothing and asks for nothing (a
//     start without a build, a resume with nothing to resume, a build with
//     no data or while one is running, a cancel with no build running);
//   * an accepted start or resume launches exactly one solver and reports
//     BUSY with the previous run's error cleared;
//   * a terminate always leaves the solver idle and uninitialized;
//   * an upload invalidates the build, clears the error and is not
//     resumable (the server lands none while a build runs);
//   * a delete resets everything but the project's name, kills the solver
//     and deletes the data;
//   * the reported status is BUILDING exactly while a build runs, and never
//     READY or RESUMABLE while an error is held;
//   * every side effect has exactly one kind of event behind it (a build is
//     spawned only by an accepted build request, a solver is killed only by
//     a terminate or a delete, and so on);
//   * selecting the project already selected refreshes what is on disk and
//     keeps the build, the solver and the verdict;
//   * a solver that finishes or crashes is no longer initialized, and a
//     crash of a built project reads FAILED;
//   * a failed build keeps its verdict (Failed with an error, read as
//     NO_BUILD while nothing runs) until an upload, an accepted build
//     request, the build thread ending, a delete or another project;
//   * a crash cause tag never outlives the message it names, and an error
//     that is not a solver crash carries no tag.

use proptest::prelude::*;

use super::transition;
use crate::effects::Effect;
use crate::events::{Event, ReconciledCrash};
use crate::state::{Build, Data, ServerState, Solver};

fn selected() -> ServerState {
    ServerState {
        name: "p".into(),
        root: "/r".into(),
        ..ServerState::default()
    }
}

fn project_selected() -> impl Strategy<Value = Event> {
    (
        (prop::sample::select(vec!["p", "q"]), prop::sample::select(vec!["/r", "/s"])),
        (any::<bool>(), any::<bool>(), any::<bool>(), any::<bool>()),
        prop::option::of(1..3u32),
        (0..3u32, 0..3i32, 0..3usize),
    )
        .prop_map(|((name, root), (d, p, app, res), crash, (u, tf, ex))| {
            Event::ProjectSelected {
                name: name.into(),
                root: root.into(),
                has_data: d,
                has_param: p,
                has_app: app,
                is_resumable: res,
                crash: crash.map(|n| ReconciledCrash {
                    kind_tag: "crash".into(),
                    rendered: format!("r{n}"),
                    violations: vec![format!("v{n}")],
                }),
                run_id: crash.map(|n| format!("l{n}")).unwrap_or_default(),
                run_start_frame: crash.map(|n| n as i32),
                run_parent_id: crash.map(|n| parent_of_launch(&format!("l{n}"))).unwrap_or_default(),
                upload_id: format!("d{u}"),
                data_hash: format!("h{u}"),
                param_hash: String::new(),
                total_frames: tf,
                exemptions: (0..ex).map(|i| format!("x{i}")).collect(),
            }
        })
}

fn event() -> impl Strategy<Value = Event> {
    prop_oneof![
        project_selected(),
        any::<bool>().prop_map(|p| Event::BuildRequested { preserve_output: p }),
        Just(Event::CancelBuildRequested),
        Just(Event::StartRequested),
        (prop::option::of(0..4i32), -1..4i32, any::<bool>())
            .prop_map(|(f, l, saved)| Event::ResumeRequested { from_frame: f, latest_saved: l, frame_saved: saved }),
        Just(Event::TerminateRequested),
        Just(Event::SaveAndQuitRequested),
        Just(Event::DeleteRequested),
        Just(Event::KillOtherSolversRequested),
        (1..4u32, any::<bool>()).prop_map(|(n, d)| Event::UploadLanded {
            upload_id: format!("u{n}"),
            data_hash: String::new(),
            param_hash: String::new(),
            has_data: d || n % 2 == 1,
            has_param: true,
        }),
        (0..5u32).prop_map(|n| Event::BuildProgress {
            progress: f64::from(n) / 4.0,
            info: format!("i{n}"),
        }),
        (0..4i32).prop_map(|t| Event::BuildMetadata { total_frames: t }),
        Just(Event::BuildCompleted { exemptions: vec![] }),
        (1..4u32, any::<bool>()).prop_map(|(n, exiting_run)| Event::BuildFailed {
            error: format!("e{n}"),
            violations: vec![],
            exiting_run,
        }),
        Just(Event::BuildCancelledEvent),
        (1..4u32).prop_map(|n| Event::GpuCheckFailed { error: format!("g{n}") }),
        (0..4i32, 0..3u32).prop_map(|(f, l)| Event::SolverFrameUpdated {
            frame: f,
            run_id: format!("l{l}"),
            run_start_frame: Some(l as i32),
            run_parent_id: parent_of_launch(&format!("l{l}")),
        }),
        Just(Event::SolverInitialized),
        Just(Event::SolverLoaded),
        Just(Event::SolverLaunched),
        any::<bool>().prop_map(|r| Event::SolverFinished { resumable: r }),
        (1..4u32).prop_map(|n| Event::SolverCrashed {
            error: format!("c{n}"),
            kind_tag: "crash".into(),
            violations: vec![],
        }),
        Just(Event::SolverSaving),
        (any::<bool>(), any::<bool>()).prop_map(|(d, a)| Event::ExternalSolverAdopted {
            has_data_on_disk: d,
            has_app_on_disk: a,
        }),
        (1..4u32).prop_map(|n| Event::ErrorOccurred { error: format!("x{n}") }),
        (1..4u32).prop_map(|n| Event::ErrorWithdrawn { error: format!("x{n}") }),
    ]
}

fn events() -> impl Strategy<Value = Vec<Event>> {
    prop::collection::vec(event(), 1..60)
}

/// Feed `events` from a selected project, checking `step` on every
/// transition. `step` sees the state before, the event, the state after and
/// the effects.
fn run(
    events: &[Event],
    step: impl Fn(&ServerState, &Event, &ServerState, &[Effect]) -> Result<(), TestCaseError>,
) -> Result<(), TestCaseError> {
    let mut s = selected();
    for e in events {
        // DeleteRequested empties the root; the server reselects the
        // project on its next request, as select_project does.
        if s.root.is_empty() {
            s.root = "/r".into();
        }
        let (next, effects) = transition(s.clone(), e.clone());
        step(&s, e, &next, &effects)?;
        s = next;
    }
    Ok(())
}

fn count(effects: &[Effect], f: impl Fn(&Effect) -> bool) -> usize {
    effects.iter().filter(|e| f(e)).count()
}

fn launches(effects: &[Effect]) -> usize {
    count(effects, |e| matches!(e, Effect::DoLaunchSolver { .. }))
}

fn build_accepted(s: &ServerState) -> bool {
    s.data == Data::Uploaded
        && s.build != Build::Building
        && !matches!(s.solver, Solver::Running | Solver::Saving)
}

/// A delete needs a project and no build in flight.
fn delete_accepted(s: &ServerState) -> bool {
    !s.root.is_empty() && s.build != Build::Building
}

/// Whether selecting `name` moves the server to another project: never while
/// the selected one builds or runs.
fn switches(s: &ServerState, name: &str) -> bool {
    name != s.name && !s.is_busy()
}

fn check_step(
    s: &ServerState,
    e: &Event,
    next: &ServerState,
    effects: &[Effect],
) -> Result<(), TestCaseError> {
    let again = transition(s.clone(), e.clone());
    prop_assert_eq!(&again.0, next, "transition is not a function on {:?}", e);
    prop_assert_eq!(again.1.as_slice(), effects);

    let idle_or_failed = matches!(s.solver, Solver::Idle | Solver::Failed);
    let refused = match e {
        Event::StartRequested => !(s.build == Build::Built && idle_or_failed),
        Event::ResumeRequested { latest_saved, frame_saved, .. } => {
            !(s.build == Build::Built && idle_or_failed && s.resumable && *latest_saved >= 0
                && *frame_saved)
        }
        Event::BuildRequested { .. } => !build_accepted(s),
        Event::CancelBuildRequested => s.build != Build::Building,
        Event::DeleteRequested => !delete_accepted(s),
        Event::ProjectSelected { name, .. } => *name != s.name && s.is_busy(),
        _ => false,
    };
    if refused {
        prop_assert_eq!(next, s, "a refused {:?} changed the state", e);
        // A refused Start or Resume launches nothing and says so; any other
        // refused request does nothing.
        let starts = matches!(e, Event::StartRequested | Event::ResumeRequested { .. });
        prop_assert!(
            if starts {
                matches!(effects, [Effect::DoRefuseLaunch { reason }] if !reason.is_empty())
            } else {
                effects.is_empty()
            },
            "a refused {:?} emitted {:?}", e, effects
        );
    }

    match e {
        Event::StartRequested | Event::ResumeRequested { .. } if !refused => {
            prop_assert_eq!(launches(effects), 1);
            prop_assert_eq!(next.solver, Solver::Running);
            prop_assert!(next.error.is_empty());
            prop_assert!(next.violations.is_empty());
            prop_assert!(!next.initialized);
            prop_assert_eq!(next.status_string(), "BUSY");
            // A resume loads the frame the state names: no later checkpoint
            // read at the launch can put the run past it.
            if matches!(e, Event::ResumeRequested { .. }) {
                let loads_named = Effect::DoLaunchSolver { resume_from: Some(next.frame) };
                prop_assert!(effects.contains(&loads_named), "{:?} loads past its frame: {:?}", e, effects);
            }
        }
        // The other solvers are not the selected project's run: the state
        // stays as it is, and the kill spares the solver of its root.
        Event::KillOtherSolversRequested => {
            prop_assert_eq!(next, s);
            prop_assert_eq!(
                effects.first(),
                Some(&Effect::DoKillOtherSolvers { root: s.root.clone() })
            );
            let kills = effects.iter().filter(|f| matches!(f, Effect::DoKillSolver { .. })).count();
            prop_assert_eq!(kills, 0);
        }
        Event::TerminateRequested => {
            prop_assert_eq!(next.solver, Solver::Idle);
            prop_assert!(!next.initialized);
            let kill = effects.iter().find(|f| matches!(f, Effect::DoKillSolver { .. }));
            prop_assert_eq!(kill, Some(&Effect::DoKillSolver { root: s.root.clone() }));
        }
        Event::UploadLanded { upload_id, .. } => {
            prop_assert_eq!(&next.upload_id, upload_id);
            prop_assert!(!next.resumable);
            prop_assert_eq!(next.build, Build::None);
            prop_assert!(next.error.is_empty());
            prop_assert!(next.crash_kind.is_empty());
            prop_assert!(next.violations.is_empty());
            prop_assert!(next.exemptions.is_empty());
        }
        Event::SaveAndQuitRequested => {
            // Saving only from a run; the request goes out either way.
            let want = if s.solver == Solver::Running { Solver::Saving } else { s.solver };
            prop_assert_eq!(next.solver, want);
        }
        Event::DeleteRequested if !refused => {
            let reset = ServerState { name: s.name.clone(), ..ServerState::default() };
            prop_assert_eq!(next, &reset);
            let kills = effects.iter().any(|f| matches!(f, Effect::DoKillSolver { .. }));
            let deletes = effects
                .iter()
                .any(|f| matches!(f, Effect::DoDeleteProjectData { root: _ }));
            prop_assert!(kills, "a delete killed no solver");
            prop_assert!(deletes, "a delete deleted no data");
        }
        _ => {}
    }
    if !matches!(e, Event::StartRequested | Event::ResumeRequested { .. }) {
        prop_assert_eq!(launches(effects), 0, "{:?} launched a solver", e);
    }

    let status = next.status_string();
    prop_assert_eq!(status == "BUILDING", next.build == Build::Building);
    if !next.error.is_empty() {
        prop_assert!(status != "READY" && status != "RESUMABLE",
                     "status {} while holding error {:?}", status, next.error);
    }
    Ok(())
}

/// Each effect kind has one source. `DoLaunchSolver` is held by
/// `check_step`; `DoLog` may come from anywhere.
fn effects_have_one_source(
    s: &ServerState,
    e: &Event,
    _next: &ServerState,
    effects: &[Effect],
) -> Result<(), TestCaseError> {
    let spawns: Vec<bool> = effects
        .iter()
        .filter_map(|f| match f {
            Effect::DoSpawnBuild { preserve_output } => Some(*preserve_output),
            _ => None,
        })
        .collect();
    match e {
        Event::BuildRequested { preserve_output } if build_accepted(s) => {
            prop_assert_eq!(spawns, vec![*preserve_output]);
        }
        _ => prop_assert!(spawns.is_empty(), "{:?} spawned a build", e),
    }

    let cancels = count(effects, |f| matches!(f, Effect::DoCancelBuild));
    let cancel_expected =
        matches!(e, Event::CancelBuildRequested) && s.build == Build::Building;
    prop_assert_eq!(cancels, usize::from(cancel_expected), "cancel effects on {:?}", e);

    let kills = count(effects, |f| matches!(f, Effect::DoKillSolver { .. }));
    let kill_expected = matches!(e, Event::TerminateRequested)
        || (matches!(e, Event::DeleteRequested) && delete_accepted(s));
    prop_assert_eq!(kills, usize::from(kill_expected), "kill effects on {:?}", e);

    let saves = count(effects, |f| matches!(f, Effect::DoRequestSaveAndQuit { .. }));
    let save_expected = matches!(e, Event::SaveAndQuitRequested);
    prop_assert_eq!(saves, usize::from(save_expected), "save effects on {:?}", e);

    let deletes: Vec<&String> = effects
        .iter()
        .filter_map(|f| match f {
            Effect::DoDeleteProjectData { root } => Some(root),
            _ => None,
        })
        .collect();
    if matches!(e, Event::DeleteRequested) && delete_accepted(s) {
        prop_assert_eq!(deletes, vec![&s.root]);
    } else {
        prop_assert!(deletes.is_empty(), "{:?} deleted data", e);
    }

    let loads: Vec<(&String, &String)> = effects
        .iter()
        .filter_map(|f| match f {
            Effect::DoLoadApp { name, root } => Some((name, root)),
            _ => None,
        })
        .collect();
    match e {
        Event::ProjectSelected { name, root, has_app, .. } if switches(s, name) && !has_app => {
            prop_assert_eq!(loads, vec![(name, root)]);
        }
        _ => prop_assert!(loads.is_empty(), "{:?} loaded an app", e),
    }
    Ok(())
}

/// Selecting the project already selected takes the disk facts (root,
/// data, upload identity) and keeps everything the server tracks itself;
/// selecting another one starts over from what the disk says, unless the
/// selected one builds or runs: then nothing changes.
fn selection_keeps_or_resets(
    s: &ServerState,
    e: &Event,
    next: &ServerState,
    _effects: &[Effect],
) -> Result<(), TestCaseError> {
    let Event::ProjectSelected {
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
        total_frames,
        exemptions,
        ..
    } = e
    else {
        return Ok(());
    };
    if *name != s.name && s.is_busy() {
        prop_assert_eq!(next, s, "a busy server moved to another project");
        return Ok(());
    }
    prop_assert_eq!(&next.name, name);
    prop_assert_eq!(&next.root, root);
    prop_assert_eq!(&next.upload_id, upload_id);
    prop_assert_eq!(next.data == Data::Uploaded, *has_data && *has_param);
    if *name == s.name {
        // A build made outside the server: its marker with the full payload,
        // the state holding none.
        let unbuilt = s.build == Build::None || (s.build == Build::Failed && s.error.is_empty());
        let outside = unbuilt && *has_app && *has_data && *has_param;
        prop_assert_eq!(next.build, if outside { Build::Built } else { s.build });
        prop_assert_eq!(next.solver, s.solver);
        prop_assert_eq!(next.frame, s.frame);
        prop_assert_eq!(&next.run_id, &s.run_id);
        prop_assert_eq!(next.run_start_frame, s.run_start_frame);
        prop_assert_eq!(&next.run_parent_id, &s.run_parent_id);
        prop_assert_eq!(next.initialized, s.initialized);
        prop_assert_eq!(&next.error, &s.error);
        prop_assert_eq!(&next.crash_kind, &s.crash_kind);
        prop_assert_eq!(&next.violations, &s.violations);
        prop_assert_eq!(&next.exemptions, if outside { exemptions } else { &s.exemptions });
        let tf = if s.total_frames > 0 { s.total_frames } else { *total_frames };
        prop_assert_eq!(next.total_frames, tf);
        let r = if next.build == Build::Built { *is_resumable } else { s.resumable };
        prop_assert_eq!(next.resumable, r);
    } else {
        prop_assert_eq!(next.build == Build::Built, *has_app);
        prop_assert_eq!(next.build == Build::None, !has_app);
        let failed = *has_app && crash.is_some();
        prop_assert_eq!(next.solver, if failed { Solver::Failed } else { Solver::Idle });
        prop_assert_eq!(next.error.is_empty(), !failed);
        let violations = crash.as_ref().filter(|_| failed).map(|c| c.violations.clone());
        prop_assert_eq!(&next.violations, &violations.unwrap_or_default());
        prop_assert_eq!(next.frame, 0);
        prop_assert_eq!(&next.run_id, if failed { run_id } else { "" });
        prop_assert_eq!(next.run_start_frame, if failed { *run_start_frame } else { None });
        prop_assert_eq!(&next.run_parent_id, if failed { run_parent_id } else { "" });
        prop_assert!(!next.initialized);
        prop_assert_eq!(next.total_frames, *total_frames);
        if !has_app {
            prop_assert!(next.exemptions.is_empty());
        }
    }
    Ok(())
}

/// A solver that ends, either way, is idle or failed and no longer
/// initialized; a crash keeps its message and cause, and a built project
/// with data reports it as FAILED.
fn solver_end_is_uninitialized(
    _s: &ServerState,
    e: &Event,
    next: &ServerState,
    _effects: &[Effect],
) -> Result<(), TestCaseError> {
    match e {
        Event::SolverFinished { resumable } => {
            prop_assert_eq!(next.solver, Solver::Idle);
            prop_assert!(!next.initialized);
            prop_assert_eq!(next.resumable, *resumable);
        }
        Event::SolverCrashed { error, kind_tag, .. } => {
            prop_assert_eq!(next.solver, Solver::Failed);
            prop_assert!(!next.initialized);
            prop_assert_eq!(&next.error, error);
            prop_assert_eq!(&next.crash_kind, kind_tag);
            if next.build == Build::Built && next.data == Data::Uploaded {
                prop_assert_eq!(next.status_string(), "FAILED");
            }
        }
        _ => {}
    }
    Ok(())
}

fn holds_verdict(s: &ServerState) -> bool {
    s.build == Build::Failed && !s.error.is_empty()
}

/// A failed build's verdict stays until something replaces the build it
/// was about, and while it stays the status never offers a run.
fn failed_build_verdict_is_held(
    s: &ServerState,
    e: &Event,
    next: &ServerState,
    _effects: &[Effect],
) -> Result<(), TestCaseError> {
    if holds_verdict(next) {
        let status = next.status_string();
        prop_assert!(
            matches!(status, "NO_BUILD" | "NO_DATA" | "BUSY" | "SAVE_AND_QUIT"),
            "status {} while a failed build is held",
            status
        );
        if matches!(next.solver, Solver::Idle | Solver::Failed) && next.data == Data::Uploaded {
            prop_assert_eq!(status, "NO_BUILD");
        }
    }
    if !holds_verdict(s) {
        return Ok(());
    }
    let released = match e {
        Event::UploadLanded { .. }
        | Event::BuildCancelledEvent
        | Event::BuildCompleted { .. } => true,
        Event::DeleteRequested => delete_accepted(s),
        Event::BuildRequested { .. } => build_accepted(s),
        Event::ProjectSelected { name, .. } => switches(s, name),
        // Takes back the message it names, which a tick told over a verdict
        // since dismissed; no build's own message is ever withdrawn.
        Event::ErrorWithdrawn { error } => *error == s.error,
        // A crash of a run found running beside the failed build replaced
        // its message; these drop that crash's report. A Terminate also ends
        // the refusal over an ended run's exiting solver, which it stops.
        Event::TerminateRequested => !s.crash_kind.is_empty() || s.exiting_refusal,
        Event::SolverFinished { .. } | Event::ExternalSolverAdopted { .. } => {
            !s.crash_kind.is_empty()
        }
        _ => false,
    };
    if !released {
        prop_assert!(holds_verdict(next), "{:?} dropped a held build verdict", e);
    }
    Ok(())
}

/// The crash cause tag names the message beside it: it is never set
/// without a message, and an event that writes a message that is not a
/// solver crash leaves no tag.
fn crash_tag_names_its_message(
    _s: &ServerState,
    e: &Event,
    next: &ServerState,
    _effects: &[Effect],
) -> Result<(), TestCaseError> {
    if !next.crash_kind.is_empty() {
        prop_assert!(!next.error.is_empty(), "tag {:?} with no message", next.crash_kind);
    }
    if matches!(
        e,
        Event::BuildFailed { .. } | Event::GpuCheckFailed { .. } | Event::ErrorOccurred { .. }
    ) {
        prop_assert!(
            next.crash_kind.is_empty(),
            "{:?} kept the crash tag {:?} beside its own message",
            e,
            next.crash_kind
        );
    }
    Ok(())
}

/// The start frame the generated records name for launch `l<n>`: `n`.
fn start_of_launch(run_id: &str) -> Option<i32> {
    run_id.strip_prefix('l').and_then(|n| n.parse().ok())
}

/// The run that the run of the generated launch id `run_id` resumed from: as
/// its records name it, none for a run that started at frame 0 (or none).
fn parent_of_launch(run_id: &str) -> String {
    match start_of_launch(run_id) {
        Some(n) if n > 0 => format!("l{}", n - 1),
        _ => String::new(),
    }
}

/// The run's start frame, and the run it resumed from, are the ones its record
/// names, whatever the state went through: they are set and cleared with the
/// run's launch id, never apart.
fn start_frame_is_its_runs(
    _s: &ServerState,
    e: &Event,
    next: &ServerState,
    _effects: &[Effect],
) -> Result<(), TestCaseError> {
    prop_assert_eq!(
        next.run_start_frame,
        start_of_launch(&next.run_id),
        "after {:?} the state's start frame is not its run's ({:?})",
        e,
        next.run_id
    );
    prop_assert_eq!(
        &next.run_parent_id,
        &parent_of_launch(&next.run_id),
        "after {:?} the state's parent run is not its run's ({:?})",
        e,
        next.run_id
    );
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4000))]

    #[test]
    fn the_start_frame_is_always_its_runs(events in events()) {
        run(&events, start_frame_is_its_runs)?;
    }

    #[test]
    fn server_machine_holds_its_properties(events in events()) {
        run(&events, check_step)?;
    }

    #[test]
    fn every_effect_has_one_source(events in events()) {
        run(&events, effects_have_one_source)?;
    }

    #[test]
    fn selection_keeps_the_same_project_and_resets_another(events in events()) {
        run(&events, selection_keeps_or_resets)?;
    }

    #[test]
    fn an_ended_solver_is_uninitialized(events in events()) {
        run(&events, solver_end_is_uninitialized)?;
    }

    #[test]
    fn a_failed_build_keeps_its_verdict(events in events()) {
        run(&events, failed_build_verdict_is_held)?;
    }

    #[test]
    fn a_crash_tag_never_outlives_its_message(events in events()) {
        run(&events, crash_tag_names_its_message)?;
    }
}
