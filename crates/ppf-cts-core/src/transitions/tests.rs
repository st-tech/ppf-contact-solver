// File: crates/ppf-cts-core/src/transitions/tests.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Historically ported from the now-removed server/test_transitions.py
// (deleted in the Rust migration). Each former Python test function
// became one Rust `#[test]`, with the same fixtures and assertions.
// These Rust tests are now the sole source of truth for `transition()`
// behavior.

use super::transition;
use crate::effects::Effect;
use crate::events::{Event, ReconciledCrash};
use crate::state::{Build, Data, ServerState, Solver};

fn has_effect(effects: &[Effect], pred: impl Fn(&Effect) -> bool) -> bool {
    effects.iter().any(pred)
}

// ---------------------------------------------------------------------------
// Project selection

#[test]
fn new_project_no_data() {
    let s = ServerState::default();
    let (s2, _fx) = transition(
        s,
        Event::ProjectSelected {
            name: "test".into(),
            root: "/tmp/test".into(),
            has_data: false,
            has_param: false,
            has_app: false,
            is_resumable: false,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: String::new(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        },
    );
    assert_eq!(s2.name, "test");
    assert_eq!(s2.root, "/tmp/test");
    assert_eq!(s2.data, Data::Empty);
    assert_eq!(s2.build, Build::None);
}

#[test]
fn new_project_with_data() {
    let s = ServerState::default();
    let (s2, fx) = transition(
        s,
        Event::ProjectSelected {
            name: "test".into(),
            root: "/tmp/test".into(),
            has_data: true,
            has_param: true,
            has_app: false,
            is_resumable: false,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: String::new(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        },
    );
    assert_eq!(s2.data, Data::Uploaded);
    assert_eq!(s2.build, Build::None);
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoLoadApp { .. })));
}

#[test]
fn new_project_with_existing_app() {
    let s = ServerState::default();
    let (s2, fx) = transition(
        s,
        Event::ProjectSelected {
            name: "test".into(),
            root: "/tmp/test".into(),
            has_data: true,
            has_param: true,
            has_app: true,
            is_resumable: true,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: String::new(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        },
    );
    assert_eq!(s2.build, Build::Built);
    assert!(s2.resumable);
    assert!(!has_effect(&fx, |e| matches!(e, Effect::DoLoadApp { .. })));
}

#[test]
fn reconnect_after_crash_reconstructs_failed() {
    // A restarted server has no in-memory Solver::Failed; the crash read back
    // from status.cbor must rebuild it so the status reads FAILED, and
    // with checkpoints present (is_resumable) the addon shows
    // "Failed (Resumable)" instead of a bare "Resumable".
    let s = ServerState::default();
    let (s2, _) = transition(
        s,
        Event::ProjectSelected {
            name: "test".into(),
            root: "/tmp/test".into(),
            has_data: true,
            has_param: true,
            has_app: true,
            is_resumable: true,
            crash: Some(ReconciledCrash {
                kind_tag: "ccd".into(),
                rendered: "Continuous collision detection failed: toi collapsed".into(),
                violations: vec![],
            }),
            run_id: "l1".into(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: String::new(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        },
    );
    assert_eq!(s2.build, Build::Built);
    assert_eq!(s2.solver, Solver::Failed);
    assert!(s2.resumable);
    assert_eq!(s2.status_string(), "FAILED");
    // The reason survives the reconnect with the fact. Reporting only that a
    // run failed would leave the user with less after restarting Blender than
    // they had while the run was live.
    assert_eq!(s2.crash_kind, "ccd");
    assert_eq!(
        s2.error,
        "Continuous collision detection failed: toi collapsed"
    );    // The record it was rebuilt from is no news to the state.
    assert_eq!(s2.run_id, "l1");
}

#[test]
fn reconnect_crash_without_build_stays_idle() {
    // No app build on disk: status_string masks solver behind NO_BUILD and
    // a crash can't resume, so don't reconstruct Failed.
    let s = ServerState::default();
    let (s2, _) = transition(
        s,
        Event::ProjectSelected {
            name: "test".into(),
            root: "/tmp/test".into(),
            has_data: true,
            has_param: true,
            has_app: false,
            is_resumable: false,
            crash: Some(ReconciledCrash {
                kind_tag: "ccd".into(),
                rendered: "Continuous collision detection failed: toi collapsed".into(),
                violations: vec![],
            }),
            run_id: "l1".into(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: String::new(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        },
    );
    assert_eq!(s2.solver, Solver::Idle);
    // Not rebuilt, so the record is news to the state at rest.
    assert_eq!(s2.run_id, "");
}

#[test]
fn same_project_refreshes_data() {
    let s = ServerState {
        name: "test".into(),
        root: "/tmp/test".into(),
        data: Data::Empty,
        build: Build::Built,
        solver: Solver::Running,
        frame: 10,
        ..Default::default()
    };
    let (s2, _fx) = transition(
        s,
        Event::ProjectSelected {
            name: "test".into(),
            root: "/tmp/test".into(),
            has_data: true,
            has_param: true,
            has_app: false,
            is_resumable: false,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: String::new(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        },
    );
    assert_eq!(s2.data, Data::Uploaded);
    assert_eq!(s2.solver, Solver::Running);
    assert_eq!(s2.frame, 10);
}

#[test]
fn project_selected_stamps_upload_id() {
    let (s2, _) = transition(
        ServerState::default(),
        Event::ProjectSelected {
            name: "p".into(),
            root: "/tmp/p".into(),
            has_data: true,
            has_param: true,
            has_app: false,
            is_resumable: false,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: "abc123".into(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        },
    );
    assert_eq!(s2.upload_id, "abc123");
}

#[test]
fn same_project_refreshes_upload_id() {
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        data: Data::Uploaded,
        upload_id: "old".into(),
        ..Default::default()
    };
    let (s2, _) = transition(
        s,
        Event::ProjectSelected {
            name: "p".into(),
            root: "/tmp/p".into(),
            has_data: true,
            has_param: true,
            has_app: false,
            is_resumable: false,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: "new".into(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        },
    );
    assert_eq!(s2.upload_id, "new");
}

// ---------------------------------------------------------------------------
// Upload landing

#[test]
fn upload_stamps_id_and_marks_uploaded() {
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::upload_landed("xyz"));
    assert_eq!(s2.upload_id, "xyz");
    assert_eq!(s2.data, Data::Uploaded);
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoLog { .. })));
}

#[test]
fn partial_upload_keeps_data_empty() {
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        ..Default::default()
    };
    let (s2, _) = transition(
        s,
        Event::UploadLanded {
            upload_id: "xyz".into(),
            data_hash: String::new(),
            param_hash: String::new(),
            has_data: true,
            has_param: false,
        },
    );
    assert_eq!(s2.upload_id, "xyz");
    assert_eq!(s2.data, Data::Empty);
}

#[test]
fn upload_invalidates_built_state() {
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        data: Data::Uploaded,
        build: Build::Built,
        upload_id: "old".into(),
        resumable: true,
        ..Default::default()
    };
    let (s2, _) = transition(s, Event::upload_landed("new"));
    assert_eq!(s2.upload_id, "new");
    assert_eq!(s2.build, Build::None);
    assert!(!s2.resumable);
}

#[test]
fn upload_drops_the_verdict_of_the_build_it_invalidates() {
    // A refused build leaves `Build::Failed` and its error. The next upload
    // replaces the payload that error was about, and the response carrying
    // the new payload's hashes must not carry the old error beside them: the
    // status is "NO_BUILD" for a failed build and for an unrequested one
    // alike, so the error is all a client has to tell them apart.
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        data: Data::Uploaded,
        build: Build::Failed,
        upload_id: "old".into(),
        error: "ValueError: the previous payload was refused".into(),
        crash_kind: "linear_solve".into(),
        violations: vec!["two triangles of the previous payload".into()],
        ..Default::default()
    };
    assert_eq!(s.status_string(), "NO_BUILD");
    let (s2, _) = transition(s, Event::upload_landed("new"));
    assert_eq!(s2.upload_id, "new");
    assert_eq!(s2.build, Build::None);
    assert_eq!(s2.status_string(), "NO_BUILD");
    assert!(s2.error.is_empty(), "the old error outlived its payload: {}", s2.error);
    assert!(s2.crash_kind.is_empty());
    // The violations are positions in the replaced payload's geometry. A
    // client draws what a response carries, so left here they are drawn
    // over the new payload until its build ends.
    assert!(
        s2.violations.is_empty(),
        "the old violations outlived their payload: {:?}",
        s2.violations
    );
}

#[test]
fn a_build_request_drops_the_previous_verdict_violations() {
    // Building again on the same payload: the error is cleared when the
    // build starts, and the violations reported with it go the same way.
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        data: Data::Uploaded,
        build: Build::Failed,
        upload_id: "same".into(),
        error: "ValueError: refused".into(),
        violations: vec!["two triangles".into()],
        ..Default::default()
    };
    let (s2, _) = transition(
        s,
        Event::BuildRequested {
            preserve_output: false,
        },
    );
    assert_eq!(s2.build, Build::Building);
    assert!(s2.error.is_empty());
    assert!(s2.violations.is_empty());
}

#[test]
fn a_run_request_drops_the_crashed_runs_violations() {
    // A run crashed over intersections. Starting or resuming clears the
    // crash's error, and the violations reported with it go the same way:
    // a client draws whatever a response carries, so the crashed run's
    // markers would stay over the new run.
    let crashed = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        data: Data::Uploaded,
        build: Build::Built,
        solver: Solver::Failed,
        resumable: true,
        error: "the run's failure".into(),
        crash_kind: "intersection".into(),
        violations: vec!["two triangles".into()],
        ..Default::default()
    };
    for event in [
        Event::StartRequested,
        Event::ResumeRequested { from_frame: None, latest_saved: 4, frame_saved: true },
    ] {
        let (s2, _) = transition(crashed.clone(), event.clone());
        assert_eq!(s2.solver, Solver::Running, "{event:?}");
        assert!(s2.error.is_empty(), "{event:?}");
        assert!(s2.violations.is_empty(), "{event:?} kept {:?}", s2.violations);
    }
}

#[test]
fn a_later_verdict_or_adoption_drops_an_earlier_crash() {
    // A run crashed over intersections. A Terminate, a run's end, a run
    // found running and a build's failure each say what the server does now:
    // the crash's message, its tag and its markers are no longer news, and a
    // client would draw them beside a live or ended run they do not belong to.
    let crashed = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        data: Data::Uploaded,
        build: Build::Built,
        solver: Solver::Failed,
        error: "the run's failure".into(),
        crash_kind: "intersection".into(),
        violations: vec!["two triangles".into()],
        ..Default::default()
    };
    let at_rest = ServerState { solver: Solver::Idle, ..crashed.clone() };
    let crashed_unbuilt = ServerState { build: Build::Failed, ..crashed.clone() };
    for (from, event) in [
        (&crashed, Event::TerminateRequested),
        (&crashed, Event::SolverFinished { resumable: false }),
        (&at_rest, Event::SolverFinished { resumable: true }),
        (&at_rest, Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true }),
        (&crashed, Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true }),
        (&crashed, Event::BuildFailed { error: "refused".into(), violations: vec![], exiting_run: false }),
        // Found running beside a build that failed: the build keeps its own
        // state, the crash's report goes all the same.
        (&crashed_unbuilt, Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: false }),
    ] {
        let (s2, _) = transition(from.clone(), event.clone());
        assert!(s2.crash_kind.is_empty(), "{event:?} kept {:?}", s2.crash_kind);
        assert!(s2.violations.is_empty(), "{event:?} kept {:?}", s2.violations);
        assert_ne!(s2.error, "the run's failure", "{event:?}");
    }
    // A launch that started nothing ends with its own error, then the run's
    // end: that error is the launch's, not an earlier crash's, and stays.
    let launching = ServerState {
        solver: Solver::Running,
        error: "solver run script not found".into(),
        crash_kind: String::new(),
        violations: vec![],
        ..crashed
    };
    let (s2, _) = transition(launching, Event::SolverFinished { resumable: false });
    assert_eq!(s2.error, "solver run script not found");
}

// ---------------------------------------------------------------------------
// Build

#[test]
fn build_from_uploaded() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::None,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::BuildRequested { preserve_output: false });
    assert_eq!(s2.build, Build::Building);
    assert_eq!(s2.build_progress, 0.0);
    assert_eq!(s2.error, "");
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoSpawnBuild { .. })));
}

#[test]
fn build_forwards_preserve_output() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::None,
        ..Default::default()
    };
    let (_s2, fx) = transition(s, Event::BuildRequested { preserve_output: true });
    let preserve = fx.iter().find_map(|e| match e {
        Effect::DoSpawnBuild { preserve_output } => Some(*preserve_output),
        _ => None,
    });
    assert_eq!(preserve, Some(true));
}

#[test]
fn build_rejected_no_data() {
    let s = ServerState {
        data: Data::Empty,
        ..Default::default()
    };
    let (s2, fx) = transition(s.clone(), Event::BuildRequested { preserve_output: false });
    assert_eq!(s2, s);
    assert!(fx.is_empty());
}

#[test]
fn build_rejected_already_building() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Building,
        ..Default::default()
    };
    let (s2, fx) = transition(s.clone(), Event::BuildRequested { preserve_output: false });
    assert_eq!(s2, s);
    assert!(fx.is_empty());
}

#[test]
fn build_progress() {
    let s = ServerState {
        build: Build::Building,
        build_progress: 0.1,
        ..Default::default()
    };
    let (s2, _) = transition(
        s,
        Event::BuildProgress {
            progress: 0.5,
            info: "Encoding meshes...".into(),
        },
    );
    assert_eq!(s2.build_progress, 0.5);
    assert_eq!(s2.build_info, "Encoding meshes...");
}

#[test]
fn build_completed() {
    let s = ServerState {
        build: Build::Building,
        build_progress: 0.9,
        root: "/tmp/test".into(),
        error: "no run of this project to save and quit".into(),
        ..Default::default()
    };
    let (s2, _) = transition(s, Event::BuildCompleted { exemptions: vec![] });
    assert_eq!(s2.build, Build::Built);
    assert_eq!(s2.build_progress, 1.0);
    assert!(!s2.resumable);
    assert_eq!(s2.error, "");
}

#[test]
fn build_failed() {
    let s = ServerState {
        build: Build::Building,
        ..Default::default()
    };
    let (s2, _) = transition(
        s,
        Event::BuildFailed {
            error: "decode error".into(),
            violations: vec![],
            exiting_run: false,
        },
    );
    assert_eq!(s2.build, Build::Failed);
    assert_eq!(s2.error, "decode error");
}

#[test]
fn gpu_check_failed() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Building,
        ..Default::default()
    };
    let (s2, _) = transition(
        s,
        Event::GpuCheckFailed {
            error: "No CUDA device".into(),
        },
    );
    assert_eq!(s2.build, Build::Failed);
    assert_eq!(s2.error, "No CUDA device");
}

#[test]
fn rebuild_after_built() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Built,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::BuildRequested { preserve_output: false });
    assert_eq!(s2.build, Build::Building);
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoSpawnBuild { .. })));
}

// ---------------------------------------------------------------------------
// Solver operations

#[test]
fn start() {
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Idle,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::StartRequested);
    assert_eq!(s2.solver, Solver::Running);
    assert_eq!(s2.frame, 0);
    assert_eq!(s2.error, "");
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoLaunchSolver { .. })));
}

#[test]
fn start_rejected_not_built() {
    let s = ServerState {
        build: Build::None,
        solver: Solver::Idle,
        ..Default::default()
    };
    let (s2, _) = transition(s.clone(), Event::StartRequested);
    assert_eq!(s2, s);
}

#[test]
fn start_rejected_already_running() {
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Running,
        ..Default::default()
    };
    let (s2, _) = transition(s.clone(), Event::StartRequested);
    assert_eq!(s2, s);
}

#[test]
fn resume() {
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Idle,
        resumable: true,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::ResumeRequested { from_frame: None, latest_saved: 6, frame_saved: true });
    assert_eq!(s2.solver, Solver::Running);
    let launch = fx.iter().find_map(|e| match e {
        Effect::DoLaunchSolver { resume_from } => Some(*resume_from),
        _ => None,
    });
    // The latest checkpoint at the request, resolved there.
    assert_eq!(launch, Some(Some(6)));
}

#[test]
fn resume_from_specific_frame() {
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Idle,
        resumable: true,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::ResumeRequested { from_frame: Some(80), latest_saved: 90, frame_saved: true });
    assert_eq!(s2.solver, Solver::Running);
    let launch = fx.iter().find_map(|e| match e {
        Effect::DoLaunchSolver { resume_from } => Some(*resume_from),
        _ => None,
    });
    assert_eq!(launch, Some(Some(80)));
}

// A run reached frame 9 with checkpoints up to 7. The resumed run discards
// every frame past the one it resumes from, so the state names that frame:
// the one asked for, or the latest checkpoint for none (as a negative load
// is read). A frame past the latest checkpoint has none to load.
#[test]
fn resume_names_the_frame_it_resumes_from() {
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Idle,
        resumable: true,
        frame: 9,
        ..Default::default()
    };
    for (from_frame, resumed_from) in [(Some(3), 3), (None, 7), (Some(-1), 7), (Some(0), 0), (Some(8), 7)] {
        let (s2, fx) =
            transition(s.clone(), Event::ResumeRequested { from_frame, latest_saved: 7, frame_saved: true });
        assert_eq!(s2.frame, resumed_from, "{from_frame:?}");
        // And the launch loads that frame, not the latest checkpoint or the
        // frame asked for as read at the launch: a run started outside may
        // save a later one in between, and the run would then load past the
        // frame the state names.
        assert!(
            fx.contains(&Effect::DoLaunchSolver { resume_from: Some(resumed_from) }),
            "{from_frame:?}: {fx:?}"
        );
    }
}

// A run saved and quit before its first step leaves one checkpoint, at frame
// 0: a Resume over it is taken up, names frame 0 and loads it.
#[test]
fn a_resume_over_only_a_frame_zero_checkpoint_loads_it() {
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Idle,
        resumable: true,
        ..Default::default()
    };
    for from_frame in [None, Some(0), Some(5)] {
        let (s2, fx) = transition(s.clone(), Event::ResumeRequested { from_frame, latest_saved: 0, frame_saved: true });
        assert_eq!((s2.solver, s2.frame), (Solver::Running, 0), "{from_frame:?}");
        assert!(fx.contains(&Effect::DoLaunchSolver { resume_from: Some(0) }), "{from_frame:?}: {fx:?}");
    }
}

// With no checkpoint on disk at the request there is nothing to resume
// from: the Resume is refused and says so, rather than launched to load
// whatever checkpoint the launch finds.
#[test]
fn a_resume_over_no_checkpoint_is_refused() {
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Idle,
        resumable: true,
        ..Default::default()
    };
    for from_frame in [None, Some(3)] {
        let (s2, fx) = transition(s.clone(), Event::ResumeRequested { from_frame, latest_saved: -1, frame_saved: true });
        assert_eq!(s2, s);
        assert!(
            matches!(fx.as_slice(), [Effect::DoRefuseLaunch { reason }] if reason.contains("no saved state")),
            "{fx:?}"
        );
    }
}

// A frame between two checkpoints has none to load: refused, and saying so,
// where it was launched and the solver failed to read it (a crash).
#[test]
fn resume_from_a_frame_without_checkpoint_is_refused() {
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Idle,
        resumable: true,
        ..Default::default()
    };
    let (s2, fx) = transition(
        s.clone(),
        Event::ResumeRequested { from_frame: Some(7), latest_saved: 10, frame_saved: false },
    );
    assert_eq!(s2, s);
    match fx.as_slice() {
        [Effect::DoRefuseLaunch { reason }] => {
            assert!(reason.contains("frame 7 has no saved state"), "{reason}")
        }
        other => panic!("{other:?}"),
    }
    let (s3, fx) = transition(
        s,
        Event::ResumeRequested { from_frame: Some(10), latest_saved: 10, frame_saved: true },
    );
    assert_eq!(s3.frame, 10);
    assert!(fx.contains(&Effect::DoLaunchSolver { resume_from: Some(10) }), "{fx:?}");
}

#[test]
fn resume_after_failed_simulation() {
    // A crash sets solver=Failed but leaves the checkpoints on disk, so
    // the user must still be able to resume from a saved state.
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Failed,
        resumable: true,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::ResumeRequested { from_frame: Some(20), latest_saved: 30, frame_saved: true });
    assert_eq!(s2.solver, Solver::Running);
    let launch = fx.iter().find_map(|e| match e {
        Effect::DoLaunchSolver { resume_from } => Some(*resume_from),
        _ => None,
    });
    assert_eq!(launch, Some(Some(20)));
}

#[test]
fn resume_rejected_not_resumable() {
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Idle,
        resumable: false,
        ..Default::default()
    };
    let (s2, _) = transition(s.clone(), Event::ResumeRequested { from_frame: None, latest_saved: 0, frame_saved: true });
    assert_eq!(s2, s);
}

// Ending the other solvers leaves the selected project's run running: the
// state does not move and the kill names the root whose solver it spares.
#[test]
fn killing_other_solvers_spares_the_selected_run() {
    let s = ServerState {
        name: "p".into(),
        root: "/data/p".into(),
        solver: Solver::Running,
        frame: 3,
        ..Default::default()
    };
    let (s2, fx) = transition(s.clone(), Event::KillOtherSolversRequested);
    assert_eq!(s2, s);
    assert_eq!(fx[0], Effect::DoKillOtherSolvers { root: "/data/p".into() });
    assert!(!has_effect(&fx, |e| matches!(e, Effect::DoKillSolver { .. })));
}

#[test]
fn terminate() {
    let s = ServerState {
        solver: Solver::Running,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::TerminateRequested);
    assert_eq!(s2.solver, Solver::Idle);
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoKillSolver { .. })));
}

#[test]
fn terminate_while_saving() {
    let s = ServerState {
        solver: Solver::Saving,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::TerminateRequested);
    assert_eq!(s2.solver, Solver::Idle);
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoKillSolver { .. })));
}

#[test]
fn terminate_idle_still_fires() {
    let s = ServerState {
        solver: Solver::Idle,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::TerminateRequested);
    assert_eq!(s2.solver, Solver::Idle);
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoKillSolver { .. })));
}

#[test]
fn save_and_quit() {
    let s = ServerState {
        solver: Solver::Running,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::SaveAndQuitRequested);
    assert_eq!(s2.solver, Solver::Saving);
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoRequestSaveAndQuit { .. })));
}

// The request still goes out (a solver started outside may be running and
// not adopted yet), but an idle server stays idle: Saving with no solver
// behind it is a run the monitor then reports as a launch that crashed.
#[test]
fn save_and_quit_idle_still_fires() {
    let s = ServerState {
        solver: Solver::Idle,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::SaveAndQuitRequested);
    assert_eq!(s2.solver, Solver::Idle);
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoRequestSaveAndQuit { .. })));
}

#[test]
fn save_and_quit_after_a_crash_keeps_the_failure() {
    let s = ServerState {
        solver: Solver::Failed,
        error: "crashed".into(),
        ..Default::default()
    };
    let (s2, _) = transition(s, Event::SaveAndQuitRequested);
    assert_eq!(s2.solver, Solver::Failed);
}

fn built(name: &str) -> ServerState {
    ServerState {
        name: name.into(),
        root: format!("/r/{name}"),
        data: Data::Uploaded,
        build: Build::Built,
        ..Default::default()
    }
}

fn select_project(name: &str) -> Event {
    Event::ProjectSelected {
        name: name.into(),
        root: format!("/r/{name}"),
        has_data: true,
        has_param: true,
        has_app: true,
        is_resumable: false,
        crash: None,
        run_id: String::new(),
        run_start_frame: None,
        run_parent_id: String::new(),
        upload_id: String::new(),
        data_hash: String::new(),
        param_hash: String::new(),
        total_frames: 0,
        exemptions: vec![],
    }
}

// A build clears the run's status record and rewrites the app it runs.
#[test]
fn build_refused_during_a_run() {
    for solver in [Solver::Running, Solver::Saving] {
        let s = ServerState { solver, ..built("p") };
        let (s2, fx) = transition(s.clone(), Event::BuildRequested { preserve_output: false });
        assert_eq!(s2, s);
        assert!(fx.is_empty());
    }
}

// The worker would write into the deleted root, and its verdict would land on
// the fresh state as a Built project with no data.
#[test]
fn delete_refused_during_a_build() {
    let s = ServerState { build: Build::Building, ..built("p") };
    let (s2, fx) = transition(s.clone(), Event::DeleteRequested);
    assert_eq!(s2, s);
    assert!(fx.is_empty());
}

// The server tracks one project: moving off a busy one would forget the build
// worker or solver that goes on running.
#[test]
fn another_project_is_refused_while_busy() {
    for busy in [
        ServerState { build: Build::Building, ..built("p") },
        ServerState { solver: Solver::Running, ..built("p") },
        ServerState { solver: Solver::Saving, ..built("p") },
    ] {
        let (s2, fx) = transition(busy.clone(), select_project("q"));
        assert_eq!(s2, busy);
        assert!(fx.is_empty());
    }
    let (s2, _) = transition(built("p"), select_project("q"));
    assert_eq!(s2.name, "q");
}

// ---------------------------------------------------------------------------
// Solver monitor events

#[test]
fn frame_update() {
    let s = ServerState {
        solver: Solver::Running,
        frame: 5,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::SolverFrameUpdated { frame: 6, run_id: "l1".into(), run_start_frame: Some(0), run_parent_id: String::new() });
    assert_eq!(s2.frame, 6);
    assert_eq!(s2.run_id, "l1");
    assert!(fx.is_empty());
}

#[test]
fn solver_finished() {
    let s = ServerState {
        solver: Solver::Running,
        frame: 100,
        initialized: true,
        ..Default::default()
    };
    let (s2, _) = transition(s, Event::SolverFinished { resumable: true });
    assert_eq!(s2.solver, Solver::Idle);
    assert!(s2.resumable);
    assert!(!s2.initialized, "finished resets initialized");
}

// A launch goes through three stages the client can tell apart: the program
// loads (neither flag), sets the scene up (loaded), then steps frames
// (initialized, which implies loaded).
#[test]
fn a_launch_loads_then_initializes() {
    let built = ServerState {
        data: Data::Uploaded,
        build: Build::Built,
        loaded: true,
        initialized: true,
        ..Default::default()
    };
    let (s, _) = transition(built, Event::StartRequested);
    assert!(!s.loaded && !s.initialized, "a start is loading the program");
    let (s, fx) = transition(s, Event::SolverLoaded);
    assert!(s.loaded && !s.initialized && fx.is_empty());
    let (s, _) = transition(s, Event::SolverInitialized);
    assert!(s.loaded && s.initialized);
    let (s, _) = transition(s, Event::SolverFinished { resumable: false });
    assert!(!s.loaded && !s.initialized, "an ended run is neither");

    // A solver seen past initialize() first (a coarse poll) has loaded too.
    let running = ServerState { solver: Solver::Running, ..Default::default() };
    let (s, _) = transition(running, Event::SolverInitialized);
    assert!(s.loaded && s.initialized);
}

// The monitor's report of a run that a Terminate has already ended leaves
// the server at rest as it is.
#[test]
fn a_late_report_does_not_mark_a_server_at_rest() {
    let idle = ServerState::default();
    for e in [Event::SolverLoaded, Event::SolverInitialized] {
        let (s, fx) = transition(idle.clone(), e);
        assert_eq!(s, idle);
        assert!(fx.is_empty());
    }
}

// An adopted solver is running, so it is past loading.
#[test]
fn an_adopted_solver_has_loaded() {
    let (s, _) = transition(
        ServerState::default(),
        Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true },
    );
    assert!(s.loaded && !s.initialized);
}

#[test]
fn solver_initialized_flips_flag() {
    let s = ServerState {
        solver: Solver::Running,
        frame: 0,
        initialized: false,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::SolverInitialized);
    assert!(s2.initialized, "SolverInitialized must set the flag");
    assert_eq!(s2.solver, Solver::Running, "solver state stays Running");
    assert_eq!(s2.frame, 0, "frame counter is independent of initialized");
    assert!(fx.is_empty(), "no side effects from the init signal");
}

#[test]
fn start_resets_initialized() {
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Idle,
        initialized: true,
        frame: 9,
        ..Default::default()
    };
    let (s2, _) = transition(s, Event::StartRequested);
    assert_eq!(s2.solver, Solver::Running);
    assert_eq!(s2.frame, 0);
    assert!(!s2.initialized, "start clears the prior run's initialized flag");
}

#[test]
fn resume_resets_initialized() {
    let s = ServerState {
        build: Build::Built,
        solver: Solver::Idle,
        resumable: true,
        initialized: true,
        ..Default::default()
    };
    let (s2, _) = transition(s, Event::ResumeRequested { from_frame: None, latest_saved: 2, frame_saved: true });
    assert_eq!(s2.solver, Solver::Running);
    assert!(!s2.initialized, "resume clears the prior run's initialized flag");
}

#[test]
fn terminate_resets_initialized() {
    let s = ServerState {
        solver: Solver::Running,
        initialized: true,
        ..Default::default()
    };
    let (s2, _) = transition(s, Event::TerminateRequested);
    assert_eq!(s2.solver, Solver::Idle);
    assert!(!s2.initialized);
}

#[test]
fn solver_finished_not_resumable() {
    let s = ServerState {
        solver: Solver::Running,
        ..Default::default()
    };
    let (s2, _) = transition(s, Event::SolverFinished { resumable: false });
    assert_eq!(s2.solver, Solver::Idle);
    assert!(!s2.resumable);
}

#[test]
fn solver_crashed() {
    let s = ServerState {
        solver: Solver::Running,
        frame: 50,
        ..Default::default()
    };
    let (s2, _) = transition(
        s,
        Event::SolverCrashed {
            error: "Segfault".into(),
            kind_tag: "killed_by_signal".into(),
            violations: vec![],
        },
    );
    assert_eq!(s2.solver, Solver::Failed);
    assert_eq!(s2.error, "Segfault");
    assert_eq!(s2.crash_kind, "killed_by_signal");
}

#[test]
fn solver_saving_event() {
    let s = ServerState {
        solver: Solver::Running,
        ..Default::default()
    };
    let (s2, _) = transition(s, Event::SolverSaving);
    assert_eq!(s2.solver, Solver::Saving);
}

#[test]
fn save_finished() {
    let s = ServerState {
        solver: Solver::Saving,
        ..Default::default()
    };
    let (s2, _) = transition(s, Event::SolverFinished { resumable: true });
    assert_eq!(s2.solver, Solver::Idle);
    assert!(s2.resumable);
}

// ---------------------------------------------------------------------------
// Delete

#[test]
fn delete() {
    let s = ServerState {
        name: "test".into(),
        root: "/tmp/test".into(),
        data: Data::Uploaded,
        build: Build::Built,
        solver: Solver::Idle,
        frame: 50,
        ..Default::default()
    };
    let (s2, fx) = transition(s, Event::DeleteRequested);
    assert_eq!(s2.data, Data::Empty);
    assert_eq!(s2.build, Build::None);
    assert_eq!(s2.solver, Solver::Idle);
    assert_eq!(s2.frame, 0);
    assert_eq!(s2.name, "test");
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoKillSolver { .. })));
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoDeleteProjectData { .. })));
}

#[test]
fn delete_no_root() {
    let s = ServerState {
        name: "test".into(),
        root: String::new(),
        ..Default::default()
    };
    let (s2, _) = transition(s.clone(), Event::DeleteRequested);
    assert_eq!(s2, s);
}

// ---------------------------------------------------------------------------
// Status string

#[test]
fn status_no_data() {
    assert_eq!(ServerState::default().status_string(), "NO_DATA");
}

#[test]
fn status_no_build() {
    let s = ServerState {
        data: Data::Uploaded,
        ..Default::default()
    };
    assert_eq!(s.status_string(), "NO_BUILD");
}

#[test]
fn status_building() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Building,
        ..Default::default()
    };
    assert_eq!(s.status_string(), "BUILDING");
}

#[test]
fn status_ready() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Built,
        ..Default::default()
    };
    assert_eq!(s.status_string(), "READY");
}

#[test]
fn status_resumable() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Built,
        resumable: true,
        ..Default::default()
    };
    assert_eq!(s.status_string(), "RESUMABLE");
}

#[test]
fn status_busy() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Built,
        solver: Solver::Running,
        ..Default::default()
    };
    assert_eq!(s.status_string(), "BUSY");
}

#[test]
fn status_saving() {
    let s = ServerState {
        solver: Solver::Saving,
        ..Default::default()
    };
    assert_eq!(s.status_string(), "SAVE_AND_QUIT");
}

#[test]
fn status_failed_solver() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Built,
        solver: Solver::Failed,
        ..Default::default()
    };
    assert_eq!(s.status_string(), "FAILED");
}

#[test]
fn status_failed_build_with_error_routes_no_build() {
    // Mirrors `test_failed_build` from the Python suite. Even with an
    // error stamped, Build::Failed maps to NO_BUILD because the
    // status check considers Build::Failed equivalent to "no
    // successful build" before the error string.
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Failed,
        error: "decoding failed".into(),
        ..Default::default()
    };
    assert_eq!(s.status_string(), "NO_BUILD");
}

#[test]
fn status_built_with_error_returns_failed() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Built,
        error: "oops".into(),
        ..Default::default()
    };
    assert_eq!(s.status_string(), "FAILED");
}

#[test]
fn status_build_failed_alone() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Failed,
        ..Default::default()
    };
    assert_eq!(s.status_string(), "NO_BUILD");
}

// ---------------------------------------------------------------------------
// Generic error

#[test]
fn error_event() {
    let s = ServerState::default();
    let (s2, fx) = transition(
        s,
        Event::ErrorOccurred {
            error: "something broke".into(),
        },
    );
    assert_eq!(s2.error, "something broke");
    assert!(has_effect(&fx, |e| matches!(e, Effect::DoLog { .. })));
}

// ---------------------------------------------------------------------------
// External solver adoption (monitor-driven)

#[test]
fn external_solver_adopt_promotes_to_running() {
    // Engine is otherwise idle but the monitor saw a live ppf-contact
    // process under our project root (e.g. JupyterLab launched it
    // outside the effect pipeline). With pickles on disk, data + build
    // also advance so the response builder reads BUSY rather than
    // NO_DATA / NO_BUILD.
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        ..ServerState::default()
    };
    let (s2, _) = transition(
        s,
        Event::ExternalSolverAdopted {
            has_data_on_disk: true,
            has_app_on_disk: true,
        },
    );
    assert_eq!(s2.solver, Solver::Running);
    assert_eq!(s2.data, Data::Uploaded);
    assert_eq!(s2.build, Build::Built);
}

// A run crashed, and a notebook resumed the project from its last
// checkpoint. That run is a new one: it is followed, and the crash's report
// goes, as it does when a run is found running beside a server at rest.
#[test]
fn external_solver_adopt_follows_a_run_started_after_a_crash() {
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        data: Data::Uploaded,
        build: Build::Built,
        solver: Solver::Failed,
        frame: 7,
        error: "the run's failure".into(),
        crash_kind: "intersection".into(),
        violations: vec!["two triangles".into()],
        ..ServerState::default()
    };
    let (s2, _) = transition(
        s,
        Event::ExternalSolverAdopted {
            has_data_on_disk: true,
            has_app_on_disk: true,
        },
    );
    assert_eq!((s2.solver, s2.build), (Solver::Running, Build::Built));
    assert!(s2.error.is_empty() && s2.crash_kind.is_empty() && s2.violations.is_empty(), "{s2:?}");
    assert_eq!(s2.status_string(), "BUSY");
}

#[test]
fn external_solver_adopt_without_pickles_keeps_data_state() {
    // Pickles missing on disk: still promote solver to Running so the
    // monitor's frame / finish / crash branches run, but leave data /
    // build alone.
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        ..ServerState::default()
    };
    let (s2, _) = transition(
        s,
        Event::ExternalSolverAdopted {
            has_data_on_disk: false,
            has_app_on_disk: false,
        },
    );
    assert_eq!(s2.solver, Solver::Running);
    assert_eq!(s2.data, Data::Empty);
    assert_eq!(s2.build, Build::None);
}

// An upload replaced the payload of an earlier build, and a run of that
// build's session, started outside the server, is adopted. The payload is the
// new one, so the data advances; the session is the earlier build's, so the
// build does not: reported Built, it would be the new upload's build, and a
// Start from a client whose hashes match would run the earlier scene.
#[test]
fn external_solver_adopt_without_the_build_marker_keeps_the_build() {
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        ..ServerState::default()
    };
    let (s, _) = transition(s, Event::upload_landed("u2"));
    let (s, _) = transition(
        s,
        Event::ExternalSolverAdopted {
            has_data_on_disk: true,
            has_app_on_disk: false,
        },
    );
    assert_eq!((s.solver, s.data, s.build), (Solver::Running, Data::Uploaded, Build::None));
}

#[test]
fn external_solver_adopt_skipped_while_building() {
    // Don't ride over a live build. The build worker subprocess can
    // briefly look like a busy ppf-contact descendant on some
    // platforms; the guard keeps Build::Building intact.
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        build: Build::Building,
        ..ServerState::default()
    };
    let (s2, fx) = transition(
        s,
        Event::ExternalSolverAdopted {
            has_data_on_disk: true,
            has_app_on_disk: true,
        },
    );
    assert_eq!(s2.solver, Solver::Idle);
    assert_eq!(s2.build, Build::Building);
    assert!(fx.is_empty(), "guarded transition emits no effects");
}

#[test]
fn external_solver_adopt_skipped_when_solver_already_running() {
    // The engine already tracks a launch (our own DoLaunchSolver, or a
    // prior adoption). Re-adopting would double-fire the DoLog effect.
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        solver: Solver::Running,
        ..ServerState::default()
    };
    let (s2, fx) = transition(
        s,
        Event::ExternalSolverAdopted {
            has_data_on_disk: true,
            has_app_on_disk: true,
        },
    );
    assert_eq!(s2.solver, Solver::Running);
    assert!(fx.is_empty());
}

// ---------------------------------------------------------------------------
// ProjectSelected.total_frames rehydration (regression coverage for the
// progress-bar-stuck-at-0-after-reconnect bug).
//
// BuildMetadata is normally the only event that sets state.total_frames,
// and it only fires during a fresh build. So a re-select of a
// previously-built project (typically the connect probe routing
// through __probe__ then back to the real project, or a server restart
// against an existing project on disk) used to leave total_frames at
// 0, which made response::shape::insert_progress skip the progress
// field for the rest of the session. The reconcile_project_from_disk
// path on the server now reads "Total Frames" from scene_info.json
// and passes it through ProjectSelected so the transition layer can
// restore the value without a rebuild.

#[test]
fn project_selected_carries_total_frames_for_new_project() {
    // Different-project branch: the disk-derived total_frames flows
    // straight through. Previously this branch hard-coded
    // total_frames: 0 and the only way to recover was BuildMetadata
    // -- which never fires when the project already has app_state.pickle.
    let (s2, _) = transition(
        ServerState::default(),
        Event::ProjectSelected {
            name: "p".into(),
            root: "/tmp/p".into(),
            has_data: true,
            has_param: true,
            has_app: true,
            is_resumable: true,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: String::new(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 89,
            exemptions: vec![],
        },
    );
    assert_eq!(s2.total_frames, 89);
    assert_eq!(s2.build, Build::Built);
}

#[test]
fn project_selected_same_project_rehydrates_total_frames_when_lost() {
    // Same-project branch: the in-memory state lost total_frames
    // (typically: server restart -> first connect TCMD lands the
    // project name back on the wire -> reconcile_project_from_disk
    // re-derives total_frames from scene_info.json). The transition
    // must adopt the disk-derived value so the progress field
    // resumes flowing on the next sim run.
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        data: Data::Uploaded,
        build: Build::Built,
        total_frames: 0,
        ..Default::default()
    };
    let (s2, _) = transition(
        s,
        Event::ProjectSelected {
            name: "p".into(),
            root: "/tmp/p".into(),
            has_data: true,
            has_param: true,
            has_app: true,
            is_resumable: true,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: String::new(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 89,
            exemptions: vec![],
        },
    );
    assert_eq!(s2.total_frames, 89);
}

#[test]
fn project_selected_same_project_does_not_clobber_live_total_frames() {
    // Inverse of the rehydration case: a same-project re-select
    // (e.g. an addon TCMD pong against an already-loaded project)
    // must not let a stale or transiently-zero scene_info.json read
    // overwrite a live BuildMetadata-derived value. Preserve the
    // in-memory state.total_frames when it is already non-zero.
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        data: Data::Uploaded,
        build: Build::Built,
        total_frames: 120,
        ..Default::default()
    };
    let (s2, _) = transition(
        s,
        Event::ProjectSelected {
            name: "p".into(),
            root: "/tmp/p".into(),
            has_data: true,
            has_param: true,
            has_app: true,
            is_resumable: true,
            crash: None,
            run_id: String::new(),
            run_start_frame: None,
            run_parent_id: String::new(),
            upload_id: String::new(),
            data_hash: String::new(),
            param_hash: String::new(),
            total_frames: 0,
            exemptions: vec![],
        },
    );
    assert_eq!(s2.total_frames, 120);
}

// ---------------------------------------------------------------------------
// Allow Existing Intersections: the exempted pairs of the latest build

fn select(name: &str, has_app: bool, exemptions: Vec<String>) -> Event {
    Event::ProjectSelected {
        name: name.into(),
        root: format!("/tmp/{name}"),
        has_data: true,
        has_param: true,
        has_app,
        is_resumable: false,
        crash: None,
        run_id: String::new(),
        run_start_frame: None,
        run_parent_id: String::new(),
        upload_id: String::new(),
        data_hash: String::new(),
        param_hash: String::new(),
        total_frames: 0,
        exemptions,
    }
}

#[test]
fn a_completed_build_carries_its_exemptions_and_the_next_build_clears_them() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Building,
        ..Default::default()
    };
    let record = r#"{"type":"existing_intersection","count":1}"#.to_string();
    let (s, _) = transition(s, Event::BuildCompleted { exemptions: vec![record.clone()] });
    assert_eq!(s.exemptions, vec![record]);
    let (s, _) = transition(s, Event::BuildRequested { preserve_output: false });
    assert!(s.exemptions.is_empty(), "a new build must not show the last one's");
}

// The exempted pairs are positions in the payload the build read: an upload
// that replaces it takes them down, as it does the violations, and as a
// selection of the project, which reads it as not built, shows none.
#[test]
fn an_upload_takes_down_the_last_builds_exemptions() {
    let record = r#"{"type":"existing_intersection","count":1}"#.to_string();
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Built,
        exemptions: vec![record],
        ..Default::default()
    };
    let (s, _) = transition(s, Event::upload_landed("u2"));
    assert!(s.exemptions.is_empty(), "the replaced payload's exemptions are still drawn");
}

#[test]
fn a_failed_build_shows_no_exemptions() {
    let s = ServerState {
        build: Build::Building,
        exemptions: vec!["stale".into()],
        ..Default::default()
    };
    let (s, _) = transition(
        s,
        Event::BuildFailed {
            error: "refused".into(),
            violations: vec![],
            exiting_run: false,
        },
    );
    assert!(s.exemptions.is_empty());
}

#[test]
fn a_reselected_built_project_restores_its_exemptions_and_an_unbuilt_one_does_not() {
    let record = r#"{"type":"existing_intersection","count":2}"#.to_string();
    let (s, _) = transition(ServerState::default(), select("built", true, vec![record.clone()]));
    assert_eq!(s.exemptions, vec![record.clone()]);
    let (s, _) = transition(ServerState::default(), select("unbuilt", false, vec![record]));
    assert!(s.exemptions.is_empty());
}

// A fresh build re-exports the session, which removes the previous run's
// output, frames included; a selection of the project reads frame 0 from
// then on. The state must not go on reporting the run's last frame over a
// session that holds none of its frames, which a client takes for frames it
// has yet to fetch. A build that keeps the output keeps the frames, and the
// frame with them.
#[test]
fn a_fresh_build_forgets_the_last_runs_frame_and_one_keeping_the_output_does_not() {
    let s = ServerState {
        data: Data::Uploaded,
        build: Build::Built,
        frame: 9,
        ..Default::default()
    };
    let (fresh, _) = transition(s.clone(), Event::BuildRequested { preserve_output: false });
    assert_eq!(fresh.frame, 0, "a fresh build reports the wiped run's frame");
    let (kept, _) = transition(s, Event::BuildRequested { preserve_output: true });
    assert_eq!(kept.frame, 9);
}

// Project p's run crashed over intersections. A selection of project q,
// which did not fail, reports none of them: they are positions in p's
// geometry, and a client draws what a response carries over its own scene.
// A selection that reads a crash back from disk reports that crash's own.
#[test]
fn a_selection_of_another_project_reports_only_its_own_crashs_violations() {
    let s = ServerState {
        name: "p".into(),
        root: "/tmp/p".into(),
        ..Default::default()
    };
    let (s, _) = transition(
        s,
        Event::SolverCrashed {
            error: "crashed".into(),
            kind_tag: "ccd".into(),
            violations: vec!["p's".into()],
        },
    );
    let (q, _) = transition(s.clone(), select("q", true, vec![]));
    assert!(q.violations.is_empty(), "q reports p's violations: {:?}", q.violations);

    let crashed = Event::ProjectSelected {
        crash: Some(ReconciledCrash {
            kind_tag: "ccd".into(),
            rendered: "q's crash".into(),
            violations: vec!["q's".into()],
        }),
        run_id: "l1".into(),
        run_start_frame: None,
        run_parent_id: String::new(),
        name: "q".into(),
        root: "/tmp/q".into(),
        has_data: true,
        has_param: true,
        has_app: true,
        is_resumable: false,
        upload_id: String::new(),
        data_hash: String::new(),
        param_hash: String::new(),
        total_frames: 0,
        exemptions: vec![],
    };
    let (q, _) = transition(s, crashed);
    assert_eq!(q.violations, vec!["q's".to_string()]);
}

// A build refused over the exiting solver of a crashed run names Terminate;
// a Terminate ends the refusal. Any other build error stays.
#[test]
fn terminate_clears_only_the_exiting_run_refusal() {
    let built = ServerState {
        data: Data::Uploaded,
        build: Build::Building,
        solver: Solver::Failed,
        ..Default::default()
    };
    for (exiting_run, cleared) in [(true, true), (false, false)] {
        let (refused, _) = transition(
            built.clone(),
            Event::BuildFailed { error: "refused".into(), violations: vec![], exiting_run },
        );
        assert_eq!(refused.exiting_refusal, exiting_run);
        let (s, _) = transition(refused, Event::TerminateRequested);
        assert_eq!(s.error.is_empty(), cleared, "exiting_run={exiting_run}: {s:?}");
        assert!(!s.exiting_refusal);
    }
    // The mark goes with its error: another error over it is not cleared.
    let (refused, _) = transition(
        built,
        Event::BuildFailed { error: "refused".into(), violations: vec![], exiting_run: true },
    );
    let (other, _) = transition(refused, Event::ErrorOccurred { error: "load failed".into() });
    let (s, _) = transition(other, Event::TerminateRequested);
    assert_eq!(s.error, "load failed");
}

// A build of the selected project made outside the server (a notebook's)
// is taken up by the next selection of the same project, with its
// exemptions, as a selection from another project reads it; a project with
// no marker, or with no full payload, stays unbuilt, and a build in flight
// is left alone.
#[test]
fn a_reselection_takes_up_a_build_made_outside_the_server() {
    let record = r#"{"type":"existing_intersection","count":1}"#.to_string();
    let (s, _) = transition(ServerState::default(), select("p", false, vec![]));
    assert_eq!(s.build, Build::None);
    let (unmarked, _) = transition(s.clone(), select("p", false, vec![]));
    assert_eq!(unmarked.build, Build::None);
    let mut partial = select("p", true, vec![]);
    if let Event::ProjectSelected { has_param, .. } = &mut partial {
        *has_param = false;
    }
    assert_eq!(transition(s.clone(), partial).0.build, Build::None);
    let (s, fx) = transition(s, select("p", true, vec![record.clone()]));
    assert_eq!(s.build, Build::Built, "the outside build was not taken up");
    assert_eq!(s.exemptions, vec![record]);
    assert!(fx.is_empty());
    let building = ServerState { build: Build::Building, ..s };
    assert_eq!(transition(building, select("p", true, vec![])).0.build, Build::Building);
}

// A build the worker turned away before it cleared anything (a run exiting,
// one started outside the server) ends Failed with the earlier build's marker
// on disk: the next selection of the project reads that build back, where it
// answered NO_BUILD for as long as the project stayed selected.
#[test]
fn a_reselection_takes_up_the_build_a_refused_build_left_on_disk() {
    let (s, _) = transition(ServerState::default(), select("p", true, vec![]));
    assert_eq!(s.build, Build::Built);
    let (s, _) = transition(s, Event::BuildRequested { preserve_output: false });
    let (s, _) = transition(
        s,
        Event::BuildFailed { error: "a run holds the project".into(), violations: vec![], exiting_run: false },
    );
    assert_eq!(s.build, Build::Failed);
    let (held, _) = transition(s.clone(), select("p", true, vec![]));
    assert_eq!(held.build, Build::Failed, "a verdict still shown is held");
    let dismissed = ServerState { error: String::new(), ..s.clone() };
    let (marked, _) = transition(dismissed, select("p", true, vec![]));
    assert_eq!(marked.build, Build::Built, "the build the refusal left was not read back");
    let (unmarked, _) = transition(s, select("p", false, vec![]));
    assert_eq!(unmarked.build, Build::Failed, "a failed build with no marker stays failed");
}

// A state with no build of its project reads the build's files: a build none,
// or a refused build's verdict once dismissed. The wire's read of a project's
// exemptions and the reducer's taking up of a build made outside the server
// share this one definition, so a dismissed refusal gets its exemptions back.
#[test]
fn a_dismissed_refusal_reads_the_project_as_unbuilt() {
    let mut s = ServerState::default();
    assert!(super::reads_unbuilt(&s));
    s.build = Build::Failed;
    s.error = "a run is exiting".into();
    assert!(!super::reads_unbuilt(&s), "a verdict still shown is held");
    s.error.clear();
    assert!(super::reads_unbuilt(&s), "a dismissed refusal leaves the earlier build to be taken up");
    s.build = Build::Built;
    assert!(!super::reads_unbuilt(&s));
    s.build = Build::Building;
    assert!(!super::reads_unbuilt(&s));
}
