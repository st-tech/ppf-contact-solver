// File: crates/ppf-cts-server/src/response/mod.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Status-response JSON builder. Every status poll from a client funnels
// through here, so the field set is the protocol contract.

use std::path::PathBuf;

use serde_json::{json, Value};

use crate::config::EngineConfig;
use ppf_cts_core::state::{Build, ServerState, Solver};
use ppf_cts_formats::files::{session_data_dir, session_dir};

mod scene_info;
mod shape;

pub use shape::insert_identity;
pub(crate) mod summary;

/// Build the full status response value.
///
/// The base map (status / data / frame / initialized / error /
/// violations / root / upload_id / hashes / protocol_version /
/// hardware) is always populated. Optional fields:
///   * `progress` + `info` while building, or while the solver is
///     running with a known `total_frames`.
///   * `scene_info` when `<root>/scene_info.json` exists and the state
///     reports the build that wrote it (`Build::Built`).
///   * `summary` while the solver is `Running` / `Saving`.
///   * `average_summary` in any non-active state (`Idle` or `Failed`)
///     when log files exist and the state reports the build that was run.
///   * `rest_easing` while shells of the run, going or ended, have not all
///     reached their rest shape.
///   * `stitch_gap` once a run of a scene with stitches, going or ended, has
///     written a frame.
///   * `stitch_join` once the run has looked at the stitches that ask to join.
pub fn build_response(state: &ServerState, config: &EngineConfig) -> Value {
    let mut m = shape::base_map(state, config);
    shape::insert_progress(&mut m, state);

    if !state.root.is_empty() {
        // A file that is there and unusable is named in the answer as
        // `scene_info_error`, never reported as no file.
        let mut unusable = vec![];
        // The file describes the scene the last build made, which is the
        // project's scene only while the state reports that build: an upload
        // that replaces the payload, or a build that begins or fails, leaves
        // the file describing a scene the project no longer has.
        if state.build == Build::Built {
            match scene_info::load_scene_info(&state.root) {
                Ok(Some(v)) => {
                    m.insert("scene_info".into(), v);
                }
                Ok(None) => {}
                Err(e) => unusable.push(e),
            }
            // So is the build's record of what it exempted. A request that
            // does not use it (a Terminate, a Cancel, ending the other
            // solvers) selects the project over it, and the state then holds
            // no exemptions: named only in the server's log, the damage was
            // never shown, and a reconnect drew the build as exempting
            // nothing.
            if let Err(e) = crate::executor::read_build_exemptions(&state.root) {
                unusable.push(e);
            }
        }
        match rest_easing(&state.root) {
            Ok(Some(easing)) => {
                m.insert("rest_easing".into(), easing);
            }
            Ok(None) => {}
            Err(e) => unusable.push(e),
        }
        match stitch_gap(&state.root) {
            Ok(Some(gap)) => {
                m.insert("stitch_gap".into(), gap);
            }
            Ok(None) => {}
            Err(e) => unusable.push(e),
        }
        match stitch_join(&state.root) {
            Ok(Some(join)) => {
                m.insert("stitch_join".into(), join);
            }
            Ok(None) => {}
            Err(e) => unusable.push(e),
        }
        if !unusable.is_empty() {
            m.insert("scene_info_error".into(), Value::String(unusable.join("; ")));
        }

        // The full ascending list of resumable checkpoint frames. Always
        // present (possibly empty) when a root is set, so the addon's
        // Resume dialog can populate its checkpoint list independently of
        // whether `scene_info.json` exists yet.
        let saved: Vec<Value> = scene_info::list_saved_state_frames(&state.root)
            .into_iter()
            .map(|n| json!(n))
            .collect();
        m.insert("saved_states".into(), Value::Array(saved));

        let info_path = session_dir(&PathBuf::from(&state.root));
        match state.solver {
            Solver::Running | Solver::Saving => {
                let live = summary::build_live_summary(
                    state.frame,
                    &info_path,
                    &summary::LIVE_SUMMARY_CHANNELS,
                );
                m.insert("summary".into(), Value::Object(live));
            }
            // The logs outlive the run they time. Over a new upload, or a
            // build that runs or failed, they would be read as timings of a
            // scene that was never run.
            _ if state.build == Build::Built => {
                let pairs = summary::average_summary_pairs(&config.log_filenames);
                let data_dir = session_data_dir(&PathBuf::from(&state.root));
                let avg = summary::build_average_summary(&data_dir, &pairs);
                if !avg.is_empty() {
                    m.insert("average_summary".into(), Value::Object(avg));
                }
            }
            _ => {}
        }
    }

    Value::Object(m)
}

/// How many shell triangles of the project's last run have not reached their
/// rest shape, and the largest stretch over it among them (0.05 is 5%). `None`
/// once all have, and for a run that eased none, which leaves no report. A
/// report that is there and unusable is an error.
fn rest_easing(root: &str) -> Result<Option<Value>, String> {
    let Some((path, report)) = run_report(root, ppf_cts_formats::files::REST_EASING)? else {
        return Ok(None);
    };
    let (Some(waiting), Some(worst)) =
        (report["waiting"].as_u64(), report["worst_stretch"].as_f64())
    else {
        return Err(format!("{} lacks `waiting` or `worst_stretch`", path.display()));
    };
    Ok((waiting > 0).then(|| json!({ "waiting": waiting, "worst_stretch": worst })))
}

/// The widest stitch gap of the run's last frame, past the rest length in the
/// units of the scene, the vertex there and its object's name, null for a scene
/// that names none, and the `stitch-closing` it was solved with, 0 once every
/// stitch should be closed. `None` for a run without stitches, which leaves no report.
/// A report that is there and unusable is an error.
fn stitch_gap(root: &str) -> Result<Option<Value>, String> {
    let Some((path, report)) = run_report(root, ppf_cts_formats::files::STITCH_GAP)? else {
        return Ok(None);
    };
    let (Some(gap), Some(vertex), Some(object), Some(closing)) = (
        report["gap"].as_f64(),
        report["vertex"].as_u64(),
        report.get("object"),
        report["closing"].as_f64(),
    ) else {
        return Err(format!("{} lacks `gap`, `vertex`, `object` or `closing`", path.display()));
    };
    Ok(Some(json!({ "gap": gap, "vertex": vertex, "object": object, "closing": closing })))
}

/// How many stitches of the run became shared vertices, and which have not, by
/// seam (`files::STITCH_JOIN`). `None` before the run looks at them and for one
/// in which none ask to. A report that is there and unusable is an error.
fn stitch_join(root: &str) -> Result<Option<Value>, String> {
    let Some((path, report)) = run_report(root, ppf_cts_formats::files::STITCH_JOIN)? else {
        return Ok(None);
    };
    if !(report["stitches"].is_u64() && report["joined"].is_u64() && report["left"].is_array()) {
        return Err(format!("{} lacks `stitches`, `joined` or `left`", path.display()));
    }
    Ok(Some(report))
}

/// The report `name` of the project's last run and its path, `None` when the
/// run left none.
fn run_report(root: &str, name: &str) -> Result<Option<(PathBuf, Value)>, String> {
    let path = ppf_cts_formats::files::session_output_dir(&PathBuf::from(root)).join(name);
    let body = match ppf_cts_disk::read_to_string(&path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let report =
        serde_json::from_str(&body).map_err(|e| format!("malformed {}: {e}", path.display()))?;
    Ok(Some((path, report)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineConfig;
    use crate::PROTOCOL_VERSION;
    use ppf_cts_core::state::{Build, Data, ServerState, Solver};

    #[test]
    fn ready_state_response_has_required_fields() {
        let s = ServerState {
            name: "demo".into(),
            root: "/tmp/demo".into(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            upload_id: "abc123abc123".into(),
            data_hash: "deadbeef".into(),
            run_id: "0123456789ab".into(),
            ..Default::default()
        };
        let cfg = EngineConfig::default();
        let r = build_response(&s, &cfg);
        let m = r.as_object().unwrap();
        assert_eq!(m["status"], "READY");
        assert_eq!(m["data"], "READY");
        assert_eq!(m["upload_id"], "abc123abc123");
        assert_eq!(m["run_id"], "0123456789ab");
        assert_eq!(m["protocol_version"], PROTOCOL_VERSION);
        assert!(m.contains_key("hardware"));
        // The build this server's runs use is on every response, empty when
        // unknown, because an attaching add-on refuses a server that does not
        // say.
        assert_eq!(m["solver_target_dir"], "");
        assert_eq!(m["solver_backend"], "");
        // No build progress when not building.
        assert!(!m.contains_key("progress"));
    }

    #[test]
    fn building_state_includes_progress() {
        let s = ServerState {
            data: Data::Uploaded,
            build: Build::Building,
            build_progress: 0.42,
            build_info: "Encoding meshes...".into(),
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let m = r.as_object().unwrap();
        assert_eq!(m["status"], "BUILDING");
        assert_eq!(m["progress"], 0.42);
        assert_eq!(m["info"], "Encoding meshes...");
    }

    #[test]
    fn running_state_includes_solver_progress_when_total_frames_known() {
        let s = ServerState {
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            loaded: true,
            initialized: true,
            frame: 30,
            total_frames: 120,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let m = r.as_object().unwrap();
        assert_eq!(m["status"], "BUSY");
        assert_eq!(m["progress"], 0.25);
        assert_eq!(m["info"], "Simulation Running, frame 30/120");
    }

    // The text says what the launched solver is doing: loading, setting the
    // scene up, stepping frames, saving. It never says frames are running
    // before the solver is past its initialize().
    #[test]
    fn the_info_text_follows_the_solvers_stage() {
        let info = |solver, loaded, initialized| {
            let s = ServerState {
                data: Data::Uploaded,
                build: Build::Built,
                solver,
                loaded,
                initialized,
                frame: 3,
                total_frames: 10,
                ..Default::default()
            };
            let r = build_response(&s, &EngineConfig::default());
            let m = r.as_object().unwrap();
            (m["loaded"].as_bool().unwrap(), m["info"].as_str().unwrap().to_string(), m["progress"].as_f64().unwrap())
        };
        assert_eq!(info(Solver::Running, false, false), (false, "Loading Solver...".into(), 0.0));
        assert_eq!(info(Solver::Running, true, false), (true, "Initializing...".into(), 0.0));
        assert_eq!(info(Solver::Running, true, true), (true, "Simulation Running, frame 3/10".into(), 0.3));
        assert_eq!(info(Solver::Saving, true, true), (true, "Saving, frame 3/10".into(), 0.3));
    }

    #[test]
    fn response_carries_initialized_flag() {
        let s = ServerState {
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 0,
            initialized: true,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let m = r.as_object().unwrap();
        assert_eq!(m["status"], "BUSY");
        assert_eq!(m["frame"], 0);
        assert_eq!(
            m["initialized"], true,
            "addon needs this flag to leave 'Initializing' before frame 1 lands",
        );

        let s_pre = ServerState {
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 0,
            initialized: false,
            ..Default::default()
        };
        let r_pre = build_response(&s_pre, &EngineConfig::default());
        assert_eq!(r_pre["initialized"], false);
    }

    #[test]
    fn running_state_omits_progress_when_total_frames_unknown() {
        let s = ServerState {
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            loaded: true,
            initialized: true,
            frame: 30,
            total_frames: 0,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let m = r.as_object().unwrap();
        assert_eq!(m["status"], "BUSY");
        assert!(!m.contains_key("progress"));
        assert!(!m.contains_key("info"));
    }

    #[test]
    fn violations_parse_back_into_nested_json() {
        let s = ServerState {
            violations: vec![r#"{"type":"tri-tri","elem0":1,"elem1":2}"#.into()],
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let arr = r["violations"].as_array().unwrap();
        assert_eq!(arr[0]["type"], "tri-tri");
        assert_eq!(arr[0]["elem0"], 1);
    }

    #[test]
    fn rest_easing_is_reported_until_every_triangle_has_arrived() {
        let dir = tempfile::tempdir().unwrap();
        let out = ppf_cts_formats::files::session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let path = out.join(ppf_cts_formats::files::REST_EASING);
        let answer = |solver: Solver| {
            let s = ServerState {
                root: dir.path().to_string_lossy().into_owned(),
                data: Data::Uploaded,
                build: Build::Built,
                solver,
                ..Default::default()
            };
            let r = build_response(&s, &EngineConfig::default());
            (r.get("rest_easing").cloned(), r.get("scene_info_error").cloned())
        };
        assert_eq!(answer(Solver::Running), (None, None));
        ppf_cts_disk::write(
            &path,
            r#"{"frame":3,"started":9,"waiting":4,"worst_stretch":0.25,"worst":[]}"#,
        )
        .unwrap();
        let left = (Some(json!({ "waiting": 4, "worst_stretch": 0.25 })), None);
        assert_eq!(answer(Solver::Running), left);
        assert_eq!(answer(Solver::Idle), left);
        ppf_cts_disk::write(&path, r#"{"waiting":0,"worst_stretch":0.0}"#).unwrap();
        assert_eq!(answer(Solver::Idle), (None, None));
        // One that is there and unusable is named, not read as none easing.
        for body in ["{oops", r#"{"waiting":4}"#] {
            ppf_cts_disk::write(&path, body).unwrap();
            let (easing, error) = answer(Solver::Running);
            assert_eq!(easing, None);
            assert!(error.unwrap().as_str().unwrap().contains("rest_easing.json"));
        }
    }

    #[test]
    fn the_widest_stitch_gap_is_reported_with_its_object() {
        let dir = tempfile::tempdir().unwrap();
        let out = ppf_cts_formats::files::session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            ..Default::default()
        };
        let answer = || {
            let r = build_response(&s, &EngineConfig::default());
            (r.get("stitch_gap").cloned(), r.get("scene_info_error").cloned())
        };
        assert_eq!(answer(), (None, None));
        let path = out.join(ppf_cts_formats::files::STITCH_GAP);
        for object in ["\"Sleeve L\"", "null"] {
            let body = format!(r#"{{"frame":3,"gap":0.003,"vertex":7,"object":{object},"closing":0.5}}"#);
            ppf_cts_disk::write(&path, &body).unwrap();
            let (gap, error) = answer();
            assert_eq!(error, None);
            let mut expected: Value = serde_json::from_str(&body).unwrap();
            expected.as_object_mut().unwrap().remove("frame");
            assert_eq!(gap, Some(expected));
        }
        for body in ["{oops", r#"{"gap":0.003,"vertex":7,"object":null}"#] {
            ppf_cts_disk::write(&path, body).unwrap();
            let (gap, error) = answer();
            assert_eq!(gap, None);
            assert!(error.unwrap().as_str().unwrap().contains("stitch_gap.json"));
        }
    }

    #[test]
    fn the_stitches_that_joined_are_reported() {
        let dir = tempfile::tempdir().unwrap();
        let out = ppf_cts_formats::files::session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let s = ServerState { root: dir.path().to_string_lossy().into_owned(), ..Default::default() };
        let answer = || {
            let r = build_response(&s, &EngineConfig::default());
            (r.get("stitch_join").cloned(), r.get("scene_info_error").cloned())
        };
        assert_eq!(answer(), (None, None));
        let path = out.join(ppf_cts_formats::files::STITCH_JOIN);
        let body = r#"{"time":0.4,"stitches":41,"joined":38,"left":[{"cross_stitch":2,"objects":["Front","Back"],"open":[0,1,7],"unsound":[],"blocked":[]}]}"#;
        ppf_cts_disk::write(&path, body).unwrap();
        assert_eq!(answer(), (Some(serde_json::from_str(body).unwrap()), None));
        for body in ["{oops", r#"{"joined":9}"#] {
            ppf_cts_disk::write(&path, body).unwrap();
            let (join, error) = answer();
            assert_eq!(join, None);
            assert!(error.unwrap().as_str().unwrap().contains("stitch_join.json"));
        }
    }

    #[test]
    fn running_state_emits_live_summary_with_frame_seed() {
        let dir = tempfile::tempdir().unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 7,
            total_frames: 120,
            ..Default::default()
        };
        // Empty data dir, but the summary is still emitted with the
        // `frame` seed and the formatted (N/A) log fields, so the
        // addon's "Realtime Statistics" panel has rows to render.
        // `cfg.log_filenames` is intentionally bogus here: the live
        // summary uses the pinned `LIVE_SUMMARY_CHANNELS` table and
        // ignores the harvested map for its six channels.
        let cfg = EngineConfig {
            log_filenames: vec![("pcg-iter".into(), "wrong.out".into())],
            ..Default::default()
        };
        let r = build_response(&s, &cfg);
        let summary = r["summary"].as_object().expect("summary present");
        assert_eq!(summary["frame"], "7");
        assert!(summary.contains_key("time-per-frame"));
        assert!(summary.contains_key("num-contact"));
        assert!(summary.contains_key("pcg-iter"));
        // Channels with no `.out` file backing render as "N/A".
        assert_eq!(summary["time-per-frame"], "N/A");
        assert_eq!(summary["num-contact"], "N/A");
        assert_eq!(summary["pcg-iter"], "N/A");
        // No `average_summary` while running.
        assert!(!r.as_object().unwrap().contains_key("average_summary"));
    }

    #[test]
    fn live_summary_reads_pinned_files_regardless_of_harvest() {
        // Smoke test for the regression that motivated
        // `LIVE_SUMMARY_CHANNELS`: even when the harvester points
        // `pcg-iter` at a non-existent path, the live summary should
        // still resolve the value from the canonical
        // `advance.iter.out` file the CUDA solver actually writes.
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("session").join("output").join("data");
        ppf_cts_disk::create_dir_all(&data).unwrap();
        ppf_cts_disk::write(data.join("advance.iter.out"), "0 7\n1 9\n").unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 1,
            ..Default::default()
        };
        let cfg = EngineConfig {
            log_filenames: vec![("pcg-iter".into(), "solver.pcg_iter.out".into())],
            ..Default::default()
        };
        let r = build_response(&s, &cfg);
        assert_eq!(r["summary"]["pcg-iter"], "9.00");
    }

    #[test]
    fn live_summary_averages_per_iteration_channels_over_latest_step() {
        // Per-Newton-iteration channels (matrix-assembly, num-contact,
        // pcg-iter, pcg-linsolve) are averaged over the latest step (all
        // rows sharing the last timestamp), not just the last row. Here
        // step t=0 had one iteration; step t=1 had three.
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("session").join("output").join("data");
        ppf_cts_disk::create_dir_all(&data).unwrap();
        ppf_cts_disk::write(data.join("advance.matrix_assembly.out"), "0 5\n1 8\n1 12\n1 16\n").unwrap();
        ppf_cts_disk::write(data.join("advance.num_contact.out"), "0 10\n1 30\n1 40\n1 50\n").unwrap();
        ppf_cts_disk::write(data.join("advance.iter.out"), "0 2\n1 3\n1 4\n1 5\n").unwrap();
        ppf_cts_disk::write(data.join("advance.linsolve.out"), "0 1\n1 100\n1 140\n1 180\n").unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 1,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        assert_eq!(r["summary"]["matrix-assembly"], "12ms"); // avg(8,12,16)
        // Sub-thousand count averages render with a fixed two decimals
        // (even when the average is whole).
        assert_eq!(r["summary"]["num-contact"], "40.00"); // avg(30,40,50)
        assert_eq!(r["summary"]["pcg-iter"], "4.00"); // avg(3,4,5)
        assert_eq!(r["summary"]["pcg-linsolve"], "140ms"); // avg(100,140,180)
    }

    #[test]
    fn live_summary_abbreviates_large_count_channels() {
        // Count averages at or above 1000 get a k/M suffix so the cell
        // reads `12.44k` instead of a long digit run like `12439.30`.
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("session").join("output").join("data");
        ppf_cts_disk::create_dir_all(&data).unwrap();
        ppf_cts_disk::write(data.join("advance.num_contact.out"), "0 12439.3\n").unwrap();
        ppf_cts_disk::write(data.join("advance.iter.out"), "0 1500\n").unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 1,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        assert_eq!(r["summary"]["num-contact"], "12.44k");
        assert_eq!(r["summary"]["pcg-iter"], "1.50k");
    }

    #[test]
    fn live_summary_reports_toi_advanced_and_dyn_consumed() {
        // toi-advanced (advanced fractional step size) and dyn-consumed
        // (contact-Hessian memory ratio) are ratios in [0, 1], rendered
        // as percentages. dyn-consumed is live-only.
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("session").join("output").join("data");
        ppf_cts_disk::create_dir_all(&data).unwrap();
        ppf_cts_disk::write(data.join("advance.toi_advanced.out"), "0 0.5\n1 0.95\n").unwrap();
        ppf_cts_disk::write(data.join("advance.dyn_consumed.out"), "0 0.1\n1 0.42\n").unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 1,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        assert_eq!(r["summary"]["toi-advanced"], "95.00%");
        assert_eq!(r["summary"]["dyn-consumed"], "42.00%");
    }

    #[test]
    fn running_state_emits_live_summary_even_when_log_filenames_empty() {
        // The `summary` field appears unconditionally during a sim,
        // so the addon's Realtime Statistics panel doesn't disappear
        // when the src-tree harvest at startup found no log channels
        // (e.g., the binary is running from a deployed bundle with
        // no src/ tree).
        let dir = tempfile::tempdir().unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 3,
            ..Default::default()
        };
        let cfg = EngineConfig::default(); // log_filenames: vec![]
        let r = build_response(&s, &cfg);
        let summary = r["summary"].as_object().expect("summary present");
        assert_eq!(summary["frame"], "3");
        assert_eq!(summary["time-per-frame"], "N/A");
        assert_eq!(summary["time-per-step"], "N/A");
        assert_eq!(summary["num-contact"], "N/A");
        assert_eq!(summary["newton-steps"], "N/A");
        assert_eq!(summary["pcg-iter"], "N/A");
        // `stretch` is omitted (max-sigma not readable). Same for the
        // GPU-utilization rows when no nvidia-smi: those keys are
        // simply absent.
        assert!(!summary.contains_key("stretch"));
    }

    #[test]
    fn idle_state_emits_average_summary_when_log_files_exist() {
        let dir = tempfile::tempdir().unwrap();
        // executor::solver writes logs at `<root>/session/output/data/`.
        let data = dir.path().join("session").join("output").join("data");
        ppf_cts_disk::create_dir_all(&data).unwrap();
        ppf_cts_disk::write(data.join("tpf.out"), "0 1000\n1 2000\n").unwrap();
        ppf_cts_disk::write(data.join("nc.out"), "0 100\n1 500\n").unwrap();

        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let cfg = EngineConfig {
            log_filenames: vec![
                ("time-per-frame".into(), "tpf.out".into()),
                ("num-contact".into(), "nc.out".into()),
            ],
            ..Default::default()
        };
        let r = build_response(&s, &cfg);
        let avg = r["average_summary"].as_object().expect("average_summary present");
        assert!(avg.contains_key("time-per-frame"));
        // No live `summary` when idle.
        assert!(!r.as_object().unwrap().contains_key("summary"));
    }

    #[test]
    fn average_summary_is_omitted_beside_a_build_that_was_not_run() {
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("session").join("output").join("data");
        ppf_cts_disk::create_dir_all(&data).unwrap();
        ppf_cts_disk::write(data.join("tpf.out"), "0 1000\n").unwrap();
        let cfg = EngineConfig {
            log_filenames: vec![("time-per-frame".into(), "tpf.out".into())],
            ..Default::default()
        };
        for build in [Build::None, Build::Building, Build::Failed] {
            let s = ServerState {
                root: dir.path().to_string_lossy().into_owned(),
                data: Data::Uploaded,
                build,
                solver: Solver::Idle,
                ..Default::default()
            };
            let r = build_response(&s, &cfg);
            assert!(!r.as_object().unwrap().contains_key("average_summary"));
        }
    }

    #[test]
    fn idle_state_omits_average_summary_when_no_log_files() {
        let dir = tempfile::tempdir().unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let cfg = EngineConfig {
            log_filenames: vec![("time-per-frame".into(), "tpf.out".into())],
            ..Default::default()
        };
        let r = build_response(&s, &cfg);
        let m = r.as_object().unwrap();
        assert!(!m.contains_key("summary"));
        assert!(!m.contains_key("average_summary"));
    }

    // The error-only response invariants are exercised in
    // `error::tests::text_decode_renders_full_tcmd_shape`.

    #[test]
    fn scene_info_merges_simulated_frames_and_last_saved() {
        let dir = tempfile::tempdir().unwrap();
        // build_worker writes `<root>/scene_info.json`.
        let static_info = serde_json::json!({
            "Vertices": "100",
            "Total Frames": "120",
            "FPS": "60",
        });
        ppf_cts_disk::write(
            dir.path().join("scene_info.json"),
            serde_json::to_string(&static_info).unwrap(),
        )
        .unwrap();
        // The solver writes `vert_<N>.bin` (per-frame exports) and
        // `state_<N>.bin.gz` (resume checkpoints) under
        // `<root>/session/output/`. "Last Saved" reflects the latter.
        let output = dir.path().join("session").join("output");
        ppf_cts_disk::create_dir_all(&output).unwrap();
        ppf_cts_disk::write(output.join("vert_0.bin"), b"").unwrap();
        ppf_cts_disk::write(output.join("vert_1.bin"), b"").unwrap();
        ppf_cts_disk::write(output.join("vert_2.bin"), b"").unwrap();
        ppf_cts_disk::write(output.join("state_5.bin.gz"), b"").unwrap();
        ppf_cts_disk::write(output.join("state_12.bin.gz"), b"").unwrap();

        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let info = r["scene_info"].as_object().expect("scene_info present");
        assert_eq!(info["Vertices"], "100");
        assert_eq!(info["Total Frames"], "120");
        assert_eq!(info["FPS"], "60");
        assert_eq!(info["Simulated Frames"], "3");
        assert_eq!(info["Last Saved"], "12");
        // The full ascending checkpoint list rides alongside scene_info.
        assert_eq!(r["saved_states"], json!([5, 12]));
    }

    #[test]
    fn scene_info_last_saved_none_when_no_save_files() {
        let dir = tempfile::tempdir().unwrap();
        ppf_cts_disk::write(dir.path().join("scene_info.json"), r#"{"Vertices":"5"}"#).unwrap();
        ppf_cts_disk::create_dir_all(dir.path().join("session").join("output")).unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let info = r["scene_info"].as_object().expect("scene_info present");
        assert_eq!(info["Simulated Frames"], "0");
        assert_eq!(info["Last Saved"], "None");
    }

    // The box describes the scene a build made: once an upload replaces the
    // payload, or a build of it begins or fails, the status is not READY and
    // the file on disk still describes the earlier build's scene.
    // A scene_info.json that is there and unusable is named in the answer,
    // not read as no file.
    #[test]
    fn an_unusable_scene_info_is_named_in_the_answer() {
        let dir = tempfile::tempdir().unwrap();
        let s = ServerState {
            name: "p".into(),
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        assert!(r.get("scene_info").is_none() && r.get("scene_info_error").is_none());
        ppf_cts_disk::write(dir.path().join("scene_info.json"), "{not json").unwrap();
        let r = build_response(&s, &EngineConfig::default());
        assert!(r.get("scene_info").is_none());
        assert!(r["scene_info_error"].as_str().unwrap().contains("malformed"));
        ppf_cts_disk::write(dir.path().join("scene_info.json"), "[1]").unwrap();
        let r = build_response(&s, &EngineConfig::default());
        assert!(r["scene_info_error"].as_str().unwrap().contains("not an object"));

        // The build's record of its exemptions, damaged, is named too, beside
        // a usable description; it is not read for a project not built.
        ppf_cts_disk::write(dir.path().join("scene_info.json"), "{}").unwrap();
        ppf_cts_disk::write(dir.path().join("build_exemptions.json"), "{oops").unwrap();
        let r = build_response(&s, &EngineConfig::default());
        assert!(r.get("scene_info").is_some());
        let named = r["scene_info_error"].as_str().unwrap();
        assert!(named.contains("build_exemptions.json"), "{named}");
        let unbuilt = ServerState { build: Build::None, ..s.clone() };
        assert!(build_response(&unbuilt, &EngineConfig::default()).get("scene_info_error").is_none());
    }

    #[test]
    fn scene_info_only_beside_the_build_it_describes() {
        let dir = tempfile::tempdir().unwrap();
        ppf_cts_disk::write(dir.path().join("scene_info.json"), r#"{"Vertices":"5"}"#).unwrap();
        for (build, shown) in [
            (Build::Built, true),
            (Build::None, false),
            (Build::Building, false),
            (Build::Failed, false),
        ] {
            let s = ServerState {
                root: dir.path().to_string_lossy().into_owned(),
                data: Data::Uploaded,
                build,
                ..Default::default()
            };
            let r = build_response(&s, &EngineConfig::default());
            assert_eq!(r.get("scene_info").is_some(), shown, "{build:?}: {}", r["status"]);
        }
    }

    #[test]
    fn saved_states_empty_array_when_no_checkpoints() {
        let dir = tempfile::tempdir().unwrap();
        // A root with an empty `session/output/` and no scene_info.json:
        // `saved_states` must still be present as an empty array.
        ppf_cts_disk::create_dir_all(dir.path().join("session").join("output")).unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let m = r.as_object().unwrap();
        assert!(m.contains_key("saved_states"));
        assert_eq!(r["saved_states"], json!([]));
    }

    #[test]
    fn saved_states_absent_when_no_root() {
        // With no root set, the whole root-derived block is skipped, so
        // `saved_states` must not appear at all.
        let s = ServerState {
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        assert!(!r.as_object().unwrap().contains_key("saved_states"));
    }

    // A build refused over the exiting solver of an ended run says so as a
    // flag, which a client offers Terminate on, and the Terminate that ends
    // that solver clears it.
    #[test]
    fn the_exiting_refusal_is_answered_and_a_terminate_clears_it() {
        use ppf_cts_core::events::Event;
        use ppf_cts_core::transitions::transition;
        let built = ServerState {
            name: "p".into(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let cfg = EngineConfig::default();
        assert_eq!(build_response(&built, &cfg)["exiting_refusal"], json!(false));
        let (refused, _) = transition(
            built,
            Event::BuildFailed {
                error: "the solver of the run that ended is still exiting".into(),
                violations: vec![],
                exiting_run: true,
            },
        );
        assert_eq!(build_response(&refused, &cfg)["exiting_refusal"], json!(true));
        let (terminated, _) = transition(refused, Event::TerminateRequested);
        let r = build_response(&terminated, &cfg);
        assert_eq!((&r["exiting_refusal"], &r["error"]), (&json!(false), &json!("")));
    }

    // The start frame of the run `run_id` names: null with no run (or a
    // record that does not say), the frame otherwise.
    #[test]
    fn the_run_start_frame_is_answered_beside_its_run() {
        let cfg = EngineConfig::default();
        let none = build_response(&ServerState::default(), &cfg);
        assert_eq!((&none["run_id"], &none["run_start_frame"]), (&json!(""), &Value::Null));
        let resumed = ServerState {
            run_id: "0123456789ab".into(),
            run_start_frame: Some(12),
            run_parent_id: String::new(),
            ..Default::default()
        };
        let r = build_response(&resumed, &cfg);
        assert_eq!((&r["run_id"], &r["run_start_frame"]), (&json!("0123456789ab"), &json!(12)));
    }
}
