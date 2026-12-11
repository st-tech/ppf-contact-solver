// File: crates/ppf-cts-formats/src/files.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! On-disk filename constants for the per-project layout.
//!
//! The Rust server, the Rust solver, the PyO3 frontend, and the
//! Blender addon all read and write the same set of files under a
//! project root. Centralizing the names here keeps the four consumers
//! from drifting; a typo in any one consumer would otherwise surface
//! only as a silent "file not found" at the next runtime poll.
//!
//! Python consumers (the Blender addon, the frontend `_decoder_`)
//! still carry their own copies; the Python literals are deliberately
//! kept in sync by hand because there is no PyO3 binding for raw
//! string constants and a runtime fetch would be more brittle than a
//! cross-reference comment.

use std::path::{Path, PathBuf};

/// Per-project session directory under the project root.
pub const SESSION_DIR: &str = "session";

/// Solver output directory under the session dir; holds the per-frame
/// vertex bins, state checkpoints, finish/sentinel markers, and the
/// intersection records.
pub const OUTPUT_DIR: &str = "output";

/// SimpleLog data directory under the output dir; holds the per-channel
/// `*.out` numeric logs the average-summary builder reads.
pub const DATA_DIR: &str = "data";

/// Solver stdout capture inside the session dir.
pub const STDOUT_LOG: &str = "stdout.log";

/// Solver stderr capture inside the session dir.
pub const ERROR_LOG: &str = "error.log";

/// Per-project run script on Unix, handed to bash by the server.
pub const COMMAND_SH: &str = "command.sh";

/// Per-project run script on Windows, invoked via cmd /C.
pub const COMMAND_BAT: &str = "command.bat";

/// Solver-written record of self-intersections, read by the monitor
/// when a run crashes.
pub const INTERSECTION_RECORDS_JSON: &str = "intersection_records.json";

/// `<root>/session`, the per-project session directory.
pub fn session_dir(root: &Path) -> PathBuf {
    root.join(SESSION_DIR)
}

/// `<root>/session/output`, the canonical solver output directory
/// (per-frame vertex bins, state checkpoints, finish/sentinel markers,
/// intersection records). Dedupes the very common two-join chain.
pub fn session_output_dir(root: &Path) -> PathBuf {
    session_dir(root).join(OUTPUT_DIR)
}

/// `<root>/session/output/data`, where the solver writes its
/// per-channel SimpleLog `*.out` files. Dedupes the three-join chain
/// the average-summary path uses.
pub fn session_data_dir(root: &Path) -> PathBuf {
    session_output_dir(root).join(DATA_DIR)
}

/// CBOR-enveloped scene payload uploaded by the addon (filename kept as
/// data.pickle for back-compat with existing project layouts).
pub const DATA_PICKLE: &str = "data.pickle";

/// The folder beside the projects (in the folder that holds them) where a
/// co-located add-on stages an upload's pickles before it tells the server
/// (`upload_notify_staged`). Outside every project, so a Delete never meets
/// staged files and a staging never makes a deleted project's folder again;
/// the server moves them in as the upload lands. Its name holds a space, which
/// no project name may, so it is never a project's folder.
pub const UPLOAD_STAGING_DIR: &str = "upload staging";

/// The name of a staged pickle `pickle` (`DATA_PICKLE` or `PARAM_PICKLE`) of
/// upload `upload_id` to project `project`, in `UPLOAD_STAGING_DIR`.
pub fn staged_upload_filename(project: &str, pickle: &str, upload_id: &str) -> String {
    format!("{project}.{pickle}.staged.{upload_id}")
}

/// The one folder of a project `data_send` writes into. Everything else in
/// the project is the server's: its payload, the build's products and
/// marker, the upload record, the session. A file sent over one of those
/// (the build marker, say) made the project read back built with no payload,
/// and one sent during a delete made the folder again.
pub const TRANSFER_DIR: &str = "transfer";

/// CBOR-enveloped parameter set uploaded alongside the scene (filename
/// kept as param.pickle for back-compat).
pub const PARAM_PICKLE: &str = "param.pickle";

/// 12-hex upload identity stamped at upload time.
pub const UPLOAD_ID_FILE: &str = "upload_id.txt";

/// Quick fingerprint of the last data.pickle write.
pub const DATA_HASH_FILE: &str = "data_hash.txt";

/// Quick fingerprint of the last param.pickle write.
pub const PARAM_HASH_FILE: &str = "param_hash.txt";

/// Per-object vertex-index map produced by the build worker.
pub const MAP_PICKLE: &str = "map.pickle";

/// Frame-embedding surface map for tetrahedralized SOLID groups.
pub const SURFACE_MAP_PICKLE: &str = "surface_map.pickle";

/// Static scene metadata (Vertices / Triangles / Tetrahedra / FPS / ...).
pub const SCENE_INFO_JSON: &str = "scene_info.json";

/// Touched by the solver immediately after `initialize()` returns true.
/// The server monitor watches for it to flip the `initialized` flag.
pub const INITIALIZE_FINISH: &str = "initialize_finish.txt";

/// Touched by the solver after the per-frame loop exits cleanly.
pub const FINISHED: &str = "finished.txt";

/// Sentinel the addon writes to request `save_and_quit` mid-run.
pub const SAVE_AND_QUIT: &str = "save_and_quit";

/// Written by a caller to HOLD a running solver at a frame boundary: one
/// line, `<frame> [<timeout seconds>]`. When the solver has written frame
/// `<frame>` it stops stepping, writes [`HELD`], and waits until the value
/// grows, the file is removed, [`SAVE_AND_QUIT`] appears, or the timeout
/// (default one hour) passes, which saves and quits so an abandoned hold
/// costs a checkpoint rather than a run or a device held forever.
pub const HOLD_AT_FRAME: &str = "hold_at_frame";

/// Written by a held solver, holding the frame it stopped at, and removed
/// when it continues. The frontend's frame-step calls wait on it.
pub const HELD: &str = "held";

/// Touched by a caller that rewrote the session's live inputs (the force
/// field and `dyn_param.txt`) while the solver was held. The solver re-reads
/// them before its next step and removes this.
pub const INPUTS_UPDATED: &str = "inputs_updated";

/// Structured run-status record written by the solver host (CBOR,
/// `Envelope<RunStatus>`; see [`crate::status`]). The single source of
/// truth for solver lifecycle and outcome, replacing the free-form log
/// scraping and the overlapping `finished.txt`/`crashed.txt` markers.
pub const STATUS_RECORD: &str = "status.cbor";

/// One-line ASCII sidecar naming the fatal signal that killed the solver,
/// written ONLY from inside a signal handler and therefore with a single
/// `write(2)` of a pre-formatted `"<SIGNAME> <launch_id>\n"`. It exists
/// because a signal death is the one exit that cannot reach the terminal
/// status record: the handler must stay async-signal-safe, so it cannot
/// serialize CBOR. Absent for `SIGKILL`, which cannot be caught at all.
pub const CRASH_SIGNAL: &str = "crash_signal";

/// Liveness lock the solver host advisory-locks for its whole lifetime.
/// The OS releases it on ANY process death (including SIGKILL), so a
/// free lock plus a dead owning PID plus no terminal outcome is a crash
/// by construction. See [`crate::status::lock`].
pub const STATUS_LOCK: &str = "status.lock";

/// Written by the server before it kills the solver, and interpreted by
/// the monitor (not the dying host, which on Windows cannot stamp
/// anything) so an intentional Terminate is never misread as a crash and
/// survives a server restart in the kill-then-observe window.
pub const TERMINATE_REQUEST: &str = "terminate_request";

/// Leading fragment of a per-frame vertex bin name (`vert_<N>.bin`).
/// Used directly by the prefix-based sites (`strip_prefix`,
/// `remove_old_files`) that need the fragment rather than a finished
/// filename.
pub const VERT_PREFIX: &str = "vert_";

/// Trailing fragment of a per-frame vertex bin name.
pub const VERT_SUFFIX: &str = ".bin";

/// Solver-written statistics manifest for one run. It fixes object UUIDs,
/// ordering, dynamics types, and supported scalar channels.
pub const STATISTICS_MANIFEST: &str = "statistics_manifest.cbor";

/// Solver input describing stable object identity and exact global topology
/// ranges for per-object statistics analysis.
pub const STATISTICS_INPUT: &str = "statistics_input.cbor";

/// Leading fragment of a per-frame statistics record
/// (`statistics_<N>.cbor`).
pub const STATISTICS_PREFIX: &str = "statistics_";

/// Trailing fragment of a per-frame statistics record.
pub const STATISTICS_SUFFIX: &str = ".cbor";

/// Leading fragment of a per-frame state checkpoint name
/// (`state_<N>.bin.gz`).
pub const STATE_PREFIX: &str = "state_";

/// Trailing fragment of a per-frame state checkpoint name.
pub const STATE_SUFFIX: &str = ".bin.gz";

/// Leading fragment of a per-frame rest-shape name (`plastic_<N>.bin.gz`).
pub const PLASTIC_PREFIX: &str = "plastic_";

/// Trailing fragment of a per-frame rest-shape name.
pub const PLASTIC_SUFFIX: &str = ".bin.gz";

/// Leading fragment of a per-frame friction-memory name
/// (`friction_<N>.bin.gz`).
pub const FRICTION_PREFIX: &str = "friction_";

/// Trailing fragment of a per-frame friction-memory name.
pub const FRICTION_SUFFIX: &str = ".bin.gz";

/// Leading fragment of a per-frame run-state name (`runstate_<N>.bin.gz`).
pub const RUNSTATE_PREFIX: &str = "runstate_";

/// Trailing fragment of a per-frame run-state name.
pub const RUNSTATE_SUFFIX: &str = ".bin.gz";

/// Leading fragment of a per-frame statistics-tracking name
/// (`statstate_<N>.bin.gz`).
pub const STATSTATE_PREFIX: &str = "statstate_";

/// Trailing fragment of a per-frame statistics-tracking name.
pub const STATSTATE_SUFFIX: &str = ".bin.gz";

/// Leading fragment of a per-frame display-pin name (`display_pin_<N>.bin`):
/// the scripted positions, at that frame's time, of the Blender vertices an
/// exact SOLID pin holds.
pub const DISPLAY_PIN_PREFIX: &str = "display_pin_";

/// Trailing fragment of a per-frame display-pin name.
pub const DISPLAY_PIN_SUFFIX: &str = ".bin";

/// The scene's build-time solver payload (mesh topology, per-element
/// properties and parameters, constraints). Written once per run, since
/// nothing in it changes as the simulation advances; the one part that does,
/// the rest shape that plasticity creeps, is also written per frame as
/// `plastic_<N>.bin.gz`.
pub const DATASET: &str = "dataset.bin.gz";

/// The collision/render mesh the solver was built from. Written once per run.
pub const MESHSET: &str = "meshset.bin.gz";

/// Marks an output directory as using the split checkpoint layout, where
/// `dataset.bin.gz` is written once and the rest shape a plastic scene creeps
/// (the `inv_rest*` matrices and rest angles) is also written per frame as
/// `plastic_<N>.bin.gz`. Written once, beside the dataset, and never pruned,
/// so its presence is an exact witness of which scheme produced the
/// checkpoints. Without it, a missing per-frame file is ambiguous: the dataset
/// always holds SOME rest shape, so the question is which frame's it is, and a
/// directory whose dataset is rewritten every save wants the opposite handling
/// from one where this checkpoint's shape was deleted.
pub const CHECKPOINT_LAYOUT: &str = "checkpoint_layout.txt";

/// Contents of `CHECKPOINT_LAYOUT`. Only the file's existence is load-bearing;
/// the text is here so someone who finds it in an output directory can tell
/// what it asserts.
pub const CHECKPOINT_LAYOUT_NOTE: &str = concat!(
    "This directory uses the split checkpoint layout.\n",
    "  dataset.bin.gz    build-time solver payload, written once\n",
    "  meshset.bin.gz    build-time mesh, written once\n",
    "  state_<N>.bin.gz  per-frame positions\n",
    "  plastic_<N>.bin.gz  per-frame rest shape (inverse rest matrices and\n",
    "                      rest bend angles), which plasticity creeps away\n",
    "                      from the build-time values held in the dataset.\n",
    "                      Paired 1:1 with state_<N>.bin.gz whenever some\n",
    "                      material has plasticity enabled.\n",
    "  friction_<N>.bin.gz per-frame friction memory: where each frictional\n",
    "                      contact stuck, carried from step to step. Paired\n",
    "                      1:1 with state_<N>.bin.gz whenever some pair of\n",
    "                      the scene can carry friction.\n",
    "  runstate_<N>.bin.gz per-frame rotational run state a step carries to\n",
    "                      the next: the Cosserat rod frames and their\n",
    "                      history, the SAND grains' spin, and the PDRD\n",
    "                      bodies' running rotation. Paired 1:1 with\n",
    "                      state_<N>.bin.gz whenever the scene has any.\n",
    "  statstate_<N>.bin.gz per-frame timeline-statistics tracking: each\n",
    "                      object's rest area, length and volume and its\n",
    "                      previous location, velocity and positions, which\n",
    "                      the next frame's statistics are measured against.\n",
    "                      Paired 1:1 with state_<N>.bin.gz whenever the\n",
    "                      scene records timeline statistics.\n",
);

/// Per-frame vertex bin written by the solver as `vert_<N>.bin`.
/// Defined in terms of `VERT_PREFIX`/`VERT_SUFFIX` so the fragment and
/// full-name forms cannot drift.
pub fn vert_filename(frame: i32) -> String {
    format!("{VERT_PREFIX}{frame}{VERT_SUFFIX}")
}

/// Per-frame solver statistics written as `statistics_<N>.cbor`.
pub fn statistics_filename(frame: i32) -> String {
    format!("{STATISTICS_PREFIX}{frame}{STATISTICS_SUFFIX}")
}

/// Per-frame state checkpoint written by the solver as `state_<N>.bin.gz`.
/// Defined in terms of `STATE_PREFIX`/`STATE_SUFFIX` so the fragment and
/// full-name forms cannot drift.
pub fn state_filename(frame: i32) -> String {
    format!("{STATE_PREFIX}{frame}{STATE_SUFFIX}")
}

/// Per-frame rest shape written by the solver as
/// `plastic_<N>.bin.gz`, alongside the `state_<N>.bin.gz` it belongs to.
/// Present only for a scene that has plasticity enabled on some material.
/// Defined in terms of `PLASTIC_PREFIX`/`PLASTIC_SUFFIX` so the fragment and
/// full-name forms cannot drift.
pub fn plastic_filename(frame: i32) -> String {
    format!("{PLASTIC_PREFIX}{frame}{PLASTIC_SUFFIX}")
}

/// Per-frame friction memory written by the solver as `friction_<N>.bin.gz`,
/// alongside the `state_<N>.bin.gz` it belongs to: the contacts that were
/// sticking at that frame and the slip each carried. Present only for a scene
/// in which some pair can carry friction. Defined in terms of
/// `FRICTION_PREFIX`/`FRICTION_SUFFIX` so the fragment and full-name forms
/// cannot drift.
pub fn friction_filename(frame: i32) -> String {
    format!("{FRICTION_PREFIX}{frame}{FRICTION_SUFFIX}")
}

/// Per-frame run state written by the solver as `runstate_<N>.bin.gz`,
/// alongside the `state_<N>.bin.gz` it belongs to: the rotational state a step
/// reads from the one before it beside the positions (Cosserat frames, grain
/// spin, PDRD running rotation). Present only for a scene that carries some.
/// Defined in terms of `RUNSTATE_PREFIX`/`RUNSTATE_SUFFIX` so the fragment and
/// full-name forms cannot drift.
pub fn runstate_filename(frame: i32) -> String {
    format!("{RUNSTATE_PREFIX}{frame}{RUNSTATE_SUFFIX}")
}

/// Per-frame timeline-statistics tracking written by the solver as
/// `statstate_<N>.bin.gz`, alongside the `state_<N>.bin.gz` it belongs to:
/// what the next frame's statistics are measured against (each object's rest
/// area, length and volume, and its previous location, velocity and
/// positions). Present only for a scene that records timeline statistics.
pub fn statstate_filename(frame: i32) -> String {
    format!("{STATSTATE_PREFIX}{frame}{STATSTATE_SUFFIX}")
}

/// Per-frame display-pin positions written by the solver as
/// `display_pin_<N>.bin`, alongside the `vert_<N>.bin` of the same frame.
/// Present only for a scene whose export carries display-pin blocks.
/// Defined in terms of `DISPLAY_PIN_PREFIX`/`DISPLAY_PIN_SUFFIX` so the
/// fragment and full-name forms cannot drift.
pub fn display_pin_filename(frame: i32) -> String {
    format!("{DISPLAY_PIN_PREFIX}{frame}{DISPLAY_PIN_SUFFIX}")
}
