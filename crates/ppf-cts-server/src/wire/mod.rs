// File: crates/ppf-cts-server/src/wire/mod.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Per-connection wire-protocol handler on top of `tokio::net::TcpStream`.
//
// Three paths after the 4-byte header:
//   * TCMD: text command line, dispatch to engine, send JSON status.
//   * JSON: JSON request line; sub-handler keyed by `request` field
//     (upload_atomic, upload_notify_staged, data_send, data_receive,
//     notebook_send, notebook_delete).
//   * BDAT: drain bytes, ack with `BINARY_OK`.
//
// The TCMD response shape is the protocol contract: every status
// poll the addon makes goes through this code. A field added to it is one an
// older add-on does not read, so additions keep the meaning of every field
// already there. Among them, `run_id`: the launch id the solver stamps on its
// status record, of the run whose frame and verdict the answer reports. It is
// the same for every answer about one run and changes when the server is told
// of another launch, whether this server started it or a notebook did. Empty
// says nothing of any run: a selection of another project clears it (and a
// crash it rebuilds from the record sets it), and the record is told again.
// A Start or Resume keeps the previous run's id until the server reads the
// new run's first record, so the first new id after a client's own Start or
// Resume is its run's, and any other id it has not seen is a run it did not
// start.
// Beside it, `run_start_frame`: the frame the run `run_id` names started from,
// as the solver stamps it on its status record: 0 for a fresh start, the
// checkpoint frame a resume loads (a resume with no checkpoint to load says 0
// and is refused before it writes or discards a frame). The session's frames
// at or below it are the earlier runs' and the run keeps them; those above it
// are the run's own, and the earlier runs' frames there are discarded once it
// initializes. It changes only together with `run_id`, so it is always the
// start of the run `run_id` names. `null` when `run_id` is empty, or when the
// record does not say (one written by a solver older than the field): then
// nothing is known of where the run began.
// Beside them, `run_parent_id`: the launch id of the run whose output the run
// `run_id` names resumed from, as its status record says: the run whose
// record the session held when it started, so the session's frames at or
// below `run_start_frame` are the ones the session held under that run. Empty
// when `run_id` is empty, when the run started at frame 0 (a fresh start,
// which keeps no earlier frame), when no record was there, or when the record
// does not say (an older solver): then none of the frames below the start is
// known to be any run's. It changes only together with `run_id`.
// And `start_refused`, on the answer to a start or resume request: why the
// request started no solver for the run it asked for (see START_REFUSED).

use ppf_cts_disk::PathExt as _;
use std::collections::HashMap;

use ppf_cts_core::effects::Effect;
use ppf_cts_core::events::Event;
use ppf_cts_core::state::{ServerState, Solver};
use ppf_cts_formats::files::{DATA_PICKLE, PARAM_PICKLE, SCENE_INFO_JSON};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::easy_parse::{self, get as get_arg};
use crate::engine::{LaunchOutcome, ServerEngine};
use crate::error::ServerError;
use crate::executor::EffectExecutor;
use crate::protocol::{
    read_header, read_line, write_json_line, HEADER_BDAT, HEADER_JSON, HEADER_TCMD,
};
use crate::response::build_response;

mod data;
mod force_field;
mod notebook;
pub(crate) mod upload;

const MAX_TCMD_BYTES: usize = 64 * 1024;
const MAX_JSON_LINE_BYTES: usize = 64 * 1024;

/// Upper bound on a single JSON-path payload (`data_send`,
/// `upload_atomic`, `notebook_send`). The client declares the byte
/// count in the JSON header line; without a ceiling, a hostile or
/// buggy declaration of e.g. 0xFFFFFFFFFFFF would drive
/// `read_exact_n_chunked` into a multi-terabyte allocation before a
/// single payload byte is read. 4 GiB sits well above the largest
/// legitimate pickle (`data_receive` streams session artifacts of a
/// few hundred MB) while still rejecting absurd declarations fast.
/// Kept here next to MAX_TCMD_BYTES / MAX_JSON_LINE_BYTES so all wire
/// input bounds live in one place; the TCMD 64 KB bound is too small
/// to reuse for these payloads.
pub(super) const MAX_PAYLOAD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Run the per-connection handler to completion. Errors during
/// reading/writing log and return; the caller drops the socket. Owns
/// the socket halves so we can split read/write across awaits.
pub async fn handle_connection(
    stream: tokio::net::TcpStream,
    peer: std::net::SocketAddr,
    engine: ServerEngine,
    executor: std::sync::Arc<dyn EffectExecutor>,
) {
    let (mut reader, mut writer) = stream.into_split();
    // A connection that sends no header is not a client: it is dropped, or
    // its open request would hold the idle stop off for good (a peer that
    // vanished without closing, or one that only connected).
    let header = match tokio::time::timeout(HEADER_TIMEOUT, read_header(&mut reader)).await {
        Err(_) => {
            log::warn!(target: "ppf::wire", "{peer}: no header within {} s; dropped", HEADER_TIMEOUT.as_secs());
            return;
        }
        Ok(Ok(Some(h))) => h,
        Ok(Ok(None)) => {
            log::debug!(target: "ppf::wire", "{peer}: clean disconnect before header");
            return;
        }
        Ok(Err(e)) => {
            log::warn!(target: "ppf::wire", "{peer}: header read: {e}");
            return;
        }
    };

    let result = if &header == HEADER_TCMD {
        handle_tcmd(&mut reader, &mut writer, &engine, executor.as_ref(), peer).await
    } else if &header == HEADER_JSON {
        handle_json(&mut reader, &mut writer, &engine, executor.as_ref(), peer).await
    } else if &header == HEADER_BDAT {
        data::handle_bdat(&mut reader, &mut writer, peer).await
    } else {
        log::warn!(target: "ppf::wire", "{peer}: unknown header {:?}", String::from_utf8_lossy(&header));
        let payload = ServerError::UnknownHeader(hex_string(&header)).into_response();
        let _ = write_json_line(&mut writer, &payload).await;
        Ok(())
    };

    if let Err(e) = result {
        log::warn!(target: "ppf::wire", "{peer}: handler error: {e}");
    }
    drain(&mut reader, &mut writer, peer).await;
}

/// How long a new connection may take to send its four header bytes.
const HEADER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// How long a connection answered is read for what its client is still
/// sending, counted from the last byte.
const DRAIN_IDLE: std::time::Duration = std::time::Duration::from_secs(5);

/// Read what the client still sends once it has its answer. An upload refused
/// before its payload was read was closed with the payload on the way, which
/// resets the connection: the client got a broken pipe in place of the reason.
async fn drain<R, W>(reader: &mut R, writer: &mut W, peer: std::net::SocketAddr)
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    // The answer ends here, which is what a client reading to the end waits
    // for. A client already gone has nothing left to receive.
    if writer.shutdown().await.is_err() {
        return;
    }
    let mut sink = [0u8; 65536];
    let mut read: u64 = 0;
    while read <= MAX_PAYLOAD_BYTES {
        match tokio::time::timeout(DRAIN_IDLE, reader.read(&mut sink)).await {
            Ok(Ok(0)) | Ok(Err(_)) => return,
            Ok(Ok(n)) => read += n as u64,
            Err(_) => break,
        }
    }
    log::debug!(target: "ppf::wire", "{peer}: closed with {read} byte(s) drained and more to come");
}

fn hex_string(buf: &[u8]) -> String {
    let mut s = String::with_capacity(buf.len() * 2);
    for b in buf {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

// ---------------------------------------------------------------------------
// TCMD path

async fn handle_tcmd<R, W>(
    reader: &mut R,
    writer: &mut W,
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    peer: std::net::SocketAddr,
) -> std::io::Result<()>
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    // TCMD wire: the 4-byte header is followed by a big-endian u32
    // length prefix, then exactly that many payload bytes (the
    // `--key value` argument string). Earlier versions of this
    // handler read until EOF instead, relying on the client calling
    // shutdown(SHUT_WR) to signal end-of-input: that worked on POSIX
    // but on Windows tokio doesn't reliably surface the half-close
    // as Ok(0) to AsyncRead, so the read loop hung forever and
    // connections piled up in FIN_WAIT_2 state until the server
    // stopped accepting new requests entirely.
    let mut len_buf = [0u8; 4];
    if let Err(e) = crate::protocol::read_full(reader, &mut len_buf).await {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            log::debug!(target: "ppf::wire", "{peer}: empty TCMD (no length prefix)");
            return Ok(());
        }
        return Err(e);
    }
    let payload_len = u32::from_be_bytes(len_buf) as usize;
    if payload_len > MAX_TCMD_BYTES {
        // Said, not closed on: a bare close reads as a server that is gone.
        let mut resp = ServerError::BadRequest(format!(
            "TCMD payload length {payload_len} exceeds max {MAX_TCMD_BYTES}"
        ))
        .into_tcmd_response();
        if let Value::Object(ref mut obj) = resp {
            crate::response::insert_identity(obj, engine.config());
        }
        return write_response(writer, &resp).await;
    }
    let buf = if payload_len == 0 {
        Vec::new()
    } else {
        crate::protocol::read_exact_n_chunked(reader, payload_len).await?
    };

    if buf.is_empty() {
        log::debug!(target: "ppf::wire", "{peer}: empty TCMD");
        return Ok(());
    }

    let line = match std::str::from_utf8(&buf) {
        Ok(s) => s,
        Err(e) => {
            let resp = ServerError::TextDecode(e.to_string()).into_response();
            return write_response(writer, &resp).await;
        }
    };
    let args = match easy_parse::parse_checked(line) {
        Ok(args) => args,
        Err(key) => {
            // Said, not answered as a ping: a `--request` with its value
            // missing is not a poll, and the client would wait for an effect
            // that never comes.
            let mut resp = ServerError::BadRequest(format!("--{key} has no value")).into_tcmd_response();
            if let Value::Object(ref mut obj) = resp {
                crate::response::insert_identity(obj, engine.config());
            }
            return write_response(writer, &resp).await;
        }
    };

    let name = match get_arg(&args, "name") {
        Some(n) => n.to_string(),
        None => {
            let resp = ServerError::NoId.into_response();
            return write_response(writer, &resp).await;
        }
    };

    // The server (not the addon) decides where project data lives:
    // `make_root` pins every project under
    // `~/.local/share/ppf-cts/git-<branch>/<name>` (POSIX) or the
    // Windows / `PPF_CTS_DATA_ROOT` equivalent. The canonical root
    // flows back to the addon via this status response's `root`
    // field, which it stores in `state.remote_root` and uses for
    // subsequent uploads.
    let root = match crate::upload::make_root(&name, engine.config()) {
        Ok(root) => root.to_string_lossy().into_owned(),
        Err(e) => {
            let mut resp = ServerError::BadName(e).into_response();
            if let Value::Object(ref mut obj) = resp {
                crate::response::insert_identity(obj, engine.config());
            }
            return write_response(writer, &resp).await;
        }
    };
    // Hydrate engine state from disk before dispatching: read the
    // upload identity, hashes, and on-disk artifact presence so the
    // engine's `data` and `build` fields reflect what the previous
    // process (or an external builder like JupyterLab) left behind.
    // Without this, a server restart against an existing project
    // would report `data="NO_DATA"` even with `data.pickle` and
    // `app_state.pickle` on disk.
    let request = get_arg(&args, "request");
    if let Some(req) = request {
        log::debug!(target: "ppf::wire", "{peer}: TCMD request name={name} request={req}");
    }
    let event = match request_event(&args) {
        Ok(event) => event,
        Err(refusal) => {
            let mut resp = refusal.into_tcmd_response();
            if let Value::Object(ref mut obj) = resp {
                crate::response::insert_identity(obj, engine.config());
            }
            return write_response(writer, &resp).await;
        }
    };
    if request.is_none() {
        log::debug!(target: "ppf::wire", "{peer}: TCMD ping name={name}");
    }
    // The selection and the request are applied together, to the state the
    // project's files were read for; when another request changed the state
    // meanwhile, the files are read again.
    let (effects, answered, launch) = loop {
        let (s, version) = engine.state_and_version();
        // A status ping of the project being deleted is answered with the
        // state as the Delete left it, its files not read: read half
        // removed, they could not be examined, and the ping was answered
        // with that error instead of the project's status. The selection is
        // left alone as well (`select_and_request`). With another project
        // selected meanwhile, the project is answered as the Delete leaves
        // it, with no files and no root: answered with the selected one's
        // state, it read as busy with that project.
        if event.is_none() && engine.is_deleting(&root) {
            let left = if s.name == name {
                s
            } else {
                ServerState { name: name.clone(), ..ServerState::default() }
            };
            break (vec![], left, None);
        }
        // A request acts on the project's files, which are going away. A
        // Delete accepted after this check changes the version, and the loop
        // looks again.
        if event.is_some() && engine.is_deleting(&root) {
            let why = format!("The project {name} is still being deleted; send it again.");
            let mut resp = ServerError::ProjectDeleting(why).into_response();
            if let Value::Object(ref mut obj) = resp {
                crate::response::insert_identity(obj, engine.config());
            }
            return write_response(writer, &resp).await;
        }
        // Ending the other solvers includes the run this server still tracks
        // for another project (the artist quit that session and opened this
        // one). It ends as a Terminate from its own project would, which
        // frees the server to select this one.
        let end_tracked_run = request == Some(KILL_OTHER_SOLVERS)
            && s.name != name
            && matches!(s.solver, Solver::Running | Solver::Saving);
        let superseded = engine.supersedes(&root);
        let leaves_build = matches!(
            event,
            Some(
                Event::BuildRequested { .. }
                    | Event::CancelBuildRequested
                    | Event::DeleteRequested
                    | Event::TerminateRequested
                    | Event::KillOtherSolversRequested
            )
        );
        let project = match reconcile_for_request(&name, &root, &s.name, ppf_cts_core::transitions::reads_unbuilt(&s), superseded, leaves_build) {
            Ok(project) => project,
            Err(e) => {
                let why = format!("The session of project {name} cannot be examined: {e}");
                let mut resp = ServerError::SessionUnreadable(why).into_response();
                if let Value::Object(ref mut obj) = resp {
                    crate::response::insert_identity(obj, engine.config());
                }
                return write_response(writer, &resp).await;
            }
        };
        let applied = event.clone().map(|e| read_with_project(e, &root));
        if let Some(done) =
            engine.select_and_request(version, end_tracked_run, project, &name, applied)
        {
            break done;
        }
    };
    // A Build, Cancel Build or Delete the state machine did not take up says
    // why: answered as a plain status, the client read the project's status
    // with no word of its request, and waited on a build that never began.
    let mut request_refused = event
        .as_ref()
        .and_then(|e| refused_request_reason(e, &effects, &answered));
    let mut effects = effects;
    if let Some(reason) = unreachable_save_reason(engine, &effects, &answered) {
        effects.retain(|fx| !matches!(fx, Effect::DoRequestSaveAndQuit { .. }));
        request_refused = Some(reason);
    }
    // A Start or Resume that starts nothing says so in its answer.
    let mut start_refused = effects.iter().find_map(|fx| match fx {
        Effect::DoRefuseLaunch { reason } => Some(reason.clone()),
        _ => None,
    });
    for fx in effects {
        executor.execute(fx, engine).await;
    }
    if let Some(seq) = launch {
        start_refused = match engine.launch_outcome(seq).await {
            Some(LaunchOutcome::Followed) => Some(FOLLOWED_RUN_REFUSAL.to_string()),
            Some(LaunchOutcome::NotStarted) => Some(NOT_STARTED_REFUSAL.to_string()),
            Some(LaunchOutcome::Spawned) | None => None,
        };
    }

    // The selection did not move: the selected project builds or runs, and
    // the server stays on it (see `ServerState::is_busy`). The request is
    // not applied, since it would act on the busy project, and the answer
    // says so instead of reporting that project's status as this one's.
    if answered.name != name {
        let resp = busy_answer(&answered, &root, engine.config());
        return write_response(writer, &resp).await;
    }

    // The state as the effects left it, while it is still this project's;
    // once another request has selected another project, this project's
    // state as the request left it.
    let now = engine.state();
    let state = if now.name == name { now } else { answered };
    // The answer samples the GPU and reads the project's files, either of which
    // can take seconds: on a runtime worker that held every other connection
    // and the monitor with it.
    let config = engine.config().clone();
    let killed = request == Some(KILL_OTHER_SOLVERS);
    let refusal = start_refused.unwrap_or_default();
    // None: the request was taken up, or was not one of those four.
    let request_refusal = match request_refused {
        Some(reason) => reason,
        None => String::new(),
    };
    let response = tokio::task::spawn_blocking(move || {
        status_answer(&state, &config, &root, killed, &refusal, &request_refusal)
    })
    .await
    .map_err(std::io::Error::other)?;
    write_response(writer, &response).await
}

/// Response field: on the answer to a build, cancel_build, delete or
/// save_and_quit request the server did not take up, why; empty when it took it up, and on every
/// other answer. The answer's `error` carries it too when it has no error of
/// its own, as `start_refused` does for a start.
const REQUEST_REFUSED: &str = "request_refused";

/// A Save and Quit with no run to reach is refused in its answer and not
/// carried out, so the state keeps the verdict of the run that ended. One the
/// state took up (it moved to Saving) is carried out instead: the executor
/// reports a run it cannot reach on the state, which leaves Saving with it.
fn unreachable_save_reason(engine: &ServerEngine, effects: &[Effect], answered: &ServerState) -> Option<String> {
    if answered.solver == ppf_cts_core::state::Solver::Saving {
        return None;
    }
    effects.iter().find_map(|fx| match fx {
        Effect::DoRequestSaveAndQuit { root } => crate::executor::save_refusal(engine, root),
        _ => None,
    })
}

/// Why the server did not take up `event`, a Build, Cancel Build or Delete,
/// given the `effects` it produced and the `state` it was judged on; None
/// when it was taken up or is another request. The reasons are the guards of
/// those three transitions, in the order the reducer tests them.
pub(crate) fn refused_request_reason(
    event: &Event,
    effects: &[Effect],
    state: &ServerState,
) -> Option<String> {
    use ppf_cts_core::state::{Build, Data};
    let building = state.build == Build::Building;
    match event {
        Event::BuildRequested { .. } => {
            if effects.iter().any(|f| matches!(f, Effect::DoSpawnBuild { .. })) {
                return None;
            }
            Some(if state.data != Data::Uploaded {
                "The build was refused: no data of this project has been transferred; transfer it first.".to_string()
            } else if building {
                "The build was refused: a build of this project is already running.".to_string()
            } else if matches!(state.solver, Solver::Running | Solver::Saving) {
                "The build was refused: a run of this project is live; stop it first.".to_string()
            } else {
                "The build was refused.".to_string()
            })
        }
        Event::CancelBuildRequested => {
            if effects.iter().any(|f| matches!(f, Effect::DoCancelBuild)) {
                return None;
            }
            Some("The cancel was refused: no build of this project is running.".to_string())
        }
        Event::DeleteRequested => {
            if effects.iter().any(|f| matches!(f, Effect::DoDeleteProjectData { .. })) {
                return None;
            }
            Some(if state.root.is_empty() {
                "The delete was refused: this project has no data on the server.".to_string()
            } else if building {
                "The delete was refused: a build of this project is running; cancel it first.".to_string()
            } else {
                "The delete was refused.".to_string()
            })
        }
        _ => None,
    }
}

/// Put `reason` in an answer as [`REQUEST_REFUSED`], and in its `error` when
/// it has none of its own.
pub(crate) fn insert_request_refusal(response: &mut Value, reason: &str) {
    if let Value::Object(obj) = response {
        if !reason.is_empty() && obj.get("error").and_then(Value::as_str).is_none_or(str::is_empty) {
            obj.insert("error".into(), json!(reason));
        }
        obj.insert(REQUEST_REFUSED.into(), json!(reason));
    }
}

/// The answer to a TCMD whose project the server did not move to, because it
/// builds or runs `answered` (the ProjectBusy envelope); `root` is the root of
/// the project the request named, whose other solvers it counts.
pub(crate) fn busy_answer(answered: &ServerState, root: &str, config: &crate::EngineConfig) -> Value {
    // A run can also be ended from here, which is what a client offers
    // when the count below is not zero; a build cannot.
    let (what, way_out) = if answered.build == ppf_cts_core::state::Build::Building {
        ("a build", "or cancel it from that project")
    } else {
        ("a run", "stop it from that project, or stop the other solvers from this one")
    };
    let mut resp = ServerError::ProjectBusy(format!(
        "The server is busy with {what} of project '{}'. Wait for it to end, \
         {way_out}, then retry.",
        answered.name
    ))
    .into_response();
    if let Value::Object(ref mut obj) = resp {
        crate::response::insert_identity(obj, config);
        // Which project the server is on, and with what, for a client
        // to show as its status in place of a status it was not given.
        obj.insert(BUSY_PROJECT.into(), json!(answered.name));
        obj.insert(BUSY_WITH.into(), json!(what.trim_start_matches("a ")));
        insert_other_solvers(obj, root, false);
    }
    resp
}

/// The status answer to a TCMD about the project at `root` in `state`:
/// `killed` after a kill of the other solvers, `refusal` why a Start or Resume
/// started nothing (empty otherwise).
pub(crate) fn status_answer(
    state: &ServerState,
    config: &crate::EngineConfig,
    root: &str,
    killed: bool,
    refusal: &str,
    request_refusal: &str,
) -> Value {
    let mut response = build_response(state, config);
    if let Value::Object(ref mut obj) = response {
        obj.entry("stdout".to_string()).or_insert_with(|| Value::String(String::new()));
        obj.entry("stderr".to_string()).or_insert_with(|| Value::String(String::new()));
        // After a kill request the count is what the kill left, so a
        // solver just signalled and still exiting is not announced again.
        insert_other_solvers(obj, root, killed);
        if !refusal.is_empty() && obj.get("error").and_then(Value::as_str).is_none_or(str::is_empty) {
            obj.insert("error".into(), json!(refusal));
        }
        obj.insert(START_REFUSED.into(), json!(refusal));
    }
    insert_request_refusal(&mut response, request_refusal);
    response
}

/// Response field: on the answer to a start or resume request, why it started
/// no solver for the run it asked for; empty when it did, and on every other
/// answer. The answer's `error` carries it too when it has no error of its
/// own. Without it a request the server did not take up over a run already at
/// work (one found running before the server named it, or another client's)
/// was answered BUSY, as a run begun, and the client took the next run the
/// server named for its own.
const START_REFUSED: &str = "start_refused";
/// The launch found a run of the project started outside at work, and the
/// server follows that run.
const FOLLOWED_RUN_REFUSAL: &str = "This run was not started: a run of this project started \
     outside the add-on is already at work, and the server follows it.";
/// The launch was refused or failed (the answer's error says why), or the run
/// was ended or replaced before it was carried out.
const NOT_STARTED_REFUSAL: &str = "This run was not started.";

/// The TCMD request that ends the solvers that are not the named project's.
const KILL_OTHER_SOLVERS: &str = "kill_other_solvers";
/// Response field: how many solvers run that are not the named project's.
/// A client offers [`KILL_OTHER_SOLVERS`] when it is not zero.
const OTHER_SOLVERS: &str = "other_solvers";

/// Response field: the projects those solvers run, by name, for the ones
/// whose command line says. A client names them beside the count.
const OTHER_SOLVER_PROJECTS: &str = "other_solver_projects";
/// Refusal fields: the project a busy server stays on, and whether it is
/// busy with a `build` or a `run` of it.
const BUSY_PROJECT: &str = "busy_project";
const BUSY_WITH: &str = "busy_with";

/// The solvers that are not the project's at `root`, for a response: how
/// many, and the projects they run. After a kill request (`killed`) the
/// answer is what the kill leaves, so a solver just signalled and still
/// exiting is not announced again.
fn insert_other_solvers(obj: &mut serde_json::Map<String, Value>, root: &str, killed: bool) {
    let (count, projects) = if killed {
        // What the kill leaves is zero, and the scan kept for the next second
        // of polls still counted the solvers it ended.
        forget_other_solvers_scan();
        (0, Vec::new())
    } else {
        other_solvers(root)
    };
    obj.insert(OTHER_SOLVERS.into(), json!(count));
    obj.insert(OTHER_SOLVER_PROJECTS.into(), json!(projects));
}

/// How many solvers run that are not the project's at `root`, and the
/// projects they run (sorted, one entry each). A connected add-on polls
/// several times a second and this takes a scan of the process table, so
/// one scan serves a second of polls for the same project.
type OtherSolversScan = (std::time::Instant, String, (usize, Vec<String>));
static LAST_OTHER_SOLVERS: parking_lot::Mutex<Option<OtherSolversScan>> = parking_lot::Mutex::new(None);

/// Drop the scan kept for the next polls: what it counted is no longer so.
fn forget_other_solvers_scan() {
    *LAST_OTHER_SOLVERS.lock() = None;
}

fn other_solvers(root: &str) -> (usize, Vec<String>) {
    use std::time::{Duration, Instant};
    let mut last = LAST_OTHER_SOLVERS.lock();
    if let Some((at, r, found)) = last.as_ref() {
        if r == root && at.elapsed() < Duration::from_secs(1) {
            return found.clone();
        }
    }
    let others = crate::executor::other_solvers(root);
    let mut projects: Vec<String> = others.iter().filter_map(|s| s.project()).collect();
    projects.sort();
    projects.dedup();
    let found = (others.len(), projects);
    *last = Some((Instant::now(), root.to_string(), found.clone()));
    found
}

/// Build a `ProjectSelected` event by reading on-disk artifacts:
/// `data.pickle` and `param.pickle` presence, the `upload_id.txt`
/// identity stamp, the data and param hash files, and
/// `app_state.pickle` (the build_worker's "make() succeeded"
/// marker). `is_resumable` falls out of `project_resumable`, which
/// scans for the solver's `state_<N>.bin.gz` checkpoints, and
/// `crash` from the solver-authored `status.cbor` so a reconnect after a
/// crash reconstructs `Solver::Failed` AND its reason (the in-memory state is
/// gone). The transition layer then advances `state.data` / `state.build` so
/// the addon's status string reflects what survived the restart.
///
/// `selected_name` is the project the engine currently holds, and it decides
/// whether the crash is reconstructed at all: see the `crash` binding.
/// `selected_unbuilt`: the state holds no build of it, so the build's
/// exemptions are read for the same project too (see `exemptions`).
///
/// An error when the session's liveness lock or terminate request cannot be
/// read: whether a run holds it is not known, and the caller refuses the
/// request.
pub(crate) fn reconcile_project_from_disk(
    name: &str,
    root: &str,
    selected_name: &str,
    selected_unbuilt: bool,
    superseded: bool,
) -> std::io::Result<Event> {
    reconcile_for_request(name, root, selected_name, selected_unbuilt, superseded, false)
}

/// [`reconcile_project_from_disk`] for a request that may not need the last
/// build's record: `leaves_build` is set for one that replaces, removes or
/// does not use it, which an unreadable record must not refuse, or nothing
/// could replace the file.
fn reconcile_for_request(
    name: &str,
    root: &str,
    selected_name: &str,
    selected_unbuilt: bool,
    superseded: bool,
    leaves_build: bool,
) -> std::io::Result<Event> {
    use std::path::PathBuf;

    let root_path = PathBuf::from(root);
    let has_data = root_path.join(DATA_PICKLE).disk_exists();
    let has_param = root_path.join(PARAM_PICKLE).disk_exists();
    // The marker of a build of the payload on disk: an upload that replaces
    // the payload removes it as it lands, and a build as it begins.
    let has_app = crate::executor::build_marker(&root_path).disk_exists();
    let is_resumable =
        ppf_cts_core::datamodel::project_resumable(&root_path);
    // Reconstruct a crash from the on-disk status.cbor (the in-memory
    // Solver::Failed is gone after a restart): a terminal Crashed outcome, or
    // a non-terminal record whose owning process is confirmed dead (liveness
    // lock free AND pid gone) and was not an intentional terminate. A
    // still-live solver (lock held) reports None here and is re-adopted as
    // Running by the monitor's live-adoption path.
    //
    // Only when the SELECTION CHANGES. The same-project branch of
    // `Event::ProjectSelected` preserves the in-memory solver state and
    // discards this field, while a connected addon stamps the project name on
    // a status poll several times a second. Reconstructing there would read
    // all of `stdout.log` and all of `error.log` on every poll, for a value
    // nothing reads; a crashed multi-frame run's stdout is routinely tens of
    // megabytes.
    //
    // The report is rendered by the SAME `render_crash` the live path uses. A
    // crash the server classified itself is sealed into `status.cbor` when it
    // is classified, so the usual reconnect reads back a terminal Crashed and
    // reproduces the live report. The non-terminal branch below covers a
    // record nothing sealed (the server was not running when the solver
    // died), and what it can name is limited to what is on disk: the
    // launcher's exit status is an in-memory witness, so a kill that left no
    // signal record comes back as "no cause recorded".
    //
    // The crash goes with the launch id of the record it is rebuilt from:
    // that record is then no news to the state, while one a later launch
    // writes is. The record's start frame and the run it resumed from go with
    // its launch id.
    //
    // Not from a record a launch on its way for the project superseded
    // (`superseded`, ServerEngine::supersedes, read before the record): a
    // Start or Resume took that run's verdict back, and the launch removes
    // the record as it begins. A Terminate before the launch leaves the
    // project at rest with the record still there for that moment.
    let (crash, run_id, run_start_frame, run_parent_id) = if name == selected_name || superseded {
        (None, String::new(), None, String::new())
    } else {
        use ppf_cts_formats::status::{self, Outcome};
        let out = ppf_cts_formats::files::session_output_dir(&root_path);
        // The records of the crash as the monitor reports them with a live one
        // (monitor::crash_records): unreadable ones are named in the report.
        let reconciled = |sub_kind: ppf_cts_formats::status::CrashKind, detail: &str| {
            let (violations, rendered) = crate::monitor::crash_records(
                &root_path,
                crate::monitor::render_crash(sub_kind, detail, &root_path),
            );
            ppf_cts_core::events::ReconciledCrash { kind_tag: sub_kind.tag().to_string(), rendered, violations }
        };
        match status::read(&out) {
            // The launcher's exit status belongs to a process this server may
            // never have spawned, so the only evidence a reconnect can read
            // for a run that died without an outcome is what the solver left
            // on disk.
            Ok(Some(rec)) => match crate::monitor::ended_outcome(&out, &rec)? {
                Some(Outcome::Crashed { sub_kind, detail }) => (
                    Some(reconciled(sub_kind, &detail)),
                    rec.launch_id,
                    rec.start_frame,
                    rec.parent_launch_id,
                ),
                _ => (None, String::new(), None, String::new()),
            },
            // No record: no run of the session to report.
            Ok(None) => (None, String::new(), None, String::new()),
            // A record that cannot be read: the crash of the run that tore it
            // (monitor::unreadable_outcome), which names no run; none for another
            // format version's record, or a session held or terminated.
            Err(e) => match crate::monitor::unreadable_outcome(&out, &e)? {
                Some(Outcome::Crashed { sub_kind, detail }) => (
                    Some(reconciled(sub_kind, &detail)),
                    String::new(),
                    None,
                    String::new(),
                ),
                _ => (None, String::new(), None, String::new()),
            },
        }
    };

    let upload_id = if has_data && has_param {
        // No id beside a payload is the project of an older upload (the
        // empty id); an id that cannot be read is an error.
        match crate::upload::read_upload_id(&root_path) {
            Ok(id) => id,
            Err(crate::upload::UploadError::MissingId(_)) => String::new(),
            Err(crate::upload::UploadError::Unreadable(e)) => return Err(e),
        }
    } else {
        String::new()
    };
    let data_hash = crate::upload::read_data_hash(&root_path)?;
    let param_hash = crate::upload::read_param_hash(&root_path)?;
    // BuildMetadata is the only event that normally sets total_frames,
    // and it only fires during a fresh build. So a re-select of a
    // previously-built project (typically the connect probe routing
    // through __probe__ and back to the real project) leaves
    // total_frames at 0 -- which makes the response shape suppress
    // the progress field entirely (shape::insert_progress requires
    // total_frames > 0), and the addon's progress bar sits at 0.
    // Read it back from scene_info.json's "Total Frames" so the
    // transition layer can rehydrate the field without forcing a
    // rebuild.
    let total_frames = match read_total_frames_from_scene_info(&root_path) {
        Ok(n) => n,
        // A summary that does not parse refuses nothing: every answer names it
        // in `scene_info_error`, and refusing here would also refuse the
        // Build, Transfer and Delete that replace it.
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => 0,
        Err(e) => return Err(e),
    };
    // What Allow Existing Intersections exempted in the project's last
    // successful build, so a reconnect keeps drawing it. Only when the
    // project is built and the selection changes, or the state holds no build
    // of the selected project (one built outside the server, which the
    // same-project branch takes up): otherwise that branch discards it, and a
    // status poll stamps the project name several times a second.
    let exemptions = if (name == selected_name && !selected_unbuilt) || !has_app {
        vec![]
    } else {
        match crate::executor::read_build_exemptions(root) {
            Ok(records) => records,
            // Every answer over the built project names the damage
            // (`scene_info_error`), as for an unusable scene description.
            Err(e) if leaves_build => {
                log::warn!(target: "ppf::wire", "{e}; this request does not use it");
                vec![]
            }
            Err(e) => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, e)),
        }
    };

    Ok(Event::ProjectSelected {
        name: name.to_string(),
        root: root.to_string(),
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
    })
}

/// The frame of the latest checkpoint in the session of the project at
/// `root`, the one a resume without a frame loads; -1 when there is none. A
/// checkpoint at frame 0 (a run saved and quit before its first step) is one
/// to resume from.
fn latest_saved(root: &str) -> i32 {
    saved_frames(root)
        .into_iter()
        .max()
        .map_or(-1, |n| i32::try_from(n).unwrap_or(i32::MAX))
}

/// The frames of every checkpoint in the session of the project at `root`.
fn saved_frames(root: &str) -> Vec<u64> {
    let out = ppf_cts_formats::files::session_output_dir(std::path::Path::new(root));
    ppf_cts_core::datamodel::list_saved_states(&out)
}

/// Whether a resume from `from_frame` has a checkpoint to load: none asked
/// for (the latest is loaded), one past the latest (the same), or one on
/// disk at that frame. Checkpoints are sparse: a frame between two has none.
fn frame_saved(root: &str, from_frame: Option<i32>) -> bool {
    let Some(frame) = from_frame.filter(|&n| n >= 0) else {
        return true;
    };
    let saved = saved_frames(root);
    saved.iter().all(|&n| i64::from(frame) > n as i64)
        || saved.iter().any(|&n| n as i64 == i64::from(frame))
}

/// Parse `<root>/scene_info.json`'s `"Total Frames"` string into an
/// `i32`. 0 when the file is missing or has no such field, as for a
/// just-uploaded project that has never been built; a file that cannot be
/// read or parsed, or a field that is not a count, is an error.
fn read_total_frames_from_scene_info(root: &std::path::Path) -> std::io::Result<i32> {
    use std::io::{Error, ErrorKind};
    let path = root.join(SCENE_INFO_JSON);
    let text = match ppf_cts_disk::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(Error::new(e.kind(), format!("{}: {e}", path.display()))),
    };
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| Error::new(ErrorKind::InvalidData, format!("malformed {}: {e}", path.display())))?;
    match v.get("Total Frames") {
        None => Ok(0),
        Some(field) => field
            .as_str()
            .and_then(|s| s.replace(',', "").parse::<i32>().ok())
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidData,
                    format!("{}: \"Total Frames\" is not a count: {field}", path.display()),
                )
            }),
    }
}

/// The request a TCMD's arguments make, before the project's files are read:
/// `None` for a ping or an unknown request. A `--resume_from` that is not a
/// frame number is refused: reading it as absent would resume from the latest
/// checkpoint instead of the frame asked.
pub(crate) fn request_event(args: &easy_parse::Args) -> Result<Option<Event>, ServerError> {
    let Some(req) = get_arg(args, "request") else {
        return Ok(None);
    };
    let resume_from = match get_arg(args, "resume_from") {
        None => None,
        Some(text) => Some(text.parse::<i32>().map_err(|_| {
            ServerError::BadRequest(format!("resume_from {text:?} is not a frame number"))
        })?),
    };
    if let Some(negative) = resume_from.filter(|n| *n < 0) {
        return Err(ServerError::BadRequest(format!(
            "resume_from {negative} is not a frame number"
        )));
    }
    // Keeping the checkpoints is the safe side, and the flag is how a build is
    // asked to: a value that is not 0 or 1 ("true", "yes") read as 0 made the
    // build wipe them.
    let preserve_output = match get_arg(args, "preserve_output") {
        None | Some("0") => false,
        Some("1") => true,
        Some(other) => {
            return Err(ServerError::BadRequest(format!(
                "preserve_output {other:?} is not 0 or 1"
            )));
        }
    };
    // A name that is no request is refused as the JSON path refuses one, not
    // answered as a ping: the client waits for an effect that never comes.
    tcmd_request_to_event(req, resume_from, preserve_output)
        .map(Some)
        .ok_or_else(|| ServerError::UnknownRequest(req.to_string()))
}

/// A request as it is applied, with what it reads from the files of the
/// project at `root`: a resume's latest checkpoint.
pub(crate) fn read_with_project(event: Event, root: &str) -> Event {
    match event {
        Event::ResumeRequested { from_frame, .. } => {
            Event::ResumeRequested {
                from_frame,
                latest_saved: latest_saved(root),
                frame_saved: frame_saved(root, from_frame),
            }
        }
        other => other,
    }
}

/// Map a TCMD `request` string to an engine `Event`. `resume_from`
/// carries the optional `--resume_from` frame for the resume request
/// (`None` resumes from the latest checkpoint). `preserve_output`
/// carries the `--preserve_output 1` flag for the build request, which
/// keeps the `session/output/` checkpoints in place across a rebuild.
fn tcmd_request_to_event(
    req: &str,
    resume_from: Option<i32>,
    preserve_output: bool,
) -> Option<Event> {
    Some(match req {
        "build" => Event::BuildRequested { preserve_output },
        "cancel_build" => Event::CancelBuildRequested,
        "start" => Event::StartRequested,
        "resume" => Event::ResumeRequested { from_frame: resume_from, latest_saved: -1, frame_saved: false },
        "terminate" => Event::TerminateRequested,
        "save_and_quit" => Event::SaveAndQuitRequested,
        "delete" => Event::DeleteRequested,
        KILL_OTHER_SOLVERS => Event::KillOtherSolversRequested,
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// JSON path

async fn handle_json<R, W>(
    reader: &mut R,
    writer: &mut W,
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    peer: std::net::SocketAddr,
) -> std::io::Result<()>
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    let line_bytes = match read_line(reader, MAX_JSON_LINE_BYTES).await {
        Ok(b) => b,
        Err(e) => {
            let resp = ServerError::JsonHeaderRead(e.to_string()).into_response();
            return write_response(writer, &resp).await;
        }
    };
    let trimmed: &[u8] = line_bytes
        .strip_suffix(b"\n")
        .unwrap_or(&line_bytes);
    let req: HashMap<String, Value> = match serde_json::from_slice(trimmed) {
        Ok(v) => v,
        Err(e) => {
            let resp = ServerError::JsonParse(e.to_string()).into_response();
            return write_response(writer, &resp).await;
        }
    };

    let req_type = req.get("request").and_then(Value::as_str).unwrap_or("");
    log::debug!(target: "ppf::wire", "{peer}: JSON request type={req_type}");

    match req_type {
        "upload_atomic" => upload::handle_upload_atomic(reader, writer, engine, executor, &req).await,
        "upload_notify_staged" => upload::handle_upload_notify(writer, engine, executor, &req).await,
        "data_send" => data::handle_data_send(reader, writer, engine, &req).await,
        "data_receive" => data::handle_data_receive(writer, engine, &req).await,
        "notebook_send" => notebook::handle_notebook_send(reader, writer, &req).await,
        "notebook_delete" => notebook::handle_notebook_delete(writer, &req).await,
        "force_field_check" => force_field::handle_force_field_check(writer, &req).await,
        other => {
            let resp = ServerError::UnknownRequest(other.to_string()).into_response();
            write_response(writer, &resp).await
        }
    }
}

// ---------------------------------------------------------------------------
// shared helpers used across submodules

/// A request's byte count: 0 when the field is absent (the handlers refuse a
/// size they cannot use), a refusal naming `key` when it is there and is not
/// a count, since a size read as 0 would leave the payload that follows in the
/// stream to be read as the next request.
pub(super) fn json_u64(req: &HashMap<String, Value>, key: &str) -> Result<u64, ServerError> {
    let bad = || ServerError::BadRequest(format!("{key} is not a byte count"));
    match req.get(key) {
        None => Ok(0),
        Some(Value::Number(n)) => n.as_u64().ok_or_else(bad),
        Some(Value::String(s)) => s.parse().map_err(|_| bad()),
        Some(_) => Err(bad()),
    }
}

pub(super) async fn write_response<W>(writer: &mut W, response: &Value) -> std::io::Result<()>
where
    W: AsyncWriteExt + Unpin,
{
    write_json_line(writer, response).await
}

#[cfg(test)]
mod tests {
    // The scan kept for a second of polls still counted the solvers a kill
    // had ended: the poll after it said they were there.
    #[test]
    fn a_kill_forgets_the_scan_kept_for_the_next_polls() {
        *super::LAST_OTHER_SOLVERS.lock() = Some((
            std::time::Instant::now(),
            "/r/p".to_string(),
            (3, vec!["q".to_string()]),
        ));
        let mut obj = serde_json::Map::new();
        super::insert_other_solvers(&mut obj, "/r/p", true);
        assert_eq!(obj[super::OTHER_SOLVERS], 0);
        // Other tests poll through the same cache at the same time: what
        // must be gone is the scan planted here, not every scan.
        let kept = super::LAST_OTHER_SOLVERS.lock().clone();
        assert!(
            !matches!(&kept, Some((_, r, (3, p))) if r == "/r/p" && p == &["q".to_string()]),
            "{kept:?}"
        );
    }

    /// A selection of a session whose liveness lock or terminate request
    /// cannot be examined is refused with the reason, not read as a session at
    /// rest; one whose status record cannot be used reads as the crash of the
    /// run that left it.
    #[test]
    fn a_selection_of_an_unexaminable_session_is_refused() {
        use ppf_cts_formats::files::{session_output_dir, STATUS_LOCK, STATUS_RECORD};
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap();
        let out = session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let crash = |e: &Event| match e {
            Event::ProjectSelected { crash, .. } => crash.is_some(),
            other => panic!("{other:?}"),
        };
        for body in [&b""[..], &b"\xa5torn"[..]] {
            ppf_cts_disk::write(out.join(STATUS_RECORD), body).unwrap();
            let e = reconcile_project_from_disk("q", root, "p", false, false).unwrap();
            assert!(crash(&e), "a record that is torn is the crash of the run that left it");
        }
        ppf_cts_disk::remove_file(out.join(STATUS_RECORD)).unwrap();
        ppf_cts_disk::create_dir_all(out.join(STATUS_RECORD)).unwrap();
        assert!(crash(&reconcile_project_from_disk("q", root, "p", false, false).unwrap()), "unreadable record");
        ppf_cts_disk::create_dir_all(out.join(STATUS_LOCK)).unwrap();
        assert!(reconcile_project_from_disk("q", root, "p", false, false).is_err(), "unexaminable lock");
    }

    use super::*;

    // Every reason refused_request_reason gives, and its accept side: a
    // request taken up (its effect present) and a request of another kind
    // are given none.
    #[test]
    fn a_build_cancel_or_delete_not_taken_up_says_why() {
        use ppf_cts_core::state::{Build, Data};
        let none = ServerState::default();
        let uploaded = ServerState { data: Data::Uploaded, root: "/r".into(), ..none.clone() };
        let building = ServerState { build: Build::Building, ..uploaded.clone() };
        let running = ServerState { solver: Solver::Running, build: Build::Built, ..uploaded.clone() };
        let build = Event::BuildRequested { preserve_output: false };
        let why = |e: &Event, s: &ServerState| refused_request_reason(e, &[], s).unwrap_or_default();
        assert!(why(&build, &none).contains("no data"), "{}", why(&build, &none));
        assert!(why(&build, &building).contains("already running"));
        assert!(why(&build, &running).contains("run of this project is live"));
        assert!(why(&Event::CancelBuildRequested, &uploaded).contains("no build"));
        assert!(why(&Event::DeleteRequested, &none).contains("no data on the server"));
        assert!(why(&Event::DeleteRequested, &building).contains("cancel it first"));
        // Taken up: no reason.
        let spawn = [Effect::DoSpawnBuild { preserve_output: false }];
        assert_eq!(refused_request_reason(&build, &spawn, &uploaded), None);
        assert_eq!(refused_request_reason(&Event::CancelBuildRequested, &[Effect::DoCancelBuild], &building), None);
        let delete = [Effect::DoDeleteProjectData { root: "/r".into() }];
        assert_eq!(refused_request_reason(&Event::DeleteRequested, &delete, &uploaded), None);
        // Another request, refused or not: no reason of this kind.
        assert_eq!(refused_request_reason(&Event::StartRequested, &[], &none), None);
        assert_eq!(refused_request_reason(&Event::TerminateRequested, &[], &none), None);
    }

    // A save the state took up is not refused in the answer: dropped there,
    // the state stayed Saving with no request written.
    #[tokio::test]
    async fn a_save_the_state_took_up_is_not_refused_in_the_answer() {
        use ppf_cts_core::state::Solver;
        let dir = tempfile::tempdir().unwrap();
        let engine = ServerEngine::new(crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        });
        let root = dir.path().join("p").to_string_lossy().into_owned();
        let save = [Effect::DoRequestSaveAndQuit { root }];
        let idle = ServerState::default();
        assert!(unreachable_save_reason(&engine, &save, &idle).is_some());
        let saving = ServerState { solver: Solver::Saving, ..idle };
        assert_eq!(unreachable_save_reason(&engine, &save, &saving), None);
    }

    // A preserve_output that is not 0 or 1 is refused: read as 0 it made the
    // build wipe the checkpoints the flag was there to keep.
    #[test]
    fn a_preserve_output_that_is_no_flag_is_refused() {
        let ask = |v: Option<&str>| {
            let line = match v {
                Some(v) => format!("--request build --name p --preserve_output {v}"),
                None => "--request build --name p".to_string(),
            };
            request_event(&easy_parse::parse(&line))
        };
        assert!(matches!(ask(Some("1")), Ok(Some(Event::BuildRequested { preserve_output: true }))));
        assert!(matches!(ask(Some("0")), Ok(Some(Event::BuildRequested { preserve_output: false }))));
        assert!(matches!(ask(None), Ok(Some(Event::BuildRequested { preserve_output: false }))));
        for bad in ["true", "True", "2", "yes", "-1"] {
            assert!(matches!(ask(Some(bad)), Err(ServerError::BadRequest(_))), "{bad}");
        }
    }

    // The reason goes in `request_refused` and in an error the answer has not
    // got; an error of the answer's own is kept; no reason writes an empty field.
    #[test]
    fn a_request_refusal_is_the_answers_error_only_when_it_has_none() {
        let mut bare = json!({"status": "NO_DATA", "error": ""});
        insert_request_refusal(&mut bare, "why");
        assert_eq!((bare["error"].as_str(), bare[REQUEST_REFUSED].as_str()), (Some("why"), Some("why")));
        let mut own = json!({"status": "FAILED", "error": "crashed"});
        insert_request_refusal(&mut own, "why");
        assert_eq!((own["error"].as_str(), own[REQUEST_REFUSED].as_str()), (Some("crashed"), Some("why")));
        let mut taken = json!({"status": "BUILDING", "error": ""});
        insert_request_refusal(&mut taken, "");
        assert_eq!((taken["error"].as_str(), taken[REQUEST_REFUSED].as_str()), (Some(""), Some("")));
    }

    // A byte count that is there and is not a count is refused: read as 0 it
    // would leave the payload that follows in the stream.
    #[test]
    fn a_size_that_is_not_a_count_is_refused() {
        let req = |v: Value| HashMap::from([("size".to_string(), v)]);
        assert_eq!(json_u64(&HashMap::new(), "size").unwrap(), 0);
        assert_eq!(json_u64(&req(json!(12)), "size").unwrap(), 12);
        assert_eq!(json_u64(&req(json!("34")), "size").unwrap(), 34);
        for bad in [json!("lots"), json!(-1), json!(1.5), json!(null), json!([1])] {
            assert!(json_u64(&req(bad.clone()), "size").is_err(), "{bad}");
        }
    }

    // A summary that does not parse (half written, or damaged by hand) does
    // not refuse the project's selection: Build, Transfer and Delete are what
    // replace it.
    #[test]
    fn a_damaged_scene_info_does_not_refuse_the_project() {
        let dir = tempfile::tempdir().unwrap();
        ppf_cts_disk::write(dir.path().join(SCENE_INFO_JSON), "").unwrap();
        let root = dir.path().to_str().unwrap();
        assert!(reconcile_project_from_disk("p", root, "", false, false).is_ok());
    }

    // A damaged record of the last build's exemptions refuses a status or a
    // Start, and not the Build or Delete that replaces it.
    #[test]
    fn a_damaged_exemptions_record_does_not_wedge_the_project() {
        let dir = tempfile::tempdir().unwrap();
        ppf_cts_disk::write(dir.path().join("app_state.pickle"), b"app").unwrap();
        ppf_cts_disk::write(dir.path().join("build_exemptions.json"), "{not json").unwrap();
        let root = dir.path().to_str().unwrap();
        let err = super::reconcile_project_from_disk("p", root, "", false, false).unwrap_err();
        assert!(err.to_string().contains("build_exemptions.json"), "{err}");
        assert!(super::reconcile_for_request("p", root, "", false, false, true).is_ok());
    }

    // No scene_info.json (never built) and no field are the count 0; a file
    // that is there and unusable, or a field that is not a count, is an error.
    #[test]
    fn total_frames_reads_none_as_zero_and_unusable_as_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join(SCENE_INFO_JSON);
        assert_eq!(read_total_frames_from_scene_info(dir.path()).unwrap(), 0);
        ppf_cts_disk::write(&p, r#"{"Total Frames":"1,200"}"#).unwrap();
        assert_eq!(read_total_frames_from_scene_info(dir.path()).unwrap(), 1200);
        ppf_cts_disk::write(&p, "{}").unwrap();
        assert_eq!(read_total_frames_from_scene_info(dir.path()).unwrap(), 0);
        ppf_cts_disk::write(&p, "{not json").unwrap();
        assert!(read_total_frames_from_scene_info(dir.path()).is_err());
        ppf_cts_disk::write(&p, r#"{"Total Frames":"many"}"#).unwrap();
        assert!(read_total_frames_from_scene_info(dir.path()).is_err());
        ppf_cts_disk::remove_file(&p).unwrap();
        ppf_cts_disk::create_dir_all(&p).unwrap();
        assert!(read_total_frames_from_scene_info(dir.path()).is_err());
    }

    #[test]
    fn tcmd_event_map_covers_all_known_requests() {
        for r in [
            "build", "cancel_build", "start", "resume",
            "terminate", "save_and_quit", "delete", "kill_other_solvers",
        ] {
            assert!(tcmd_request_to_event(r, None, false).is_some(), "missing {r}");
        }
        assert!(tcmd_request_to_event("not_a_real_request", None, false).is_none());
    }

    #[test]
    fn resume_request_carries_from_frame() {
        assert_eq!(
            tcmd_request_to_event("resume", Some(80), false),
            Some(Event::ResumeRequested { from_frame: Some(80), latest_saved: -1, frame_saved: false }),
        );
        assert_eq!(
            tcmd_request_to_event("resume", None, false),
            Some(Event::ResumeRequested { from_frame: None, latest_saved: -1, frame_saved: false }),
        );
    }

    /// An executor that runs nothing, so a test sees what the requests do to
    /// the state alone.
    struct Inert;

    #[async_trait::async_trait]
    impl EffectExecutor for Inert {
        async fn execute(&self, _: ppf_cts_core::effects::Effect, _: &ServerEngine) {}
    }

    async fn tcmd(engine: &ServerEngine, args: &str) -> Value {
        let mut input = Vec::from((args.len() as u32).to_be_bytes());
        input.extend_from_slice(args.as_bytes());
        let mut reader = std::io::Cursor::new(input);
        let mut out = Vec::new();
        let peer = "127.0.0.1:1".parse().unwrap();
        handle_tcmd(&mut reader, &mut out, engine, &Inert, peer).await.unwrap();
        serde_json::from_slice(&out).unwrap()
    }

    async fn send(engine: &ServerEngine, name: &str, path: &std::path::Path, body: &[u8]) -> String {
        let mut req = std::collections::HashMap::new();
        req.insert("name".to_string(), serde_json::json!(name));
        req.insert("path".to_string(), serde_json::json!(path.to_string_lossy()));
        req.insert("size".to_string(), serde_json::json!(body.len()));
        let mut reader = std::io::Cursor::new(body.to_vec());
        let mut out = Vec::new();
        super::data::handle_data_send(&mut reader, &mut out, engine, &req).await.unwrap();
        String::from_utf8(out).unwrap()
    }

    // `data_send` writes only into the project's transfer folder, and not
    // while the project is being deleted: a file sent over the build marker
    // read the project back built with no payload, and one sent during a
    // delete made the folder again.
    #[tokio::test]
    async fn a_data_send_keeps_off_the_servers_files() {
        let dir = tempfile::tempdir().unwrap();
        let engine = ServerEngine::new(crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        });
        let root = dir.path().join("p");
        let marker = crate::executor::build::build_marker(&root);
        for target in [
            marker.clone(),
            root.join(ppf_cts_formats::files::UPLOAD_ID_FILE),
            root.join("session").join("output").join("vert_1.bin"),
            root.join("transferx"),
            root.join("transfer"),
        ] {
            let answer = send(&engine, "p", &target, b"x").await;
            assert!(answer.contains("only under the project's transfer/"), "{target:?}: {answer}");
            assert!(!ppf_cts_disk::exists(&target), "{target:?} was written");
        }
        let sent = root.join("transfer").join("dummy_data.pickle");
        assert_eq!(send(&engine, "p", &sent, b"xyz").await, "OK\n");
        assert_eq!(ppf_cts_disk::read(&sent).unwrap(), b"xyz");
        // A write that fails is answered, with its cause.
        let under_a_file = sent.join("x.bin");
        let answer = send(&engine, "p", &under_a_file, b"x").await;
        assert!(answer.contains("data_send"), "{answer}");

        ppf_cts_disk::write(root.join(DATA_PICKLE), b"x").unwrap();
        ppf_cts_disk::write(root.join(PARAM_PICKLE), b"x").unwrap();
        tcmd(&engine, "--name p --request delete").await;
        assert!(engine.is_deleting(root.to_str().unwrap()));
        let other = root.join("transfer").join("again.bin");
        let answer = send(&engine, "p", &other, b"x").await;
        assert!(answer.contains("still being deleted"), "{answer}");
        assert!(!ppf_cts_disk::exists(&other));
    }

    // A Delete accepted while a data send's payload streams in: the send is
    // refused as it is about to write, under the files lock, instead of
    // making the folder again after the removal.
    #[tokio::test]
    async fn a_data_send_streaming_when_a_delete_begins_writes_nothing() {
        struct DeleteOnRead {
            engine: ServerEngine,
            body: std::io::Cursor<Vec<u8>>,
            fired: bool,
        }
        impl tokio::io::AsyncRead for DeleteOnRead {
            fn poll_read(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
                buf: &mut tokio::io::ReadBuf<'_>,
            ) -> std::task::Poll<std::io::Result<()>> {
                if !self.fired {
                    self.fired = true;
                    self.engine.dispatch(Event::DeleteRequested);
                }
                std::pin::Pin::new(&mut self.body).poll_read(cx, buf)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let engine = ServerEngine::new(crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        });
        let root = dir.path().join("p");
        ppf_cts_disk::create_dir_all(&root).unwrap();
        ppf_cts_disk::write(root.join(DATA_PICKLE), b"x").unwrap();
        ppf_cts_disk::write(root.join(PARAM_PICKLE), b"x").unwrap();
        tcmd(&engine, "--name p").await;
        assert_eq!(engine.state().root, root.to_string_lossy());
        let target = root.join("transfer").join("late.bin");
        let mut req = std::collections::HashMap::new();
        req.insert("name".to_string(), serde_json::json!("p"));
        req.insert("path".to_string(), serde_json::json!(target.to_string_lossy()));
        req.insert("size".to_string(), serde_json::json!(3));
        let mut reader = DeleteOnRead { engine: engine.clone(), body: std::io::Cursor::new(b"xyz".to_vec()), fired: false };
        let mut out = Vec::new();
        super::data::handle_data_send(&mut reader, &mut out, &engine, &req).await.unwrap();
        assert!(reader.fired, "the payload was never read");
        assert!(engine.is_deleting(root.to_str().unwrap()));
        let answer = String::from_utf8(out).unwrap();
        assert!(answer.contains("still being deleted"), "{answer}");
        assert!(!ppf_cts_disk::exists(&target), "written during the delete");
    }

    // A request that would act on a project whose folder is still being
    // removed is refused; its status poll still answers.
    #[tokio::test]
    async fn a_request_waits_for_the_delete_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let engine = ServerEngine::new(crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        });
        let root = dir.path().join("p");
        ppf_cts_disk::create_dir_all(&root).unwrap();
        ppf_cts_disk::write(root.join(DATA_PICKLE), b"x").unwrap();
        ppf_cts_disk::write(root.join(PARAM_PICKLE), b"x").unwrap();
        // Accepted, and not carried out: the folder is being removed.
        tcmd(&engine, "--name p --request delete").await;
        let refused = tcmd(&engine, "--name p --request build").await;
        assert!(refused.to_string().contains("still being deleted"), "{refused}");
        // The envelope of every other refusal: the add-on reads an answer
        // without these as a malformed reply.
        assert_eq!(refused["upload_id"], "", "{refused}");
        assert_eq!(refused["status"], "", "{refused}");
        assert_ne!(engine.state().build, ppf_cts_core::state::Build::Building);
        assert!(!tcmd(&engine, "--name p").await.to_string().contains("still being deleted"));
        // The poll did not select the half-removed folder again: the Delete's
        // failure, told on the root it left empty, still reaches the state.
        assert_eq!(engine.state().root, "", "a poll re-selected the project being deleted");
        engine.dispatch_on_root(Event::ErrorOccurred { error: "rig: not deleted".into() }, "").unwrap();
        assert_eq!(engine.state().error, "rig: not deleted");
        // Half removed, the folder's files cannot be examined: the ping is
        // still answered with the status, its files not read.
        let hash = root.join(ppf_cts_formats::files::DATA_HASH_FILE);
        ppf_cts_disk::create_dir_all(&hash).unwrap();
        let polled = tcmd(&engine, "--name p").await;
        assert!(!polled.to_string().contains("cannot be examined"), "{polled}");
        // Another client selects q while p's folder is still being removed:
        // p's ping is answered as the Delete leaves p, not as busy with q,
        // and its files are still not read.
        tcmd(&engine, "--name q").await;
        assert_eq!(engine.state().name, "q");
        let polled = tcmd(&engine, "--name p").await;
        assert!(!polled.to_string().contains("busy"), "{polled}");
        assert!(!polled.to_string().contains("cannot be examined"), "{polled}");
        assert_eq!(polled["status"], "NO_DATA", "{polled}");
        assert_eq!(engine.state().name, "q", "the ping moved the selection");
        ppf_cts_disk::remove_dir_all(&hash).unwrap();
        engine.delete_done(&root.to_string_lossy());
        let taken = tcmd(&engine, "--name p --request build").await;
        assert!(!taken.to_string().contains("still being deleted"), "{taken}");
    }

    // While project p runs, a request naming q neither moves the server nor
    // acts on p, and its answer still identifies the server (the add-on's
    // reconnect check reads protocol_version and solver_target_dir).
    #[tokio::test]
    async fn a_request_for_another_project_is_refused_while_busy() {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            solver_target_dir: "/builds/gpu".into(),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        tcmd(&engine, "--name p").await;
        engine.dispatch(Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true });
        assert_eq!(engine.state().solver, ppf_cts_core::state::Solver::Running);

        let resp = tcmd(&engine, "--name q --request terminate").await;
        assert!(resp["error"].as_str().unwrap().contains("busy with a run of project 'p'"), "{resp}");
        assert_eq!(resp["status"], "");
        assert_eq!(resp["protocol_version"], crate::PROTOCOL_VERSION);
        assert_eq!(resp["solver_target_dir"], "/builds/gpu");
        let s = engine.state();
        assert_eq!(s.name, "p");
        assert_eq!(s.solver, ppf_cts_core::state::Solver::Running, "terminate reached p's run");

        // p itself is answered as before.
        let resp = tcmd(&engine, "--name p").await;
        assert_eq!(resp["status"], "BUSY", "{resp}");
    }

    // The run of p is one an earlier session left behind. From q, the
    // refusal says how many solvers are not q's, and the request to end
    // them ends p's run as a Terminate would and moves the server to q.
    #[tokio::test]
    async fn another_projects_run_can_be_ended_from_this_one() {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        tcmd(&engine, "--name p").await;
        engine.dispatch(Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true });

        let resp = tcmd(&engine, "--name q").await;
        assert!(resp["error"].as_str().unwrap().contains("project 'p'"), "{resp}");
        assert!(resp["other_solvers"].is_u64(), "{resp}");

        let resp = tcmd(&engine, "--name q --request kill_other_solvers").await;
        assert_eq!(resp["error"], "", "{resp}");
        assert_eq!(resp["other_solvers"], 0, "{resp}");
        let s = engine.state();
        assert_eq!(s.name, "q");
        assert_eq!(s.solver, Solver::Idle);

        // A build of p is not a solver: it is left, and so is the refusal.
        tcmd(&engine, "--name p").await;
        engine.dispatch(Event::UploadLanded {
            upload_id: "u".into(),
            data_hash: "d".into(),
            param_hash: "h".into(),
            has_data: true,
            has_param: true,
        });
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        assert_eq!(engine.state().build, ppf_cts_core::state::Build::Building);
        let resp = tcmd(&engine, "--name q --request kill_other_solvers").await;
        assert!(resp["error"].as_str().unwrap().contains("a build of project 'p'"), "{resp}");
        assert_eq!(engine.state().name, "p");
    }

    /// Project `name` under `data_root` as a run that crashed over
    /// intersections leaves it: the payload and the build marker, the
    /// crashed status record, and the intersection records beside it.
    fn crashed_over_intersections(data_root: &std::path::Path, name: &str) {
        use ppf_cts_formats::status::{self, CrashKind, Outcome, Phase, RunStatus};
        let root = data_root.join(name);
        let out = ppf_cts_formats::files::session_output_dir(&root);
        ppf_cts_disk::create_dir_all(&out).unwrap();
        ppf_cts_disk::write(root.join(DATA_PICKLE), b"x").unwrap();
        ppf_cts_disk::write(root.join(PARAM_PICKLE), b"x").unwrap();
        let marker = crate::executor::build_marker(&root);
        ppf_cts_disk::create_dir_all(marker.parent().unwrap()).unwrap();
        ppf_cts_disk::write(marker, b"x").unwrap();
        let rec = RunStatus {
            phase: Phase::Ended,
            frame: 4,
            sim_time: 0.0,
            resumable: false,
            outcome: Some(Outcome::Crashed {
                sub_kind: CrashKind::Ccd,
                detail: "the run's failure".into(),
            }),
            seq: 3,
            pid: 0,
            launch_id: "testlaunch00".into(),
            start_frame: Some(2),
            parent_launch_id: "earlier00000".into(),
        };
        status::write_terminal(&out, &rec).unwrap();
        let records = json!({"records": [{"type": "tri-tri", "elem0": 1, "elem1": 2}], "count": 1});
        ppf_cts_disk::write(
            out.join(ppf_cts_formats::files::INTERSECTION_RECORDS_JSON),
            records.to_string(),
        )
        .unwrap();
    }

    // Project p's run crashed over intersections, which the server reported
    // with the crash. A client of project q, which never ran, selects q: its
    // answer carries no violation. The violations are positions in p's
    // geometry, and a client draws whatever an answer carries over its own
    // scene.
    #[tokio::test]
    async fn a_selection_of_another_project_carries_none_of_the_last_ones_violations() {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        tcmd(&engine, "--name p").await;
        engine.dispatch(Event::SolverCrashed {
            error: "crashed".into(),
            kind_tag: "ccd".into(),
            violations: vec![r#"{"type":"tri-tri","elem0":1,"elem1":2}"#.into()],
        });
        let resp = tcmd(&engine, "--name p").await;
        assert_eq!(resp["violations"].as_array().unwrap().len(), 1, "{resp}");

        let resp = tcmd(&engine, "--name q").await;
        assert_eq!(resp["violations"], json!([]), "q's answer carries p's violations: {resp}");
    }

    // A Resume reads the latest checkpoint with the request: none is -1, and
    // one at frame 0 (a run saved and quit before its first step) is a frame
    // to resume from, not none.
    #[test]
    fn the_latest_checkpoint_tells_frame_zero_from_none() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().to_string();
        assert_eq!(latest_saved(&root), -1);
        let out = ppf_cts_formats::files::session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        ppf_cts_disk::write(out.join(ppf_cts_formats::files::state_filename(0)), "").unwrap();
        assert_eq!(latest_saved(&root), 0);
        ppf_cts_disk::write(out.join(ppf_cts_formats::files::state_filename(3)), "").unwrap();
        assert_eq!(latest_saved(&root), 3);
    }

    // A resume names a frame with a checkpoint: the one asked for on disk, or
    // none asked for, or one past the latest (both load the latest). A frame
    // between two checkpoints, or any with none on disk, has none.
    #[test]
    fn a_resume_frame_is_saved_only_with_its_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().to_string();
        assert!(frame_saved(&root, None));
        // With none at all, any frame is past the latest: the resume is
        // refused for having no checkpoint (latest_saved -1), not for this.
        assert!(frame_saved(&root, Some(0)));
        let out = ppf_cts_formats::files::session_output_dir(dir.path());
        ppf_cts_disk::create_dir_all(&out).unwrap();
        for n in [0, 5, 10] {
            ppf_cts_disk::write(out.join(ppf_cts_formats::files::state_filename(n)), "").unwrap();
        }
        for (frame, saved) in [(0, true), (5, true), (10, true), (7, false), (3, false),
                               (11, true), (-1, true)] {
            assert_eq!(frame_saved(&root, Some(frame)), saved, "frame {frame}");
        }
        assert!(frame_saved(&root, None));
    }

    // The violations of a crash are the project's own, so a selection that
    // reconstructs the crash from disk reports them with it: a client that
    // went through another project (the connect probe's `__probe__`), or a
    // restarted server, draws what it drew while the run was live.
    #[tokio::test]
    async fn a_crash_read_back_from_disk_brings_its_violations() {
        let dir = tempfile::tempdir().unwrap();
        crashed_over_intersections(dir.path(), "p");
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        for name in ["p", "__probe__", "p"] {
            let resp = tcmd(&engine, &format!("--name {name}")).await;
            let expected = if name == "p" { 1 } else { 0 };
            assert_eq!(resp["violations"].as_array().unwrap().len(), expected, "{name}: {resp}");
            if name == "p" {
                assert_eq!((resp["status"].as_str(), resp["crash_kind"].as_str()), (Some("FAILED"), Some("ccd")));
                // The rebuilt crash names its run, the frame that run
                // resumed from, and the run it resumed from.
                assert_eq!((&resp["run_id"], &resp["run_start_frame"]), (&json!("testlaunch00"), &json!(2)));
                assert_eq!(resp["run_parent_id"], "earlier00000", "{resp}");
            } else {
                assert_eq!((&resp["run_id"], &resp["run_start_frame"]), (&json!(""), &Value::Null));
                assert_eq!(resp["run_parent_id"], "", "{resp}");
            }
        }
    }

    // Project p's run crashed, and a Start of p is accepted: its launch is on
    // its way, the crash's record still on disk, superseded. A Terminate
    // ends the run before the launch, and the client moves to q and back to
    // p in that moment: the selection rebuilds no crash from the record the
    // Start took back.
    #[tokio::test]
    async fn a_selection_rebuilds_no_crash_from_a_record_a_launch_superseded() {
        let dir = tempfile::tempdir().unwrap();
        crashed_over_intersections(dir.path(), "p");
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        let resp = tcmd(&engine, "--name p").await;
        assert_eq!(resp["status"].as_str(), Some("FAILED"), "{resp}");
        assert!(!engine.dispatch(Event::StartRequested).is_empty());
        engine.dispatch(Event::TerminateRequested);
        tcmd(&engine, "--name q").await;
        let resp = tcmd(&engine, "--name p").await;
        assert_eq!(
            (resp["status"].as_str(), resp["crash_kind"].as_str(), &resp["run_id"]),
            (Some("READY"), Some(""), &json!("")),
            "the crash the Start superseded was rebuilt: {resp}"
        );
    }

    // The run of p tore its status record as it died, and its crash was not
    // sealed (the write failed, or the server restarted before its tick): a
    // selection reads the crash from the torn record, naming no run. A
    // session a solver holds, or one terminated on purpose, reads no crash.
    #[tokio::test]
    async fn a_selection_reads_the_crash_of_a_torn_record() {
        use ppf_cts_formats::status::lock;
        let dir = tempfile::tempdir().unwrap();
        crashed_over_intersections(dir.path(), "p");
        let out = ppf_cts_formats::files::session_output_dir(&dir.path().join("p"));
        ppf_cts_disk::write(out.join(ppf_cts_formats::files::STATUS_RECORD), b"\xa5torn").unwrap();
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        let resp = tcmd(&engine, "--name p").await;
        assert_eq!(
            (resp["status"].as_str(), resp["crash_kind"].as_str(), &resp["run_id"]),
            (Some("FAILED"), Some("unknown_abrupt"), &json!("")),
            "the torn record's crash was not read: {resp}"
        );
        tcmd(&engine, "--name q").await;
        let held = lock::acquire(&out).unwrap();
        let resp = tcmd(&engine, "--name p").await;
        assert_eq!(resp["crash_kind"].as_str(), Some(""), "a crash was read from a held session: {resp}");
        drop(held);
        tcmd(&engine, "--name q").await;
        ppf_cts_disk::write(out.join(ppf_cts_formats::files::TERMINATE_REQUEST), b"").unwrap();
        let resp = tcmd(&engine, "--name p").await;
        assert_eq!(resp["crash_kind"].as_str(), Some(""), "a crash was read from a terminated session: {resp}");
    }

    // A project name is one directory under the data root. `.` and `..` are
    // not: as names they resolve to the data root itself and to its parent,
    // so a delete of either removed every project there.
    #[tokio::test]
    async fn a_name_that_is_not_one_directory_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let data_root = dir.path().join("root");
        ppf_cts_disk::create_dir_all(data_root.join("other")).unwrap();
        ppf_cts_disk::write(data_root.join("other").join(DATA_PICKLE), b"x").unwrap();
        ppf_cts_disk::write(dir.path().join("outside.txt"), b"x").unwrap();
        let config = crate::EngineConfig {
            data_root: Some(data_root.clone()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        let exec = crate::executor::DefaultExecutor::new();
        for name in [".", "..", "a/b", "/abs"] {
            let args = format!("--name {name} --request delete");
            let mut input = Vec::from((args.len() as u32).to_be_bytes());
            input.extend_from_slice(args.as_bytes());
            let mut reader = std::io::Cursor::new(input);
            let mut out = Vec::new();
            let peer = "127.0.0.1:1".parse().unwrap();
            handle_tcmd(&mut reader, &mut out, &engine, &exec, peer).await.unwrap();
            let resp: Value = serde_json::from_slice(&out).unwrap();
            assert!(resp["error"].as_str().is_some_and(|e| !e.is_empty()), "{name}: {resp}");
            assert_ne!(engine.state().name, name);
        }
        assert!(data_root.join("other").join(DATA_PICKLE).disk_exists(), "a project was deleted");
        assert!(dir.path().join("outside.txt").disk_exists(), "a file outside the data root was deleted");
    }

    /// The default executor, except that the first time it has loaded project
    /// `p`'s app it lets another client's poll for `q` land: a request for
    /// `p` is then still being handled, and a connection of its own may be
    /// handled meanwhile.
    struct AnotherClientSelects {
        q: String,
        q_root: String,
        done: std::sync::atomic::AtomicBool,
    }

    #[async_trait::async_trait]
    impl EffectExecutor for AnotherClientSelects {
        async fn execute(&self, effect: ppf_cts_core::effects::Effect, engine: &ServerEngine) {
            use std::sync::atomic::Ordering;
            let p_loads = matches!(&effect,
                ppf_cts_core::effects::Effect::DoLoadApp { name, .. } if name == "p");
            crate::executor::DefaultExecutor::new().execute(effect, engine).await;
            if p_loads && !self.done.swap(true, Ordering::SeqCst) {
                let selected = engine.state().name;
                engine.dispatch(reconcile_project_from_disk(&self.q, &self.q_root, &selected, false, false).unwrap());
            }
        }
    }

    /// Two uploaded projects, neither built, under a data root of their own,
    /// and an executor that selects q in the middle of a request for p.
    fn two_projects() -> (tempfile::TempDir, ServerEngine, AnotherClientSelects) {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        for n in ["p", "q"] {
            let root = dir.path().join(n);
            ppf_cts_disk::create_dir_all(&root).unwrap();
            ppf_cts_disk::write(root.join(DATA_PICKLE), b"x").unwrap();
            ppf_cts_disk::write(root.join(PARAM_PICKLE), b"x").unwrap();
        }
        let q_root = crate::upload::make_root("q", &config).unwrap().to_string_lossy().into_owned();
        let exec = AnotherClientSelects {
            q: "q".into(),
            q_root,
            done: false.into(),
        };
        (dir, ServerEngine::new(config), exec)
    }

    async fn tcmd_with(engine: &ServerEngine, exec: &dyn EffectExecutor, args: &str) -> Value {
        let mut input = Vec::from((args.len() as u32).to_be_bytes());
        input.extend_from_slice(args.as_bytes());
        let mut reader = std::io::Cursor::new(input);
        let mut out = Vec::new();
        let peer = "127.0.0.1:1".parse().unwrap();
        handle_tcmd(&mut reader, &mut out, engine, exec, peer).await.unwrap();
        serde_json::from_slice(&out).unwrap()
    }

    // A client deletes project p while another client's poll selects project
    // q. The delete is p's: q's data stays.
    #[tokio::test]
    async fn a_request_acts_on_the_project_it_names() {
        let _slot = crate::executor::solver::exit_watch::TEST_LOCK.lock().await;
        let (dir, engine, exec) = two_projects();
        tcmd_with(&engine, &exec, "--name p --request delete").await;
        assert!(dir.path().join("q").join(DATA_PICKLE).disk_exists(), "p's delete removed q's data");
        assert!(!dir.path().join("p").join(DATA_PICKLE).disk_exists(), "p's delete left p's data");
    }

    // A client polls project p while another client's poll selects project
    // q. The answer is p's: its root, which the client uploads and fetches by.
    #[tokio::test]
    async fn a_status_answer_is_about_the_project_it_names() {
        let (dir, engine, exec) = two_projects();
        let resp = tcmd_with(&engine, &exec, "--name p").await;
        let p_root = dir.path().join("p").to_string_lossy().into_owned();
        assert_eq!(resp["root"], p_root.as_str(), "{resp}");
    }

    /// Project `name` under `data_root` as a run that reached frame 3 leaves
    /// it, built, with checkpoints at frames 1 and 2.
    fn ran_to_frame_three(data_root: &std::path::Path, name: &str) {
        let root = data_root.join(name);
        let out = ppf_cts_formats::files::session_output_dir(&root);
        ppf_cts_disk::create_dir_all(&out).unwrap();
        ppf_cts_disk::write(root.join(DATA_PICKLE), b"x").unwrap();
        ppf_cts_disk::write(root.join(PARAM_PICKLE), b"x").unwrap();
        let marker = crate::executor::build_marker(&root);
        ppf_cts_disk::create_dir_all(marker.parent().unwrap()).unwrap();
        ppf_cts_disk::write(marker, b"x").unwrap();
        for n in 0..=3 {
            ppf_cts_disk::write(out.join(format!("vert_{n}.bin")), b"").unwrap();
        }
        for n in [1, 2] {
            ppf_cts_disk::write(out.join(ppf_cts_formats::files::state_filename(n)), b"").unwrap();
        }
    }

    // A run reached frame 3 with checkpoints at 1 and 2. A resume rewrites
    // every frame past the frame it resumes from, so the answer to it names
    // that frame, not the earlier run's frame 3: a client fetches the frame
    // an answer names while the run is on, and frame 3 on disk is the
    // earlier run's until the resumed run discards it.
    #[tokio::test]
    async fn the_answer_to_a_resume_names_the_frame_it_resumes_from() {
        let dir = tempfile::tempdir().unwrap();
        ran_to_frame_three(dir.path(), "p");
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        for (args, resumed_from) in [("--resume_from 1", 1), ("", 2)] {
            let engine = ServerEngine::new(config.clone());
            tcmd(&engine, "--name p").await;
            engine.dispatch(Event::SolverFrameUpdated { frame: 3, run_id: "l1".into(), run_start_frame: Some(0), run_parent_id: String::new() });
            let resp = tcmd(&engine, &format!("--name p --request resume {args}")).await;
            assert_eq!(resp["status"], "BUSY", "{resp}");
            assert_eq!(resp["frame"], resumed_from, "resume {args:?}: {resp}");
        }
    }

    // A resume_from that is not a frame number is refused, not read as absent:
    // absent resumes from the latest checkpoint, a frame nobody asked for.
    #[tokio::test]
    async fn a_resume_from_that_is_not_a_frame_number_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        ran_to_frame_three(dir.path(), "p");
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        tcmd(&engine, "--name p").await;
        let before = engine.state();
        let resp = tcmd(&engine, "--name p --request resume --resume_from abc").await;
        assert!(resp["error"].as_str().unwrap().contains("resume_from"), "{resp}");
        assert_eq!(engine.state(), before);
    }

    // A request name the server does not know is refused by name, as the JSON
    // path refuses one: answered as a ping, the client waited on an effect
    // that never came. A negative resume_from is no frame number either.
    #[tokio::test]
    async fn an_unknown_request_and_a_negative_resume_from_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        ran_to_frame_three(dir.path(), "p");
        let engine = ServerEngine::new(crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        });
        tcmd(&engine, "--name p").await;
        let before = engine.state();
        let resp = tcmd(&engine, "--name p --request pause_everything").await;
        assert!(resp["error"].as_str().unwrap().contains("pause_everything"), "{resp}");
        let resp = tcmd(&engine, "--name p --request resume --resume_from -5").await;
        assert!(resp["error"].as_str().unwrap().contains("resume_from"), "{resp}");
        assert_eq!(engine.state(), before);
    }

    // A notebook started a run of p, and the server has found it running but
    // has not read its record yet (the tick between the two). A Start or
    // Resume from a client then starts nothing, and its answer says so: read
    // as the request's own answer, BUSY told the client its run had begun,
    // and the run the server names next, the notebook's, was taken for it.
    #[tokio::test]
    async fn a_start_over_a_run_found_running_is_refused_in_its_answer() {
        let dir = tempfile::tempdir().unwrap();
        ran_to_frame_three(dir.path(), "p");
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        let resp = tcmd(&engine, "--name p").await;
        assert_eq!((&resp["status"], &resp["start_refused"]), (&json!("RESUMABLE"), &json!("")), "{resp}");
        engine.dispatch(Event::ExternalSolverAdopted { has_data_on_disk: true, has_app_on_disk: true });
        for req in ["start", "resume"] {
            let resp = tcmd(&engine, &format!("--name p --request {req}")).await;
            assert_eq!(resp["status"], "BUSY", "{req}: {resp}");
            let refused = resp["start_refused"].as_str().unwrap_or_default();
            assert!(refused.contains("already at work"), "{req} answered as begun: {resp}");
            assert_eq!(resp["error"], refused, "{req}: {resp}");
        }
        // The refusal is the request's answer alone.
        let resp = tcmd(&engine, "--name p").await;
        assert_eq!((&resp["start_refused"], &resp["error"]), (&json!(""), &json!("")), "{resp}");

        // Not built: a Start is refused, and says why.
        let engine = ServerEngine::new(crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        });
        tcmd(&engine, "--name q").await;
        let resp = tcmd(&engine, "--name q --request start").await;
        assert!(resp["start_refused"].as_str().is_some_and(|r| !r.is_empty()), "{resp}");
    }

    // A notebook started a run of p a moment before a client's Start, and the
    // server had not found it yet: the launch finds it at work and follows it.
    // The answer says the request started nothing. A Start that spawns a
    // solver is answered as before.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_start_whose_launch_follows_a_run_started_outside_is_refused_in_its_answer() {
        use crate::executor::solver::{kill_test_process, outside_test_solver};
        use ppf_cts_formats::status;
        use std::os::unix::fs::PermissionsExt;
        let _slot = crate::executor::solver::exit_watch::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        ran_to_frame_three(dir.path(), "p");
        let root = dir.path().join("p");
        let out = ppf_cts_formats::files::session_output_dir(&root);
        let bin_dir = tempfile::tempdir().unwrap();
        let bin = bin_dir.path().join("ppf-contact-test");
        ppf_cts_disk::write(&bin, "#!/bin/sh\ni=0; while [ $i -lt 1200 ]; do sleep 0.1; i=$((i+1)); done\n").unwrap();
        ppf_cts_disk::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        ppf_cts_disk::write(
            root.join("session").join(ppf_cts_formats::files::COMMAND_SH),
            format!("'{}' --output '{}'\n", bin.display(), out.display()),
        )
        .unwrap();
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        let exec = crate::executor::DefaultExecutor::new();
        tcmd_with(&engine, &exec, "--name p").await;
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
        let followed = tcmd_with(&engine, &exec, "--name p --request start").await;
        drop(held);
        kill_test_process(outside);

        tcmd_with(&engine, &exec, "--name p --request terminate").await;
        let spawned = tcmd_with(&engine, &exec, "--name p --request start").await;
        tcmd_with(&engine, &exec, "--name p --request terminate").await;
        crate::executor::solver::exit_watch::disarm(&root.to_string_lossy());

        assert_eq!(followed["status"], "BUSY", "{followed}");
        let refused = followed["start_refused"].as_str().unwrap_or_default();
        assert!(refused.contains("follows it"), "answered as begun: {followed}");
        assert_eq!(followed["error"], refused, "{followed}");
        assert_eq!(spawned["status"], "BUSY", "{spawned}");
        assert_eq!((&spawned["start_refused"], &spawned["error"]), (&json!(""), &json!("")), "{spawned}");
    }

    #[test]
    fn build_request_carries_preserve_output() {
        assert_eq!(
            tcmd_request_to_event("build", None, true),
            Some(Event::BuildRequested { preserve_output: true }),
        );
        assert_eq!(
            tcmd_request_to_event("build", None, false),
            Some(Event::BuildRequested { preserve_output: false }),
        );
    }
}
