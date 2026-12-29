// File: crates/ppf-cts-server/src/wire/upload.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Atomic upload sub-handler. Handles the `upload_atomic` JSON
// request: receive optional `data.pickle` + `param.pickle` payloads,
// stage them under tempfile names, then rename them into place and
// dispatch `UploadLanded` together, so the engine can advance.

use ppf_cts_disk::PathExt as _;
use std::collections::HashMap;

use ppf_cts_core::events::Event;
use ppf_cts_core::state::Solver;
use ppf_cts_formats::files::{staged_upload_filename, DATA_PICKLE, PARAM_PICKLE, UPLOAD_STAGING_DIR};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{json_u64, write_response, MAX_PAYLOAD_BYTES};
use crate::engine::{LandRefused, ServerEngine};
use crate::error::ServerError;
use crate::executor::EffectExecutor;
use crate::protocol::read_exact_n_chunked;
use crate::upload;

/// Stage the hashes of the payloads this upload carries; one that cannot be
/// staged fails the upload.
fn stage_hashes(
    staged: &mut upload::Staged,
    root: &std::path::Path,
    has_data: bool,
    data_hash: &str,
    has_param: bool,
    param_hash: &str,
) -> std::io::Result<()> {
    if has_data {
        staged.data_hash(root, data_hash)?;
    }
    if has_param {
        staged.param_hash(root, param_hash)?;
    }
    Ok(())
}

pub(super) async fn handle_upload_atomic<R, W>(
    reader: &mut R,
    writer: &mut W,
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    req: &HashMap<String, Value>,
) -> std::io::Result<()>
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    // The client's `path` field is accepted for protocol compatibility
    // but ignored for the actual write location: the server resolves
    // the project root via `make_root(name)` so every upload lands at
    // the canonical `~/.local/share/ppf-cts/git-<branch>/<name>` (or
    // `PPF_CTS_DATA_ROOT` equivalent), regardless of what
    // `current_directory` the addon connected with. The addon mirrors
    // the canonical path back via `state.remote_root` after the next
    // status round-trip.
    let _path = req.get("path").and_then(Value::as_str).unwrap_or("");
    let name = req.get("name").and_then(Value::as_str).unwrap_or("");
    let (data_size, param_size) = match (json_u64(req, "data_size"), json_u64(req, "param_size")) {
        (Ok(data), Ok(param)) => (data, param),
        (Err(e), _) | (_, Err(e)) => return write_response(writer, &e.into_response()).await,
    };
    let data_hash = req
        .get("data_hash")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let param_hash = req
        .get("param_hash")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    if name.is_empty() {
        let resp = ServerError::BadRequest("Missing name".into()).into_response();
        return write_response(writer, &resp).await;
    }
    let project_root = match crate::upload::make_root(name, engine.config()) {
        Ok(root) => root,
        Err(e) => return write_response(writer, &ServerError::BadRequest(e).into_response()).await,
    };
    if data_size == 0 && param_size == 0 {
        let resp = ServerError::BadRequest(
            "upload_atomic requires at least one of data_size or param_size to be positive".into(),
        )
        .into_response();
        return write_response(writer, &resp).await;
    }
    // Bound each declared size, and their sum, on the u64 before the
    // `as usize` casts feed read_exact_n_chunked. The sum check guards
    // against two individually-legal sizes that together still ask for
    // an outsized total transfer; `saturating_add` keeps the
    // comparison sound at the u64 ceiling.
    if data_size > MAX_PAYLOAD_BYTES
        || param_size > MAX_PAYLOAD_BYTES
        || data_size.saturating_add(param_size) > MAX_PAYLOAD_BYTES
    {
        let resp = ServerError::BadRequest(format!(
            "declared payload (data_size {data_size}, param_size {param_size}) exceeds max payload {MAX_PAYLOAD_BYTES}"
        ))
        .into_response();
        return write_response(writer, &resp).await;
    }
    // Another project while the selected one builds or runs: an upload sets
    // the project context, which would move the server off the project
    // whose build or run is in flight (see `ServerState::is_busy`). Named
    // first: the build of that project is not one this project's session can
    // abort.
    if let Some(resp) = busy_with_another(engine, name) {
        return write_response(writer, &resp).await;
    }
    if let Some(resp) = in_flight_response(engine) {
        return write_response(writer, &resp).await;
    }
    if let Some(resp) = deleting_response(engine, name, &project_root) {
        return write_response(writer, &resp).await;
    }

    let stamp = upload::temp_suffix();
    let data_final = project_root.join(DATA_PICKLE);
    let param_final = project_root.join(PARAM_PICKLE);
    let data_tmp = project_root.join(format!("{DATA_PICKLE}.tmp.{stamp}"));
    let param_tmp = project_root.join(format!("{PARAM_PICKLE}.tmp.{stamp}"));

    // The payload streams into memory, then is staged beside its place under
    // the project files lock, and refused if a Delete began meanwhile:
    // written beside the removal, its files stopped the folder being removed.
    let payloads: std::io::Result<(Vec<u8>, Vec<u8>)> = async {
        let data = read_exact_n_chunked(reader, data_size as usize).await?;
        let param = read_exact_n_chunked(reader, param_size as usize).await?;
        Ok((data, param))
    }
    .await;
    let (data_payload, param_payload) = match payloads {
        Ok(payloads) => payloads,
        Err(e) => {
            let resp = ServerError::Internal(format!("upload_atomic transfer: {e}")).into_response();
            return write_response(writer, &resp).await;
        }
    };
    let files = engine.lock_project_files().await;
    if let Some(resp) = deleting_response(engine, name, &project_root) {
        return write_response(writer, &resp).await;
    }
    if let Err(e) = ppf_cts_disk::tokio::create_dir_all(&project_root).await {
        let resp = ServerError::Internal(format!(
            "create_dir_all({}): {}",
            project_root.display(),
            e
        ))
        .into_response();
        return write_response(writer, &resp).await;
    }

    // The staged payload is put in place only as the upload lands; dropped,
    // the staging removes it.
    let mut staged = upload::Staged::default();
    let result: std::io::Result<()> = async {
        if data_size > 0 {
            staged.payload(data_tmp.clone(), data_final.clone());
            ppf_cts_disk::tokio::write(&data_tmp, &data_payload).await?;
        }
        if param_size > 0 {
            staged.payload(param_tmp.clone(), param_final.clone());
            ppf_cts_disk::tokio::write(&param_tmp, &param_payload).await?;
        }
        Ok(())
    }
    .await;

    if let Err(e) = result {
        let resp = ServerError::Internal(format!("upload_atomic transfer: {e}")).into_response();
        return write_response(writer, &resp).await;
    }

    // Mint the upload id + stage hashes (only the side that uploaded)
    let upload_id = upload::new_upload_id();
    if let Err(e) = staged.upload_id(&project_root, &upload_id) {
        let resp = ServerError::Internal(format!("write_upload_id: {e}")).into_response();
        return write_response(writer, &resp).await;
    }
    if let Err(e) = stage_hashes(&mut staged, &project_root, data_size > 0, &data_hash, param_size > 0, &param_hash) {
        let resp = ServerError::Internal(format!("write_hash: {e}")).into_response();
        return write_response(writer, &resp).await;
    }

    drop(files);

    // The same for the answer: only a half carried has a hash to report.
    let data_hash = if data_size > 0 { data_hash } else { String::new() };
    let param_hash = if param_size > 0 { param_hash } else { String::new() };

    // What is on disk once the staged files are in place.
    let has_data = data_size > 0 || data_final.disk_exists();
    let has_param = param_size > 0 || param_final.disk_exists();

    // Refresh project context so the engine knows about this upload.
    let landed = Event::UploadLanded {
        upload_id,
        data_hash,
        param_hash,
        has_data,
        has_param,
    };
    land(writer, engine, executor, name, &project_root, landed, staged).await
}

/// The pickles an `upload_notify_staged` names, removed when the handler
/// ends: moved into the project by a landing they are already gone, left by a
/// refusal they would stay for good. An id that is not letters and digits
/// names no file (the handler refuses it).
struct UnstagedOnDrop(Vec<std::path::PathBuf>);

impl UnstagedOnDrop {
    fn of(name: &str, upload_id: &str, project_root: &std::path::Path, req: &HashMap<String, Value>) -> Self {
        let mut files = Vec::new();
        if let Some(staging) = project_root.parent().map(|p| p.join(UPLOAD_STAGING_DIR)) {
            if !upload_id.is_empty() && upload_id.chars().all(|c| c.is_ascii_alphanumeric()) {
                for (key, pickle) in [("has_data", DATA_PICKLE), ("has_param", PARAM_PICKLE)] {
                    if req.get(key).and_then(Value::as_bool) == Some(true) {
                        files.push(staging.join(staged_upload_filename(name, pickle, upload_id)));
                    }
                }
            }
        }
        Self(files)
    }
}

impl Drop for UnstagedOnDrop {
    fn drop(&mut self) {
        for f in &self.0 {
            // Gone already is the landing's doing (it moved the file in);
            // any other failure leaves a pickle behind and is said.
            match ppf_cts_disk::remove_file(f) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => log::error!("the staged upload {} could not be removed: {e}", f.display()),
            }
        }
    }
}

/// Handle the `upload_notify_staged` JSON request: the co-located addon
/// (`local` / `win_native`) has already written the pickles to the staging
/// folder beside the projects (`UPLOAD_STAGING_DIR`, each named by
/// `staged_upload_filename`), so there is no payload
/// to stream. This handler does what the tail of
/// `handle_upload_atomic` does: stamp the addon-supplied `upload_id`
/// and hash files, then dispatch the same `UploadLanded` event so the
/// engine advances to `Data::Uploaded` and invalidates any stale
/// build, identical to the streamed path.
///
/// Unlike `upload_atomic`, the `upload_id` is minted by the addon and
/// carried on the wire; the server trusts it rather than generating
/// its own, so the addon can assert end-to-end that the direct-disk
/// path ran (the streamed path would surface a server-minted id).
pub(super) async fn handle_upload_notify<W>(
    writer: &mut W,
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    req: &HashMap<String, Value>,
) -> std::io::Result<()>
where
    W: AsyncWriteExt + Unpin,
{
    let name = req.get("name").and_then(Value::as_str).unwrap_or("");
    let upload_id = req
        .get("upload_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let data_hash = req
        .get("data_hash")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let param_hash = req
        .get("param_hash")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    if name.is_empty() {
        let resp = ServerError::BadRequest("Missing name".into()).into_response();
        return write_response(writer, &resp).await;
    }
    if upload_id.is_empty() {
        let resp =
            ServerError::BadRequest("upload_notify_staged requires a non-empty upload_id".into())
                .into_response();
        return write_response(writer, &resp).await;
    }
    let project_root = match crate::upload::make_root(name, engine.config()) {
        Ok(root) => root,
        Err(e) => {
            // The add-on staged its pickles under this name and does not send
            // them again: a refusal of the name or the root removes them, when
            // the folder they sit in can be named.
            let one_folder_name = matches!(
                std::path::Path::new(name).components().collect::<Vec<_>>().as_slice(),
                [std::path::Component::Normal(_)]
            );
            if one_folder_name {
                match crate::upload::data_dir(engine.config()) {
                    Ok(dir) => drop(UnstagedOnDrop::of(name, &upload_id, &dir.join(name), req)),
                    Err(why) => log::error!(
                        "the staged upload of {name} stays: the folder it sits in is not known: {why}"
                    ),
                }
            }
            return write_response(writer, &ServerError::BadRequest(e).into_response()).await;
        }
    };
    // Whatever refuses this notice from here on, the pickles the add-on
    // staged for it are the server's to remove: it does not send them again,
    // and nothing else sweeps the staging folder.
    let _unstaged = UnstagedOnDrop::of(name, &upload_id, &project_root, req);
    // Another project while the selected one builds or runs: an upload sets
    // the project context, which would move the server off the project
    // whose build or run is in flight (see `ServerState::is_busy`). Named
    // first: the build of that project is not one this project's session can
    // abort.
    if let Some(resp) = busy_with_another(engine, name) {
        return write_response(writer, &resp).await;
    }
    if let Some(resp) = in_flight_response(engine) {
        return write_response(writer, &resp).await;
    }
    if let Some(resp) = deleting_response(engine, name, &project_root) {
        return write_response(writer, &resp).await;
    }

    // The addon staged the pickles in the staging folder beside the projects,
    // under the upload's id; they are moved in as the upload lands, so a
    // refused one changes nothing (and `Staged` removes them). The id names
    // files here, so it is held to letters and digits.
    if !upload_id.chars().all(|c| c.is_ascii_alphanumeric()) {
        let resp = ServerError::BadRequest(format!("invalid upload_id '{upload_id}'"))
            .into_response();
        return write_response(writer, &resp).await;
    }
    let Some(staging) = project_root.parent().map(|p| p.join(UPLOAD_STAGING_DIR)) else {
        let resp = ServerError::BadRequest(format!("{} has no parent folder", project_root.display()))
            .into_response();
        return write_response(writer, &resp).await;
    };
    // The project's folder is the server's to make, as for a streamed upload.
    if let Err(e) = ppf_cts_disk::tokio::create_dir_all(&project_root).await {
        let resp = ServerError::Internal(format!("create_dir_all({}): {e}", project_root.display()))
            .into_response();
        return write_response(writer, &resp).await;
    }
    let data_final = project_root.join(DATA_PICKLE);
    let param_final = project_root.join(PARAM_PICKLE);
    let mut staged = upload::Staged::default();
    for (key, pickle, final_path) in [("has_data", DATA_PICKLE, &data_final), ("has_param", PARAM_PICKLE, &param_final)] {
        let sent = match req.get(key).and_then(Value::as_bool) {
            Some(sent) => sent,
            None => {
                let resp = ServerError::BadRequest(format!("upload_notify_staged: missing {key}"))
                    .into_response();
                return write_response(writer, &resp).await;
            }
        };
        if !sent {
            continue;
        }
        let tmp = staging.join(staged_upload_filename(name, pickle, &upload_id));
        if !tmp.disk_exists() {
            let resp = ServerError::BadRequest(format!(
                "upload_notify_staged: {} is not there",
                tmp.display()
            ))
            .into_response();
            return write_response(writer, &resp).await;
        }
        staged.payload(tmp, final_path.clone());
    }
    let sent_data = req.get("has_data").and_then(Value::as_bool) == Some(true);
    let sent_param = req.get("has_param").and_then(Value::as_bool) == Some(true);
    let has_data = sent_data || data_final.disk_exists();
    let has_param = sent_param || param_final.disk_exists();

    // A notice names the payload it moves in. One naming none, over pickles
    // an earlier upload left, would land as a new upload (a new id, the build
    // retired, the verdict cleared) with nothing uploaded; the streamed path
    // refuses the same request.
    if !sent_data && !sent_param {
        let resp = ServerError::BadRequest(format!(
            "upload_notify_staged: neither {DATA_PICKLE} nor {PARAM_PICKLE} named by the notice"
        ))
        .into_response();
        return write_response(writer, &resp).await;
    }
    if !has_data && !has_param {
        let resp = ServerError::BadRequest(format!(
            "upload_notify_staged: neither {DATA_PICKLE} nor {PARAM_PICKLE} found under {}",
            project_root.display()
        ))
        .into_response();
        return write_response(writer, &resp).await;
    }

    // Stamp the addon-supplied id + hashes next to the pickles so a
    // later disk reconcile (server restart, status round-trip) reads
    // back the same identity the streamed path would have written.
    if let Err(e) = staged.upload_id(&project_root, &upload_id) {
        let resp = ServerError::Internal(format!("write_upload_id: {e}")).into_response();
        return write_response(writer, &resp).await;
    }
    // A hash names the payload this notice moved in. One sent beside a payload
    // it did not carry named an old file the upload never replaced: it was
    // written next to it and read back as that file's, so a later compare
    // skipped a re-upload the scene needed (the streamed path stages only the
    // half it carried).
    let data_hash = if sent_data { data_hash } else { String::new() };
    let param_hash = if sent_param { param_hash } else { String::new() };
    if let Err(e) = stage_hashes(&mut staged, &project_root, sent_data, &data_hash, sent_param, &param_hash) {
        let resp = ServerError::Internal(format!("write_hash: {e}")).into_response();
        return write_response(writer, &resp).await;
    }

    let landed = Event::UploadLanded {
        upload_id,
        data_hash,
        param_hash,
        has_data,
        has_param,
    };
    land(writer, engine, executor, name, &project_root, landed, staged).await
}

/// An upload's landing, with the payload files it names as on the disk now,
/// under the lock every landing takes: read before it, two partial uploads
/// of a project landing together (the scene, then the parameters) each
/// missed the other's file, and the one landing last said the payload half
/// empty though both files were there.
pub(crate) fn landed_as_on_disk(landed: Event, root: &str) -> Event {
    match landed {
        Event::UploadLanded { upload_id, data_hash, param_hash, has_data, has_param } => {
            let on_disk = |file: &str| ppf_cts_disk::exists(std::path::Path::new(root).join(file));
            Event::UploadLanded {
                upload_id,
                data_hash,
                param_hash,
                has_data: has_data || on_disk(ppf_cts_formats::files::DATA_PICKLE),
                has_param: has_param || on_disk(ppf_cts_formats::files::PARAM_PICKLE),
            }
        }
        other => other,
    }
}

/// Land an upload whose files are `staged` ([`ServerEngine::land_upload`]),
/// carry out what it asks for, and answer.
async fn land<W>(
    writer: &mut W,
    engine: &ServerEngine,
    executor: &dyn EffectExecutor,
    name: &str,
    project_root: &std::path::Path,
    landed: Event,
    mut staged: upload::Staged,
) -> std::io::Result<()>
where
    W: AsyncWriteExt + Unpin,
{
    // A root that is not text cannot be named in the state or the answer: the
    // upload is refused, not landed under an empty root.
    let Some(root) = project_root.to_str() else {
        let resp = ServerError::Internal(format!(
            "the project folder {} is not valid UTF-8, so the server cannot record it",
            project_root.display()
        ))
        .into_response();
        return write_response(writer, &resp).await;
    };
    staged.supersede_build(project_root);
    match engine.land_upload_with(name, root, || {
        staged.commit()?;
        Ok(landed_as_on_disk(landed, root))
    }) {
        Ok(effects) => {
            for fx in effects {
                executor.execute(fx, engine).await;
            }
        }
        Err(LandRefused::Busy(busy)) => return write_response(writer, &busy_response(name, &busy)).await,
        Err(LandRefused::Building) => return write_response(writer, &building_response()).await,
        Err(LandRefused::Running) => return write_response(writer, &running_response()).await,
        Err(LandRefused::Deleting) => {
            let resp = ServerError::BadRequest(format!(
                "The project {name} is still being deleted; send it again."
            ))
            .into_response();
            return write_response(writer, &resp).await;
        }
        Err(LandRefused::Commit(e)) => {
            let resp = ServerError::Internal(format!("upload commit: {e}")).into_response();
            return write_response(writer, &resp).await;
        }
    }

    writer.write_all(b"OK\n").await?;
    Ok(())
}

/// The refusal for an upload naming another project while the selected one
/// builds or runs, or None when the upload may proceed. Checked before the
/// payload streams in, and again as it lands ([`ServerEngine::land_upload`]),
/// since a build or run can start meanwhile.
fn busy_with_another(engine: &ServerEngine, name: &str) -> Option<Value> {
    let s = engine.state();
    (s.is_busy() && s.name != name).then(|| busy_response(name, &s.name))
}

/// The refusal for an upload of a project whose folder is being removed, or
/// None. Checked before the folder is made or a payload streams in, as the
/// landing checks again ([`ServerEngine::land_upload`]): else the upload makes
/// files beside the removal and sends the whole payload for a refusal.
pub(super) fn deleting_response(engine: &ServerEngine, name: &str, root: &std::path::Path) -> Option<Value> {
    root.to_str().filter(|r| engine.is_deleting(r)).map(|_| {
        ServerError::BadRequest(format!(
            "The project {name} is still being deleted; send it again."
        ))
        .into_response()
    })
}

/// The refusal for an upload of the selected project while it builds or runs,
/// or None. Checked before the payload streams in, and again as it lands
/// ([`ServerEngine::land_upload`]). Asked once [`busy_with_another`] has
/// answered for another project.
fn in_flight_response(engine: &ServerEngine) -> Option<Value> {
    let s = engine.state();
    if s.build == ppf_cts_core::state::Build::Building {
        return Some(building_response());
    }
    matches!(s.solver, Solver::Running | Solver::Saving).then(running_response)
}

fn running_response() -> Value {
    ServerError::Conflict(
        "Cannot upload while the simulation is running. Terminate it or wait for it to end, then retry the upload.".into(),
    )
    .into_response()
}

fn building_response() -> Value {
    ServerError::Conflict(
        "Cannot upload while a build is in progress. Abort the build first, then retry the upload.".into(),
    )
    .into_response()
}

fn busy_response(name: &str, busy: &str) -> Value {
    ServerError::Conflict(format!(
        "Cannot upload project '{name}' while the server is busy with project '{busy}'. \
         Wait for its build or run to end, then retry the upload."
    ))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ppf_cts_core::state::Build;
    use std::path::Path;

    // A refused notice removes the pickles it named from the staging folder:
    // the add-on does not send them again, and nothing else sweeps the folder.
    // An id that is not letters and digits names no file.
    #[test]
    fn a_refused_notice_removes_the_pickles_it_staged() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("p");
        let staging = dir.path().join(UPLOAD_STAGING_DIR);
        ppf_cts_disk::create_dir_all(&staging).unwrap();
        let data = staging.join(staged_upload_filename("p", DATA_PICKLE, "u1"));
        let param = staging.join(staged_upload_filename("p", PARAM_PICKLE, "u1"));
        let other = staging.join(staged_upload_filename("p", DATA_PICKLE, "u2"));
        for f in [&data, &param, &other] {
            ppf_cts_disk::write(f, b"x").unwrap();
        }
        let req: HashMap<String, Value> = serde_json::from_value(serde_json::json!({
            "has_data": true, "has_param": false,
        })).unwrap();
        drop(UnstagedOnDrop::of("p", "u1", &root, &req));
        assert!(!ppf_cts_disk::exists(&data), "the staged data pickle stayed");
        assert!(ppf_cts_disk::exists(&param), "a pickle the notice did not name was removed");
        assert!(ppf_cts_disk::exists(&other), "another upload's pickle was removed");
        drop(UnstagedOnDrop::of("p", "../u1", &root, &req));
        drop(UnstagedOnDrop::of("p", "", &root, &req));
        assert!(ppf_cts_disk::exists(&param) && ppf_cts_disk::exists(&other));
    }

    // A notice whose project name the server refuses removes the pickles the
    // add-on staged under that name too: they sit in the same staging folder.
    #[tokio::test]
    async fn a_notice_for_a_refused_name_removes_the_pickles_it_staged() {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        let staging = dir.path().join(UPLOAD_STAGING_DIR);
        ppf_cts_disk::create_dir_all(&staging).unwrap();
        let data = staging.join(staged_upload_filename("a b", DATA_PICKLE, "u1"));
        ppf_cts_disk::write(&data, b"x").unwrap();
        let req: HashMap<String, Value> = serde_json::from_value(serde_json::json!({
            "name": "a b", "upload_id": "u1", "has_data": true, "has_param": false,
        }))
        .unwrap();
        let mut out = Vec::new();
        let exec = crate::executor::DefaultExecutor::new();
        handle_upload_notify(&mut out, &engine, &exec, &req).await.unwrap();
        assert!(String::from_utf8(out).unwrap().contains("Invalid project name"));
        assert!(!ppf_cts_disk::exists(&data), "the staged pickle of a refused name stayed");
    }

    // A streamed upload writes nothing into the project while the files lock
    // is held, by the Delete removing the folder for one.
    #[tokio::test]
    async fn a_streamed_upload_stages_under_the_project_files_lock() {
        let dir = tempfile::tempdir().unwrap();
        let engine = ServerEngine::new(crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        });
        let held = engine.lock_project_files().await;
        let sending = {
            let engine = engine.clone();
            tokio::spawn(async move { upload(&engine, "p", b"d", b"p").await })
        };
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(!ppf_cts_disk::exists(dir.path().join("p")), "staged beside the lock's holder");
        drop(held);
        assert!(sending.await.unwrap().starts_with("OK"));
        assert!(ppf_cts_disk::exists(dir.path().join("p").join(DATA_PICKLE)));
    }

    fn request(name: &str, data: &[u8], param: &[u8]) -> HashMap<String, Value> {
        serde_json::from_value(serde_json::json!({
            "name": name,
            "data_size": data.len(),
            "param_size": param.len(),
            "data_hash": format!("d-{}", String::from_utf8_lossy(data)),
            "param_hash": format!("p-{}", String::from_utf8_lossy(param)),
        }))
        .unwrap()
    }

    async fn upload(engine: &ServerEngine, name: &str, data: &[u8], param: &[u8]) -> String {
        let mut reader = std::io::Cursor::new([data, param].concat());
        let mut out = Vec::new();
        let exec = crate::executor::DefaultExecutor::new();
        handle_upload_atomic(&mut reader, &mut out, engine, &exec, &request(name, data, param))
            .await
            .unwrap();
        String::from_utf8(out).unwrap()
    }

    fn files(root: &Path) -> Vec<String> {
        let mut names: Vec<String> = ppf_cts_disk::read_dir(root)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    // A hash sent beside a payload the upload did not carry names a file it
    // never replaced: the old scene's hash stays, and the state reports it.
    #[tokio::test]
    async fn a_hash_without_its_payload_does_not_replace_the_old_one() {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        assert_eq!(upload(&engine, "p", b"old", b"old").await, "OK\n");
        let root = dir.path().join("p");
        let hash = |f: &str| ppf_cts_disk::read_to_string(root.join(f)).unwrap();
        assert_eq!(hash(ppf_cts_formats::files::DATA_HASH_FILE), "d-old");
        assert_eq!(upload(&engine, "p", b"", b"new").await, "OK\n");
        assert_eq!(hash(ppf_cts_formats::files::DATA_HASH_FILE), "d-old", "the request's d- hash replaced the old scene's");
        assert_eq!(hash(ppf_cts_formats::files::PARAM_HASH_FILE), "p-new");
        assert_eq!(engine.state().data_hash, "d-old", "the state took a hash for a payload not sent");
    }

    // An upload of a project whose own run is live, running or saving, is
    // refused before it stages anything, streamed or staged by the add-on: the
    // build and the files the run would resume from stay.
    #[tokio::test]
    async fn an_upload_of_a_running_project_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let engine = ServerEngine::new(crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        });
        assert_eq!(upload(&engine, "p", b"old", b"old").await, "OK\n");
        engine.dispatch(Event::BuildCompleted { exemptions: vec![] });
        engine.dispatch(Event::StartRequested);
        let root = dir.path().join("p");
        let staging = dir.path().join(UPLOAD_STAGING_DIR);
        ppf_cts_disk::create_dir_all(&staging).unwrap();
        for solver in [Solver::Running, Solver::Saving] {
            if solver == Solver::Saving {
                engine.dispatch(Event::SaveAndQuitRequested);
            }
            let before = (engine.state(), files(&root));
            assert_eq!(before.0.solver, solver);
            let answer = upload(&engine, "p", b"new", b"new").await;
            assert!(answer.contains("simulation is running"), "{answer}");
            let data = staging.join(staged_upload_filename("p", DATA_PICKLE, "u9"));
            ppf_cts_disk::write(&data, b"new").unwrap();
            let req: HashMap<String, Value> = serde_json::from_value(serde_json::json!({
                "name": "p", "upload_id": "u9", "has_data": true, "has_param": false,
            }))
            .unwrap();
            let mut out = Vec::new();
            let exec = crate::executor::DefaultExecutor::new();
            handle_upload_notify(&mut out, &engine, &exec, &req).await.unwrap();
            let answer = String::from_utf8(out).unwrap();
            assert!(answer.contains("simulation is running"), "{answer}");
            assert!(!ppf_cts_disk::exists(&data), "the staged pickle of a refused upload stayed");
            assert_eq!((engine.state(), files(&root)), before, "a refused upload changed the project");
        }
    }

    // An upload of a project whose folder is being removed is refused before
    // it makes a file there or reads the payload.
    #[tokio::test]
    async fn an_upload_of_a_project_being_deleted_is_refused_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        assert_eq!(upload(&engine, "p", b"old", b"old").await, "OK\n");
        let root = dir.path().join("p");
        engine.dispatch(Event::DeleteRequested);
        assert!(engine.is_deleting(root.to_str().unwrap()));
        ppf_cts_disk::remove_dir_all(&root).unwrap();
        let answer = upload(&engine, "p", b"new", b"new").await;
        assert!(answer.contains("still being deleted"), "{answer}");
        assert!(!ppf_cts_disk::exists(&root), "the refused upload made the folder again");
        engine.delete_done(root.to_str().unwrap());
        assert_eq!(upload(&engine, "p", b"new", b"new").await, "OK\n");
    }

    // Project p's payload "old" is uploaded. A second upload of p, "new",
    // passes the build check and streams in; meanwhile another client's
    // build of p starts, over "old". The new payload must not land under the
    // build: its files would change while the build reads them, and the
    // build's Built would be reported under the new upload's id and hashes,
    // as current, for an app made from the old payload or from a mix.
    #[tokio::test]
    async fn an_upload_does_not_land_under_a_build_started_while_it_streamed() {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let engine = ServerEngine::new(config);
        assert_eq!(upload(&engine, "p", b"old", b"old").await, "OK\n");
        let root = dir.path().join("p");
        let before = engine.state();
        let on_disk = files(&root);

        let (mut client, mut server) = tokio::io::duplex(4);
        let streaming = {
            let engine = engine.clone();
            tokio::spawn(async move {
                let mut out = Vec::new();
                let exec = crate::executor::DefaultExecutor::new();
                let req = request("p", b"new-data", b"new");
                handle_upload_atomic(&mut server, &mut out, &engine, &exec, &req).await.unwrap();
                String::from_utf8(out).unwrap()
            })
        };
        // Past its four-byte buffer, the payload is taken only by the
        // handler, which has made its checks by then.
        client.write_all(b"new-").await.unwrap();
        client.write_all(b"data").await.unwrap();
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        assert_eq!(engine.state().build, Build::Building);
        client.write_all(b"new").await.unwrap();
        let answer = streaming.await.unwrap();

        assert!(answer.contains("build is in progress"), "{answer}");
        let s = engine.state();
        assert_eq!(s.build, Build::Building);
        assert_eq!((s.upload_id, s.data_hash, s.param_hash), (before.upload_id, before.data_hash, before.param_hash));
        assert_eq!(ppf_cts_disk::read(root.join(DATA_PICKLE)).unwrap(), b"old", "the build's payload changed under it");
        assert_eq!(ppf_cts_disk::read(root.join(PARAM_PICKLE)).unwrap(), b"old");
        assert_eq!(files(&root), on_disk, "the refused upload left files behind");
    }

    // An upload for another project while the selected one builds is told the
    // server is busy with that project, not "abort the build first": the
    // build is not one the uploading project's session can abort.
    #[tokio::test]
    async fn an_upload_for_another_project_names_the_busy_one_not_the_build() {
        let dir = tempfile::tempdir().unwrap();
        let engine = ServerEngine::new(crate::EngineConfig {
            data_root: Some(dir.path().to_path_buf()),
            ..Default::default()
        });
        assert_eq!(upload(&engine, "p", b"old", b"old").await, "OK\n");
        engine.dispatch(Event::BuildRequested { preserve_output: false });
        assert_eq!(engine.state().build, Build::Building);
        let answer = upload(&engine, "q", b"new", b"new").await;
        assert!(!answer.contains("Abort the build first"), "{answer}");
        assert!(answer.contains("\"p\"") || answer.contains(" p"), "{answer}");
    }
}
