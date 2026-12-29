// File: crates/ppf-cts-server/tests/wire_integration.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// End-to-end test for the wire protocol. Spawns the real
// tokio server on an ephemeral port, opens TcpStreams from the test,
// sends raw protocol bytes (TCMD / JSON / upload_atomic), and asserts
// the response shape + on-disk side effects.
//
// This is the closest analog to a Blender-addon ↔ server interaction
// we can run from cargo test, so it locks in byte compatibility for
// whatever PROTOCOL_VERSION the crate currently advertises.

// An integration test writes its own scratch directories (clippy.toml).
#![allow(clippy::disallowed_methods)]

use std::time::Duration;

use ppf_cts_server::PROTOCOL_VERSION;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

mod common;
use common::{read_to_eof, send_tcmd, spawn_server, spawn_server_with_data_root, REPLY_WAIT};


/// Where the co-located add-on stages pickle `pickle` of upload `id` for the
/// project at `root`: the staging folder beside the projects, made here.
fn staged_at(root: &std::path::Path, pickle: &str, id: &str) -> std::path::PathBuf {
    let staging = root.parent().unwrap().join(ppf_cts_formats::files::UPLOAD_STAGING_DIR);
    std::fs::create_dir_all(&staging).unwrap();
    let project = root.file_name().unwrap().to_str().unwrap();
    staging.join(ppf_cts_formats::files::staged_upload_filename(project, pickle, id))
}

#[tokio::test]
async fn tcmd_ping_returns_status_response() {
    let (addr, cancel) = spawn_server().await;

    let mut s = TcpStream::connect(addr).await.unwrap();
    send_tcmd(&mut s, b"--name demo").await;

    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    let response: Value = serde_json::from_str(body).unwrap_or_else(|e| {
        panic!("invalid JSON: {e}\n--- raw ---\n{body}");
    });

    assert_eq!(response["protocol_version"], PROTOCOL_VERSION);
    // No data uploaded yet, so status must be NO_DATA.
    assert_eq!(response["status"], "NO_DATA");
    assert_eq!(response["data"], "NO_DATA");
    // protocol_version + hardware always present.
    assert!(response.get("hardware").is_some());

    let _ = cancel.send(());
}

// The add-on reads `protocol_version` of an answer before anything else; a
// refused request that came back as a bare `{"error": ...}` read as a server
// of another protocol, and the reason was lost.
#[tokio::test]
async fn a_refused_tcmd_request_answers_in_the_full_envelope() {
    let (addr, cancel) = spawn_server().await;
    for args in [
        &b"--name demo --request resume --resume_from -5"[..],
        &b"--name demo --request no_such_request"[..],
    ] {
        let r = tcmd(addr, args).await;
        assert_eq!(r["protocol_version"], PROTOCOL_VERSION, "{r}");
        assert_eq!(r["status"], "", "{r}");
        assert_eq!(r["upload_id"], "", "{r}");
        assert!(r["error"].as_str().is_some_and(|e| !e.is_empty()), "{r}");
    }
    let _ = cancel.send(());
}

// A request over the size limit was closed on, which the add-on reads as a
// server that is gone. It is answered.
#[tokio::test]
async fn an_oversized_tcmd_is_answered_not_closed_on() {
    let (addr, cancel) = spawn_server().await;
    let mut s = TcpStream::connect(addr).await.unwrap();
    use tokio::io::AsyncWriteExt as _;
    s.write_all(b"TCMD").await.unwrap();
    s.write_all(&(10_000_000u32).to_be_bytes()).await.unwrap();
    s.flush().await.unwrap();
    let bytes = read_to_eof(&mut s).await;
    let r: Value = serde_json::from_slice(&bytes).expect("an answer");
    assert_eq!(r["protocol_version"], PROTOCOL_VERSION, "{r}");
    assert!(r["error"].as_str().is_some_and(|e| e.contains("exceeds")), "{r}");
    let _ = cancel.send(());
}

// A `--request` with no value is not a poll: read as absent, it was answered
// as a status ping and the client waited for an effect that never came.
#[tokio::test]
async fn a_request_without_its_value_is_refused_not_answered_as_a_ping() {
    let (addr, cancel) = spawn_server().await;
    let mut s = TcpStream::connect(addr).await.unwrap();
    send_tcmd(&mut s, b"--request --name p").await;
    let bytes = read_to_eof(&mut s).await;
    let r: Value = serde_json::from_slice(&bytes).expect("an answer");
    assert_eq!(r["protocol_version"], PROTOCOL_VERSION, "{r}");
    assert!(r["error"].as_str().is_some_and(|e| e.contains("--request has no value")), "{r}");
    let _ = cancel.send(());
}

#[tokio::test]
async fn tcmd_no_id_returns_error() {
    let (addr, cancel) = spawn_server().await;

    let mut s = TcpStream::connect(addr).await.unwrap();
    // No --name → server returns NO_ID error.
    send_tcmd(&mut s, b"--request build").await;

    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    let response: Value = serde_json::from_str(body).expect(body);
    assert_eq!(response["error"], "NO_ID");
    assert_eq!(response["protocol_version"], PROTOCOL_VERSION);

    let _ = cancel.send(());
}

#[tokio::test]
async fn unknown_header_returns_error_json() {
    let (addr, cancel) = spawn_server().await;

    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"XXXX").await.unwrap();
    s.shutdown().await.unwrap();

    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    let response: Value = serde_json::from_str(body).expect(body);
    let err = response["error"].as_str().unwrap();
    assert!(err.contains("Unknown header"), "got: {err}");

    let _ = cancel.send(());
}

#[tokio::test]
async fn upload_atomic_lands_data_and_param_files() {
    let dir = tempfile::tempdir().unwrap();
    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;
    // With a `data_root` override, make_root uses the flat layout
    // `<data_root>/<name>` (the per-worker rig path). The `git-<branch>`
    // segment is only inserted for the production home-relative root,
    // not when a data_root override is in play.
    let data_payload = b"DATA-PICKLE-BYTES".to_vec();
    let param_payload = b"PARAM-PICKLE-BYTES-MORE".to_vec();

    let header = serde_json::json!({
        "request": "upload_atomic",
        "name": "p",
        "data_size": data_payload.len(),
        "param_size": param_payload.len(),
        "data_hash": "deadbeef",
        "param_hash": "feedface",
    });
    let header_bytes = format!("{header}\n");

    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"JSON").await.unwrap();
    s.write_all(header_bytes.as_bytes()).await.unwrap();
    s.write_all(&data_payload).await.unwrap();
    s.write_all(&param_payload).await.unwrap();
    s.flush().await.unwrap();

    let mut buf = [0u8; 32];
    let n = tokio::time::timeout(REPLY_WAIT, s.read(&mut buf))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(&buf[..n], b"OK\n");

    // Flat override layout: the upload lands directly at
    // `<data_root>/p`.
    let project_root = dir.path().join("p");

    // Files must exist with the right contents and the right names.
    let on_data = tokio::fs::read(project_root.join("data.pickle")).await.unwrap();
    let on_param = tokio::fs::read(project_root.join("param.pickle")).await.unwrap();
    assert_eq!(on_data, data_payload);
    assert_eq!(on_param, param_payload);

    // Upload-id, hashes written.
    let uid = tokio::fs::read_to_string(project_root.join("upload_id.txt"))
        .await
        .unwrap();
    assert_eq!(uid.len(), 12, "upload_id should be 12-char hex");
    assert_eq!(
        tokio::fs::read_to_string(project_root.join("data_hash.txt"))
            .await
            .unwrap(),
        "deadbeef"
    );
    assert_eq!(
        tokio::fs::read_to_string(project_root.join("param_hash.txt"))
            .await
            .unwrap(),
        "feedface"
    );

    let _ = cancel.send(());
}

#[tokio::test]
async fn upload_atomic_then_tcmd_status_reflects_uploaded() {
    let dir = tempfile::tempdir().unwrap();
    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;

    let header = serde_json::json!({
        "request": "upload_atomic",
        "name": "proj",
        "data_size": 4,
        "param_size": 4,
    });
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"JSON").await.unwrap();
    s.write_all(format!("{header}\n").as_bytes()).await.unwrap();
    s.write_all(b"AAAA").await.unwrap();
    s.write_all(b"BBBB").await.unwrap();
    s.flush().await.unwrap();
    let mut ack = [0u8; 8];
    let n = tokio::time::timeout(REPLY_WAIT, s.read(&mut ack)).await.unwrap().unwrap();
    assert_eq!(&ack[..n], b"OK\n");

    // Now poll status with TCMD --name proj. The same in-memory
    // engine handled the upload, so its state should now be
    // UPLOADED.
    drop(s);
    let mut s = TcpStream::connect(addr).await.unwrap();
    send_tcmd(&mut s, b"--name proj").await;

    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    let response: Value = serde_json::from_str(body).expect(body);
    assert_eq!(response["data"], "READY", "data must be READY after upload");
    assert_eq!(
        response["status"], "NO_BUILD",
        "status must be NO_BUILD (uploaded but never built)",
    );
    assert_eq!(response["upload_id"].as_str().unwrap().len(), 12);

    let _ = cancel.send(());
}

#[tokio::test]
async fn upload_atomic_rejects_zero_sizes() {
    let (addr, cancel) = spawn_server().await;
    let dir = tempfile::tempdir().unwrap();

    let header = serde_json::json!({
        "request": "upload_atomic",
        "name": "p",
        "path": dir.path().to_string_lossy().to_string(),
        "data_size": 0,
        "param_size": 0,
    });
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"JSON").await.unwrap();
    s.write_all(format!("{header}\n").as_bytes()).await.unwrap();
    s.shutdown().await.unwrap();

    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    let response: Value = serde_json::from_str(body).expect(body);
    assert!(
        response["error"]
            .as_str()
            .unwrap()
            .contains("at least one of data_size or param_size"),
        "got: {body}",
    );

    let _ = cancel.send(());
}

#[tokio::test]
async fn tcmd_reconciles_existing_project_from_disk() {
    // Plant a fully-built project on disk: data.pickle + param.pickle
    // (Data::Uploaded), upload_id.txt + hash files, app_state.pickle
    // (Build::Built marker), and a state checkpoint
    // (project_resumable). Then start the server and TCMD-ping it.
    // The status response must reflect the restored state instead of
    // the default "NO_DATA" / "NO_BUILD" the engine starts at -- this
    // is what the addon panel reads to decide whether the Run button
    // is enabled.
    let dir = tempfile::tempdir().unwrap();
    let project_root = dir.path().join("p");
    std::fs::create_dir_all(project_root.join("session/output")).unwrap();
    std::fs::write(project_root.join("data.pickle"), b"DUMMY").unwrap();
    std::fs::write(project_root.join("param.pickle"), b"DUMMY").unwrap();
    std::fs::write(project_root.join("upload_id.txt"), b"abcdef012345").unwrap();
    std::fs::write(project_root.join("data_hash.txt"), b"deadbeef").unwrap();
    std::fs::write(project_root.join("param_hash.txt"), b"feedface").unwrap();
    std::fs::write(project_root.join("app_state.pickle"), b"DUMMY").unwrap();
    std::fs::write(
        project_root.join("session/output/state_1.bin.gz"),
        b"DUMMY",
    )
    .unwrap();

    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;
    let mut s = TcpStream::connect(addr).await.unwrap();
    send_tcmd(&mut s, b"--name p").await;
    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    let response: Value = serde_json::from_str(body).expect(body);
    assert_eq!(response["data"], "READY", "data must be READY: {body}");
    assert_eq!(
        response["upload_id"], "abcdef012345",
        "upload_id should hydrate from upload_id.txt: {body}"
    );
    assert_eq!(response["data_hash"], "deadbeef", "got: {body}");
    assert_eq!(response["param_hash"], "feedface", "got: {body}");
    // Built + resumable means the status is RESUMABLE (the resumable
    // gate wins over READY when state.resumable is true).
    let status = response["status"].as_str().unwrap();
    assert!(
        status == "RESUMABLE" || status == "READY",
        "status should be a runnable state, got: {status} body={body}"
    );

    let _ = cancel.send(());
}

/// One TCMD round trip: `args` sent, the response parsed.
async fn tcmd(addr: std::net::SocketAddr, args: &[u8]) -> Value {
    let mut s = TcpStream::connect(addr).await.unwrap();
    send_tcmd(&mut s, args).await;
    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    serde_json::from_str(body).expect(body)
}

// A Save and Quit that arrives after the run ended is refused in its own
// answer, and the project does not read as failed afterwards.
#[tokio::test]
async fn a_save_with_no_run_is_refused_in_its_answer_alone() {
    let dir = tempfile::tempdir().unwrap();
    plant_built_project(&dir.path().join("p"), "abc000000000");
    std::fs::create_dir_all(dir.path().join("p/session/output")).unwrap();
    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;
    let refused = tcmd(addr, b"--name p --request save_and_quit").await;
    assert_eq!(refused["request_refused"], "no run of this project to save and quit", "{refused}");
    let after = tcmd(addr, b"--name p").await;
    assert_eq!(after["error"], "", "{after}");
    assert_ne!(after["status"], "FAILED", "{after}");
    assert!(!dir.path().join("p/session/output/save_and_quit").exists());
    let _ = cancel.send(());
}

/// A project at `root` as a successful build of upload `id` leaves it.
fn plant_built_project(root: &std::path::Path, id: &str) {
    std::fs::create_dir_all(root).unwrap();
    std::fs::write(root.join("data.pickle"), b"DUMMY").unwrap();
    std::fs::write(root.join("param.pickle"), b"DUMMY").unwrap();
    std::fs::write(root.join("upload_id.txt"), id).unwrap();
    std::fs::write(root.join("app_state.pickle"), b"DUMMY").unwrap();
}

// An upload replaces the payload the project's build was made from. The
// server stops reporting that build at once; a selection of the project from
// another one (or by a restarted server) reads the project's files, and must
// not report it either, under the new upload's id and hashes, which is what
// lets a client run the old scene as this upload's.
#[tokio::test]
async fn reselect_after_upload_reads_no_build() {
    let dir = tempfile::tempdir().unwrap();
    let project_root = dir.path().join("p");
    plant_built_project(&project_root, "old000000000");
    std::fs::create_dir_all(dir.path().join("q")).unwrap();

    std::fs::write(staged_at(&project_root, "data.pickle", "new000000000"), b"NEW-DATA").unwrap();
    std::fs::write(staged_at(&project_root, "param.pickle", "new000000000"), b"NEW-PARAM").unwrap();

    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;
    let r = tcmd(addr, b"--name p").await;
    assert_eq!((r["status"].as_str(), r["upload_id"].as_str()), (Some("READY"), Some("old000000000")));

    let header = serde_json::json!({
        "request": "upload_notify_staged", "name": "p", "upload_id": "new000000000",
        "data_hash": "d1", "param_hash": "p1", "has_data": true, "has_param": true,
    });
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"JSON").await.unwrap();
    s.write_all(format!("{header}\n").as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    let mut buf = [0u8; 32];
    let n = tokio::time::timeout(REPLY_WAIT, s.read(&mut buf)).await.unwrap().unwrap();
    assert_eq!(&buf[..n], b"OK\n");
    drop(s);

    let r = tcmd(addr, b"--name p").await;
    assert_eq!((r["status"].as_str(), r["upload_id"].as_str()), (Some("NO_BUILD"), Some("new000000000")));
    tcmd(addr, b"--name q").await;
    let r = tcmd(addr, b"--name p").await;
    assert_eq!(
        (r["status"].as_str(), r["upload_id"].as_str()),
        (Some("NO_BUILD"), Some("new000000000")),
        "a re-selection reported the earlier upload's build as this upload's: {r}"
    );
    let _ = cancel.send(());
}

// A build that does not complete leaves the project unbuilt, as the server
// reports it: the build begins by replacing what the previous build left, so
// a selection of the project from another one must not read that build back.
#[tokio::test]
async fn reselect_after_failed_rebuild_reads_no_build() {
    let dir = tempfile::tempdir().unwrap();
    let project_root = dir.path().join("p");
    plant_built_project(&project_root, "old000000000");
    std::fs::create_dir_all(dir.path().join("q")).unwrap();

    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;
    let r = tcmd(addr, b"--name p").await;
    assert_eq!(r["status"], "READY", "{r}");
    tcmd(addr, b"--name p --request build").await;
    // The test binary has no build worker, so the build ends unbuilt.
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        let r = tcmd(addr, b"--name p").await;
        if r["status"] != "BUILDING" {
            assert_eq!(r["status"], "NO_BUILD", "{r}");
            break;
        }
        assert!(std::time::Instant::now() < deadline, "the build never ended");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    tcmd(addr, b"--name q").await;
    let r = tcmd(addr, b"--name p").await;
    assert_eq!(r["status"], "NO_BUILD", "a re-selection reported a build the server had not: {r}");
    let _ = cancel.send(());
}

// A parameter-only upload (Update Params) carries no data hash and leaves the
// data in place, so the data's hash stays what it was, on disk as in the
// state: a status reads it back from disk, and a client that reads it empty
// stops refusing a Run over geometry edited since the data was sent.
#[tokio::test]
async fn param_only_upload_notify_keeps_the_data_hash() {
    let dir = tempfile::tempdir().unwrap();
    let project_root = dir.path().join("p");
    plant_built_project(&project_root, "old000000000");
    std::fs::write(project_root.join("data_hash.txt"), b"dh0").unwrap();
    std::fs::write(project_root.join("param_hash.txt"), b"ph0").unwrap();
    std::fs::write(staged_at(&project_root, "param.pickle", "new000000000"), b"NEW-PARAM").unwrap();

    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;
    let r = tcmd(addr, b"--name p").await;
    assert_eq!(r["data_hash"], "dh0", "{r}");

    let header = serde_json::json!({
        "request": "upload_notify_staged", "name": "p", "upload_id": "new000000000",
        "data_hash": "", "param_hash": "ph1", "has_data": false, "has_param": true,
    });
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"JSON").await.unwrap();
    s.write_all(format!("{header}\n").as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    let mut buf = [0u8; 32];
    let n = tokio::time::timeout(REPLY_WAIT, s.read(&mut buf)).await.unwrap().unwrap();
    assert_eq!(&buf[..n], b"OK\n");
    drop(s);

    let r = tcmd(addr, b"--name p").await;
    assert_eq!(
        (r["data_hash"].as_str(), r["param_hash"].as_str()),
        (Some("dh0"), Some("ph1")),
        "a parameter-only upload lost the data's hash: {r}"
    );
    let _ = cancel.send(());
}

#[tokio::test]
async fn upload_notify_stamps_id_and_advances_state() {
    // Co-located transport: the addon writes the pickles to the staging
    // folder beside the projects and sends only the payload-free upload notice
    // control message. The server must stamp the addon-supplied
    // upload_id + hashes (which we deliberately do NOT pre-plant, so
    // their appearance proves the handler ran) and advance engine
    // state to uploaded, exactly as the streamed upload_atomic path.
    let dir = tempfile::tempdir().unwrap();
    let project_root = dir.path().join("p");
    std::fs::create_dir_all(&project_root).unwrap();
    std::fs::write(project_root.join("data.pickle"), b"EARLIER-DATA").unwrap();
    std::fs::write(staged_at(&project_root, "data.pickle", "abcdef012345"), b"DATA-ON-DISK").unwrap();
    std::fs::write(staged_at(&project_root, "param.pickle", "abcdef012345"), b"PARAM-ON-DISK").unwrap();

    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;

    let header = serde_json::json!({
        "request": "upload_notify_staged",
        "name": "p",
        "upload_id": "abcdef012345",
        "data_hash": "deadbeef",
        "param_hash": "feedface",
        "has_data": true,
        "has_param": true,
    });
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"JSON").await.unwrap();
    s.write_all(format!("{header}\n").as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    let mut buf = [0u8; 32];
    let n = tokio::time::timeout(REPLY_WAIT, s.read(&mut buf))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(&buf[..n], b"OK\n");
    drop(s);

    // The staged payloads were moved into place.
    assert_eq!(std::fs::read(project_root.join("data.pickle")).unwrap(), b"DATA-ON-DISK");
    assert!(!staged_at(&project_root, "data.pickle", "abcdef012345").exists());

    // The handler wrote the metadata next to the pickles.
    assert_eq!(
        tokio::fs::read_to_string(project_root.join("upload_id.txt"))
            .await
            .unwrap(),
        "abcdef012345",
    );
    assert_eq!(
        tokio::fs::read_to_string(project_root.join("data_hash.txt"))
            .await
            .unwrap(),
        "deadbeef",
    );
    assert_eq!(
        tokio::fs::read_to_string(project_root.join("param_hash.txt"))
            .await
            .unwrap(),
        "feedface",
    );

    // Engine state advanced: a TCMD status now reports the project as
    // uploaded with the stamped id.
    let mut s = TcpStream::connect(addr).await.unwrap();
    send_tcmd(&mut s, b"--name p").await;
    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    let response: Value = serde_json::from_str(body).expect(body);
    assert_eq!(response["data"], "READY", "data must be READY after notify: {body}");
    assert_eq!(response["upload_id"], "abcdef012345", "got: {body}");

    let _ = cancel.send(());
}

// The first upload of a project over the co-located transport: the add-on
// staged its pickles beside the projects and made no folder; the server makes
// the project's folder as the upload lands, and the staging is left empty.
#[tokio::test]
async fn upload_notify_of_a_new_project_makes_its_folder() {
    let dir = tempfile::tempdir().unwrap();
    let project_root = dir.path().join("fresh");
    std::fs::write(staged_at(&project_root, "data.pickle", "abcdef012345"), b"D").unwrap();
    std::fs::write(staged_at(&project_root, "param.pickle", "abcdef012345"), b"P").unwrap();
    assert!(!project_root.exists());
    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;
    let header = serde_json::json!({
        "request": "upload_notify_staged", "name": "fresh", "upload_id": "abcdef012345",
        "data_hash": "d", "param_hash": "p", "has_data": true, "has_param": true,
    });
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"JSON").await.unwrap();
    s.write_all(format!("{header}\n").as_bytes()).await.unwrap();
    s.flush().await.unwrap();
    let mut buf = [0u8; 32];
    let n = tokio::time::timeout(REPLY_WAIT, s.read(&mut buf)).await.unwrap().unwrap();
    assert_eq!(&buf[..n], b"OK\n");
    assert_eq!(std::fs::read(project_root.join("data.pickle")).unwrap(), b"D");
    assert_eq!(std::fs::read(project_root.join("param.pickle")).unwrap(), b"P");
    let staging = dir.path().join(ppf_cts_formats::files::UPLOAD_STAGING_DIR);
    assert_eq!(std::fs::read_dir(&staging).unwrap().count(), 0, "staged files left behind");
    let _ = cancel.send(());
}

#[tokio::test]
async fn upload_notify_missing_pickles_errors() {
    // An upload notice with no pickles on disk is a client bug (the addon
    // should have written them first); the server refuses to advance
    // state on an empty root.
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("p")).unwrap();
    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;

    let header = serde_json::json!({
        "request": "upload_notify_staged",
        "name": "p",
        "upload_id": "abcdef012345",
        "has_data": false,
        "has_param": false,
    });
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"JSON").await.unwrap();
    s.write_all(format!("{header}\n").as_bytes()).await.unwrap();
    s.shutdown().await.unwrap();
    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    let response: Value = serde_json::from_str(body).expect(body);
    assert!(
        response["error"].as_str().unwrap().contains("neither"),
        "got: {body}",
    );

    let _ = cancel.send(());
}

#[tokio::test]
async fn upload_notify_naming_no_payload_is_refused_over_earlier_pickles() {
    // Pickles an earlier upload left are not a payload of this notice: it
    // would land as a new upload (a new id, the build retired) with nothing
    // uploaded, which the streamed path refuses.
    let dir = tempfile::tempdir().unwrap();
    let project_root = dir.path().join("p");
    plant_built_project(&project_root, "old000000000");
    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;
    let before = tcmd(addr, b"--name p").await;

    let header = serde_json::json!({
        "request": "upload_notify_staged", "name": "p", "upload_id": "new000000000",
        "data_hash": "", "param_hash": "", "has_data": false, "has_param": false,
    });
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"JSON").await.unwrap();
    s.write_all(format!("{header}\n").as_bytes()).await.unwrap();
    s.shutdown().await.unwrap();
    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    let response: Value = serde_json::from_str(body).expect(body);
    assert!(response["error"].as_str().unwrap().contains("neither"), "got: {body}");

    let after = tcmd(addr, b"--name p").await;
    assert_eq!(after["upload_id"], before["upload_id"], "a refused notice minted an upload: {after}");
    let _ = cancel.send(());
}

#[tokio::test]
async fn upload_notify_requires_upload_id() {
    // A missing / empty upload_id is rejected before any disk write.
    let dir = tempfile::tempdir().unwrap();
    let project_root = dir.path().join("p");
    std::fs::create_dir_all(&project_root).unwrap();
    std::fs::write(project_root.join("data.pickle"), b"DATA").unwrap();
    let (addr, cancel) = spawn_server_with_data_root(Some(dir.path().to_path_buf())).await;

    let header = serde_json::json!({
        "request": "upload_notify_staged",
        "name": "p",
    });
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"JSON").await.unwrap();
    s.write_all(format!("{header}\n").as_bytes()).await.unwrap();
    s.shutdown().await.unwrap();
    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    let response: Value = serde_json::from_str(body).expect(body);
    assert!(
        response["error"].as_str().unwrap().contains("upload_id"),
        "got: {body}",
    );

    let _ = cancel.send(());
}
