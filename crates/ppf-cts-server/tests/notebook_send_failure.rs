// File: crates/ppf-cts-server/tests/notebook_send_failure.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// A notebook_send whose write fails is answered with its cause, as data_send
// is: returned bare, it closed the connection with no answer, which the client
// read as a lost server. Alone in this file: the examples folder is chosen by
// an environment variable of the whole process.

// An integration test writes its own scratch directories (clippy.toml).
#![allow(clippy::disallowed_methods)]

use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

mod common;
use common::{read_to_eof, spawn_server};

#[tokio::test]
async fn notebook_send_naming_a_directory_is_answered_with_the_cause() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("taken")).unwrap();
    std::env::set_var("PPF_CTS_EXAMPLES_DIR", dir.path());
    let (addr, cancel) = spawn_server().await;

    let header = serde_json::json!({
        "request": "notebook_send",
        "name": "demo",
        "relative_path": "taken",
        "size": 3,
    });
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(b"JSON").await.unwrap();
    s.write_all(format!("{header}\n").as_bytes()).await.unwrap();
    s.write_all(b"abc").await.unwrap();
    s.shutdown().await.unwrap();

    let bytes = read_to_eof(&mut s).await;
    let body = std::str::from_utf8(&bytes).unwrap().trim_end();
    let response: Value = serde_json::from_str(body).expect(body);
    assert!(
        response["error"].as_str().unwrap_or_default().contains("notebook_send taken"),
        "got: {body}"
    );
    // Nothing half-written is left beside it.
    let leftovers: Vec<_> = std::fs::read_dir(dir.path()).unwrap().flatten().collect();
    assert_eq!(leftovers.len(), 1, "{leftovers:?}");

    let _ = cancel.send(());
}
