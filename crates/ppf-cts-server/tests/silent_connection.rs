// File: crates/ppf-cts-server/tests/silent_connection.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// A connection that sends no header is dropped after a while. Its open
// request held the idle stop off for good, so a peer that vanished without
// closing kept a remote box billing.

// An integration test writes its own scratch directories (clippy.toml).
#![allow(clippy::disallowed_methods)]

use tokio::net::TcpStream;

mod common;
use common::spawn_server;
use tokio::io::AsyncReadExt as _;

#[tokio::test(start_paused = true)]
async fn a_connection_that_sends_nothing_is_closed_by_the_server() {
    let (addr, cancel) = spawn_server().await;
    let mut s = TcpStream::connect(addr).await.unwrap();
    // Nothing is sent. The read ends when the server closes its side; with
    // no limit on the header it would wait for ever.
    let mut bytes = Vec::new();
    tokio::time::timeout(std::time::Duration::from_secs(120), s.read_to_end(&mut bytes))
        .await
        .expect("the server kept a silent connection open")
        .expect("reading the closed connection");
    assert!(bytes.is_empty());
    let _ = cancel.send(());
}
