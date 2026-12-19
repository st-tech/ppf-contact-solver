// File: crates/ppf-cts-server/src/wire/data.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Generic file transports + the BDAT stub.
//
// `data_send` and `data_receive` move files between the addon and the
// server, anchored under the per-project root (`make_root(name)`, the
// same canonical directory `upload_atomic` writes to). The client
// `path` is resolved against that root and any attempt to escape it
// (absolute path outside the root, or a `..` component) is rejected
// with `SandboxEscape`. They additionally refuse `data.pickle` /
// `param.pickle` so the only path for scene uploads is `upload_atomic`
// (atomic + hashed). BDAT is a binary-frame header kept for
// compatibility with older smoke tools: it drains bytes and acks
// `BINARY_OK`.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use ppf_cts_formats::files::{DATA_PICKLE, PARAM_PICKLE, TRANSFER_DIR};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{json_u64, write_response, MAX_PAYLOAD_BYTES};
use crate::engine::ServerEngine;
use crate::error::ServerError;
use crate::protocol::read_exact_n_chunked;

/// The refusal of a `data_send` whose `path` is a scene payload.
fn refuse_payload(path: &Path) -> Option<Value> {
    let payload = [DATA_PICKLE, PARAM_PICKLE]
        .into_iter()
        .find(|p| path.file_name() == Some(std::ffi::OsStr::new(p)))?;
    Some(
        ServerError::BadRequest(format!(
            "data_send no longer accepts {payload}; use upload_atomic for scene uploads."
        ))
        .into_response(),
    )
}

pub(super) async fn handle_data_send<R, W>(
    reader: &mut R,
    writer: &mut W,
    engine: &ServerEngine,
    req: &HashMap<String, Value>,
) -> std::io::Result<()>
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    let path = req.get("path").and_then(Value::as_str).unwrap_or("");
    let name = req.get("name").and_then(Value::as_str).unwrap_or("");
    let size = match json_u64(req, "size") {
        Ok(n) => n,
        Err(e) => return write_response(writer, &e.into_response()).await,
    };
    if path.is_empty() || name.is_empty() {
        let resp = ServerError::BadRequest("Missing path or name".into()).into_response();
        return write_response(writer, &resp).await;
    }
    if let Some(resp) = refuse_payload(Path::new(path)) {
        return write_response(writer, &resp).await;
    }
    if size == 0 {
        let resp = ServerError::BadRequest("Invalid size".into()).into_response();
        return write_response(writer, &resp).await;
    }
    // Bound the client-declared size on the u64 before the `as usize`
    // cast so an absurd declaration can't drive a giant allocation in
    // read_exact_n_chunked.
    if size > MAX_PAYLOAD_BYTES {
        let resp = ServerError::BadRequest(format!(
            "size {size} exceeds max payload {MAX_PAYLOAD_BYTES}"
        ))
        .into_response();
        return write_response(writer, &resp).await;
    }
    let project_root = match crate::upload::make_root(name, engine.config()) {
        Ok(root) => root,
        Err(e) => return write_response(writer, &ServerError::BadRequest(e).into_response()).await,
    };
    let target = match resolve_under_root(&project_root, path) {
        Some(p) => p,
        None => {
            let resp = ServerError::SandboxEscape(path.to_string()).into_response();
            return write_response(writer, &resp).await;
        }
    };
    // And off the resolved path: `data.pickle/x/..` names no file and
    // resolves to the payload.
    if let Some(resp) = refuse_payload(&target) {
        return write_response(writer, &resp).await;
    }
    // Only into the project's transfer folder: the rest is the server's
    // state (see `TRANSFER_DIR`).
    // A file in it, not the folder: written as a file, `transfer` turned every
    // later send away.
    let transfer = project_root.join(TRANSFER_DIR);
    if !target.starts_with(&transfer) || target == transfer {
        let resp = ServerError::BadRequest(format!(
            "data_send writes only under the project's {TRANSFER_DIR}/ folder, not {path}"
        ))
        .into_response();
        return write_response(writer, &resp).await;
    }
    if let Some(resp) = super::upload::deleting_response(engine, name, &project_root) {
        return write_response(writer, &resp).await;
    }
    let payload = read_exact_n_chunked(reader, size as usize).await?;
    // Written under the project files lock, and refused if a Delete began
    // while the payload streamed in: written after its removal, the folder
    // was back after the Delete said done.
    let _files = engine.lock_project_files().await;
    if let Some(resp) = super::upload::deleting_response(engine, name, &project_root) {
        return write_response(writer, &resp).await;
    }
    // A write that fails is answered with its cause: returned bare, it closed
    // the connection with no answer, which the client read as a lost server.
    let written = async {
        if let Some(parent) = target.parent() {
            ppf_cts_disk::tokio::create_dir_all(parent).await?;
        }
        let tmp = PathBuf::from(format!("{}.tmp.{}", target.display(), crate::upload::temp_suffix()));
        crate::upload::stage_and_rename(&tmp, &target, &payload).await
    }
    .await;
    if let Err(e) = written {
        let resp = ServerError::Internal(format!("data_send {path}: {e}")).into_response();
        return write_response(writer, &resp).await;
    }
    writer.write_all(b"OK\n").await?;
    Ok(())
}

pub(super) async fn handle_data_receive<W>(
    writer: &mut W,
    engine: &ServerEngine,
    req: &HashMap<String, Value>,
) -> std::io::Result<()>
where
    W: AsyncWriteExt + Unpin,
{
    let path = req.get("path").and_then(Value::as_str).unwrap_or("");
    let name = req.get("name").and_then(Value::as_str).unwrap_or("");
    if path.is_empty() || name.is_empty() {
        let resp = ServerError::BadRequest("Missing path or name".into()).into_response();
        return write_response(writer, &resp).await;
    }
    let project_root = match crate::upload::make_root(name, engine.config()) {
        Ok(root) => root,
        Err(e) => return write_response(writer, &ServerError::BadRequest(e).into_response()).await,
    };
    let path = match resolve_under_root(&project_root, path) {
        Some(p) => p,
        None => {
            let resp = ServerError::SandboxEscape(path.to_string()).into_response();
            return write_response(writer, &resp).await;
        }
    };
    let path = path.as_path();
    // The size goes out first, as the metadata header (a single
    // `{"size": N}` JSON line), then the body. Both are of the file as it
    // was opened: one replaced by a rename after it was opened stays the
    // file read, and exactly the size named is sent. Read by path, the size
    // was the old file's and the body the new one's.
    let (file, size) = match ppf_cts_disk::tokio::File::open(path).await {
        Ok(f) => {
            let meta = f.metadata().await?;
            // A directory opens on Unix and has a size, which a header would
            // promise before the first read fails: it is no file to send.
            if !meta.is_file() {
                let resp = ServerError::NotFound("File not found".into()).into_response();
                return write_response(writer, &resp).await;
            }
            (f, meta.len())
        }
        Err(_) => {
            let resp = ServerError::NotFound("File not found".into()).into_response();
            return write_response(writer, &resp).await;
        }
    };
    let header = serde_json::json!({"size": size});
    write_response(writer, &header).await?;

    // Stream the body in 32 KB chunks. Reading the whole file into a
    // `Vec<u8>` before writing OOM-trips the server on large
    // `app_state.pickle` / session artifacts (hundreds of MB).
    use tokio::io::AsyncReadExt as _;
    let mut file = file.take(size);
    let mut buf = vec![0u8; 32 * 1024];
    let mut sent: u64 = 0;
    loop {
        let n = file.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        sent += n as u64;
        // A client that stops reading is given up on, as one that stops
        // sending is: held open, it also holds off the idle stop.
        tokio::time::timeout(crate::protocol::READ_IDLE, writer.write_all(&buf[..n]))
            .await
            .map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::TimedOut, "the client stopped reading")
            })??;
    }
    // A file cut short after the header promised its size: the connection
    // drops, so the body is not closed as if it were whole.
    if sent < size {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("the file shrank while it was sent: {sent} of {size} bytes"),
        ));
    }
    Ok(())
}

pub(super) async fn handle_bdat<R, W>(
    reader: &mut R,
    writer: &mut W,
    peer: std::net::SocketAddr,
) -> std::io::Result<()>
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    let mut total: u64 = 0;
    let mut buf = [0u8; 4096];
    loop {
        let n = match crate::protocol::read_some(reader, &mut buf).await {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        };
        total += n as u64;
    }
    log::debug!(target: "ppf::wire", "{peer}: BDAT received {total} bytes");
    writer.write_all(b"BINARY_OK").await?;
    Ok(())
}

/// Resolve a client-supplied `data_send` / `data_receive` path against
/// the per-project root and reject anything that escapes it.
///
/// The legitimate caller (`debug.data_send`) builds an absolute path of
/// the form `{remote_root}/transfer/dummy_data.pickle`, where `remote_root` is
/// exactly the server's `make_root(name)` directory mirrored back over a
/// status round-trip. We therefore accept an absolute path iff it lies
/// inside `root` after the same `..`-rejecting component walk used by
/// `notebook::resolve_sandbox`; a relative path is normalized under
/// `root` with that same walk. Returns `None` for any path that would
/// land outside `root` so the handler can answer `SandboxEscape`.
fn resolve_under_root(root: &Path, path: &str) -> Option<PathBuf> {
    let candidate = Path::new(path);
    let mut normalized = if candidate.is_absolute() {
        // An absolute request must already point inside the project
        // root. Reject any `..` (and any RootDir component beyond the
        // leading one) so the contained check can't be defeated by
        // climbing back out after entering the root prefix.
        if !candidate.starts_with(root) {
            return None;
        }
        PathBuf::new()
    } else {
        root.to_path_buf()
    };
    for comp in candidate.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir => normalized.push(comp.as_os_str()),
            Component::Normal(s) => normalized.push(s),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() || !normalized.starts_with(root) {
                    return None;
                }
            }
        }
    }
    if !normalized.starts_with(root) {
        return None;
    }
    Some(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absolute_under_root_is_allowed() {
        let root = PathBuf::from("/data/proj");
        let p = resolve_under_root(&root, "/data/proj/dummy_data.pickle").unwrap();
        assert_eq!(p, PathBuf::from("/data/proj/dummy_data.pickle"));
    }

    #[test]
    fn relative_is_anchored_under_root() {
        let root = PathBuf::from("/data/proj");
        let p = resolve_under_root(&root, "sub/dummy_data.pickle").unwrap();
        assert_eq!(p, PathBuf::from("/data/proj/sub/dummy_data.pickle"));
    }

    #[test]
    fn absolute_outside_root_is_rejected() {
        let root = PathBuf::from("/data/proj");
        assert!(resolve_under_root(&root, "/etc/cron.d/x").is_none());
        assert!(resolve_under_root(&root, "/home/user/.ssh/authorized_keys").is_none());
    }

    /// A path that names no file of its own and resolves to the payload.
    #[tokio::test]
    async fn the_payload_cannot_be_reached_through_a_parent_step() {
        let dir = tempfile::tempdir().unwrap();
        let engine = ServerEngine::new(crate::EngineConfig {
            data_root: Some(dir.path().into()),
            ..Default::default()
        });
        let req: HashMap<String, Value> = serde_json::from_value(
            serde_json::json!({"name": "p", "path": "data.pickle/x/..", "size": 4}),
        )
        .unwrap();
        let mut out = Vec::new();
        handle_data_send(&mut std::io::Cursor::new(b"evil".to_vec()), &mut out, &engine, &req)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&out).contains("no longer accepts data.pickle"));
        assert!(!ppf_cts_disk::exists(dir.path().join("p").join(DATA_PICKLE)));
    }

    #[test]
    fn parent_dir_escape_is_rejected() {
        let root = PathBuf::from("/data/proj");
        assert!(resolve_under_root(&root, "../escape").is_none());
        assert!(resolve_under_root(&root, "sub/../../escape").is_none());
        assert!(resolve_under_root(&root, "/data/proj/../escape").is_none());
    }
}
