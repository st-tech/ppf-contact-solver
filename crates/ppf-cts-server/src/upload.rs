// File: crates/ppf-cts-server/src/upload.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Upload-id and content-hash file helpers. All writes are atomic:
// temp file in the same directory + `fs::rename` so concurrent
// readers never see a half-written upload-id. An empty hash is not
// written: the upload did not carry that side's hash, and the hash on
// disk stays, as in the state (`UploadLanded`). An upload's files are
// staged first and put in place together as it lands (`Staged`).

use ppf_cts_disk::PathExt as _;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use ppf_cts_core::datamodel::compose_data_dir;
use ppf_cts_formats::files::{DATA_HASH_FILE, PARAM_HASH_FILE, UPLOAD_ID_FILE};

/// Resolve the on-disk project root for `name`. The server (not the
/// client) decides where uploads land. The addon's
/// `current_directory` is advisory for SSH-and-friends bootstrapping
/// (where `server/restart.sh` lives, where the venv is) but does NOT
/// pick the data location.
///
/// Resolution order:
///   1. `config.data_root` (set in tests via `EngineConfig`):
///      `<override>/<name>` (flat -- no git-<branch> segment).
///   2. `PPF_CTS_DATA_ROOT` env var (set by the test rig orchestrator):
///      `<env>/<name>` (flat -- no git-<branch> segment).
///   3. POSIX: `~/.local/share/ppf-cts/git-<branch>/<name>`.
///   4. Windows: `<repo_root>/local/share/ppf-cts/git-<branch>/<name>`.
///
/// Branch resolution mirrors `data_dirpath_for`: read
/// `<repo_root>/.git/branch_name.txt` first (release packaging stamps
/// it; its absence is the unstamped tree), then `git branch --show-current`
/// when the tree has a `.git`, and `"unknown"` for a tree with none or a
/// detached head. A stamp that cannot be read, a git that cannot run or
/// answers with a failure, and a working directory that cannot be read are
/// refused with the cause: a project root under a guessed branch is another
/// project's folder.
///
/// A name that is not one directory name is refused with the message to
/// answer: `.` and `..` resolve to the data directory and its parent, and a
/// separator or a root reaches anywhere, so a delete of the project would
/// remove what is there.
pub fn make_root(name: &str, config: &crate::EngineConfig) -> Result<PathBuf, String> {
    let mut parts = Path::new(name).components();
    let single = matches!(
        (parts.next(), parts.next()),
        (Some(std::path::Component::Normal(part)), None) if part == std::ffi::OsStr::new(name)
    );
    if !single {
        return Err(format!(
            "Invalid project name '{name}': a project name is one folder name, \
             not '.', '..' or a path."
        ));
    }
    if let Some(why) = aliasing_name(name) {
        return Err(format!("Invalid project name '{name}': a project name {why}."));
    }
    let data_dir = data_dir(config)?;
    let root = data_dir.join(name);
    if let Some(other) = other_casing(&data_dir, name)? {
        return Err(format!(
            "Invalid project name '{name}': it differs from the project '{other}' only in \
             letter case, and this filesystem keeps one folder for both."
        ));
    }
    // A packaged tree's projects stay inside it, whichever override named
    // their parent.
    if let Some(tree) = ppf_cts_core::datamodel::app::current_packaged_root() {
        ppf_cts_core::datamodel::app::confine_to_tree(&tree, &root, "the project folder")
            .map_err(|e| e.to_string())?;
    }
    Ok(root)
}

/// The folder the projects live in: [`make_root`] without a project name,
/// which is also the parent of the upload staging folder.
pub fn data_dir(config: &crate::EngineConfig) -> Result<PathBuf, String> {
    let repo_root = repo_root_from_exe()?;
    let home_dir = ppf_cts_core::datamodel::app::home_dir();

    // Override roots (config.data_root, PPF_CTS_DATA_ROOT) layout:
    // `<override>/<name>` -- flat. The test rig orchestrator allocates
    // a per-worker temp dir as PPF_CTS_DATA_ROOT and expects the upload
    // to land directly at `<root>/<name>` (see
    // blender_addon/debug/orchestrator.py). Production layout still
    // uses `<base>/git-<branch>/<name>` so multiple checkouts don't
    // collide on the canonical home-relative path.
    let data_dir = if let Some(over) = config.data_root.as_deref() {
        over.to_path_buf()
    } else if let Some(over) = std::env::var_os("PPF_CTS_DATA_ROOT") {
        let over = PathBuf::from(over);
        if !over.as_os_str().is_empty() {
            over
        } else {
            let branch = resolve_branch(&repo_root)?;
            compose_data_dir(&repo_root, home_dir.as_deref(), &branch)
        }
    } else {
        let branch = resolve_branch(&repo_root)?;
        compose_data_dir(&repo_root, home_dir.as_deref(), &branch)
    };
    Ok(data_dir)
}

/// Why `name` would reach the disk, or another request, as a different name:
/// a status query splits on space and reads a leading `--` as an option, and
/// Windows drops a trailing `.` (so `a.` is the folder `a`, and `...` the data
/// directory itself) and keeps device names for itself.
fn aliasing_name(name: &str) -> Option<&'static str> {
    if name.chars().any(char::is_whitespace) {
        return Some("holds no space");
    }
    if name.starts_with("--") {
        return Some("does not start with '--'");
    }
    if name.ends_with('.') {
        return Some("does not end in '.'");
    }
    let stem = match name.split_once('.') {
        Some((stem, _)) => stem,
        None => name,
    }
    .to_ascii_uppercase();
    let port = |p: &str| {
        stem.strip_prefix(p)
            .is_some_and(|n| n.len() == 1 && n.chars().all(|c| ('1'..='9').contains(&c)))
    };
    if matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL") || port("COM") || port("LPT") {
        return Some("is not a Windows device name");
    }
    None
}

/// The folder `name` reaches under `data_dir` while being spelled otherwise,
/// which a filesystem that ignores letter case allows; none when there is no
/// folder yet or it is spelled as asked.
fn other_casing(data_dir: &Path, name: &str) -> Result<Option<String>, String> {
    let root = data_dir.join(name);
    let unread = |e: io::Error| format!("{}: {e}", data_dir.display());
    if !ppf_cts_disk::try_exists(&root).map_err(unread)? {
        return Ok(None);
    }
    let mut entries = Vec::new();
    for entry in ppf_cts_disk::read_dir(data_dir).map_err(unread)? {
        entries.push(entry.map_err(unread)?.file_name().to_string_lossy().into_owned());
    }
    Ok(spelled_otherwise(&entries, name))
}

fn spelled_otherwise(entries: &[String], name: &str) -> Option<String> {
    if entries.iter().any(|e| e == name) {
        return None;
    }
    let lower = name.to_lowercase();
    entries.iter().find(|e| e.to_lowercase() == lower).cloned()
}

/// Resolve the repo root from the running binary, or `None` when it
/// can't be recovered. The binary lives at
/// `<repo>/target/release/ppf-cts-server`, or one directory deeper under
/// `target/<backend>`; `tree_root_of_exe` answers both. Returns `None` inside
/// `cargo test`, where the test binary lives somewhere unrelated to
/// the repo root. Callers keep their own fallback so the single definition
/// of the parent-walk depth is shared without changing each site's
/// fallback behavior.
pub(crate) fn repo_root_from_exe_opt() -> Result<Option<PathBuf>, String> {
    let exe = std::env::current_exe()
        .map_err(|e| format!("cannot resolve the path of the running binary: {e}"))?;
    Ok(ppf_cts_core::datamodel::app::tree_root_of_exe(&exe))
}

/// The repo root of the running binary; the working directory for a binary
/// outside a tree (`cargo test`), which is then a defined place, and an
/// error when the working directory cannot be read either.
fn repo_root_from_exe() -> Result<PathBuf, String> {
    match repo_root_from_exe_opt()? {
        Some(root) => Ok(root),
        None => std::env::current_dir()
            .map_err(|e| format!("cannot resolve the repo root: the working directory is unreadable: {e}")),
    }
}

fn resolve_branch(repo_root: &Path) -> Result<String, String> {
    // Match `app::data_dirpath_for`: branch_name.txt first, then
    // `git branch --show-current`, then "unknown". Inlined because the
    // helpers are private to ppf_cts_core::datamodel::app, but the
    // logic is short enough to duplicate.
    let branch_file = repo_root.join(".git").join("branch_name.txt");
    match ppf_cts_disk::read_to_string(&branch_file) {
        Ok(raw) => {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Ok(trimmed.to_string());
            }
        }
        // In a linked worktree `.git` is a file, so there is no stamp under it.
        Err(e) if matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory) => {}
        Err(e) => return Err(format!("cannot read {}: {e}", branch_file.display())),
    }
    if !repo_root.join(".git").disk_exists() {
        return Ok("unknown".to_string());
    }
    let out = std::process::Command::new("git")
        .args(["branch", "--show-current"])
        .current_dir(repo_root)
        .output()
        .map_err(|e| format!("cannot run git to name the branch of {}: {e}", repo_root.display()))?;
    if !out.status.success() {
        return Err(format!(
            "git branch --show-current failed in {}: {}",
            repo_root.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    // A detached head names no branch.
    Ok(if s.is_empty() { "unknown".to_string() } else { s })
}

/// Mint a 12-character hex upload id (`uuid.uuid4().hex[:12]`).
pub(crate) fn new_upload_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..12].to_string()
}

fn upload_id_path(root: impl AsRef<Path>) -> PathBuf {
    root.as_ref().join(UPLOAD_ID_FILE)
}
fn data_hash_path(root: impl AsRef<Path>) -> PathBuf {
    root.as_ref().join(DATA_HASH_FILE)
}
fn param_hash_path(root: impl AsRef<Path>) -> PathBuf {
    root.as_ref().join(PARAM_HASH_FILE)
}

/// Per-write temp-file suffix: process id plus nanoseconds since the
/// UNIX epoch. Shared by the sync `Staged` writes here and the async
/// wire-layer stagers (`wire::data`, `wire::upload`) so all three agree
/// on one `tmp.{pid}.{nanos}` naming scheme. The suffix only needs to
/// avoid collisions between concurrent writers in the same directory;
/// the `unwrap_or(0)` on a clock that predates the epoch is harmless
/// because the pid still disambiguates and the rename is atomic.
pub(crate) fn temp_suffix() -> String {
    format!(
        "{}.{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0),
    )
}

/// Async single-file atomic stage: write `bytes` to `tmp`, then rename
/// onto `final_`, removing `tmp` if the rename fails. Unlike the sync
/// id/hash writes of `Staged` this does NOT fsync: the wire payloads it backs
/// can be hundreds of MB and the cross-restart durability that the tiny
/// id/hash metadata needs is not worth the latency here. Callers own
/// the `tmp` name (build it with `temp_suffix`); this helper only
/// stages and commits the one file, so it is unsuitable for the
/// multi-file commit of an upload (`Staged`).
pub(crate) async fn stage_and_rename(tmp: &Path, final_: &Path, bytes: &[u8]) -> io::Result<()> {
    // A write that fails part way (a full disk, a quota) leaves a truncated
    // file: each failed send left another, on a disk already full, and in
    // the examples tree a stray name in the notebook's file list.
    let staged = match ppf_cts_disk::tokio::write(tmp, bytes).await {
        Ok(()) => ppf_cts_disk::tokio::rename(tmp, final_).await,
        Err(e) => Err(e),
    };
    if let Err(e) = staged {
        return Err(match ppf_cts_disk::tokio::remove_file(tmp).await {
            Ok(()) => e,
            Err(r) if r.kind() == io::ErrorKind::NotFound => e,
            Err(r) => io::Error::new(
                e.kind(),
                format!("{e}; the unwritten {} could not be removed: {r}", tmp.display()),
            ),
        });
    }
    Ok(())
}

/// An upload's files, written beside the places they go to, and put in place
/// together by [`Staged::commit`] as the upload lands
/// (`ServerEngine::land_upload`). Whatever is not put in place is removed
/// when this is dropped, so a refused or failed upload leaves the project's
/// files as they were.
#[derive(Default)]
pub(crate) struct Staged {
    /// Payload files, the upload id and the hashes, in order: one that cannot be put in
    /// place fails the upload.
    required: Vec<(PathBuf, PathBuf)>,
    /// The marker of the build made from the payload this upload replaces,
    /// removed before anything is put in place.
    superseded_build: Option<PathBuf>,
    /// The hashes this upload replaces, removed before the payloads are put in
    /// place: a crash between the payload's rename and the hash's would leave
    /// the new payload beside the hash of the one it replaced, which reads as
    /// that one (a scene that hashes to the old value is then not uploaded
    /// again). A missing hash reads as unknown, and the scene is uploaded.
    replaced_hashes: Vec<PathBuf>,
}

impl Staged {
    /// A payload file already written at `tmp`, to go to `final_`.
    pub(crate) fn payload(&mut self, tmp: PathBuf, final_: PathBuf) {
        self.required.push((tmp, final_));
    }

    /// Stage the upload id of the project at `root`.
    pub(crate) fn upload_id(&mut self, root: &Path, id: &str) -> io::Result<()> {
        let path = upload_id_path(root);
        let tmp = write_temp(&path, id)?;
        // Removed with the hashes, before the payloads: a stop between the
        // payload's rename and the id's would leave the new payload under
        // the id of the one it replaced. A missing id reads as the empty id.
        self.replaced_hashes.push(path.clone());
        self.required.push((tmp, path));
        Ok(())
    }

    /// Retire the build of the project at `root`: it was made from the
    /// payload this upload replaces, so once the upload lands a selection of
    /// the project reads it as not built, as the state reports it from then
    /// on (`UploadLanded`).
    pub(crate) fn supersede_build(&mut self, root: &Path) {
        self.superseded_build = Some(crate::executor::build_marker(root));
    }

    /// Stage the data hash of the project at `root`; empty keeps the one in
    /// place.
    pub(crate) fn data_hash(&mut self, root: &Path, hash: &str) -> io::Result<()> {
        self.hash(data_hash_path(root), hash)
    }

    /// Stage the param hash of the project at `root`; empty keeps the one in
    /// place.
    pub(crate) fn param_hash(&mut self, root: &Path, hash: &str) -> io::Result<()> {
        self.hash(param_hash_path(root), hash)
    }

    /// A hash that cannot be staged fails the upload: a payload that lands
    /// beside the hash of the one before it reads as the one it replaced.
    fn hash(&mut self, path: PathBuf, hash: &str) -> io::Result<()> {
        if hash.is_empty() {
            return Ok(());
        }
        let tmp = write_temp(&path, hash)?;
        self.replaced_hashes.push(path.clone());
        self.required.push((tmp, path));
        Ok(())
    }

    /// Put every staged file in place: renames and removals only, so this is
    /// quick enough to make under the state's lock. The superseded build
    /// goes first: when it cannot be removed, nothing is put in place and
    /// the upload fails.
    pub(crate) fn commit(&mut self) -> io::Result<()> {
        if let Some(marker) = self.superseded_build.take() {
            match ppf_cts_disk::remove_file(&marker) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => {
                    return Err(io::Error::new(e.kind(), format!("{}: {e}", marker.display())));
                }
                _ => {}
            }
        }
        for hash in std::mem::take(&mut self.replaced_hashes) {
            match ppf_cts_disk::remove_file(&hash) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => {
                    return Err(io::Error::new(e.kind(), format!("{}: {e}", hash.display())));
                }
                _ => {}
            }
        }
        let mut rest = std::mem::take(&mut self.required).into_iter();
        while let Some((tmp, final_)) = rest.next() {
            if let Err(e) = ppf_cts_disk::rename(&tmp, &final_) {
                // This one and every one not yet moved: taken out of
                // `required`, `Drop` would no longer remove them.
                remove_staged(&tmp);
                for (left, _) in rest {
                    remove_staged(&left);
                }
                return Err(io::Error::new(e.kind(), format!("{}: {e}", final_.display())));
            }
        }
        Ok(())
    }
}

/// A staged file a failed landing leaves behind: gone already is fine, any
/// other failure leaves it in the project folder and is said.
fn remove_staged(path: &Path) {
    match ppf_cts_disk::remove_file(path) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => log::error!("the staged file {} could not be removed: {e}", path.display()),
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        for (tmp, _) in &self.required {
            let _ = ppf_cts_disk::remove_file(tmp);
        }
    }
}

/// `content` written and synced to a temp file beside `path`; its name.
fn write_temp(path: &Path, content: &str) -> io::Result<PathBuf> {
    let tmp = path.with_extension(format!("tmp.{}", temp_suffix()));
    let written = (|| {
        let mut f = ppf_cts_disk::File::create(&tmp)?;
        f.write_all(content.as_bytes())?;
        f.sync_all()
    })();
    if let Err(e) = written {
        let _ = ppf_cts_disk::remove_file(&tmp);
        return Err(e);
    }
    Ok(tmp)
}

// `read_text_file` and the `read_*` helpers below read the identity and
// hashes back when a TCMD request reconciles a project from disk
// (`wire::reconcile_project_from_disk`).
// A file that is not there is the modelled `None`; any other failure is the
// error to answer.
fn read_text_file(path: &Path) -> io::Result<Option<String>> {
    match ppf_cts_disk::read_to_string(path) {
        Ok(text) => Ok(Some(text.trim().to_string())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io::Error::new(e.kind(), format!("{}: {e}", path.display()))),
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum UploadError {
    /// `read_upload_id` returns this when the file is missing or
    /// empty. The wire-layer reconcile path treats it as "no upload
    /// id yet"; only `data + param + missing id` is the invariant
    /// violation worth flagging (we log rather than panic).
    #[error("upload_id.txt is missing or empty in {0}")]
    MissingId(PathBuf),
    /// The file is there and cannot be read.
    #[error("upload_id.txt cannot be read: {0}")]
    Unreadable(io::Error),
}

/// Read the persisted upload id. Returns `MissingId` if the file
/// doesn't exist or is empty (invariant violation: callers should
/// raise).
pub(crate) fn read_upload_id(root: impl AsRef<Path>) -> Result<String, UploadError> {
    let p = upload_id_path(&root);
    match read_text_file(&p).map_err(UploadError::Unreadable)? {
        Some(s) if !s.is_empty() => Ok(s),
        _ => Err(UploadError::MissingId(p)),
    }
}

/// Read the data hash. Empty when the file is absent (a project from before
/// hashes carried none); an error when it cannot be read.
pub(crate) fn read_data_hash(root: impl AsRef<Path>) -> io::Result<String> {
    Ok(read_text_file(&data_hash_path(&root))?.unwrap_or_default())
}

/// Read the param hash. Empty when absent; an error when it cannot be read.
pub(crate) fn read_param_hash(root: impl AsRef<Path>) -> io::Result<String> {
    Ok(read_text_file(&param_hash_path(&root))?.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    // A write that fails leaves nothing of the staged name behind. /dev/full
    // fails every write, so a link to it is a staged file whose write fails.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_failed_write_leaves_no_staged_file_behind() {
        let dir = tempfile::tempdir().unwrap();
        let tmp = dir.path().join("payload.tmp.1");
        ppf_cts_disk::symlink("/dev/full", &tmp).unwrap();
        let target = dir.path().join("payload");
        let err = stage_and_rename(&tmp, &target, b"x").await.unwrap_err();
        assert!(!err.to_string().is_empty());
        assert!(ppf_cts_disk::symlink_metadata(&tmp).is_err(), "the staged name stayed");
        assert!(!ppf_cts_disk::PathExt::disk_exists(target.as_path()));
    }

    // A landing whose rename fails removes the staged files it did not get to,
    // not only the one that failed: taken out of `required`, `Drop` no longer
    // sees them, and they stay in the project folder for good.
    #[test]
    fn a_failed_commit_leaves_no_staged_file_behind() {
        let dir = tempfile::tempdir().unwrap();
        let blocked = dir.path().join("blocked");
        ppf_cts_disk::create_dir_all(blocked.join("inside")).unwrap();
        let (tmp1, tmp2) = (dir.path().join("a.tmp"), dir.path().join("b.tmp"));
        ppf_cts_disk::write(&tmp1, b"1").unwrap();
        ppf_cts_disk::write(&tmp2, b"2").unwrap();
        let mut staged = Staged::default();
        staged.payload(tmp1.clone(), blocked);
        staged.payload(tmp2.clone(), dir.path().join("b.final"));
        assert!(staged.commit().is_err());
        assert!(!ppf_cts_disk::exists(&tmp1), "the failed one stayed");
        assert!(!ppf_cts_disk::exists(&tmp2), "the one not reached stayed");
        assert!(!ppf_cts_disk::exists(dir.path().join("b.final")));
    }

    // The id of the payload an upload replaces goes before the payloads are
    // put in place, as the hashes do: a commit that stops after them reads as
    // the old upload otherwise.
    #[test]
    fn a_commit_that_stops_at_a_payload_leaves_no_upload_id() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        ppf_cts_disk::write(upload_id_path(root), b"old").unwrap();
        let blocked = root.join("blocked");
        ppf_cts_disk::create_dir_all(blocked.join("inside")).unwrap();
        let tmp = root.join("data.tmp");
        ppf_cts_disk::write(&tmp, b"1").unwrap();
        let mut staged = Staged::default();
        staged.payload(tmp, blocked);
        staged.upload_id(root, "new").unwrap();
        assert!(staged.commit().is_err());
        assert!(matches!(read_upload_id(root), Err(UploadError::MissingId(_))));
    }

    #[test]
    fn a_project_root_is_one_folder_under_the_data_root() {
        let config = crate::EngineConfig {
            data_root: Some(PathBuf::from("/data/root")),
            ..Default::default()
        };
        assert_eq!(make_root("p", &config), Ok(PathBuf::from("/data/root/p")));
        assert_eq!(make_root("__probe__", &config), Ok(PathBuf::from("/data/root/__probe__")));
        assert_eq!(make_root("my.scene-1", &config), Ok(PathBuf::from("/data/root/my.scene-1")));
        for bad in [".", "..", "a/b", "a/", "./a", "a/.", "/abs", "../p", ""] {
            assert!(make_root(bad, &config).is_err(), "{bad:?} accepted");
        }
    }

    #[test]
    fn upload_id_is_12_hex() {
        let id = new_upload_id();
        assert_eq!(id.len(), 12);
        assert!(id.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn upload_id_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let mut staged = Staged::default();
        staged.upload_id(dir.path(), "abc123").unwrap();
        assert!(read_upload_id(dir.path()).is_err(), "staged, not yet in place");
        staged.commit().unwrap();
        assert_eq!(read_upload_id(dir.path()).unwrap(), "abc123");
    }

    #[test]
    fn read_upload_id_missing_errors() {
        let dir = tempfile::tempdir().unwrap();
        match read_upload_id(dir.path()) {
            Err(UploadError::MissingId(_)) => {}
            other => panic!("expected MissingId, got {other:?}"),
        }
    }

    // A file that is there and cannot be read is an error, not an empty
    // identity: here the id and the hashes are directories.
    #[test]
    fn an_unreadable_identity_file_is_an_error_not_empty() {
        let dir = tempfile::tempdir().unwrap();
        ppf_cts_disk::create_dir_all(dir.path().join(UPLOAD_ID_FILE)).unwrap();
        ppf_cts_disk::create_dir_all(dir.path().join(DATA_HASH_FILE)).unwrap();
        ppf_cts_disk::create_dir_all(dir.path().join(PARAM_HASH_FILE)).unwrap();
        assert!(matches!(read_upload_id(dir.path()), Err(UploadError::Unreadable(_))));
        assert!(read_data_hash(dir.path()).is_err());
        assert!(read_param_hash(dir.path()).is_err());
    }

    // The branch of a tree whose stamp cannot be read is refused, not named
    // "unknown".
    #[test]
    fn a_linked_worktree_names_a_branch() {
        // `.git` is a file there; git is asked, and refuses this stand-in.
        let dir = tempfile::tempdir().unwrap();
        ppf_cts_disk::write(dir.path().join(".git"), "gitdir: /nowhere\n").unwrap();
        let err = resolve_branch(dir.path()).unwrap_err();
        assert!(err.contains("git branch"), "{err}");
    }

    #[test]
    fn an_unreadable_branch_stamp_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        ppf_cts_disk::create_dir_all(dir.path().join(".git").join("branch_name.txt")).unwrap();
        assert!(resolve_branch(dir.path()).is_err());
        let bare = tempfile::tempdir().unwrap();
        assert_eq!(resolve_branch(bare.path()).unwrap(), "unknown");
        ppf_cts_disk::create_dir_all(bare.path().join(".git")).unwrap();
        ppf_cts_disk::write(bare.path().join(".git").join("branch_name.txt"), b"rel\n").unwrap();
        assert_eq!(resolve_branch(bare.path()).unwrap(), "rel");
    }

    fn commit(f: impl FnOnce(&mut Staged)) {
        let mut staged = Staged::default();
        f(&mut staged);
        staged.commit().unwrap();
    }

    #[test]
    fn data_hash_roundtrip_and_empty_keeps() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_data_hash(dir.path()).unwrap(), "");
        commit(|s| s.data_hash(dir.path(), "deadbeef").unwrap());
        assert_eq!(read_data_hash(dir.path()).unwrap(), "deadbeef");
        // An upload that carried no data hash keeps the one in place.
        commit(|s| s.data_hash(dir.path(), "").unwrap());
        assert_eq!(read_data_hash(dir.path()).unwrap(), "deadbeef");
    }

    #[test]
    fn param_hash_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        commit(|s| s.param_hash(dir.path(), "feedface").unwrap());
        assert_eq!(read_param_hash(dir.path()).unwrap(), "feedface");
    }

    // A hash that cannot be staged fails the upload: the payload would land
    // beside the hash of the one it replaced.
    #[test]
    fn a_hash_that_cannot_be_staged_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let mut staged = Staged::default();
        let absent = dir.path().join("no-such-dir");
        assert!(staged.data_hash(&absent, "deadbeef").is_err());
    }

    // The hash of the payload an upload replaces is gone before the new
    // payload is put in place: a landing that stops between the two leaves
    // the hash unknown, not the old payload's beside the new one.
    #[test]
    fn a_landing_that_stops_leaves_no_old_hash_beside_the_new_payload() {
        let dir = tempfile::tempdir().unwrap();
        commit(|s| s.data_hash(dir.path(), "old").unwrap());
        let tmp = dir.path().join("data.pickle.tmp.1");
        ppf_cts_disk::write(&tmp, b"x").unwrap();
        // The payload cannot be put in place: its place is a folder.
        let blocked = dir.path().join("data.pickle");
        ppf_cts_disk::create_dir_all(blocked.join("in")).unwrap();
        let mut staged = Staged::default();
        staged.payload(tmp, blocked);
        staged.data_hash(dir.path(), "new").unwrap();
        assert!(staged.commit().is_err());
        assert_eq!(read_data_hash(dir.path()).unwrap(), "", "the old payload's hash stayed");
    }

    // What an upload staged and did not put in place is removed: a refused
    // upload leaves the project's files as they were.
    #[test]
    fn a_staged_upload_dropped_leaves_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let tmp = dir.path().join("data.pickle.tmp.1");
        ppf_cts_disk::write(&tmp, b"x").unwrap();
        let mut staged = Staged::default();
        staged.payload(tmp, dir.path().join("data.pickle"));
        staged.upload_id(dir.path(), "abc").unwrap();
        staged.data_hash(dir.path(), "d").unwrap();
        drop(staged);
        assert_eq!(ppf_cts_disk::read_dir(dir.path()).unwrap().count(), 0);
    }
}

#[cfg(test)]
mod aliasing_name_tests {
    use super::{aliasing_name, spelled_otherwise};

    #[test]
    fn refuses_names_that_reach_another_folder() {
        for bad in ["a ", " a", "a b", "--x", "a.", "...", "CON", "nul.txt", "Com3", "lpt9"] {
            assert!(aliasing_name(bad).is_some(), "{bad:?} was accepted");
        }
        for good in ["a", "drape_test-01.v2", ".hidden", "a..b", "console", "com10", "-x"] {
            assert!(aliasing_name(good).is_none(), "{good:?} was refused");
        }
    }

    #[test]
    fn a_name_in_other_letter_case_is_found() {
        let entries = vec!["Proj".to_string(), "other".to_string()];
        assert_eq!(spelled_otherwise(&entries, "proj").as_deref(), Some("Proj"));
        assert_eq!(spelled_otherwise(&entries, "Proj"), None);
        assert_eq!(spelled_otherwise(&entries, "new"), None);
    }
}
