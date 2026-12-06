// File: crates/ppf-cts-disk/src/lib.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! THE ONE WAY THE SERVER, THE SOLVER, THE CORE, THE FORMATS AND THE PYTHON
//! BINDINGS TOUCH THE DISK.
//!
//! Every function here has the name and the signature of its `std::fs`
//! counterpart (`disk::write` is `std::fs::write`, `disk::File::open` is
//! `std::fs::File::open`, `disk::OpenOptions` builds like
//! `std::fs::OpenOptions`), and `disk::tokio` mirrors `tokio::fs` for the
//! server. Each one asks [`policy`] before it touches anything, so the rule a
//! packaged distribution lives by is stated once, here, and any later rule on
//! disk access (logging, an atomic-write discipline, Windows path quirks, an
//! open/close pattern the virus scanner tolerates) has one place to go.
//!
//! THE RULE. A packaged distribution (a tree whose root carries
//! [`SELFCONTAINED_MARKER`], found above the running executable) reads and
//! writes only inside its own folder. A write outside is refused with
//! `PermissionDenied` naming the path and the folder. A read outside is
//! refused too, except for the operating system's own pseudo filesystems
//! ([`system_read_allowed`]): `/dev`, `/proc` and `/sys` on Linux and macOS,
//! the `\\.\` device namespace and `NUL` on Windows. Writes outside are allowed
//! only to the null and terminal devices. A developer checkout has no marker,
//! and there every function is exactly its `std` counterpart.
//!
//! WHAT IT COSTS. The packaged root is found once per process (one
//! `current_exe` and one `canonicalize`, cached). A path spelled under the root,
//! which is every path the server and the solver build by joining onto their
//! project or output directory, is accepted by comparing components: no
//! system call. Only a path spelled some other way (relative, through a link
//! into the tree, an 8.3 name on Windows) is resolved on the disk before it is
//! accepted or refused. [`TreePath`] carries a path that was resolved once, so
//! everything joined onto it is accepted the cheap way.
//!
//! WHAT IT DOES NOT SEE. A link that lives inside the folder and points out of
//! it is accepted by the comparison, since resolving every path would cost a
//! system call per write; the release workflow's sandboxed run of every
//! bundle (Landlock, sandbox-exec, a write-denying ACL) is what catches that.
//! A library that opens files by itself (the CUDA driver, a dynamic loader) does
//! not come through here either; the launchers point its locations inside the
//! folder through the environment.
//!
//! EVERY REFUSAL IS RECORDED, in `<root>/cache/ppf-cts/outside-access.log`, one
//! line per refusal, because the caller may swallow the error (`let _ =
//! remove_file(..)`) and a refusal nobody sees is a violation nobody fixes.
//! The release workflow's confined run requires that file to be absent.

// THE CHOKEPOINT ITSELF: the only module the workspace's clippy.toml lets name
// `std::fs`, `std::fs::File`, `std::fs::OpenOptions`, `tokio::fs` and the
// `Path` methods that read the disk.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::ffi::OsString;
use std::fmt;
use std::fs as stdfs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

pub use std::fs::{DirEntry, FileType, Metadata, Permissions, ReadDir};

/// The marker the bundlers write at the root of a packaged distribution.
///
/// A file at the tree root, rather than anything an entry point sets, because
/// the Blender add-on spawns the distribution's `ppf-cts-server` directly,
/// without its launcher, and every entry point has to reach the same answer.
pub const SELFCONTAINED_MARKER: &str = ".ppf-selfcontained";

/// Where each refusal is recorded, under a packaged root.
pub const OUTSIDE_ACCESS_LOG: &str = "cache/ppf-cts/outside-access.log";

/// Whether `base_dir` is a packaged tree that keeps its own state.
pub fn is_selfcontained(base_dir: &Path) -> bool {
    base_dir.join(SELFCONTAINED_MARKER).is_file()
}

/// How far above an executable a packaged tree's root may sit. The deepest
/// layout is `<root>/target/<backend>/release/<binary>`, four levels; the
/// distribution's interpreter is `<root>/python/bin/python3`, three.
const EXE_TO_ROOT_MAX: usize = 4;

/// The packaged tree an executable belongs to, or `None` for a developer
/// build. Walked for the marker rather than counted, because a distribution
/// keeps one build per backend one level deeper than a checkout does.
pub fn packaged_root_of_exe(exe: &Path) -> Option<PathBuf> {
    exe.ancestors()
        .skip(1)
        .take(EXE_TO_ROOT_MAX)
        .find(|dir| is_selfcontained(dir))
        .map(Path::to_path_buf)
}

/// The packaged root of this process, found once.
struct Root {
    /// As `canonicalize` answers it (`\\?\C:\...` on Windows).
    real: PathBuf,
    /// The same without the Windows verbatim prefix, which is how a path
    /// built from an environment variable or a command line is spelled.
    plain: PathBuf,
}

impl Root {
    fn new(real: PathBuf) -> Self {
        let plain = strip_verbatim(&real);
        Root { real, plain }
    }

    fn contains(&self, path: &Path) -> bool {
        path.starts_with(&self.real) || path.starts_with(&self.plain)
    }
}

static ROOT: OnceLock<Option<Root>> = OnceLock::new();

fn root() -> Option<&'static Root> {
    ROOT.get_or_init(|| {
        let exe = std::env::current_exe().ok()?;
        let exe = stdfs::canonicalize(&exe).unwrap_or(exe);
        packaged_root_of_exe(&exe).map(Root::new)
    })
    .as_ref()
}

/// The packaged tree the running executable belongs to, if any, with symlinks
/// resolved and spelled without the Windows verbatim prefix (`\\?\`), which is
/// the spelling an environment variable or a command line uses.
pub fn current_packaged_root() -> Option<PathBuf> {
    root().map(|r| r.plain.clone())
}

#[cfg(windows)]
fn strip_verbatim(p: &Path) -> PathBuf {
    let s = p.as_os_str().to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        p.to_path_buf()
    }
}

#[cfg(not(windows))]
fn strip_verbatim(p: &Path) -> PathBuf {
    p.to_path_buf()
}

/// A location a packaged tree was asked to touch that is not inside it.
#[derive(Debug)]
pub struct OutsideTree {
    pub what: String,
    pub path: PathBuf,
    pub root: PathBuf,
}

impl fmt::Display for OutsideTree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} is {}, which is outside the packaged folder {}. This distribution \
             reads and writes only inside its own folder, so it refuses rather than \
             touching it. Name a location inside {}, or run from a developer checkout.",
            self.what,
            self.path.display(),
            self.root.display(),
            self.root.display()
        )
    }
}

impl std::error::Error for OutsideTree {}

impl From<OutsideTree> for io::Error {
    fn from(e: OutsideTree) -> Self {
        io::Error::new(io::ErrorKind::PermissionDenied, e.to_string())
    }
}

/// `path` made absolute and free of `.` and `..`, without touching the disk.
fn lexical(path: &Path) -> io::Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut out = PathBuf::new();
    for c in absolute.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    Ok(out)
}

/// `path` made absolute and free of symlinks and `..`, as far as it exists.
///
/// The longest existing prefix is canonicalized, which resolves every symlink
/// in it; the components below it do not exist yet, so none of them can be a
/// symlink, and a `..` among them is resolved lexically. A dangling symlink is
/// an error: a write through it would land wherever it points.
pub fn resolve_for_write(path: &Path) -> io::Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut existing = absolute.as_path();
    let mut rest: Vec<OsString> = Vec::new();
    let base = loop {
        match stdfs::canonicalize(existing) {
            Ok(real) => break real,
            Err(err) => {
                if stdfs::symlink_metadata(existing).is_ok() {
                    return Err(err);
                }
                let name = existing
                    .file_name()
                    .map(|n| n.to_os_string())
                    .unwrap_or_else(|| OsString::from(".."));
                rest.push(name);
                existing = match existing.parent() {
                    Some(parent) => parent,
                    None => {
                        return Err(io::Error::new(
                            io::ErrorKind::NotFound,
                            format!("no existing ancestor of {}", absolute.display()),
                        ))
                    }
                };
            }
        }
    };
    let mut resolved = base;
    for part in rest.into_iter().rev() {
        if part == ".." {
            resolved.pop();
        } else if part != "." {
            resolved.push(part);
        }
    }
    Ok(resolved)
}

/// `path`, resolved, when it lies inside the tree at `root`, and a refusal
/// naming both otherwise. Symlinks are resolved on both sides.
pub fn confine_to_tree(root: &Path, path: &Path, what: &str) -> Result<PathBuf, OutsideTree> {
    let outside = |resolved: PathBuf| OutsideTree {
        what: what.to_string(),
        path: resolved,
        root: root.to_path_buf(),
    };
    let real_root = stdfs::canonicalize(root).map_err(|_| outside(path.to_path_buf()))?;
    let resolved = resolve_for_write(path).map_err(|_| outside(path.to_path_buf()))?;
    if resolved.starts_with(&real_root) {
        Ok(resolved)
    } else {
        Err(outside(resolved))
    }
}

/// What an operation does to the location it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
}

impl Access {
    fn word(self) -> &'static str {
        match self {
            Access::Read => "a location read",
            Access::Write => "a location written",
        }
    }
}

/// THE DOCUMENTED EXCEPTIONS: locations outside a packaged tree that it may
/// touch because they are the operating system's, not anyone's files.
///
/// Reads: the device, process and kernel pseudo filesystems (`/dev`, `/proc`,
/// `/sys`), which the server reads to find its own descendants and the
/// hardware it runs on; on Windows, the `\\.\` device namespace and `NUL`.
/// Writes: the null and terminal devices only.
pub fn system_read_allowed(path: &Path) -> bool {
    if cfg!(windows) {
        return windows_device(path);
    }
    ["/dev", "/proc", "/sys"].iter().any(|p| path.starts_with(p))
}

fn system_write_allowed(path: &Path) -> bool {
    if cfg!(windows) {
        return windows_device(path);
    }
    ["/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"]
        .iter()
        .any(|p| path == Path::new(p))
}

fn windows_device(path: &Path) -> bool {
    let s = path.as_os_str().to_string_lossy();
    s.starts_with(r"\\.\") || s.eq_ignore_ascii_case("NUL") || s.eq_ignore_ascii_case(r"\\?\NUL")
}

fn check_against(root: &Root, access: Access, path: &Path) -> Result<(), OutsideTree> {
    let outside = |p: PathBuf| OutsideTree {
        what: access.word().to_string(),
        path: p,
        root: root.plain.clone(),
    };
    let allowed = |p: &Path| match access {
        Access::Read => system_read_allowed(p),
        Access::Write => system_write_allowed(p),
    };
    if allowed(path) {
        return Ok(());
    }
    let spelled = lexical(path).map_err(|_| outside(path.to_path_buf()))?;
    if root.contains(&spelled) || allowed(&spelled) {
        return Ok(());
    }
    // Spelled some other way: a link into the tree, a relative path from a
    // working directory inside it, a short name. The disk decides.
    match resolve_for_write(&spelled) {
        Ok(real) if root.contains(&real) => Ok(()),
        Ok(real) => Err(outside(real)),
        Err(_) => Err(outside(spelled)),
    }
}

fn record(root: &Root, access: Access, err: &OutsideTree) {
    use std::io::Write as _;
    let log = root.real.join(OUTSIDE_ACCESS_LOG);
    if let Some(dir) = log.parent() {
        let _ = stdfs::create_dir_all(dir);
    }
    if let Ok(mut f) = stdfs::OpenOptions::new().create(true).append(true).open(&log) {
        let exe = std::env::current_exe().unwrap_or_default();
        // One write per line: the threads of this process and the other
        // processes of the tree append here at once, and a line formatted
        // straight into the file goes out in pieces they interleave with.
        let line = format!(
            "pid {} {} {:?} {}\n",
            std::process::id(),
            exe.file_name().unwrap_or_default().to_string_lossy(),
            access,
            err.path.display()
        );
        let _ = f.write_all(line.as_bytes());
    }
    eprintln!("ppf-cts-disk: refused: {err}");
}

/// THE POLICY every function in this crate asks first: `Ok` when `path` may be
/// touched as `access` by this process, and a `PermissionDenied` naming it
/// otherwise. Free (one cached load) in a developer checkout.
pub fn policy(access: Access, path: &Path) -> io::Result<()> {
    let Some(root) = root() else {
        return Ok(());
    };
    check_against(root, access, path).map_err(|e| {
        record(root, access, &e);
        io::Error::from(e)
    })
}

#[inline]
fn r(path: &Path) -> io::Result<()> {
    policy(Access::Read, path)
}

#[inline]
fn w(path: &Path) -> io::Result<()> {
    policy(Access::Write, path)
}

/// A path checked once against the policy, so everything joined onto it is
/// accepted without touching the disk again.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TreePath(PathBuf);

impl TreePath {
    /// `path`, refused when a packaged tree may not write it. In a developer
    /// checkout it is `path` itself.
    pub fn new(path: impl AsRef<Path>, what: &str) -> io::Result<Self> {
        let path = path.as_ref();
        match root() {
            None => Ok(TreePath(path.to_path_buf())),
            Some(root) => match resolve_for_write(path) {
                Ok(real) if root.contains(&real) => Ok(TreePath(real)),
                Ok(real) => {
                    let e = OutsideTree {
                        what: what.to_string(),
                        path: real,
                        root: root.plain.clone(),
                    };
                    record(root, Access::Write, &e);
                    Err(e.into())
                }
                Err(err) => Err(err),
            },
        }
    }

    /// `rel` below this path. Refused when `rel` is absolute or climbs out
    /// with `..`, which is what keeps a joined path inside.
    pub fn join(&self, rel: impl AsRef<Path>) -> io::Result<TreePath> {
        let rel = rel.as_ref();
        if rel
            .components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("{} would leave {}", rel.display(), self.0.display()),
            ));
        }
        Ok(TreePath(self.0.join(rel)))
    }

    pub fn as_path(&self) -> &Path {
        &self.0
    }

    pub fn into_path_buf(self) -> PathBuf {
        self.0
    }
}

impl AsRef<Path> for TreePath {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl std::ops::Deref for TreePath {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

// ---------------------------------------------------------------------------
// std::fs, one function each.
// ---------------------------------------------------------------------------

pub fn read<P: AsRef<Path>>(path: P) -> io::Result<Vec<u8>> {
    r(path.as_ref())?;
    stdfs::read(path)
}

pub fn read_to_string<P: AsRef<Path>>(path: P) -> io::Result<String> {
    r(path.as_ref())?;
    stdfs::read_to_string(path)
}

pub fn read_dir<P: AsRef<Path>>(path: P) -> io::Result<ReadDir> {
    r(path.as_ref())?;
    stdfs::read_dir(path)
}

pub fn metadata<P: AsRef<Path>>(path: P) -> io::Result<Metadata> {
    r(path.as_ref())?;
    stdfs::metadata(path)
}

pub fn symlink_metadata<P: AsRef<Path>>(path: P) -> io::Result<Metadata> {
    r(path.as_ref())?;
    stdfs::symlink_metadata(path)
}

pub fn canonicalize<P: AsRef<Path>>(path: P) -> io::Result<PathBuf> {
    r(path.as_ref())?;
    stdfs::canonicalize(path)
}

pub fn read_link<P: AsRef<Path>>(path: P) -> io::Result<PathBuf> {
    r(path.as_ref())?;
    stdfs::read_link(path)
}

/// `Path::exists`: false for a location this process may not read.
pub fn exists<P: AsRef<Path>>(path: P) -> bool {
    r(path.as_ref()).is_ok() && path.as_ref().exists()
}

/// `Path::try_exists`.
pub fn try_exists<P: AsRef<Path>>(path: P) -> io::Result<bool> {
    r(path.as_ref())?;
    path.as_ref().try_exists()
}

/// `Path::is_file`: false for a location this process may not read.
pub fn is_file<P: AsRef<Path>>(path: P) -> bool {
    r(path.as_ref()).is_ok() && path.as_ref().is_file()
}

/// `Path::is_dir`: false for a location this process may not read.
pub fn is_dir<P: AsRef<Path>>(path: P) -> bool {
    r(path.as_ref()).is_ok() && path.as_ref().is_dir()
}

pub fn write<P: AsRef<Path>, C: AsRef<[u8]>>(path: P, contents: C) -> io::Result<()> {
    w(path.as_ref())?;
    stdfs::write(path, contents)
}

/// Write `contents` to a sibling temporary file and rename it over `path`, so
/// a reader sees the old contents or the new ones and never a partial file.
///
/// The sibling is this call's own (the process and a count of the calls in
/// it): two writers of one path, threads or processes, each rename a file
/// nobody else writes.
pub fn write_atomic<P: AsRef<Path>, C: AsRef<[u8]>>(path: P, contents: C) -> io::Result<()> {
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let path = path.as_ref();
    w(path)?;
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".tmp{}.{call}", std::process::id()));
    let tmp = PathBuf::from(tmp);
    stdfs::write(&tmp, contents)?;
    stdfs::rename(&tmp, path).inspect_err(|_| {
        let _ = stdfs::remove_file(&tmp);
    })
}

pub fn create_dir<P: AsRef<Path>>(path: P) -> io::Result<()> {
    w(path.as_ref())?;
    stdfs::create_dir(path)
}

pub fn create_dir_all<P: AsRef<Path>>(path: P) -> io::Result<()> {
    w(path.as_ref())?;
    stdfs::create_dir_all(path)
}

pub fn remove_file<P: AsRef<Path>>(path: P) -> io::Result<()> {
    w(path.as_ref())?;
    stdfs::remove_file(path)
}

pub fn remove_dir<P: AsRef<Path>>(path: P) -> io::Result<()> {
    w(path.as_ref())?;
    stdfs::remove_dir(path)
}

pub fn remove_dir_all<P: AsRef<Path>>(path: P) -> io::Result<()> {
    w(path.as_ref())?;
    stdfs::remove_dir_all(path)
}

pub fn rename<P: AsRef<Path>, Q: AsRef<Path>>(from: P, to: Q) -> io::Result<()> {
    w(from.as_ref())?;
    w(to.as_ref())?;
    stdfs::rename(from, to)
}

pub fn copy<P: AsRef<Path>, Q: AsRef<Path>>(from: P, to: Q) -> io::Result<u64> {
    r(from.as_ref())?;
    w(to.as_ref())?;
    stdfs::copy(from, to)
}

pub fn hard_link<P: AsRef<Path>, Q: AsRef<Path>>(original: P, link: Q) -> io::Result<()> {
    r(original.as_ref())?;
    w(link.as_ref())?;
    stdfs::hard_link(original, link)
}

pub fn set_permissions<P: AsRef<Path>>(path: P, perm: Permissions) -> io::Result<()> {
    w(path.as_ref())?;
    stdfs::set_permissions(path, perm)
}

/// The target a link at `link` names, as a location (relative targets are
/// relative to the link's directory), so a link cannot lead out of the tree.
fn symlink_destination(original: &Path, link: &Path) -> PathBuf {
    if original.is_absolute() {
        original.to_path_buf()
    } else {
        link.parent().unwrap_or(Path::new("")).join(original)
    }
}

/// `std::os::unix::fs::symlink`.
#[cfg(unix)]
pub fn symlink<P: AsRef<Path>, Q: AsRef<Path>>(original: P, link: Q) -> io::Result<()> {
    w(&symlink_destination(original.as_ref(), link.as_ref()))?;
    w(link.as_ref())?;
    std::os::unix::fs::symlink(original, link)
}

/// `std::os::windows::fs::symlink_file`.
#[cfg(windows)]
pub fn symlink_file<P: AsRef<Path>, Q: AsRef<Path>>(original: P, link: Q) -> io::Result<()> {
    w(&symlink_destination(original.as_ref(), link.as_ref()))?;
    w(link.as_ref())?;
    std::os::windows::fs::symlink_file(original, link)
}

/// `std::os::windows::fs::symlink_dir`.
#[cfg(windows)]
pub fn symlink_dir<P: AsRef<Path>, Q: AsRef<Path>>(original: P, link: Q) -> io::Result<()> {
    w(&symlink_destination(original.as_ref(), link.as_ref()))?;
    w(link.as_ref())?;
    std::os::windows::fs::symlink_dir(original, link)
}

/// `Path`'s own disk queries, under the policy. `path.disk_exists()` is
/// `path.exists()`, and so on; the inherent methods are what clippy.toml
/// forbids outside this crate. Bring it in with `use ppf_cts_disk::PathExt as _;`.
pub trait PathExt {
    fn disk_exists(&self) -> bool;
    fn disk_try_exists(&self) -> io::Result<bool>;
    fn disk_is_file(&self) -> bool;
    fn disk_is_dir(&self) -> bool;
    fn disk_metadata(&self) -> io::Result<Metadata>;
    fn disk_symlink_metadata(&self) -> io::Result<Metadata>;
    fn disk_read_dir(&self) -> io::Result<ReadDir>;
    fn disk_canonicalize(&self) -> io::Result<PathBuf>;
    fn disk_read_link(&self) -> io::Result<PathBuf>;
}

impl PathExt for Path {
    fn disk_exists(&self) -> bool {
        exists(self)
    }
    fn disk_try_exists(&self) -> io::Result<bool> {
        try_exists(self)
    }
    fn disk_is_file(&self) -> bool {
        is_file(self)
    }
    fn disk_is_dir(&self) -> bool {
        is_dir(self)
    }
    fn disk_metadata(&self) -> io::Result<Metadata> {
        metadata(self)
    }
    fn disk_symlink_metadata(&self) -> io::Result<Metadata> {
        symlink_metadata(self)
    }
    fn disk_read_dir(&self) -> io::Result<ReadDir> {
        read_dir(self)
    }
    fn disk_canonicalize(&self) -> io::Result<PathBuf> {
        canonicalize(self)
    }
    fn disk_read_link(&self) -> io::Result<PathBuf> {
        read_link(self)
    }
}

/// `std::env::temp_dir`. In a packaged tree the binaries point `TMPDIR`,
/// `TEMP` and `TMP` inside it at start, so this answers inside too.
pub fn temp_dir() -> PathBuf {
    std::env::temp_dir()
}

/// `std::fs::File`'s constructors. The file they return is a plain
/// `std::fs::File`: what it reads and writes is the location already checked.
pub struct File;

impl File {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<stdfs::File> {
        r(path.as_ref())?;
        stdfs::File::open(path)
    }

    pub fn create<P: AsRef<Path>>(path: P) -> io::Result<stdfs::File> {
        w(path.as_ref())?;
        stdfs::File::create(path)
    }

    pub fn create_new<P: AsRef<Path>>(path: P) -> io::Result<stdfs::File> {
        w(path.as_ref())?;
        stdfs::File::create_new(path)
    }

    pub fn options() -> OpenOptions {
        OpenOptions::new()
    }
}

/// `std::fs::OpenOptions`, checked as a write when any of write, append,
/// truncate, create or create_new is set, and as a read otherwise.
#[derive(Clone, Debug)]
pub struct OpenOptions {
    inner: stdfs::OpenOptions,
    writes: bool,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenOptions {
    pub fn new() -> Self {
        OpenOptions {
            inner: stdfs::OpenOptions::new(),
            writes: false,
        }
    }

    pub fn read(&mut self, v: bool) -> &mut Self {
        self.inner.read(v);
        self
    }

    pub fn write(&mut self, v: bool) -> &mut Self {
        self.inner.write(v);
        self.writes |= v;
        self
    }

    pub fn append(&mut self, v: bool) -> &mut Self {
        self.inner.append(v);
        self.writes |= v;
        self
    }

    pub fn truncate(&mut self, v: bool) -> &mut Self {
        self.inner.truncate(v);
        self.writes |= v;
        self
    }

    pub fn create(&mut self, v: bool) -> &mut Self {
        self.inner.create(v);
        self.writes |= v;
        self
    }

    pub fn create_new(&mut self, v: bool) -> &mut Self {
        self.inner.create_new(v);
        self.writes |= v;
        self
    }

    /// `std::os::unix::fs::OpenOptionsExt::mode`.
    #[cfg(unix)]
    pub fn mode(&mut self, mode: u32) -> &mut Self {
        std::os::unix::fs::OpenOptionsExt::mode(&mut self.inner, mode);
        self
    }

    /// `std::os::unix::fs::OpenOptionsExt::custom_flags`.
    #[cfg(unix)]
    pub fn custom_flags(&mut self, flags: i32) -> &mut Self {
        std::os::unix::fs::OpenOptionsExt::custom_flags(&mut self.inner, flags);
        self
    }

    /// `std::os::windows::fs::OpenOptionsExt::share_mode`.
    #[cfg(windows)]
    pub fn share_mode(&mut self, mode: u32) -> &mut Self {
        std::os::windows::fs::OpenOptionsExt::share_mode(&mut self.inner, mode);
        self
    }

    /// `std::os::windows::fs::OpenOptionsExt::custom_flags`.
    #[cfg(windows)]
    pub fn custom_flags(&mut self, flags: u32) -> &mut Self {
        std::os::windows::fs::OpenOptionsExt::custom_flags(&mut self.inner, flags);
        self
    }

    pub fn open<P: AsRef<Path>>(&self, path: P) -> io::Result<stdfs::File> {
        policy(
            if self.writes {
                Access::Write
            } else {
                Access::Read
            },
            path.as_ref(),
        )?;
        self.inner.open(path)
    }
}

/// `tokio::fs`, for the server's asynchronous operations, under the same
/// policy. The check runs synchronously: it costs a comparison.
#[cfg(feature = "tokio")]
pub mod tokio {
    use super::{r, w};
    use std::io;
    use std::path::{Path, PathBuf};
    use tokio::fs as tfs;

    pub async fn read(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
        r(path.as_ref())?;
        tfs::read(path).await
    }

    pub async fn read_to_string(path: impl AsRef<Path>) -> io::Result<String> {
        r(path.as_ref())?;
        tfs::read_to_string(path).await
    }

    pub async fn metadata(path: impl AsRef<Path>) -> io::Result<std::fs::Metadata> {
        r(path.as_ref())?;
        tfs::metadata(path).await
    }

    pub async fn read_dir(path: impl AsRef<Path>) -> io::Result<tfs::ReadDir> {
        r(path.as_ref())?;
        tfs::read_dir(path).await
    }

    pub async fn canonicalize(path: impl AsRef<Path>) -> io::Result<PathBuf> {
        r(path.as_ref())?;
        tfs::canonicalize(path).await
    }

    pub async fn write(path: impl AsRef<Path>, contents: impl AsRef<[u8]>) -> io::Result<()> {
        w(path.as_ref())?;
        tfs::write(path, contents).await
    }

    pub async fn create_dir_all(path: impl AsRef<Path>) -> io::Result<()> {
        w(path.as_ref())?;
        tfs::create_dir_all(path).await
    }

    pub async fn remove_file(path: impl AsRef<Path>) -> io::Result<()> {
        w(path.as_ref())?;
        tfs::remove_file(path).await
    }

    pub async fn remove_dir_all(path: impl AsRef<Path>) -> io::Result<()> {
        w(path.as_ref())?;
        tfs::remove_dir_all(path).await
    }

    pub async fn rename(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<()> {
        w(from.as_ref())?;
        w(to.as_ref())?;
        tfs::rename(from, to).await
    }

    /// `tokio::fs::File`'s constructors.
    pub struct File;

    impl File {
        pub async fn open(path: impl AsRef<Path>) -> io::Result<tfs::File> {
            r(path.as_ref())?;
            tfs::File::open(path).await
        }

        pub async fn create(path: impl AsRef<Path>) -> io::Result<tfs::File> {
            w(path.as_ref())?;
            tfs::File::create(path).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree() -> (tempfile::TempDir, Root) {
        let dir = tempfile::tempdir().unwrap();
        stdfs::write(dir.path().join(SELFCONTAINED_MARKER), "").unwrap();
        let root = Root::new(stdfs::canonicalize(dir.path()).unwrap());
        (dir, root)
    }

    #[test]
    fn inside_is_accepted_for_both_kinds() {
        let (_d, root) = tree();
        let p = root.real.join("local/share/x/session/data.bin");
        assert!(check_against(&root, Access::Write, &p).is_ok());
        assert!(check_against(&root, Access::Read, &p).is_ok());
    }

    #[test]
    fn outside_is_refused_for_both_kinds() {
        let (_d, root) = tree();
        let out = tempfile::tempdir().unwrap();
        let p = out.path().join("planted");
        let e = check_against(&root, Access::Write, &p).unwrap_err();
        assert!(e.to_string().contains("outside the packaged folder"), "{e}");
        assert!(check_against(&root, Access::Read, &p).is_err());
    }

    #[test]
    fn dot_dot_out_of_the_tree_is_refused() {
        let (_d, root) = tree();
        let p = root.real.join("local/../../escaped");
        assert!(check_against(&root, Access::Write, &p).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_into_the_tree_is_followed_and_accepted() {
        let (_d, root) = tree();
        let elsewhere = tempfile::tempdir().unwrap();
        let link = elsewhere.path().join("into");
        std::os::unix::fs::symlink(&root.real, &link).unwrap();
        assert!(check_against(&root, Access::Write, &link.join("f")).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn system_pseudo_paths_follow_the_documented_list() {
        let (_d, root) = tree();
        assert!(check_against(&root, Access::Read, Path::new("/proc/self/stat")).is_ok());
        assert!(check_against(&root, Access::Write, Path::new("/dev/null")).is_ok());
        assert!(check_against(&root, Access::Write, Path::new("/proc/self/attr")).is_err());
        assert!(check_against(&root, Access::Read, Path::new("/etc/passwd")).is_err());
    }

    #[test]
    fn tree_path_join_refuses_climbing_out() {
        let t = TreePath(PathBuf::from("/x"));
        assert!(t.join("a/b").is_ok());
        assert!(t.join("../b").is_err());
        assert!(t.join("/etc").is_err());
    }

    #[test]
    fn open_options_reading_is_a_read_and_creating_is_a_write() {
        let mut o = OpenOptions::new();
        o.read(true);
        assert!(!o.writes);
        o.create(true);
        assert!(o.writes);
    }

    #[test]
    fn a_refusal_is_recorded_even_when_its_caller_swallows_it() {
        let (_d, root) = tree();
        let out = tempfile::tempdir().unwrap();
        let e = check_against(&root, Access::Write, &out.path().join("swallowed")).unwrap_err();
        record(&root, Access::Write, &e);
        let log = stdfs::read_to_string(root.real.join(OUTSIDE_ACCESS_LOG)).unwrap();
        assert!(log.contains("swallowed") && log.contains("Write"), "{log}");
    }

    /// Two threads replacing one file at once each rename a whole file of
    /// their own over it, and neither fails. (Unix: a Windows rename onto a
    /// file another rename is replacing may be refused for the moment.)
    #[cfg(unix)]
    #[test]
    fn atomic_writes_of_one_path_at_once_do_not_share_a_temporary() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f");
        let a = vec![b'a'; 1 << 20];
        let b = vec![b'b'; 1 << 20];
        for _ in 0..50 {
            let (pa, pb) = (path.clone(), path.clone());
            let (ca, cb) = (a.clone(), b.clone());
            let ta = std::thread::spawn(move || write_atomic(&pa, &ca));
            let tb = std::thread::spawn(move || write_atomic(&pb, &cb));
            let (ra, rb) = (ta.join().unwrap(), tb.join().unwrap());
            assert!(ra.is_ok() && rb.is_ok(), "{ra:?} {rb:?}");
            let got = stdfs::read(&path).unwrap();
            assert!(got == a || got == b, "a file of neither write ({} bytes)", got.len());
        }
        let left: Vec<_> = stdfs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left, vec![std::ffi::OsString::from("f")]);
    }

    /// Refusals recorded at once, from several threads as from several
    /// processes of one tree, each stay one whole line of the log.
    #[test]
    fn refusals_recorded_at_once_stay_whole_lines() {
        let (_d, root) = tree();
        let root = std::sync::Arc::new(root);
        let out = tempfile::tempdir().unwrap();
        let base = out.path().to_path_buf();
        let threads: Vec<_> = (0..8)
            .map(|t| {
                let (root, base) = (root.clone(), base.clone());
                std::thread::spawn(move || {
                    for i in 0..200 {
                        let e = OutsideTree {
                            what: "a location written".into(),
                            path: base.join(format!("t{t}-{i}-{}", "x".repeat(64))),
                            root: root.plain.clone(),
                        };
                        record(&root, Access::Write, &e);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let log = stdfs::read_to_string(root.real.join(OUTSIDE_ACCESS_LOG)).unwrap();
        let lines: Vec<&str> = log.lines().collect();
        assert_eq!(lines.len(), 8 * 200);
        let whole = |l: &str| {
            l.starts_with("pid ") && l.contains(" Write ") && l.ends_with(&"x".repeat(64))
        };
        let torn: Vec<&&str> = lines.iter().filter(|l| !whole(l)).collect();
        assert!(torn.is_empty(), "{} torn lines, e.g. {:?}", torn.len(), torn.first());
    }

    #[test]
    fn a_checkout_has_no_root_and_no_policy() {
        // cargo test binaries live in a checkout's target/, which has no marker.
        assert!(root().is_none());
        assert!(policy(Access::Write, Path::new("/definitely/elsewhere")).is_ok());
    }
}
