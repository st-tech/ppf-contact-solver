// File: status_writer.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Process-global writer for the structured solver status record
//! (`ppf_cts_formats::status`). The solver host is the sole writer of
//! `status.cbor` and the holder of the liveness lock.
//!
//! A healthy run always stamps a terminal [`Outcome`]; its absence
//! (with a freed lock and a dead owning PID) is the server's
//! crash-by-absence verdict. So the contract here is: write a terminal
//! record at every clean or detectable-failure exit, and hold the lock for
//! the whole process.
//!
//! Four writers cover the exits, in decreasing order of how much of the
//! process still works when they run:
//!
//! * the lifecycle calls (Starting / Initialized / Running / Saving /
//!   Finished / SavedAndQuit) and `Crashed` from the `StepResult` booleans,
//! * the Rust panic hook,
//! * the `libc::atexit` hook, which covers every C++ `exit(1)` fatal path
//!   (`fatal` and the CUDA error handler) since those never unwind Rust,
//! * the fatal-signal handler in [`crate::signal_sidecar`], which cannot
//!   write a record at all and leaves a one-token sidecar for the server.
//!
//! `SIGKILL` escapes all four by construction, so an OOM-kill still reaches
//! the server as an exit with no record; the server names it from the
//! launcher's status rather than guessing a cause.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use ppf_cts_formats::files;
use ppf_cts_formats::status::{
    self, crash_kind_from_error_code, lock::Lock, CrashKind, Outcome, Phase, RunStatus,
};

extern "C" {
    // Defined by the linked backend (libsimbackend_cuda / libsimbackend_metal):
    // the fatal-exit reason a C++ exit(1) path stamped before dying (see
    // `ppf_cts_formats::status::error_code`), or 0 for a clean run / panic.
    fn fatal_code() -> u8;
    // First line of that path's report, or an empty string when the path set
    // a code without a message.
    fn fatal_detail() -> *const std::os::raw::c_char;
}

/// The backend's one-line fatal detail, or `None` when it is empty.
///
/// Named apart from the `fatal_detail` C symbol it wraps: the two were
/// distinguished by that symbol's prefix and now need distinguishing by this
/// one's role.
fn fatal_detail_string() -> Option<String> {
    // SAFETY: the backend returns a pointer to a process-lived static buffer
    // that is NUL-terminated by construction (`snprintf` into a fixed array).
    let raw = unsafe { fatal_detail() };
    if raw.is_null() {
        return None;
    }
    let text = unsafe { std::ffi::CStr::from_ptr(raw) }
        .to_string_lossy()
        .into_owned();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

struct Inner {
    output_dir: PathBuf,
    pid: u32,
    launch_id: String,
    // The frame the run started from, fixed at init: stamped on every record.
    start_frame: i32,
    // The run whose output it resumed from, fixed at init: stamped on every
    // record (`RunStatus::parent_launch_id`).
    parent_launch_id: String,
    frame: i32,
    sim_time: f64,
    resumable: bool,
    seq: u64,
    terminal_written: bool,
    // The terminal record, from the moment one is stamped (before its I/O),
    // so a progress write that lands on top of it can put it back.
    terminal: Option<RunStatus>,
    // Held (never explicitly dropped) for the whole process; the OS
    // releases the advisory lock on any death, which is the point.
    _lock: Option<Lock>,
}

static WRITER: Mutex<Option<Inner>> = Mutex::new(None);

/// Poison-tolerant lock: the writer must keep working even if some other
/// thread panicked while holding it (we never panic while holding it, but
/// the panic hook calls in here, so recover defensively).
fn writer_lock() -> MutexGuard<'static, Option<Inner>> {
    WRITER.lock().unwrap_or_else(|e| e.into_inner())
}

/// What an earlier run left in the session that would be read as this run's:
/// its status record, a terminate request, and its intersection records, the
/// crash report of the run that wrote them. A resume keeps the session's
/// output, and one started outside the server (JupyterLab, command.sh) finds
/// the earlier run's records still there: a crash of this run would be
/// reported with them. The server scrubs them for its own launches; the
/// solver does so for every run.
///
/// Also the signal sidecar a fatal signal of the earlier run left. A file
/// that is not there needs nothing done; one that cannot be removed refuses
/// the start, since this run would be reported with it.
fn scrub_earlier_run(dir: &std::path::Path) -> Result<(), String> {
    // The hold the earlier run reached (`held`) and the frontend's request to
    // reload inputs made at it (`inputs_updated`) go too: kept by a run
    // started outside the server, a frame-step caller read the earlier run's
    // hold as this run's, and read the frame's output before it was written.
    // (`hold_at_frame` is a request for this run and stays.)
    for name in [
        files::STATUS_RECORD,
        files::TERMINATE_REQUEST,
        files::INTERSECTION_RECORDS_JSON,
        files::HELD,
        files::INPUTS_UPDATED,
    ] {
        let path = dir.join(name);
        match ppf_cts_disk::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(format!(
                    "the earlier run's {} could not be removed: {e}; this run was not started",
                    path.display()
                ))
            }
        }
    }
    status::signal_sidecar::scrub(dir).map_err(|e| {
        format!(
            "the earlier run's {} could not be removed: {e}; this run was not started",
            dir.join(files::CRASH_SIGNAL).display()
        )
    })
}

/// The session's seal lock, `seal.lock` in the session directory (the
/// output directory's parent, which the run's setup never wipes). The server
/// holds it to seal the crash of a run that died, from its check (no solver
/// holds the session, and the record is still the dead run's) through its
/// write, and a starting solver holds it while it takes the session. Nothing
/// else takes it, and neither holds it past a few file operations.
/// ppf-cts-server's monitor names the same file (`SEAL_LOCK`).
pub(crate) const SEAL_LOCK: &str = "seal.lock";

/// Take the session whose output is `dir` for this run, or say why not.
///
/// Under the session's seal lock, taken waiting for it: the liveness lock,
/// held from here for the whole process; the run the session's record names
/// (as [`resumed_from`] reads it, for a run starting at `frame`); and the
/// earlier run's files scrubbed. A seal the server is making finishes before
/// the scrub, which removes it, and one that starts after finds the session
/// held and does not write: no seal lands on this run's session.
///
/// Refused, with nothing scrubbed, when another solver of the session holds
/// its liveness lock (two runs of one project): the session and its record
/// are that run's. A lock that cannot be opened or taken is refused too:
/// without it the server would read this run as dead.
fn take_session(dir: &std::path::Path, frame: i32) -> Result<Session, String> {
    let _seal = take_seal_lock(dir)?;
    let lock = match status::lock::take(dir) {
        Ok(l) => l,
        Err(e) if status::lock::contended(&e) => {
            return Err(format!(
                "another solver of this session is running (it holds {}); this run was not \
                 started. Stop that run, or wait for it to end, then start again.",
                dir.join(files::STATUS_LOCK).display()
            ))
        }
        Err(e) => {
            return Err(format!(
                "the session's liveness lock {} could not be taken: {e}; this run was not started",
                dir.join(files::STATUS_LOCK).display()
            ))
        }
    };
    let on_disk = status::read(dir);
    let passed = match crate::env_options::resumed_from_launch() {
        Ok(id) => Some(id),
        Err(std::env::VarError::NotPresent) => None,
        Err(e) => return Err(format!("{} is not text: {e}; this run was not started", status::RESUMED_FROM_ENV)),
    };
    let parent = resumed_from(frame, &on_disk, passed);
    scrub_earlier_run(dir)?;
    Ok(Session { dir: dir.to_path_buf(), lock, parent })
}

/// The session a run has taken ([`take`]): its output directory, the
/// liveness lock it holds for the whole process, and the run it resumes from.
pub struct Session {
    dir: PathBuf,
    lock: status::Lock,
    parent: Parent,
}

/// The run a run resumes from, as [`resumed_from`] decides it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Parent {
    /// A run that starts at frame 0 keeps none of the session's frames, and
    /// a resume of a session that holds no record and was passed none (the
    /// record was scrubbed or never written) has none to name.
    None,
    /// The run of the record the session held, or the one a server launch
    /// passed on, having scrubbed that record itself.
    Named(String),
    /// A resume whose session holds a record that cannot be read (torn by a
    /// run that died writing it, or written by another format version) and
    /// that was passed none. The frames it keeps are an earlier run's, which
    /// is not known: the run names no parent, as for a session with no
    /// record, and says why in its log.
    Unknown(String),
}

impl Parent {
    fn launch_id(&self) -> String {
        match self {
            Parent::Named(id) => id.clone(),
            Parent::None | Parent::Unknown(_) => String::new(),
        }
    }
}

/// Take the session whose output is `output_dir` for a run starting at
/// `frame`, before anything of the session is touched: the directory made if
/// missing, then [`take_session`]. Refused, the reason; the caller stops.
pub fn take(output_dir: &str, frame: i32) -> Result<Session, String> {
    let dir = PathBuf::from(output_dir);
    ppf_cts_disk::create_dir_all(&dir)
        .map_err(|e| format!("the output directory {} could not be made: {e}; this run was not started", dir.display()))?;
    take_session(&dir, frame)
}

/// The seal lock of the session whose output is `dir`, waited for.
fn take_seal_lock(dir: &std::path::Path) -> Result<Lock, String> {
    let Some(session) = dir.parent() else {
        return Err(format!("the output directory {} has no session directory above it", dir.display()));
    };
    let path = session.join(SEAL_LOCK);
    let file = ppf_cts_disk::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&path)
        .map_err(|e| format!("the session's seal lock {} could not be opened: {e}; this run was not started", path.display()))?;
    file.lock()
        .map_err(|e| format!("the session's seal lock {} could not be taken: {e}; this run was not started", path.display()))?;
    Ok(Lock::holding(file))
}

/// What the solver exits with when it does not take its session.
pub const SESSION_REFUSED_EXIT: i32 = 1;

/// Initialize the process-global writer over the `session` [`take`] took
/// (under its seal lock: the liveness lock, held for the whole process, and
/// the stale `status.cbor` / `terminate_request` / `intersection_records` /
/// `crash_signal` scrubbed; a resume skips the wipe, so a prior run's files
/// can survive). Call once in `main()`, after `setup()`'s output-dir wipe,
/// which keeps `status.lock`, and before the backend runs:
///   * stamp `pid` + `launch_id`, write the initial `Starting` record at
///     `frame`: the frame a resume loads, 0 for a fresh run. Every frame of a
///     resumed session past it is the earlier run's until the run discards
///     it, and the server reports the frame a record names. Every record of
///     the run also names it as `start_frame`, the point below which the
///     session's frames are kept, and as `parent_launch_id` the run whose
///     output it resumed from: the launch id of the record the session held,
///     read before it is scrubbed, or, when a server launch already scrubbed
///     it, the one the server passes in `RESUMED_FROM_ENV`; none for a run
///     that starts at frame 0,
///   * install the panic hook that stamps `Crashed{Panic}`, the fatal-signal
///     handler that records the signal, and the `atexit` hook that reads the
///     backend's fatal code.
pub fn init(session: Session, launch_id: String, frame: i32, resumable_initial: bool) {
    let Session { dir, lock, parent } = session;
    if let Parent::Unknown(why) = &parent {
        log::warn!("status: the run this one resumes from is not known: {why}; it names none");
    }
    let parent_launch_id = parent.launch_id();
    // Stamped with the same launch id as the record, so a sidecar left by a
    // prior run in a resumed output directory is not read as this run's.
    #[cfg(unix)]
    crate::signal_sidecar::install(&dir, &launch_id);
    let inner = Inner {
        output_dir: dir,
        pid: std::process::id(),
        launch_id,
        start_frame: frame,
        parent_launch_id,
        frame,
        sim_time: 0.0,
        resumable: resumable_initial,
        seq: 0,
        terminal_written: false,
        terminal: None,
        _lock: Some(lock),
    };
    *writer_lock() = Some(inner);
    write(Phase::Starting, None);
    install_panic_hook();
    // The backend's exit(1) paths (`fatal` and the CUDA error handler)
    // bypass Rust unwinding and the panic hook, so catch them via a C atexit
    // hook that reads the backend's fatal code and detail.
    unsafe { libc::atexit(atexit_fatal_hook) };
}

/// The run whose output a run starting at `frame` resumes from: none for a
/// run that starts at frame 0, which keeps none of the session's frames;
/// otherwise the run of the status record the session holds (`on_disk`, read
/// before it is scrubbed), or the one a server launch passed on (`passed`),
/// having scrubbed that record itself; none when neither says.
fn resumed_from(
    frame: i32,
    on_disk: &Result<Option<RunStatus>, ppf_cts_formats::FormatError>,
    passed: Option<String>,
) -> Parent {
    if frame <= 0 {
        return Parent::None;
    }
    match (on_disk, passed) {
        (Ok(Some(rec)), _) => Parent::Named(rec.launch_id.clone()),
        (_, Some(id)) => Parent::Named(id),
        (Ok(None), None) => Parent::None,
        (Err(e), None) => Parent::Unknown(format!("the session's status record cannot be read ({e})")),
    }
}

/// Registered with `libc::atexit`; runs on every process exit, including
/// the C++ `exit(1)` fatal paths that never unwind Rust. If the backend
/// stamped a fatal code, write the matching terminal `Crashed{kind}`
/// (idempotent: a clean run leaves the code 0 and a terminal record
/// already present, so this is a no-op then).
extern "C" fn atexit_fatal_hook() {
    stamp_fatal();
}

/// Write the terminal `Crashed{kind}` record for the fatal code the backend
/// stamped, or do nothing when it stamped none.
///
/// A path that exits from Rust calls this itself rather than relying on the
/// `atexit` hook: `std::process::exit` is `libc::exit` on Unix, which runs the
/// hook, and `ExitProcess` on Windows, which does not, so a fatal exit there
/// would leave `status.cbor` with no outcome at all.
pub fn stamp_fatal() {
    let code = unsafe { fatal_code() };
    if code != 0 {
        let kind = crash_kind_from_error_code(code).unwrap_or(CrashKind::UnknownAbrupt);
        // The fallback covers a path that stamped a code without a message.
        // It names the code rather than inventing a cause, so a future path
        // that forgets its detail reports honestly instead of borrowing the
        // wrong text.
        let detail = fatal_detail_string()
            .unwrap_or_else(|| format!("solver exited via fatal hook (code {code}); see solver log"));
        terminal_crash(kind, detail);
    }
}

/// Stamp the terminal record for a backend `initialize()` that returned
/// false.
///
/// `initialize()` reports failure through its return value alone, so the
/// cause is whatever fatal code and detail it stamped on the way out. A code
/// of zero means it failed without naming a cause, which is reported as
/// exactly that: the solver knows more here than the server can (the server
/// would only see a process that exited), and an honest unknown outranks
/// attributing the failure to the one path that does set a code.
pub fn terminal_init_failure(first_pair: Option<&str>) {
    let code = unsafe { fatal_code() };
    let (kind, mut detail) = init_failure_outcome(code, fatal_detail_string());
    // The pair by name, so that the refusal itself says which objects to move,
    // not only the log quoted below it.
    if let Some(pair) = first_pair {
        detail = format!("First pair {pair}. {detail}");
    }
    terminal_crash(kind, detail);
}

/// The decision `terminal_init_failure` makes, separated from the FFI read so
/// it can be exercised without a backend.
fn init_failure_outcome(code: u8, detail: Option<String>) -> (CrashKind, String) {
    match crash_kind_from_error_code(code) {
        Some(kind) => (
            kind,
            detail.unwrap_or_else(|| {
                format!("initialize() failed with fatal code {code}; see solver log")
            }),
        ),
        None => (
            CrashKind::UnknownAbrupt,
            "initialize() failed without setting a cause; see solver log".to_string(),
        ),
    }
}

/// Update the live progress record in place (no fsync; cheap per frame).
/// No-op once a terminal outcome has been written.
pub fn progress(phase: Phase, frame: i32, sim_time: f64) {
    {
        let mut g = writer_lock();
        if let Some(inner) = g.as_mut() {
            inner.frame = frame;
            inner.sim_time = sim_time;
        }
    }
    write(phase, None);
}

/// Record that a resumable checkpoint now exists on disk (call wherever a
/// `state_<N>.bin.gz` is written).
pub fn note_saved() {
    if let Some(inner) = writer_lock().as_mut() {
        inner.resumable = true;
    }
}

/// Stamp a terminal outcome durably (idempotent, first-writer-wins).
pub fn terminal(outcome: Outcome) {
    write(Phase::Ended, Some(outcome));
}


/// Convenience for the crash terminal.
pub fn terminal_crash(kind: CrashKind, detail: String) {
    terminal(Outcome::Crashed {
        sub_kind: kind,
        detail,
    });
}

/// Build the record under the lock, release it, then do the file I/O, so
/// the panic hook (which also calls here) can never deadlock on a write
/// that is in flight. A status-write failure ends the process
/// ([`status_write_failed`]).
///
/// Because the lock is not held across the I/O, a progress record built
/// before a terminal one was stamped (the panic hook on another thread while
/// main writes progress) can land on disk after the terminal record's
/// rename and overwrite it. So after every progress write the terminal is
/// looked for again under the lock, and written back if one was stamped
/// meanwhile; otherwise the server would read a clean end as an abrupt one.
fn write(phase: Phase, outcome: Option<Outcome>) {
    write_with(phase, outcome, || {});
}

/// `write`, with `before_io` run between building the record and writing
/// it: the window a terminal stamp from another thread can fall into.
fn write_with(phase: Phase, outcome: Option<Outcome>, before_io: impl FnOnce()) {
    if let Err(e) = try_write_with(phase, outcome, before_io) {
        status_write_failed(&e);
    }
}

/// A run whose status cannot be written is not a run the server or the
/// add-on can follow: its progress would read as stale and its end as none.
/// The process stops with the cause on stderr and in the log, which frees the
/// liveness lock with no terminal record, and the server reads that as the
/// crash by absence it already models (a dead owner, a free lock, no
/// outcome). `abort`, not `exit`: the `atexit` hook would write a record
/// again and fail the same way.
fn status_write_failed(error: &str) -> ! {
    eprintln!("status: write failed: {error}; the solver stops, since its status can no longer be followed");
    log::error!("status: write failed: {error}; the solver stops");
    std::process::abort()
}

/// [`write_with`], returning the failed write instead of stopping on it.
fn try_write_with(
    phase: Phase,
    outcome: Option<Outcome>,
    before_io: impl FnOnce(),
) -> Result<(), String> {
    let (dir, record, is_terminal) = {
        let mut g = writer_lock();
        let inner = match g.as_mut() {
            Some(i) => i,
            None => return Ok(()),
        };
        if inner.terminal_written {
            return Ok(());
        }
        inner.seq += 1;
        let is_terminal = outcome.is_some();
        let record = RunStatus {
            phase,
            frame: inner.frame,
            sim_time: inner.sim_time,
            resumable: inner.resumable,
            outcome,
            seq: inner.seq,
            pid: inner.pid,
            launch_id: inner.launch_id.clone(),
            start_frame: Some(inner.start_frame),
            parent_launch_id: inner.parent_launch_id.clone(),
        };
        if is_terminal && inner.terminal.is_none() {
            inner.terminal = Some(record.clone());
        }
        (inner.output_dir.clone(), record, is_terminal)
    };
    before_io();
    let res = if is_terminal {
        status::write_terminal(&dir, &record)
    } else {
        status::write_progress(&dir, &record)
    };
    match res {
        Ok(()) if is_terminal => {
            if let Some(inner) = writer_lock().as_mut() {
                inner.terminal_written = true;
            }
        }
        Ok(()) => {
            // A terminal stamped while this progress record was in flight
            // may now be under it: write it back (write_terminal finds no
            // terminal on disk and writes; if the terminal landed last it is
            // a no-op).
            let stamped = writer_lock().as_ref().and_then(|i| i.terminal.clone());
            if let Some(terminal) = stamped {
                status::write_terminal(&dir, &terminal)
                    .map_err(|e| format!("rewriting the terminal record: {e}"))?;
            }
        }
        Err(e) => {
            if is_terminal {
                if let Some(inner) = writer_lock().as_mut() {
                    if inner.terminal.as_ref() == Some(&record) {
                        inner.terminal = None;
                    }
                }
            }
            return Err(e.to_string());
        }
    }
    Ok(())
}

fn install_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // Catch-all: a detectable failure (advance / init) stamps its
        // specific sub-kind first, and write_terminal is first-writer-
        // wins, so this only fires for panics with no prior terminal
        // record (e.g. an unexpected host panic).
        terminal_crash(CrashKind::Panic, info.to_string());
        prev(info);
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    // The writer is process-global: the tests that install one take turns.
    static WRITER_SLOT: Mutex<()> = Mutex::new(());

    fn writer_at(dir: &std::path::Path, start_frame: i32) -> Inner {
        Inner {
            output_dir: dir.to_path_buf(),
            pid: std::process::id(),
            launch_id: "test".into(),
            start_frame,
            parent_launch_id: if start_frame > 0 { "parent".into() } else { String::new() },
            frame: start_frame,
            sim_time: 0.0,
            resumable: start_frame > 0,
            seq: 0,
            terminal_written: false,
            terminal: None,
            _lock: None,
        }
    }

    #[test]
    fn every_record_of_a_resumed_run_names_the_frame_it_resumed_from() {
        let _g = WRITER_SLOT.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        *writer_lock() = Some(writer_at(dir.path(), 12));
        write(Phase::Starting, None);
        let first = status::read(dir.path()).unwrap().unwrap();
        progress(Phase::Running, 14, 0.5);
        let running = status::read(dir.path()).unwrap().unwrap();
        terminal(Outcome::Finished);
        let ended = status::read(dir.path()).unwrap().unwrap();
        *writer_lock() = None;
        assert_eq!((first.frame, first.start_frame), (12, Some(12)));
        assert_eq!((running.frame, running.start_frame), (14, Some(12)));
        assert_eq!((ended.frame, ended.start_frame), (14, Some(12)));
        for rec in [&first, &running, &ended] {
            assert_eq!(rec.parent_launch_id, "parent");
        }
    }

    // A resume names the run whose record the session held, read before it
    // is scrubbed, or the one the server passed on after scrubbing it itself;
    // a run that starts at frame 0 keeps no frame of the session, and names
    // none, as does a resume with nothing to say.
    #[test]
    fn a_resume_names_the_run_it_resumed_from_and_a_fresh_start_none() {
        let rec = |id: &str| RunStatus {
            phase: Phase::Ended,
            frame: 9,
            sim_time: 0.0,
            resumable: true,
            outcome: Some(Outcome::Finished),
            seq: 3,
            pid: 1,
            launch_id: id.into(),
            start_frame: Some(0),
            parent_launch_id: String::new(),
        };
        let named = |id: &str| Parent::Named(id.into());
        assert_eq!(resumed_from(5, &Ok(Some(rec("aaaaaaaaaaaa"))), None), named("aaaaaaaaaaaa"));
        assert_eq!(resumed_from(5, &Ok(None), Some("bbbbbbbbbbbb".into())), named("bbbbbbbbbbbb"));
        assert_eq!(
            resumed_from(5, &Ok(Some(rec("aaaaaaaaaaaa"))), Some("bbbbbbbbbbbb".into())),
            named("aaaaaaaaaaaa")
        );
        assert_eq!(resumed_from(5, &Ok(None), None), Parent::None);
        assert_eq!(resumed_from(0, &Ok(Some(rec("aaaaaaaaaaaa"))), Some("bbbbbbbbbbbb".into())), Parent::None);
    }

    /// A status record that cannot be read: torn bytes in a session.
    fn torn_read() -> Result<Option<RunStatus>, ppf_cts_formats::FormatError> {
        let dir = tempfile::tempdir().unwrap();
        ppf_cts_disk::write(dir.path().join(files::STATUS_RECORD), b"\xa5torn").unwrap();
        let read = status::read(dir.path());
        assert!(read.is_err(), "the torn record was read: {read:?}");
        read
    }

    // A resume whose session holds a record that cannot be read: the parent
    // the server passed on when it gave one, and otherwise unknown, saying
    // why, and named as none. A fresh start names none whatever it finds.
    #[test]
    fn a_resume_over_an_unreadable_record_names_its_parent_unknown() {
        let torn = torn_read();
        assert_eq!(resumed_from(5, &torn, Some("bbbbbbbbbbbb".into())), Parent::Named("bbbbbbbbbbbb".into()));
        let unknown = resumed_from(5, &torn, None);
        assert!(matches!(&unknown, Parent::Unknown(why) if why.contains("cannot be read")), "{unknown:?}");
        assert_eq!(unknown.launch_id(), "");
        assert_eq!(resumed_from(0, &torn, None), Parent::None);
    }

    // A status write that fails is returned, not logged and passed over: the
    // caller stops the process on it.
    #[test]
    fn a_failed_status_write_is_an_error_not_a_log_line() {
        let _slot = WRITER_SLOT.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("no-such-output");
        *writer_lock() = Some(writer_at(&missing, 0));
        let progress = try_write_with(Phase::Running, None, || {});
        let terminal = try_write_with(Phase::Ended, Some(Outcome::Finished), || {});
        *writer_lock() = None;
        assert!(progress.is_err(), "a failed progress write was passed over");
        assert!(terminal.is_err(), "a failed terminal write was passed over");
    }

    #[test]
    fn a_run_starts_without_the_earlier_runs_intersection_records() {
        use ppf_cts_disk::PathExt as _;
        let dir = tempfile::tempdir().unwrap();
        let records = dir.path().join(files::INTERSECTION_RECORDS_JSON);
        ppf_cts_disk::write(&records, "[]").unwrap();
        ppf_cts_disk::write(dir.path().join(files::STATUS_RECORD), "x").unwrap();
        ppf_cts_disk::write(dir.path().join(files::HELD), "5").unwrap();
        ppf_cts_disk::write(dir.path().join(files::INPUTS_UPDATED), "").unwrap();
        ppf_cts_disk::write(dir.path().join(files::HOLD_AT_FRAME), "9").unwrap();
        scrub_earlier_run(dir.path()).unwrap();
        assert!(!dir.path().join(files::HELD).disk_exists());
        assert!(!dir.path().join(files::INPUTS_UPDATED).disk_exists());
        assert!(dir.path().join(files::HOLD_AT_FRAME).disk_exists(), "a request for this run was scrubbed");
        assert!(!records.disk_exists());
        assert!(!dir.path().join(files::STATUS_RECORD).disk_exists());
    }

    // A file of the earlier run that is not there needs nothing done; one
    // that cannot be removed (here a directory where the record goes) refuses
    // the start, naming it.
    #[test]
    fn a_scrub_that_cannot_remove_a_file_refuses_the_start() {
        let dir = tempfile::tempdir().unwrap();
        scrub_earlier_run(dir.path()).unwrap();
        ppf_cts_disk::create_dir_all(dir.path().join(files::STATUS_RECORD)).unwrap();
        let refused = scrub_earlier_run(dir.path()).unwrap_err();
        assert!(refused.contains(files::STATUS_RECORD) && refused.contains("could not be removed"), "{refused}");
    }

    /// The output directory of a session under `root`, made.
    fn session_output(root: &std::path::Path) -> std::path::PathBuf {
        let out = root.join("session").join("output");
        ppf_cts_disk::create_dir_all(&out).unwrap();
        out
    }

    fn running_record(id: &str) -> RunStatus {
        RunStatus {
            phase: Phase::Running,
            frame: 4,
            sim_time: 0.0,
            resumable: false,
            outcome: None,
            seq: 2,
            pid: 0,
            launch_id: id.into(),
            start_frame: Some(0),
            parent_launch_id: String::new(),
        }
    }

    /// The seal lock of the session whose output is `out`, taken as the
    /// server's seal takes it.
    fn seal_lock(out: &std::path::Path) -> std::fs::File {
        let f = ppf_cts_disk::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(out.parent().unwrap().join(SEAL_LOCK))
            .unwrap();
        f.lock().unwrap();
        f
    }

    // A seal of the server's is in flight: it holds the session's seal lock,
    // its check made over the dead run's record, and writes the crash a
    // moment later. The run starting meanwhile takes the session only after
    // the seal releases the lock, and then scrubs it: the seal is gone with
    // the dead run's record, and this run holds the liveness lock.
    #[test]
    fn a_run_starting_during_a_seal_waits_for_it_and_scrubs_it() {
        let dir = tempfile::tempdir().unwrap();
        let out = session_output(dir.path());
        let rec = running_record("dead00000000");
        status::write_progress(&out, &rec).unwrap();
        let held = seal_lock(&out);
        let (tx, rx) = std::sync::mpsc::channel();
        let o = out.clone();
        let seal = std::thread::spawn(move || {
            rx.recv().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            let sealed = RunStatus {
                phase: Phase::Ended,
                outcome: Some(Outcome::Crashed { sub_kind: CrashKind::UnknownAbrupt, detail: "sealed".into() }),
                ..rec
            };
            status::write_terminal(&o, &sealed).unwrap();
            drop(held);
        });
        tx.send(()).unwrap();
        let taken = take_session(&out, 0);
        seal.join().unwrap();
        assert!(taken.is_ok(), "the session was not taken: {:?}", taken.as_ref().err());
        let left = status::read(&out).unwrap();
        assert!(left.is_none(), "the seal landed after the scrub: the run starts over {left:?}");
        assert!(status::lock::is_held_by_other(&out).unwrap(), "the run does not hold the liveness lock");
    }

    // A live solver of the session holds its liveness lock (two runs of one
    // project): the run starting beside it is refused, saying so, and leaves
    // that run's session as it is.
    #[test]
    fn a_run_beside_a_live_solver_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let out = session_output(dir.path());
        status::write_progress(&out, &running_record("live00000000")).unwrap();
        let _live = status::lock::acquire(&out).unwrap();
        let refused = take_session(&out, 0).map(|_| ()).unwrap_err();
        assert!(refused.contains("another solver of this session is running"), "{refused}");
        let left = status::read(&out).unwrap().unwrap();
        assert_eq!(left.launch_id, "live00000000", "the live run's record was scrubbed");
    }

    // A lock that cannot be opened refuses the run: the session directory
    // missing (the seal lock), or the output directory (the liveness lock).
    #[test]
    fn a_lock_that_cannot_be_opened_refuses_the_run() {
        let dir = tempfile::tempdir().unwrap();
        let no_session = dir.path().join("gone").join("output");
        let refused = take_session(&no_session, 0).map(|_| ()).unwrap_err();
        assert!(refused.contains("seal lock") && refused.contains("could not be opened"), "{refused}");
        let no_output = dir.path().join("output");
        let refused = take_session(&no_output, 0).map(|_| ()).unwrap_err();
        assert!(refused.contains("liveness lock") && refused.contains("could not be taken"), "{refused}");
    }

    // With nothing holding the session, the run takes it, and the seal lock
    // is free again once it has.
    #[test]
    fn a_run_takes_a_free_session_and_releases_the_seal_lock() {
        let dir = tempfile::tempdir().unwrap();
        let out = session_output(dir.path());
        let taken = take_session(&out, 0);
        assert!(taken.is_ok(), "{:?}", taken.as_ref().err());
        assert!(status::lock::is_held_by_other(&out).unwrap());
        let seal = ppf_cts_disk::OpenOptions::new().read(true).write(true).open(dir.path().join("session").join(SEAL_LOCK)).unwrap();
        assert!(seal.try_lock().is_ok(), "the seal lock is still held");
    }

    #[test]
    fn a_fresh_run_names_frame_zero_as_its_start() {
        let _g = WRITER_SLOT.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        *writer_lock() = Some(writer_at(dir.path(), 0));
        progress(Phase::Running, 3, 0.1);
        let rec = status::read(dir.path()).unwrap().unwrap();
        *writer_lock() = None;
        assert_eq!((rec.frame, rec.start_frame), (3, Some(0)));
    }

    #[test]
    fn a_progress_write_landing_after_the_terminal_does_not_erase_it() {
        let _g = WRITER_SLOT.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        *writer_lock() = Some(Inner {
            output_dir: dir.path().to_path_buf(),
            pid: std::process::id(),
            launch_id: "test".into(),
            start_frame: 0,
            parent_launch_id: String::new(),
            frame: 3,
            sim_time: 0.0,
            resumable: false,
            seq: 0,
            terminal_written: false,
            terminal: None,
            _lock: None,
        });
        // main has built a progress record; before it reaches the disk, the
        // panic hook on another thread stamps the terminal.
        write_with(Phase::Running, None, || terminal(Outcome::Finished));
        let on_disk = status::read(dir.path()).unwrap().unwrap();
        *writer_lock() = None;
        assert!(on_disk.is_terminal(), "the progress write erased the terminal: {on_disk:?}");
        assert!(matches!(on_disk.outcome, Some(Outcome::Finished)));
    }

    #[test]
    fn init_failure_names_the_cause_the_backend_stamped() {
        let (kind, detail) = init_failure_outcome(
            ppf_cts_formats::status::error_code::INIT_INTERSECTION,
            Some("the scene is already self-intersecting at t=0".into()),
        );
        assert_eq!(kind, CrashKind::InitIntersection);
        assert_eq!(detail, "the scene is already self-intersecting at t=0");
    }

    #[test]
    fn init_failure_without_a_code_reports_unknown_not_intersection() {
        // The point of the branch: `initialize()` returns a bare false, and
        // exactly one path inside it stamps a code. A second failure mode
        // added later must report honestly rather than inheriting the label
        // of the path that does stamp one.
        let (kind, detail) = init_failure_outcome(0, None);
        assert_eq!(kind, CrashKind::UnknownAbrupt);
        assert!(detail.contains("without setting a cause"), "{detail}");
    }

    #[test]
    fn init_failure_with_a_code_but_no_detail_names_the_code() {
        let (kind, detail) =
            init_failure_outcome(ppf_cts_formats::status::error_code::OOM, None);
        assert_eq!(kind, CrashKind::Oom);
        assert!(detail.contains("fatal code 2"), "{detail}");
    }
}
