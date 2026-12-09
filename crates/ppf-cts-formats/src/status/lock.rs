// File: crates/ppf-cts-formats/src/status/lock.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Kernel-released liveness lock and PID-scoped liveness probe, the two
//! primitives behind the "crash by absence" verdict.
//!
//! The solver host advisory-locks `status.lock` for its whole lifetime.
//! The OS releases an advisory lock on ANY process death, including
//! `SIGKILL` and a segfault, with zero cooperation from the dying
//! process. So a FREE lock plus a DEAD owning PID plus NO terminal
//! outcome on disk is, by construction, an abrupt crash.
//!
//! Two primitives, never one signal alone:
//!   * [`is_held_by_other`]: is the lock currently held (by a live
//!     process)? Uses a non-blocking exclusive lock attempt on a fresh
//!     handle; advisory locks conflict across independent opens even
//!     within one process, so the server (a separate process from the
//!     solver) sees a live solver's lock as held.
//!   * [`pid_alive`]: is THIS specific PID alive? Always keyed off
//!     `RunStatus.pid`, never the global process-name scan, so a second
//!     unrelated solver (two checkouts of this project running side by
//!     side, for instance) cannot suppress one project's crash detection.
//!
//! The verdict gates on BOTH agreeing.

use std::fs::File;
use std::path::Path;

use crate::files;

/// An acquired liveness lock. Held by value for the solver host's whole
/// lifetime; dropping it (or the process dying) releases the advisory
/// lock. The inner handle is intentionally unused after construction.
#[derive(Debug)]
pub struct Lock {
    _file: File,
}

// Closing a handle releases a `flock` only once every duplicate of it is
// closed, and a process being started from another thread holds a duplicate
// until its exec. The release is therefore explicit, so the lock is free when
// the drop returns.
#[cfg(unix)]
impl Drop for Lock {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        // Safety: the fd is owned by `_file`, which is closed after this.
        unsafe { libc::flock(self._file.as_raw_fd(), libc::LOCK_UN) };
    }
}

// ---------------------------------------------------------------------------
// Unix: flock(LOCK_EX | LOCK_NB), FD_CLOEXEC, kill(pid, 0).
// ---------------------------------------------------------------------------
#[cfg(unix)]
mod sys {
    use super::*;
    use std::os::unix::io::AsRawFd;

    /// Acquire the exclusive lock, creating `status.lock` if needed. The
    /// fd is marked `FD_CLOEXEC` so the lock never leaks to a forked or
    /// exec'd child (which would keep it "held" after the host dies).
    /// Fails if another live process already holds it.
    pub fn acquire(output_dir: &Path) -> std::io::Result<Lock> {
        let path = output_dir.join(files::STATUS_LOCK);
        let file = ppf_cts_disk::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        let fd = file.as_raw_fd();
        // Safety: fd is owned by `file` and valid for these calls.
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFD);
            if flags < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) != 0 {
                return Err(std::io::Error::last_os_error());
            }
        }
        Ok(Lock { _file: file })
    }

    /// Whether the lock is currently held by some (live) process. A missing
    /// lock file means nobody holds it (no solver of the session has reached
    /// init). A lock file that cannot be opened, or a lock attempt that fails
    /// for another reason than the lock being held, is an error: the answer
    /// is not known, and a caller must not read it as "free".
    pub fn is_held_by_other(output_dir: &Path) -> std::io::Result<bool> {
        let path = output_dir.join(files::STATUS_LOCK);
        let file = match ppf_cts_disk::OpenOptions::new().read(true).write(true).open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e),
        };
        let fd = file.as_raw_fd();
        // Safety: fd is owned by `file` for the duration of these calls.
        unsafe {
            if libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) == 0 {
                // We acquired it, so nobody held it. Release immediately;
                // closing `file` would release it anyway.
                libc::flock(fd, libc::LOCK_UN);
                Ok(false)
            } else {
                // EWOULDBLOCK (== EAGAIN) means a live process holds it.
                let e = std::io::Error::last_os_error();
                match e.raw_os_error() {
                    Some(libc::EWOULDBLOCK) => Ok(true),
                    _ => Err(e),
                }
            }
        }
    }

    /// True iff `pid` names a live process. `kill(pid, 0)` returns 0 when
    /// the process exists and is signalable, `EPERM` when it exists but
    /// is not ours, and `ESRCH` when no such process exists.
    pub fn pid_alive(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        if unsafe { libc::kill(pid as libc::pid_t, 0) } == 0 {
            return true;
        }
        !matches!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        )
    }
}

// ---------------------------------------------------------------------------
// Windows: LockFileEx(EXCLUSIVE | FAIL_IMMEDIATELY), OpenProcess +
// GetExitCodeProcess. std::fs::File handles are non-inheritable by
// default on Windows, so there is no FD_CLOEXEC analogue to set.
//
// NOTE: this path compiles only on Windows, so a build on any other host
// never type-checks it.
// ---------------------------------------------------------------------------
#[cfg(windows)]
mod sys {
    use super::*;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE};
    use windows_sys::Win32::Storage::FileSystem::{LockFileEx, UnlockFileEx};
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;

    // Defined locally to keep the windows-sys import surface minimal and
    // version-stable. Values are fixed by the Win32 ABI.
    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x0000_0001;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;
    const ERROR_LOCK_VIOLATION: u32 = 33;
    const ERROR_INVALID_PARAMETER: u32 = 87;
    const STILL_ACTIVE: u32 = 259;

    fn try_lock(handle: HANDLE) -> bool {
        let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
        unsafe {
            LockFileEx(
                handle,
                LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                0,
                1,
                0,
                &mut ov,
            ) != 0
        }
    }

    fn release(handle: HANDLE) {
        let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
        unsafe {
            UnlockFileEx(handle, 0, 1, 0, &mut ov);
        }
    }

    pub fn acquire(output_dir: &Path) -> std::io::Result<Lock> {
        let path = output_dir.join(files::STATUS_LOCK);
        let file = ppf_cts_disk::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        let handle = file.as_raw_handle() as HANDLE;
        if !try_lock(handle) {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Lock { _file: file })
    }

    pub fn is_held_by_other(output_dir: &Path) -> std::io::Result<bool> {
        let path = output_dir.join(files::STATUS_LOCK);
        let file = match ppf_cts_disk::OpenOptions::new().read(true).write(true).open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e),
        };
        let handle = file.as_raw_handle() as HANDLE;
        if try_lock(handle) {
            release(handle);
            Ok(false)
        } else {
            let code = unsafe { GetLastError() };
            if code == ERROR_LOCK_VIOLATION {
                Ok(true)
            } else {
                Err(std::io::Error::from_raw_os_error(code as i32))
            }
        }
    }

    pub fn pid_alive(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                // ERROR_INVALID_PARAMETER => no such pid; any other error
                // (e.g. access denied) means the process exists.
                return GetLastError() != ERROR_INVALID_PARAMETER;
            }
            let mut code: u32 = 0;
            let ok = GetExitCodeProcess(h, &mut code) != 0;
            CloseHandle(h);
            ok && code == STILL_ACTIVE
        }
    }
}

pub use sys::{acquire, is_held_by_other, pid_alive};

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn no_lock_file_means_not_held() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!is_held_by_other(dir.path()).unwrap(), "no lock file -> not held");
    }

    #[test]
    fn exclusive_while_held_then_reacquire_after_drop() {
        let dir = tempfile::tempdir().unwrap();
        let lock = acquire(dir.path()).unwrap();
        assert!(
            is_held_by_other(dir.path()).unwrap(),
            "a held lock is visible to a separate open"
        );
        assert!(
            acquire(dir.path()).is_err(),
            "exclusive lock blocks a second acquire while held"
        );
        drop(lock);
        drop(acquire(dir.path()).expect("lock is released on drop"));
    }

    // `try_clone` makes the duplicate a process being started holds.
    #[test]
    fn a_dropped_lock_is_free_while_a_duplicate_of_its_handle_is_open() {
        let dir = tempfile::tempdir().unwrap();
        let lock = acquire(dir.path()).unwrap();
        let duplicate = lock._file.try_clone().unwrap();
        assert!(is_held_by_other(dir.path()).unwrap());
        drop(lock);
        assert!(!is_held_by_other(dir.path()).unwrap(), "the duplicate kept the lock");
        drop(acquire(dir.path()).expect("the duplicate kept the lock"));
        drop(duplicate);
    }

    /// A lock file that cannot be opened is an error, not "free".
    #[test]
    fn an_unopenable_lock_file_is_an_error_not_free() {
        let dir = tempfile::tempdir().unwrap();
        ppf_cts_disk::create_dir_all(dir.path().join(files::STATUS_LOCK)).unwrap();
        assert!(is_held_by_other(dir.path()).is_err());
    }

    #[test]
    fn pid_alive_self_true_zero_false() {
        assert!(pid_alive(std::process::id()));
        assert!(!pid_alive(0));
    }

    #[test]
    fn pid_alive_false_for_reaped_child() {
        // Spawn and reap a child, then its PID is dead (modulo the
        // negligible reuse race a unit test can tolerate).
        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn /usr/bin/true");
        let pid = child.id();
        child.wait().unwrap();
        assert!(!pid_alive(pid));
    }
}
