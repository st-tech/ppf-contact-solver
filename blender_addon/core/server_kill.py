# File: server_kill.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Ending a ppf-cts-server process, with or without a live backend.
#
# Two kills live here, one per place a server can run:
#
# - ``kill_local_server`` ends whatever listens on a loopback port of THIS
#   machine. It is what the local, Windows Native and macOS Native backends
#   run from ``stop_server``, and what the Force Terminate Process button runs while the
#   add-on is NOT connected: a native Connect is refused while a server from
#   an earlier session still holds the port, and in that state there is no
#   backend to ask, only the port.
# - ``kill_remote_server`` ends the server on a host reached through a
#   backend's ``exec_command`` (SSH, Docker, Docker over SSH). It needs a live
#   transport, so it runs only while connected.
#
# Both return a ``KillReport`` rather than raising: the caller is a button
# whose whole job is recovery, so a failure to kill has to be read as a
# reason in the report, never as a traceback in the UI.

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass

# The server binary's name, which is unique to this project. Both kills below
# match it with ``-f``, against the whole command line, and the remote one
# then compares each candidate against ``ps -o comm=``. That comparison is
# what the length matters for: Linux truncates ``comm`` to 15 characters, and
# this name is 14, so it survives intact and the comparison is exact rather
# than a prefix. macOS reports a full path there instead, which is why the
# comparison is written as a substring match at both ends.
SERVER_PROCESS_NAME = "ppf-cts-server"

# How long a SIGTERM is given to close the listen socket before SIGKILL. The
# server passes a cancel to an in-flight build worker on its own shutdown
# path, which is why the first signal is the polite one.
_TERM_GRACE_S = 2.0

# Subprocess bound for every tool call here (lsof, netstat, pkill), and how
# long a Windows kill waits for the processes to end.
# All of them answer in well under a second; the bound exists so a hung tool
# cannot hang the button.
_TOOL_TIMEOUT_S = 10.0


# The code page Windows console tools write in when their output is a pipe.
# netstat prints localized text (a French netstat says "ÉCOUTE") in the
# console's OEM code page, never in UTF-8, and Blender reads text as UTF-8:
# decoded as that, the first such byte raised UnicodeDecodeError out of a kill
# that is meant never to raise. "oem" is the codec Python names for that code
# page on Windows. A console switched to another code page (chcp) can still
# hand it bytes that code page does not hold; those are replaced: everything
# parsed out of this output (addresses, ports, pids) is ASCII.
CONSOLE_CODEC = "oem"

# No console window for the tool: Blender has no console of its own on Windows,
# so each netstat would flash a new one over it. Spelled out here
# rather than imported from child_process.py because this file is also loaded
# on its own, outside the add-on's package.
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _run_console_tool(args: list) -> subprocess.CompletedProcess:
    """Run a Windows console tool and read its output in the console's code page."""
    return subprocess.run(
        args, capture_output=True, encoding=CONSOLE_CODEC, errors="replace",
        timeout=_TOOL_TIMEOUT_S, check=False, creationflags=NO_WINDOW,
    )


@dataclass(frozen=True)
class KillReport:
    """What a kill found and did.

    ``where`` names the machine or container the kill ran on, ``killed`` the
    pids it signaled, ``survivors`` the pids still present after the forced
    pass, and ``error`` the reason nothing could be attempted (a tool missing,
    a transport failure). ``checked`` is False exactly when ``error`` says the
    port could not even be inspected, which separates "nothing was listening"
    from "could not tell".
    """

    where: str
    port: int
    killed: tuple[int, ...] = ()
    survivors: tuple[int, ...] = ()
    error: str = ""
    checked: bool = True

    @property
    def nothing_found(self) -> bool:
        return self.checked and not self.killed and not self.survivors

    def describe(self) -> str:
        """One sentence for the artist, naming pid and port."""
        if not self.checked:
            return (
                f"Could not inspect port {self.port} on {self.where}: "
                f"{self.error}"
            )
        if self.nothing_found:
            return f"No ppf-cts-server was listening on port {self.port} on {self.where}."
        pids = ", ".join(str(p) for p in self.killed)
        text = f"Killed pid {pids} (port {self.port} on {self.where})."
        if self.survivors:
            left = ", ".join(str(p) for p in self.survivors)
            text += f" Still running: pid {left}."
        if self.error:
            text += f" {self.error}"
        return text


# ---------------------------------------------------------------------------
# This machine
# ---------------------------------------------------------------------------

def _windows_process_tree(root: int) -> list[int]:
    """*root* and every process started from it, parents before children.

    Read from a process snapshot, as ``taskkill /T`` reads it. A process
    records only its parent's pid, which Windows reuses, so a "child" created
    before its parent is another process's and is left out.
    """
    import collections
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG), ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    k32 = _kernel32()
    snapshot = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if snapshot == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    children = collections.defaultdict(list)
    try:
        entry = Entry()
        entry.dwSize = ctypes.sizeof(entry)
        more = k32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            children[entry.th32ParentProcessID].append(entry.th32ProcessID)
            more = k32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snapshot)

    tree = [root]
    for parent in tree:  # grows as it is read
        born = _windows_creation_time(parent)
        for child in children[parent]:
            if child in tree:
                continue
            child_born = _windows_creation_time(child)
            if born is not None and child_born is not None and child_born >= born:
                tree.append(child)
    return tree


def _kernel32():
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.OpenProcess.restype = wintypes.HANDLE
    for name in ("Process32FirstW", "Process32NextW"):
        getattr(k32, name).argtypes = (wintypes.HANDLE, ctypes.c_void_p)
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.c_void_p,) * 4
    return k32


# What OpenProcess answers for a pid no process has.
_NO_SUCH_PROCESS = 87  # ERROR_INVALID_PARAMETER


def _windows_creation_time(pid: int) -> int | None:
    """When *pid* was started, or ``None`` when no process has that pid.

    Raises OSError for a process that is there and cannot be asked.
    """
    import ctypes
    from ctypes import wintypes

    k32 = _kernel32()
    handle = k32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
    if not handle:
        code = ctypes.get_last_error()
        if code == _NO_SUCH_PROCESS:
            return None
        raise ctypes.WinError(code)
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
    finally:
        k32.CloseHandle(handle)


def _windows_kill_tree(pid: int) -> list[str]:
    """End *pid* and what it started; the reasons for what could not be ended.

    Done with the Win32 calls rather than ``taskkill /F /T``, which took over
    10 s on a loaded machine (12 busy loops on 8 CPUs), past the bound here,
    while the Force Terminate button waited for it. These take milliseconds.
    """
    import ctypes

    k32 = _kernel32()
    errors: list[str] = []
    handles = []
    try:
        # Every process is opened before any is ended, so that a pid cannot
        # pass to another process between the snapshot and its kill.
        for member in _windows_process_tree(pid):
            # TERMINATE | SYNCHRONIZE
            handle = k32.OpenProcess(0x0001 | 0x00100000, False, member)
            if handle:
                handles.append((member, handle))
                continue
            code = ctypes.get_last_error()
            # A child that ended since the snapshot needs no kill.
            if member == pid or code != _NO_SUCH_PROCESS:
                errors.append(f"kill pid {member}: {ctypes.FormatError(code)}")
        for member, handle in handles:
            if not k32.TerminateProcess(handle, 1):
                code = ctypes.get_last_error()
                # A process that has ended answers "access denied".
                if k32.WaitForSingleObject(handle, 0) != 0:
                    errors.append(f"kill pid {member}: {ctypes.FormatError(code)}")
        deadline = time.monotonic() + _TOOL_TIMEOUT_S
        for member, handle in handles:
            left = max(0.0, deadline - time.monotonic())
            if k32.WaitForSingleObject(handle, int(left * 1000)) != 0:
                errors.append(f"kill pid {member}: it has not ended")
    finally:
        for _, handle in handles:
            k32.CloseHandle(handle)
    return errors


def find_local_listener_pids(port: int) -> list[int]:
    """The pids of every process LISTENING on loopback *port*, or ``[]``.

    ``netstat -ano`` on Windows, ``lsof -ti tcp:N`` elsewhere; both ship
    with the OS. A missing tool or a parse failure raises ``OSError`` so the
    caller can report that the port could not be inspected, which is a
    different answer from "nobody is listening".
    """
    if os.name == "nt":
        r = _run_console_tool(["netstat", "-ano", "-p", "TCP"])
        if r.returncode != 0:
            raise OSError(f"netstat exited {r.returncode}")
        suffix = f":{port}"
        pids: list[int] = []
        for line in r.stdout.splitlines():
            parts = line.split()
            # The state column is translated on a localized Windows, so a
            # listener is told by its foreign address, which has no port yet.
            if len(parts) >= 5 and (
                parts[3].upper() == "LISTENING" or parts[2].endswith(":0")
            ):
                if parts[1].endswith(suffix):
                    try:
                        pid = int(parts[4])
                    except ValueError:
                        continue
                    if pid not in pids:
                        pids.append(pid)
        return pids
    r = subprocess.run(
        ["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"],
        capture_output=True, encoding="utf-8", timeout=_TOOL_TIMEOUT_S,
        creationflags=NO_WINDOW,
    )
    # lsof exits 1 when nothing matches, which is an answer, not a failure.
    if r.returncode not in (0, 1):
        raise OSError(f"lsof exited {r.returncode}: {r.stderr.strip()}")
    pids = []
    for tok in r.stdout.split():
        try:
            pids.append(int(tok))
        except ValueError:
            continue
    return pids


def _wait_port_free(port: int, deadline: float) -> list[int]:
    """Poll the port until no listener is left or *deadline* passes; return
    the listeners still present."""
    while True:
        # An inspection that fails raises: read as "nobody left", a kill
        # that could not look would have been reported as clean.
        left = find_local_listener_pids(port)
        if not left or time.monotonic() >= deadline:
            return left
        time.sleep(0.1)


# Credit: Revln9 reported and traced a Windows connect failure in the local
# server kill path (GitHub issue #10).
def kill_local_server(port: int) -> KillReport:
    """End whatever listens on loopback *port* of this machine, and any
    ``ppf-cts-server`` launched for that port.

    POSIX: SIGTERM every listener, wait ``_TERM_GRACE_S`` for the socket to
    close, SIGKILL what remains, then sweep a detached wrapper by command
    line. THE SWEEP CARRIES THE PORT: the rig runs one server per worker
    slot, each on its own port, and a name-wide kill would end another
    worker's solve mid-flight (``bl_server_stop_is_real`` states that
    invariant).

    Windows: every listener is terminated with its whole process tree
    (``_windows_kill_tree``), so the solver child a server spawned goes with
    it. THERE IS NO IMAGE-NAME SWEEP ON WINDOWS
    EITHER: the rig runs its Windows workers in parallel, one server each on
    its own port, and ``taskkill /F /IM ppf-cts-server.exe`` would end every
    one of them. The listener walk names the pid, which is what the sweep
    existed to do without. A socket inherited by a solver child whose parent
    is already gone (see ``WinNativeBackend.disconnect``) shows in
    ``netstat`` under the dead parent's pid; that kill fails and the pid is
    reported as a survivor rather than hidden.

    Never raises; a tool that is missing or fails is the report's ``error``.
    """
    where = "this machine"
    try:
        pids = find_local_listener_pids(port)
    except (OSError, subprocess.SubprocessError) as exc:
        return KillReport(where, port, error=str(exc), checked=False)

    errors: list[str] = []
    if os.name == "nt":
        for pid in pids:
            try:
                errors.extend(_windows_kill_tree(pid))
            except OSError as exc:
                errors.append(f"kill pid {pid}: {exc}")
    else:
        import signal

        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                continue
            except OSError as exc:
                errors.append(f"kill pid {pid}: {exc}")
        try:
            left = _wait_port_free(port, time.monotonic() + _TERM_GRACE_S) if pids else []
        except (OSError, subprocess.SubprocessError) as exc:
            return KillReport(
                where, port, killed=tuple(pids),
                error="; ".join(errors + [f"could not look at the port after the kill: {exc}"]),
                checked=False)
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                continue
            except OSError as exc:
                errors.append(f"kill -9 pid {pid}: {exc}")
        # A detached wrapper (``bash -c "...; ppf-cts-server --port N"``)
        # holds no socket, so the listener walk cannot see it.
        try:
            subprocess.run(
                ["pkill", "-f", f"{SERVER_PROCESS_NAME} .*--port {port}([^0-9]|$)"],
                capture_output=True, timeout=_TOOL_TIMEOUT_S, check=False,
                creationflags=NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"pkill: {exc}")

    try:
        survivors = _wait_port_free(port, time.monotonic() + 1.0) if pids else []
    except (OSError, subprocess.SubprocessError) as exc:
        return KillReport(
            where, port, killed=tuple(pids),
            error="; ".join(errors + [f"could not look at the port after the kill: {exc}"]),
            checked=False)
    return KillReport(
        where, port,
        killed=tuple(pids),
        survivors=tuple(survivors),
        error="; ".join(errors),
    )


# ---------------------------------------------------------------------------
# A host reached through a backend
# ---------------------------------------------------------------------------

# Runs as ``/bin/sh -c`` on the solver host or inside the container. It
# prints two lines the caller parses: the pids it signaled and the pids
# still present after the forced pass.
#
# THE KILL CARRIES THE PORT, as the local sweep does. A name-wide
# ``pkill -x ppf-cts-server`` ends every server on the host, and a solver
# host is not always one person's: on a shared machine it takes down other
# people's runs, and a name-wide pass run as a test has done exactly that,
# ending a server a different session was using.
# The add-on launches the remote server as ``ppf-cts-server ... --port N``
# (``effect_runner._do_launch_server``), so the command line names the port.
#
# TWO FILTERS, AND THE SECOND IS WHAT MAKES ``-f`` SAFE. ``pgrep -f`` matches
# whole COMMAND LINES, so its candidates include any process that merely
# MENTIONS the server and the port: an editor holding the command, another
# ssh carrying it, the shell running this very script. ``pkill -f`` matches
# the same way, so it carries the same trap. Every candidate is therefore
# checked against ``ps -o comm=``, its process NAME, which none of them
# passes: a shell is named ``sh``.
#
# The issuing shell additionally happens not to match the pattern at all,
# because the port reaches the pattern as ``$PORT`` and is expanded inside
# the shell rather than written into its argv. Do not let that remove the
# name check: it is an accident of this spelling, and it says nothing about
# the other mentions above.
#
# A server started by hand WITHOUT ``--port`` on its command line is not
# matched. That is a deliberate miss: reporting nothing found and leaving it
# running is recoverable, and killing the wrong process is not.
def _remote_kill_script(port: int) -> str:
    name = SERVER_PROCESS_NAME
    return (
        f"PORT={int(port)}; PIDS=''; "
        # The trailing group bounds the number, so port 909 does not match a
        # server on 9090.
        f'for p in $(pgrep -f "{name}.*--port $PORT([^0-9]|$)" 2>/dev/null); do '
        f'case "$(ps -o comm= -p $p 2>/dev/null)" in *{name}*) PIDS="$PIDS $p";; esac; '
        "done; "
        'echo "KILLED $PIDS"; '
        '[ -n "$PIDS" ] && kill $PIDS 2>/dev/null; '
        "for i in 1 2 3 4 5; do LEFT=''; "
        'for p in $PIDS; do kill -0 $p 2>/dev/null && LEFT="$LEFT $p"; done; '
        '[ -z "$LEFT" ] && break; sleep 1; done; '
        '[ -n "$LEFT" ] && kill -9 $LEFT 2>/dev/null; '
        "sleep 1; LEFT=''; "
        'for p in $PIDS; do kill -0 $p 2>/dev/null && LEFT="$LEFT $p"; done; '
        'echo "LEFT $LEFT"; true'
    )


def _parse_pid_line(lines: list[str], tag: str) -> tuple[int, ...]:
    for line in lines:
        if line.startswith(tag + " ") or line == tag:
            out = []
            for tok in line[len(tag):].split():
                try:
                    out.append(int(tok))
                except ValueError:
                    continue
            return tuple(out)
    return ()


def kill_remote_server(exec_command, *, where: str, port: int) -> KillReport:
    """End the ``ppf-cts-server`` serving *port* on the host *exec_command*
    reaches.

    *exec_command* is a backend's ``exec_command`` (SSH runs it on the host
    or inside the container, Docker inside the container). The kill is
    scoped to *port*, not to the process name, for the reason
    ``_remote_kill_script`` records: a solver host can be shared, and a
    name-wide pass ends other people's runs. *where* labels the report.

    Never raises. A transport failure, or a host without ``pgrep`` or
    ``ps``, is the report's ``error`` with ``checked=False``.
    """
    try:
        result = exec_command(_remote_kill_script(port), shell=True)
    except Exception as exc:  # noqa: BLE001 - the report is the channel
        return KillReport(where, port, error=str(exc), checked=False)
    stdout = list(result.get("stdout") or [])
    stderr = list(result.get("stderr") or [])
    if result.get("exit_code") != 0 or not any(
        line.startswith("KILLED") for line in stdout
    ):
        detail = " ".join(stderr).strip() or " ".join(stdout).strip()
        return KillReport(
            where, port,
            error=f"kill command failed (exit {result.get('exit_code')}): "
                  f"{detail or 'no output'}",
            checked=False,
        )
    return KillReport(
        where, port,
        killed=_parse_pid_line(stdout, "KILLED"),
        survivors=_parse_pid_line(stdout, "LEFT"),
        error=" ".join(stderr).strip(),
    )
