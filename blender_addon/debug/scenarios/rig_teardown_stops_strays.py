# File: scenarios/rig_teardown_stops_strays.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Guard for the rig's own teardown: when a scenario ends, nothing it started
# outlives it.
#
# Background: the server launches a solver in a process group of its own, so
# that a server shutdown does not take a long run down with it. The rig stops
# a worker's server by signalling the SERVER's group, which never reached
# that solver: a scenario whose solve never ended left it running after the
# rig had finished, reparented to init, writing its log until the disk filled.
#
#   A. stray_under_worker_stopped: a launcher and its solver, detached the
#      way the server detaches them (own process group, parent gone) and
#      naming the worker's session on their command lines, are both gone
#      once run_one returns.
#   B. foreign_process_kept: the same pair under a sibling directory whose
#      name merely starts with the worker's is left running. The teardown
#      scopes by the worker's own directory, never by name.
#   C. stray_by_environment_stopped (Linux): a pair whose command lines name
#      a directory outside the worker, but which inherited an environment
#      naming the worker (as everything the worker's server or Blender starts
#      does), is gone too.
#   D. env_mention_alone_kept (Linux): a pair whose environment names the
#      worker only in a variable the rig does not set (OLDPWD, as a shell
#      someone opened in a kept worker directory exports) is left running.
#   E. failed_scan_printed: when the process listing fails (the PowerShell
#      query on Windows, ps where there is no /proc) by exiting non-zero,
#      timing out, or answering something unreadable, the teardown prints
#      the failure under the slot's label instead of stopping nothing in
#      silence. Run in a child process that stands in for the listing, so
#      both branches are checked on a POSIX host, the Windows one on Windows.
#
# On Windows the launcher is a command.bat run by cmd.exe, as the server runs
# it, and the server's tree kill reaches neither it nor its solver once the
# server has exited, so A is the Windows teardown's guard too.
#
# Server-only and fast: a nested run_one with its own server, and a stand-in
# for the solver (a Python loop) instead of a build.

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import types

from . import _runner as r

BACKENDS = ("real",)
PLATFORMS = ("linux", "darwin", "win32")

_NT = os.name == "nt"

_FIXTURE = "_rig_teardown_fixture"

# The stand-in solver: records its pid, then never ends on its own.
_LOOP = (
    "import os, sys, time\n"
    "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
    "while True:\n"
    "    time.sleep(0.2)\n"
)

# Spawns argv in a new process group and exits at once, so the child is
# reparented away from whoever asked, as the server's solver is once the
# server is gone.
_DETACH = (
    "import os, subprocess, sys\n"
    "p = subprocess.Popen(sys.argv[1:], start_new_session=os.name != 'nt',\n"
    "                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,\n"
    "                     stderr=subprocess.DEVNULL)\n"
    "print(p.pid)\n"
)


def _launch_detached(session: str, env=None) -> tuple[int, int]:
    """Start a launcher script and its never-ending solver under *session*.

    Returns (launcher pid, solver pid)."""
    os.makedirs(session, exist_ok=True)
    pid_file = os.path.join(session, "solver.pid")
    if _NT:
        loop = os.path.join(session, "solver.py")
        with open(loop, "w", encoding="utf-8") as f:
            f.write(_LOOP)
        launcher = os.path.join(session, "command.bat")
        with open(launcher, "w", encoding="utf-8") as f:
            f.write(f'@echo off\r\n"{sys.executable}" "{loop}" "{pid_file}" '
                    f'--path "{session}"\r\n')
        argv = ["cmd.exe", "/c", launcher]
    else:
        launcher = os.path.join(session, "command.sh")
        with open(launcher, "w", encoding="utf-8") as f:
            f.write(
                '#!/bin/sh\n'
                '"$1" -c "$2" "$3" --path "$4"\n'
            )
        argv = ["/bin/sh", launcher, sys.executable, _LOOP, pid_file, session]
    out = subprocess.run(
        [sys.executable, "-c", _DETACH, *argv],
        capture_output=True, text=True, timeout=10, check=True, env=env,
    )
    launcher_pid = int(out.stdout.strip())
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            with open(pid_file, encoding="utf-8") as f:
                text = f.read().strip()
            if text:
                return launcher_pid, int(text)
        except OSError:
            pass
        time.sleep(0.05)
    raise RuntimeError(f"stand-in solver under {session} never started")


def _alive(pid: int) -> bool:
    if _NT:
        # os.kill(pid, 0) would send CTRL_C_EVENT on Windows.
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return code.value == 259
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _gone_within(pids, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not any(_alive(p) for p in pids):
            return True
        time.sleep(0.05)
    return not any(_alive(p) for p in pids)


def _kill(pids) -> None:
    import signal
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM if _NT else signal.SIGKILL)
        except OSError:
            pass


# Drives the teardown of a worker directory with the process listing standing
# in for a failing one, per platform branch and failure, and prints what the
# teardown printed for each, as JSON.
_SCAN_FAILURE_CHILD = r"""
import contextlib, io, json, os, subprocess, sys
sys.path.insert(0, sys.argv[1])
import orchestrator as o

real_os = os

class _Path:
    def __getattr__(self, name):
        return getattr(real_os.path, name)

    @staticmethod
    def isdir(p):
        return False if p == "/proc/self" else real_os.path.isdir(p)

class _Os:
    def __init__(self, name):
        self.name = name
        self.path = _Path()

    def __getattr__(self, name):
        return getattr(real_os, name)

class _Sub:
    TimeoutExpired = subprocess.TimeoutExpired
    SubprocessError = subprocess.SubprocessError

    def __init__(self, mode):
        self.mode = mode

    def run(self, argv, **kw):
        if self.mode == "timeout":
            raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
        if self.mode == "exit":
            out, err, code = b"", b"Get-CimInstance : Access is denied.", 1
        else:
            out, err, code = b"<html>not a listing</html>", b"", 0
        if kw.get("text"):
            out, err = out.decode(), err.decode()
        return subprocess.CompletedProcess(argv, code, out, err)

shown = {}
# The POSIX branch needs POSIX signals and process groups, so a Windows host
# checks the Windows branch only.
for os_name in ("nt",) if real_os.name == "nt" else ("nt", "posix"):
    for mode in ("exit", "timeout", "unreadable"):
        o.os, o.subprocess = _Os(os_name), _Sub(mode)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                res = o._stop_processes_under(sys.argv[2])
                o._report_stopped("slot 00", *(res if isinstance(res, tuple) else (res,)))
        except Exception as exc:
            buf.write("raised " + type(exc).__name__ + ": " + str(exc))
        finally:
            o.os, o.subprocess = real_os, subprocess
        shown[os_name + "/" + mode] = buf.getvalue()
print(json.dumps(shown))
"""

# What each failure's printed line must carry, besides the slot's label.
_SCAN_FAILURE_NAMES = {
    "exit": "Access is denied",
    "timeout": "timed out",
    "unreadable": "not a listing",
}


def _failed_scan_check(workspace: str) -> dict:
    import orchestrator
    out = subprocess.run(
        [sys.executable, "-c", _SCAN_FAILURE_CHILD,
         os.path.dirname(os.path.abspath(orchestrator.__file__)), workspace],
        capture_output=True, text=True, timeout=60,
    )
    try:
        shown = json.loads(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ok": False, "details": {"stdout": out.stdout[-800:],
                                         "stderr": out.stderr[-800:]}}
    missing = {
        case: text for case, text in shown.items()
        if not (text.startswith("[orchestrator] slot 00:")
                and _SCAN_FAILURE_NAMES[case.split("/")[1]] in text)
    }
    return {"ok": len(shown) == (3 if _NT else 6) and not missing,
            "details": {"not_printed": missing, "shown": shown}}


def run(ctx: r.ScenarioContext) -> dict:
    import orchestrator
    import scenarios as registry

    started: dict[str, tuple[int, int]] = {}

    def fixture_run(inner: r.ScenarioContext) -> dict:
        started["stray"] = _launch_detached(
            os.path.join(inner.project_root, "session"))
        if sys.platform.startswith("linux"):
            started["by_env"] = _launch_detached(
                os.path.join(ctx.workspace, "elsewhere", "session"),
                env=dict(os.environ,
                         TMPDIR=os.path.join(inner.workspace, "tmp")),
            )
            started["env_mention"] = _launch_detached(
                os.path.join(ctx.workspace, "viewer", "session"),
                env=dict(os.environ,
                         OLDPWD=os.path.join(inner.workspace, "tmp")),
            )
        return r.passed()

    fixture = types.ModuleType(_FIXTURE)
    fixture.BACKENDS = BACKENDS
    fixture.run = fixture_run

    inner_run_root = os.path.join(ctx.workspace, "nested")
    os.makedirs(inner_run_root, exist_ok=True)
    decoy = _launch_detached(
        os.path.join(inner_run_root, "worker-00-other", "session"))
    registry.REGISTRY[_FIXTURE] = fixture
    try:
        inner = orchestrator.run_one(
            _FIXTURE, slot=0, run_root=inner_run_root, backend=ctx.backend,
            timeout=30.0,
        )
        stray = started.get("stray", ())
        checks = {
            "A_stray_under_worker_stopped": {
                "ok": inner.status == "pass" and bool(stray)
                and _gone_within(stray, 1.0),
                "details": {
                    "inner_status": inner.status,
                    "inner_violations": inner.violations[:3],
                    "alive": [p for p in stray if _alive(p)],
                },
            },
            "B_foreign_process_kept": {
                "ok": all(_alive(p) for p in decoy),
                "details": {"alive": [p for p in decoy if _alive(p)]},
            },
        }
        if sys.platform.startswith("linux"):
            by_env = started.get("by_env", ())
            checks["C_stray_by_environment_stopped"] = {
                "ok": bool(by_env) and _gone_within(by_env, 1.0),
                "details": {"alive": [p for p in by_env if _alive(p)]},
            }
            mention = started.get("env_mention", ())
            checks["D_env_mention_alone_kept"] = {
                "ok": bool(mention) and all(_alive(p) for p in mention),
                "details": {"alive": [p for p in mention if _alive(p)]},
            }
        checks["E_failed_scan_printed"] = _failed_scan_check(
            os.path.join(ctx.workspace, "scan"))
    finally:
        registry.REGISTRY.pop(_FIXTURE, None)
        _kill([p for pair in started.values() for p in pair] + list(decoy))
    return r.report_named_checks(checks)
