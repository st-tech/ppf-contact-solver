# File: frontend/tests/_build_worker_ends_with_server_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# The build worker runs in a process group of its own, so a server killed
# outright left it building into the project. The server now gives it a
# stdin pipe it holds and never writes: the worker ends when that pipe
# closes, which the system does when the server dies however it dies.
#
#   * spawned by a server (PPF_BUILD_SERVER_PIPE=1), the worker exits once
#     its stdin closes;
#   * a worker that finishes while its server is there exits as it would
#     have (the watch read through ``sys.stdin.buffer`` held its lock and
#     aborted the interpreter at shutdown: SIGABRT on every finished build);
#   * run without it (by hand, a test), its stdin is not watched.

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

try:
    from .. import build_worker as bw
except Exception as exc:  # pragma: no cover - environment-dependent
    pytest.skip(
        f"frontend / _ppf_cts_py not importable in this environment: {exc}",
        allow_module_level=True,
    )

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(bw.__file__))))

_WATCHED = (
    "import sys, time; sys.path.insert(0, sys.argv[1]); "
    "from frontend import build_worker as bw; bw._end_with_the_server(); "
    "print('watching', flush=True); time.sleep(60)"
)


_FINISHES = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from frontend import build_worker as bw; bw._end_with_the_server(); "
    "print('done', flush=True)"
)


def _spawn(env_value):
    env = {k: v for k, v in os.environ.items() if k != "PPF_BUILD_SERVER_PIPE"}
    if env_value is not None:
        env["PPF_BUILD_SERVER_PIPE"] = env_value
    child = subprocess.Popen(
        [sys.executable, "-c", _WATCHED, REPO],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    assert child.stdout.readline().strip() == b"watching"
    return child


def test_the_worker_ends_when_the_servers_pipe_closes():
    child = _spawn("1")
    child.stdin.close()
    assert child.wait(timeout=20) == 3


def test_a_worker_that_finishes_with_its_server_there_exits_cleanly():
    env = dict(os.environ, PPF_BUILD_SERVER_PIPE="1")
    child = subprocess.Popen(
        [sys.executable, "-c", _FINISHES, REPO],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=env)
    try:
        assert child.wait(timeout=20) == 0, child.stderr.read().decode()[-400:]
    finally:
        child.stdin.close()


def test_a_worker_not_spawned_by_a_server_does_not_watch():
    child = _spawn(None)
    try:
        child.stdin.close()
        time.sleep(1.0)
        assert child.poll() is None, "a worker run by hand ended with its stdin"
    finally:
        child.kill()
        child.wait(timeout=20)


# The watch's read raises (os.read on POSIX, the pipe poll on Windows).
_WATCH_FAILS = (
    "import os, sys, time; sys.path.insert(0, sys.argv[1]); "
    "from frontend import build_worker as bw\n"
    "def fail(*a):\n    raise OSError(5, 'injected')\n"
    "os.read = fail; bw._wait_for_pipe_to_break = fail\n"
    "bw._end_with_the_server(); time.sleep(60)"
)


def test_a_watch_that_fails_says_why():
    env = dict(os.environ, PPF_BUILD_SERVER_PIPE="1")
    child = subprocess.Popen(
        [sys.executable, "-c", _WATCH_FAILS, REPO],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=env)
    try:
        assert child.wait(timeout=20) == 3
        assert b"server pipe watch failed" in child.stderr.read()
    finally:
        child.stdin.close()
