# File: addon_host_tests/_remote_foreign_server_refused_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A server of another build on an SSH or Docker solver host is not taken for
# the connection's server: not by the status poll (which is also what follows
# Connect), and not by Start Server. The same build is accepted, however its
# directory is spelled.
#
# The solver host is this machine: the backends' exec_command is run by the
# local shell over real build directories.

from __future__ import annotations

import subprocess

import pytest

from conftest import load_addon_module

# The comparison of two paths is made by the solver host's POSIX shell.
pytestmark = pytest.mark.skipif(
    __import__("os").name == "nt", reason="the solver host is a POSIX shell")


@pytest.fixture(scope="module")
def mods():
    return {name: load_addon_module(f"core.{name}") for name in (
        "state", "effect_runner", "backends", "remote_builds", "protocol")}


@pytest.fixture
def host(mods, tmp_path):
    """A solver root holding a CUDA-less GPU build and a CPU build, listed as
    Connect lists it."""
    root = tmp_path / "solver root"
    for sub, marker in (("target/release", "cuda"), ("target/cpu/release", "cpu")):
        (root / sub).mkdir(parents=True)
        (root / sub / "ppf-cts-server").write_text("")
        (root / sub / ".ppf-backend").write_text(marker)
    link = tmp_path / "link"
    link.symlink_to(root)
    remote_builds = mods["remote_builds"]
    listed = subprocess.run(
        ["/bin/sh", "-c", remote_builds.probe_command(str(link))],
        capture_output=True, text=True, check=True)
    remote_builds.load_builds(listed.stdout.splitlines(), str(link))
    yield root, link
    remote_builds.forget_builds()


def make(mods, kind, directory, device, answer_dir):
    backends = mods["backends"]
    base = getattr(backends, kind)
    version = mods["protocol"].PROTOCOL_VERSION

    class Host(base):
        commands = []

        def is_alive(self):
            return True

        def query(self, request, project, chunk):
            return {"status": "ok", "protocol_version": version,
                    "solver_target_dir": str(answer_dir)}, True

        def exec_command(self, command, *, shell=False, cwd=None, timeout=None):
            self.commands.append(command)
            run = subprocess.run(["/bin/sh", "-c", command],
                                 capture_output=True, text=True)
            return {"exit_code": run.returncode,
                    "stdout": run.stdout.splitlines(),
                    "stderr": run.stderr.splitlines()}

    return Host(None, str(directory), 9090, device=device)


@pytest.mark.parametrize("kind", ["SSHBackend", "DockerBackend"])
@pytest.mark.parametrize("device, answering, refused", [
    ("GPU", "target", False),
    ("CPU", "target/cpu", False),
    ("CPU", "target", True),
    ("GPU", "target/cpu", True),
    ("GPU", "", True),
])
def test_the_poll_judges_a_remote_server_by_its_build(
        mods, host, kind, device, answering, refused):
    root, link = host
    # The connection spells the root through a link, the server reports the
    # physical directory.
    answer = root / answering if answering else ""
    backend = make(mods, kind, link, device, answer)
    state = mods["state"]

    class Engine:
        def __init__(self):
            self.state = state.AppState(
                phase=state.Phase.ONLINE, server=state.Server.UNKNOWN,
                remote_root="/r")
            self.sent = []

        def dispatch(self, event):
            self.sent.append(event)

    engine = Engine()
    runner = mods["effect_runner"].EffectRunner(engine)
    runner.stop()
    runner._backend = backend
    runner._project_name = "p"
    runner._do_query({})
    names = [type(e).__name__ for e in engine.sent]
    if refused:
        assert names == ["ServerLost", "ErrorOccurred"]
        assert "Compute Device is set to " + device in engine.sent[1].error
    else:
        assert names == ["ServerPolled"]


def test_nothing_to_compare_is_not_refused(mods, host):
    root, _link = host
    backend = make(mods, "SSHBackend", root, "CPU", root / "target")
    version = mods["protocol"].PROTOCOL_VERSION
    answer = {"protocol_version": "0", "solver_target_dir": "/elsewhere"}
    assert backend.other_build_refusal(answer) == ""
    mods["remote_builds"].forget_builds()
    answer["protocol_version"] = version
    assert backend.other_build_refusal(answer) == ""


@pytest.mark.parametrize("kind", ["SSHBackend", "DockerBackend"])
@pytest.mark.parametrize("answering, refused", [
    ("target/cpu", False),
    ("target", True),
])
def test_start_server_judges_the_server_already_there(
        mods, host, kind, answering, refused):
    root, link = host
    backend = make(mods, kind, link, "GPU", root / answering)
    state = mods["state"]

    class Engine:
        def __init__(self):
            self.state = state.AppState(
                phase=state.Phase.ONLINE, server=state.Server.UNKNOWN,
                remote_root="/r")
            self.sent = []

        def dispatch(self, event):
            self.sent.append(event)

    engine = Engine()
    runner = mods["effect_runner"].EffectRunner(engine)
    runner.stop()
    runner._backend = backend
    runner._project_name = "p"
    if refused:
        with pytest.raises(RuntimeError, match="Compute Device is set to CPU"):
            runner._do_launch_server(device="CPU")
    else:
        runner._do_launch_server(device="CPU")
        assert [type(e).__name__ for e in engine.sent] == ["ServerLaunched"]
    # Nothing was launched beside the server that holds the port.
    assert not any("ppf-cts-server --" in c for c in backend.commands)


# A path that holds no build of the selection has nothing to refuse a server
# by, so one left running by another tree is taken, and warned of.
@pytest.mark.parametrize("kind", ["SSHBackend", "DockerBackend"])
@pytest.mark.parametrize("path, answering, said", [
    # The path is mistyped.
    ("nowhere", "other/target", "does not exist"),
    # A directory with no build in it.
    ("empty", "other/target", "holds no GPU build"),
    # The same directory, the server running from inside it.
    ("empty", "empty/target", ""),
    # A solver root with its builds, as the Docker image lays them out.
    ("solver root", "solver root/target", ""),
])
def test_a_server_outside_a_path_with_no_build_is_warned_of(
        mods, host, tmp_path, kind, path, answering, said):
    for name in ("empty/target", "other/target"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
    directory = tmp_path / path
    remote_builds = mods["remote_builds"]
    listed = subprocess.run(
        ["/bin/sh", "-c", remote_builds.probe_command(str(directory))],
        capture_output=True, text=True, check=True)
    remote_builds.load_builds(listed.stdout.splitlines(), str(directory))
    answer = tmp_path / answering
    backend = make(mods, kind, directory, "GPU", answer)
    state = mods["state"]

    class Engine:
        def __init__(self):
            self.state = state.AppState(
                phase=state.Phase.ONLINE, server=state.Server.UNKNOWN,
                remote_root="/r")
            self.sent = []

        def dispatch(self, event):
            self.sent.append(event)

    engine = Engine()
    runner = mods["effect_runner"].EffectRunner(engine)
    runner.stop()
    runner._backend = backend
    runner._project_name = "p"
    runner._do_query({})
    # Taken either way: a warning, not a refusal.
    assert [type(e).__name__ for e in engine.sent] == ["ServerPolled"]
    warning = remote_builds.server_warning()
    if said:
        assert said in warning
        assert str(directory) in warning and str(answer) in warning
    else:
        assert warning == ""


def test_the_warning_goes_with_the_connection(mods, host):
    remote_builds = mods["remote_builds"]
    remote_builds.set_server_warning("w")
    remote_builds.forget_builds()
    assert remote_builds.server_warning() == ""
