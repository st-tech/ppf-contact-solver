# File: addon_host_tests/_rig_ports_are_not_ephemeral_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A server the rig starts is never given a number allocated for it earlier.
#
# A port taken by binding port 0 and closing was free to be taken by the next
# program that asked the kernel for one, or by an outgoing connection, before
# the server bound it: the server then died with "Address already in use"
# and the scenario reported a slow start (eight gate runs lost one scenario
# each this way). So the rig's servers start on port 0 and the orchestrator
# reads the port they got; a server that died is named at once instead of
# being waited for; and the ports a Blender-side driver names before its
# listener exists come from below the ephemeral range, where neither another
# allocation nor an outgoing connection can be given one.
#
#   python -m pytest addon_host_tests/_rig_ports_are_not_ephemeral_.py

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

DEBUG = Path(__file__).resolve().parents[1] / "blender_addon" / "debug"
sys.path.insert(0, str(DEBUG))

import orchestrator  # noqa: E402
from scenarios import _mcp_lib  # noqa: E402


def _ephemeral_low() -> int:
    # The lowest source port any platform the rig runs on hands out: Linux
    # 32768 (read from the kernel when it says), Windows and macOS 49152.
    try:
        low = int(Path("/proc/sys/net/ipv4/ip_local_port_range")
                  .read_text().split()[0])
    except (OSError, ValueError):
        low = 32768
    return min(low, 32768)


# As a driver has it: one namespace inside the Blender process.
_MCP_NAMESPACE: dict = {}
exec(_mcp_lib.MCP_LIB, _MCP_NAMESPACE)


def _mcp_port() -> int:
    return _MCP_NAMESPACE["mcp_alloc_free_port"]()


def _spec(tmp_path, port):
    return orchestrator.WorkerSpec(
        slot=7, workspace=str(tmp_path), server_dir=str(tmp_path),
        project_dir=str(tmp_path), probe_dir=str(tmp_path),
        scenario_log=str(tmp_path / "s.log"), server_port=port)


def test_driver_ports_are_below_the_ephemeral_range():
    ports = [_mcp_port() for _ in range(300)]
    assert max(ports) < _ephemeral_low(), max(ports)
    # None is given twice: one taken but not yet bound would pass the bind
    # check again.
    assert len(set(ports)) == len(ports)


def test_a_connection_cannot_hold_a_driver_port():
    # A connected client of any process on the host holds a number of the
    # ephemeral range as its source port.
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4096)
    clients = []
    try:
        for _ in range(2000):
            client = socket.socket()
            client.connect(listener.getsockname())
            clients.append(client)
        held = {c.getsockname()[1] for c in clients}
        assert not held & {_mcp_port() for _ in range(1000)}
    finally:
        for c in clients:
            c.close()
        listener.close()


def test_a_server_that_died_is_named_at_once(tmp_path):
    spec = _spec(tmp_path, 0)
    (tmp_path / "stderr.log").write_text("Error: Address already in use\n")
    proc = subprocess.Popen([sys.executable, "-c", "raise SystemExit(1)"])
    proc.wait()
    start = time.monotonic()
    with pytest.raises(ChildProcessError) as caught:
        orchestrator._wait_for_server_ready(spec, proc, timeout=15.0)
    assert time.monotonic() - start < 2.0
    assert "Address already in use" in str(caught.value)
    assert "code 1" in str(caught.value)


_FAKE_SERVER = (
    "import socket, time\n"
    "s = socket.socket()\n"
    "s.bind(('127.0.0.1', 0))\n"
    "s.listen(5)\n"
    "print('INFO ppf::serve - ppf-cts-server listening on 127.0.0.1:%d'"
    " % s.getsockname()[1], flush=True)\n"
    "open('progress.log', 'w').write('SERVER_STARTING\\nSERVER_READY\\n')\n"
    "time.sleep(30)\n"
)


def test_the_port_a_server_got_is_read_from_its_log(tmp_path):
    # The server is started on port 0 (see _spawn_server) and the wait reads
    # the port it got, so no number is named before the server owns it.
    spec = _spec(tmp_path, 0)
    out = open(tmp_path / "stdout.log", "wb")
    proc = subprocess.Popen([sys.executable, "-c", _FAKE_SERVER],
                            cwd=tmp_path, stdout=out)
    try:
        orchestrator._wait_for_server_ready(spec, proc, timeout=15.0)
        assert spec.server_port > 0
        with socket.create_connection(("127.0.0.1", spec.server_port),
                                      timeout=2.0):
            pass
    finally:
        proc.kill()
        proc.wait()
        out.close()


def test_the_orchestrator_starts_its_servers_on_port_zero():
    assert '"--port", "0"' in Path(orchestrator.__file__).read_text()
