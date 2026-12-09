# File: _ssh_config_reads_as_ssh_.py
# License: Apache v2.0
#
# ~/.ssh/config is read the way ssh reads it, so a connection goes where `ssh`
# would go: negated patterns, %h, "Key = Value", Match, Include, quoting and
# lines before the first Host.

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys

import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "blender_addon", "core",
                     "ssh_config.py")


@pytest.fixture(scope="module")
def ssh_config():
    spec = importlib.util.spec_from_file_location("ssh_config_under_test", _PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


CONFIG = """\
User early
Host * !bastion
    ProxyJump bastion
Host bastion
    HostName = 192.0.2.1
    Port = 2222
Host gpu
    HostName %h.corp.example
    Include {included}
    IdentityFile "/keys/my key"
Match host nowhere
    Port 9
Host last
    Port 2200
Match all
    Port 2300
"""


@pytest.mark.parametrize("alias, expected", [
    ("bastion", ("192.0.2.1", 2222, "early", None)),
    ("gpu", ("gpu.corp.example", 2300, "early", "bastion")),
    ("last", ("last", 2200, "early", "bastion")),
])
def test_resolves_as_ssh_does(ssh_config, tmp_path, alias, expected):
    included = tmp_path / "included"
    included.write_text("IdentityFile /keys/included\n")
    path = tmp_path / "config"
    path.write_text(CONFIG.format(included=included))
    got = ssh_config.resolve_ssh_config(alias, config_path=str(path))
    assert (got.hostname, got.port, got.user, got.proxy_jump) == expected
    if alias == "gpu":
        assert got.identity_file == "/keys/included"
    ssh = shutil.which("ssh")
    if ssh:
        out = subprocess.run([ssh, "-F", str(path), "-G", alias],
                             capture_output=True, text=True, check=True).stdout
        said = dict(line.split(" ", 1) for line in out.splitlines() if " " in line)
        assert (said["hostname"], int(said["port"]), said["user"],
                said.get("proxyjump")) == expected
