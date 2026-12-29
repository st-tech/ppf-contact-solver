# File: _ssh_container_is_the_one_named_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The connect asked `docker ps --filter name=X`, which matches every name
# holding X, so a container that did not exist passed when another's name
# contained it. The named container alone is asked for.

import pytest

from conftest import load_addon_module

backends = load_addon_module("core.backends")


class Host:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.commands = []

    def exec_command(self, command):
        self.commands.append(command)
        code, out, err = self.answers.pop(0)
        return {"exit_code": code, "stdout": out, "stderr": err}


def test_a_missing_container_is_named():
    host = Host((1, [], ["Error response from daemon: No such container: solver"]))
    with pytest.raises(Exception, match="Container 'solver' does not exist"):
        backends._require_running_container(host, "solver")
    (command,) = host.commands
    assert command.startswith("docker container inspect") and "filter" not in command


def test_a_stopped_container_is_started():
    host = Host((0, ["false"], []), (0, ["solver"], []))
    backends._require_running_container(host, "solver")
    assert host.commands[1] == "docker start solver"


def test_another_error_is_reported_as_it_is():
    host = Host((1, [], ["permission denied"]))
    with pytest.raises(Exception, match="Error: permission denied"):
        backends._require_running_container(host, "solver")
