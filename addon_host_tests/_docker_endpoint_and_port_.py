# File: _docker_endpoint_and_port_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Docker connection reaches the solver at its own port number on loopback, so
# a container published under another number is refused at Connect. Docker
# (Local) asks the daemon the Docker CLI context names, and says what is wrong
# when none answers.

import hashlib
import json

import pytest

from conftest import load_addon_module

backends = load_addon_module("core.backends")
endpoint = load_addon_module("core.docker_endpoint")
connection = load_addon_module("core.connection")


class Host:
    def __init__(self, mode, ports):
        self.text = json.dumps(
            {"HostConfig": {"NetworkMode": mode}, "NetworkSettings": {"Ports": ports}})

    def exec_command(self, command):
        assert command.startswith("docker container inspect ")
        return {"exit_code": 0, "stdout": [self.text], "stderr": []}


def bound(number):
    return [{"HostIp": "0.0.0.0", "HostPort": str(number)}]


def test_a_port_published_under_another_number_is_refused():
    host = Host("bridge", {"9090/tcp": bound(9190)})
    with pytest.raises(Exception, match="publishes port 9090 as 9190.*-p 9090:9090"):
        backends._require_published_port_over_ssh(host, "solver", 9090)


@pytest.mark.parametrize("mode, ports", [
    ("bridge", {"9090/tcp": bound(9090)}),
    ("host", {}),
])
def test_a_reachable_port_is_accepted_over_ssh(mode, ports):
    backends._require_published_port_over_ssh(Host(mode, ports), "solver", 9090)


def context(tmp_path, name, host, current=True):
    meta = tmp_path / "contexts" / "meta" / hashlib.sha256(name.encode()).hexdigest()
    meta.mkdir(parents=True)
    (meta / "meta.json").write_text(json.dumps({"Endpoints": {"docker": {"Host": host}}}))
    if current:
        (tmp_path / "config.json").write_text(json.dumps({"currentContext": name}))
    return {"DOCKER_CONFIG": str(tmp_path)}


def test_the_current_context_names_the_daemon(tmp_path):
    env = context(tmp_path, "rootless", "unix:///run/user/1000/docker.sock")
    assert endpoint.context_host(env) == "unix:///run/user/1000/docker.sock"


def test_docker_host_overrides_the_current_context_and_docker_context_overrides_it(tmp_path):
    env = context(tmp_path, "rootless", "unix:///a.sock")
    env["DOCKER_HOST"] = "unix:///b.sock"
    assert endpoint.context_host(env) is None
    env["DOCKER_CONTEXT"] = "rootless"
    assert endpoint.context_host(env) == "unix:///a.sock"


def test_a_context_on_another_machine_is_refused(tmp_path):
    env = context(tmp_path, "far", "ssh://me@far")
    with pytest.raises(Exception, match="'far' points at ssh://me@far.*Docker over SSH"):
        endpoint.context_host(env)


def test_a_missing_context_is_not_replaced_by_the_default(tmp_path):
    with pytest.raises(Exception, match="'gone'"):
        endpoint.context_host({"DOCKER_CONFIG": str(tmp_path), "DOCKER_CONTEXT": "gone"})


def test_an_unselected_rootless_socket_is_named(tmp_path):
    (tmp_path / "docker.sock").write_text("")
    text = endpoint.unreachable_message(
        "Permission denied", None, {"XDG_RUNTIME_DIR": str(tmp_path)})
    assert "rootless" in text and "DOCKER_HOST=unix://" in text and "'docker' group" not in text


def test_a_refused_socket_without_rootless_names_the_group():
    assert "'docker' group" in endpoint.unreachable_message("Permission denied", None, {})
    assert "'docker' group" not in endpoint.unreachable_message("No such file", None, {})


def test_a_container_refusal_names_the_container_path():
    text = connection.remote_not_found_message(
        "/opt/ppf", {}, connection.DEVICE_GPU, path_field="Container Path")
    assert "Point Container Path at" in text and "Remote Path" not in text
