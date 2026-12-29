# File: docker_endpoint.py
# License: Apache v2.0
#
# Which Docker daemon Docker (Local) talks to: the one the `docker` command
# line would. docker-py's from_env() reads DOCKER_HOST and ignores the CLI
# context, so a rootless or Desktop install, which `docker context` selects,
# was looked for at /var/run/docker.sock.

from __future__ import annotations

import hashlib
import json
import os
import urllib.parse

_LOOPBACK = ("localhost", "127.0.0.1", "::1")


def _config_dir(env) -> str:
    return env.get("DOCKER_CONFIG") or os.path.join(os.path.expanduser("~"), ".docker")


def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def context_host(env=None) -> "str | None":
    """The daemon address the current Docker CLI context names, or ``None``
    where no context applies and ``DOCKER_HOST`` or the default socket does.

    Raises where the context cannot be honored, rather than answering with
    another daemon: the named one is the one holding the user's containers.
    """
    env = os.environ if env is None else env
    directory = _config_dir(env)
    name = env.get("DOCKER_CONTEXT") or ""
    if not name:
        if env.get("DOCKER_HOST"):
            return None
        config = os.path.join(directory, "config.json")
        if not os.path.isfile(config):
            return None
        try:
            name = _read_json(config).get("currentContext") or ""
        except (OSError, ValueError, AttributeError) as e:
            raise Exception(f"Cannot read the Docker config {config}: {e}") from e
    if name in ("", "default"):
        return None
    digest = hashlib.sha256(name.encode()).hexdigest()
    meta = os.path.join(directory, "contexts", "meta", digest, "meta.json")
    try:
        host = _read_json(meta)["Endpoints"]["docker"]["Host"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Exception(
            f"The current Docker context is '{name}', and it cannot be read "
            f"from {meta} ({e}). Run 'docker context ls' and select one that "
            f"exists with 'docker context use'."
        ) from e
    address = urllib.parse.urlsplit(host)
    if address.scheme in ("unix", "npipe"):
        return host
    tls = os.path.join(directory, "contexts", "tls", digest)
    if address.scheme == "tcp" and address.hostname in _LOOPBACK and not os.path.isdir(tls):
        return host
    raise Exception(
        f"The current Docker context '{name}' points at {host}. Docker (Local) "
        f"reaches the solver through this machine's loopback, so it takes a "
        f"local socket. Select a local context with 'docker context use', or "
        f"for a container on another machine use Docker over SSH."
    )


def unreachable_message(error, host: "str | None", env=None) -> str:
    """Why the daemon at *host* (``None`` for docker-py's own choice) did not
    answer, naming the cause that can be told apart."""
    env = os.environ if env is None else env
    used = host or env.get("DOCKER_HOST") or ""
    lead = f"Cannot reach the Docker daemon{f' at {used}' if used else ''} ({error})."
    if not used:
        runtime = env.get("XDG_RUNTIME_DIR") or ""
        rootless = os.path.join(runtime, "docker.sock") if runtime else ""
        if rootless and os.path.exists(rootless):
            return (
                f"{lead} A rootless Docker socket is at {rootless}, and neither "
                f"DOCKER_HOST nor a Docker context selects it. Run 'docker "
                f"context use rootless', or set DOCKER_HOST=unix://{rootless} "
                f"before starting Blender."
            )
    if "permission denied" in str(error).lower():
        return f"{lead} Add your user to the 'docker' group, then log in again."
    return f"{lead} Check that Docker is running."


def client(docker):
    """A client of the daemon the ``docker`` command line would use.
    *docker* is the docker-py module."""
    host = context_host()
    try:
        if host is None:
            return docker.from_env()
        return docker.DockerClient(base_url=host)
    except Exception as e:
        raise Exception(unreachable_message(e, host)) from e
