#!/usr/bin/env python3
# File: .github/workflows/scripts/bundle-confinement/exercise.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# A short real use of a native distribution, the way the Blender add-on drives
# it: start the distribution's own ppf-cts-server from the distribution folder,
# upload a small scene, build it (the server's Python build worker, on the
# distribution's own interpreter), run the solver for a few frames, stop the
# run and stop the server. Then the same through the frontend API a notebook
# uses, on the distribution's interpreter.
#
#     exercise.py DIST [--backend cpu] [--frames 3] [--timeout 600] [--fixtures DIR]
#
# It writes nothing itself: every file that appears is the distribution's
# doing. The caller runs it inside a sandbox that denies writes outside DIST
# (run-confined.sh, run-confined.ps1), so a write outside fails the run where
# it happens, and the caller also checks sentinel directories afterwards.
#
# The scene is cut down from the format fixtures
# `crates/ppf-cts-formats/tests/cbor_fixtures` carries (--fixtures names another
# copy of that directory, for a machine that has no checkout), so it is in the
# encoding the add-on uploads as data.pickle and param.pickle.

import argparse
import json
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
FIXTURES = os.path.join(REPO, "crates", "ppf-cts-formats", "tests", "cbor_fixtures")
PROJECT = "bundle-confinement"


def log(msg):
    print(f"[exercise] {msg}", flush=True)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def tcmd(port, args, timeout=30.0):
    payload = args.encode()
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.sendall(b"TCMD" + len(payload).to_bytes(4, "big") + payload)
        buf = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf.decode())


def upload(port, data, param):
    header = {
        "request": "upload_atomic", "path": "", "name": PROJECT,
        "data_size": len(data), "param_size": len(param),
        "data_hash": "", "param_hash": "",
    }
    with socket.create_connection(("127.0.0.1", port), timeout=60) as s:
        s.sendall(b"JSON" + json.dumps(header).encode() + b"\n")
        s.sendall(data)
        s.sendall(param)
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(1024)
            if not chunk:
                break
            buf += chunk
    if b"OK" not in buf:
        raise SystemExit(f"upload refused: {buf!r}")


def wait_for(port, what, predicate, timeout):
    deadline = time.time() + timeout
    last = None
    shown = None
    while time.time() < deadline:
        last = tcmd(port, f"--name {PROJECT}")
        brief = {k: last.get(k) for k in ("status", "data", "build", "frame", "error")}
        if brief != shown:
            log(f"{what}: {brief}")
            shown = brief
        if predicate(last):
            return last
        if last.get("error"):
            raise SystemExit(f"{what}: the server reports an error: {last.get('error')}")
        time.sleep(0.5)
    raise SystemExit(f"{what}: timed out; last status {json.dumps(last)[:2000]}")


def payloads(frames, fixtures):
    """data.pickle and param.pickle for one pinned cloth square.

    Cut down from the format fixtures, so the envelope and the field names are
    the ones the format tests pin: the first fixture shell alone, its own
    material group, no pins' operations, colliders or stitches, and a short
    run.
    """
    import cbor2

    with open(os.path.join(fixtures, "scene.cbor"), "rb") as f:
        scene = cbor2.load(f)
    with open(os.path.join(fixtures, "param.cbor"), "rb") as f:
        param = cbor2.load(f)
    shell = next(g for g in scene["payload"] if g["type"] == "SHELL")
    cloth = dict(shell["object"][0])
    cloth.pop("stitch", None)
    scene["payload"] = [{"type": "SHELL", "object": [cloth]}]
    p = param["payload"]
    p["group"] = [g for g in p["group"] if cloth["uuid"] in g[2]]
    p["pin_config"] = {}
    p["cross_stitch"] = []
    p["invisible_colliders"] = {"spheres": [], "walls": []}
    p["scene"]["frames"] = frames + 2
    p["scene"]["dt"] = 0.01
    return cbor2.dumps(scene), cbor2.dumps(param)


def server_binary(dist, backend):
    exe = "ppf-cts-server.exe" if os.name == "nt" else "ppf-cts-server"
    for rel in (("target", backend, "release"), ("target", "release")):
        path = os.path.join(dist, *rel, exe)
        if os.path.isfile(path):
            marker = os.path.join(os.path.dirname(path), ".ppf-backend")
            if not os.path.isfile(marker) or open(marker).read().strip() == backend:
                return path
    raise SystemExit(f"no {backend} {exe} under {dist}/target")


def interpreter(dist):
    for rel in (("python", "bin", "python3"), ("python", "python.exe")):
        path = os.path.join(dist, *rel)
        if os.path.isfile(path):
            return path
    raise SystemExit(f"no interpreter under {dist}/python")


def through_server(dist, backend, frames, timeout, fixtures):
    port = free_port()
    exe = server_binary(dist, backend)
    env = dict(os.environ)
    # What the add-on hands its local server: the build's own directory names
    # the solver, and the distribution's interpreter runs the build worker.
    env["CARGO_TARGET_DIR"] = os.path.dirname(os.path.dirname(exe))
    env["PPF_CTS_BUILD_PYTHON"] = interpreter(dist)
    env["PYTHONPATH"] = dist
    log(f"server {exe} on port {port}")
    # The server's console goes where the add-on sends it: server.log in the
    # folder the server runs from.
    server_log = os.path.join(dist, "server.log")
    with open(server_log, "ab") as out:
        proc = subprocess.Popen(
            [exe, "--port", str(port), "--idle-timeout", "0"], cwd=dist, env=env,
            stdout=out, stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.time() + 60
        while True:
            try:
                status = tcmd(port, f"--name {PROJECT}", timeout=2)
                break
            except OSError:
                if proc.poll() is not None or time.time() > deadline:
                    raise SystemExit(f"the server did not come up (exit {proc.poll()}); "
                                     f"see {server_log}")
                time.sleep(0.2)
        log(f"project root reported by the server: {status.get('root')}")
        data, param = payloads(frames, fixtures)
        upload(port, data, param)
        log("uploaded")
        tcmd(port, f"--name {PROJECT} --request build")
        wait_for(port, "build", lambda s: s.get("status") == "READY"
                 and s.get("scene_info"), timeout)
        log("built")
        tcmd(port, f"--name {PROJECT} --request start")
        wait_for(port, "run", lambda s: int(s.get("frame") or 0) >= frames, timeout)
        log(f"ran {frames} frames")
        tcmd(port, f"--name {PROJECT} --request terminate")
        wait_for(port, "terminate", lambda s: s.get("status") != "BUSY", 120)
        log("terminated")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        with open(server_log, errors="replace") as f:
            sys.stdout.write(f.read()[-4000:])


NOTEBOOK = r"""
from frontend import App
app = App.create("bundle-confinement-notebook")
V, F = app.mesh.square(res=4)
app.asset.add.tri("sheet", V, F)
scene = app.scene.create()
scene.add("sheet").at(0, 0.5, 0).pin([0])
fixed = scene.build()
session = app.session.create(fixed)
session.param.set("frames", FRAMES)
session = session.build()
session.start(blocking=True)
frames = session.get.latest_frame()
assert frames >= FRAMES, f"the run wrote {frames} frames"
# The export renders every frame and encodes an animation: the path a
# notebook takes that writes the most files of its own choosing.
print("exported to", session.export.animation())
print("notebook frames:", frames)
"""


def through_frontend(dist, backend, frames, timeout):
    env = dict(os.environ)
    env["PYTHONPATH"] = dist
    # The same build the server run used, named the way a launcher names it.
    env["CARGO_TARGET_DIR"] = os.path.dirname(os.path.dirname(server_binary(dist, backend)))
    log("frontend through the distribution's interpreter")
    subprocess.run([interpreter(dist), "-c", NOTEBOOK.replace("FRAMES", str(frames))],
                   cwd=dist, env=env, check=True, timeout=timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dist")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--only", choices=("server", "frontend"))
    ap.add_argument("--fixtures", default=FIXTURES)
    a = ap.parse_args()
    dist = os.path.abspath(a.dist)
    if a.only != "frontend":
        through_server(dist, a.backend, a.frames, a.timeout, a.fixtures)
    if a.only != "server":
        through_frontend(dist, a.backend, a.frames, a.timeout)
    log("PASS: built and ran through the server and the frontend")


if __name__ == "__main__":
    main()
