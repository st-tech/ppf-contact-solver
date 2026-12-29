# File: debug/solve.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Solve one example, or one .blend, in Blender with the add-on, and keep the
# finished .blend with its fetched animation:
#
#   python blender_addon/debug/solve.py --example tailor-skirt --out DIR
#   python blender_addon/debug/solve.py --blend scene.blend --out DIR
#
# Run it on the machine that solves (a Linux box with a built ppf-cts-server);
# debug/solve-box.sh runs it on a dev box from another host. Every step is an
# MCP tool call against a Blender the rig harness starts, so it does what an
# artist's buttons do. DIR/progress.json is rewritten while it runs and
# DIR/report.json says how it ended. A step that fails ends the command with a
# nonzero status, naming the step and the reason.

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# What runs inside Blender: the MCP server, until the stop file appears.
_DRIVER = r"""
import json, os
mcp = __import__(pkg + ".mcp.mcp_server", fromlist=["start_mcp_server"])
mcp.start_mcp_server(<<PORT>>)

def DEFERRED():
    if os.path.exists(<<STOP>>):
        mcp.stop_mcp_server()
        return None
    return 0.2
"""

# The add-on as the harness enables it.
_PACKAGE = "bl_ext.user_default.ppf_contact_solver"

# get_remote_status `current_status` values that end a wait.
_IDLE = ("Ready to Run", "Resumable")
_FAILED = ("Simulation Failed", "Error", "Protocol Version Mismatch")


class StepError(Exception):
    """A step that did not do its job; the message is the reason."""


class Solve:
    """The steps of one solve, over *call*(tool, arguments, timeout) -> reply.

    *alive* returns why Blender can no longer answer, or "" while it can.
    """

    def __init__(self, call, out_dir: str, *, stall: float = 1800.0,
                 alive=lambda: "", clock=time.monotonic, sleep=time.sleep,
                 echo=print):
        self._call = call
        self.out_dir = out_dir
        self.stall = stall
        self._alive = alive
        self._clock = clock
        self._sleep = sleep
        self._echo = echo
        self._started = clock()
        self.step = "start"
        self.report: dict = {"ok": False, "seconds": {}}
        self._step_started = self._started
        self._said = None

    # -- progress ---------------------------------------------------------

    def progress(self, **now) -> None:
        body = {"step": self.step, "elapsed": round(self._clock() - self._started, 1), **now}
        _write_json(os.path.join(self.out_dir, "progress.json"), body)
        line = (self.step, now.get("state"), now.get("frame"), now.get("done"))
        if line != self._said:
            self._said = line
            self._echo(json.dumps(body))

    def enter(self, step: str) -> None:
        self.leave()
        self.step = step
        self._step_started = self._clock()
        self.progress()

    def leave(self) -> None:
        if self.step != "start":
            self.report["seconds"][self.step] = round(self._clock() - self._step_started, 1)

    # -- calls ------------------------------------------------------------

    def tool(self, name: str, timeout: float = 120.0, **arguments) -> dict:
        gone = self._alive()
        if gone:
            raise StepError(gone)
        try:
            reply = self._call(name, arguments, timeout)
        except OSError as exc:
            raise StepError(self._alive() or f"{name} was not answered: {exc}") from exc
        if reply.get("status") != "success":
            raise StepError(f"{name}: {reply.get('message') or json.dumps(reply)}")
        return reply

    def wait(self, what: str, look, interval: float = 0.5):
        """Poll *look*() -> (done, seen) until done. *seen* is the progress
        dict; one unchanged for ``stall`` seconds fails the step."""
        last, since = None, self._clock()
        while True:
            done, seen = look()
            self.progress(**seen)
            if done:
                return seen
            if seen != last:
                last, since = seen, self._clock()
            elif self._clock() - since > self.stall:
                raise StepError(f"{what}: nothing changed for {self.stall:g} s: {json.dumps(seen)}")
            self._sleep(interval)

    # -- steps ------------------------------------------------------------

    def load_example(self, key: str, parameters: dict, blend: str) -> None:
        self.enter("populate")
        # The factory scene's cube would stand inside the example.
        self.tool("run_python_script", code=(
            "import bpy\n"
            "cube = bpy.data.objects.get('Cube')\n"
            "if cube is not None:\n"
            "    bpy.data.objects.remove(cube)\n"))
        arguments = {"example": key, "target": "CURRENT"}
        if parameters:
            arguments["parameters"] = parameters
        self.tool("populate_example", timeout=1800.0, **arguments)
        # Saved before anything is cached, so the caches land beside it.
        self.tool("run_python_script", code=(
            "import bpy\n"
            f"bpy.ops.wm.save_as_mainfile(filepath={blend!r})\n"))

    def prepare_blend(self) -> None:
        self.enter("open")
        # A .blend that already holds a solve: Run refuses over it. The caches
        # cleared are those of the copy made in the output directory; one the
        # file points to elsewhere is another file's, and is left alone.
        held = self.tool("run_python_script", code=(
            "import bpy, os\n"
            f"out = os.path.realpath({self.out_dir!r}) + os.sep\n"
            "outside = [m.filepath for o in bpy.data.objects for m in o.modifiers\n"
            "           if m.type == 'MESH_CACHE' and m.name.startswith('ContactSolver')\n"
            "           and not os.path.realpath(bpy.path.abspath(m.filepath)).startswith(out)]\n"
            "if outside:\n"
            "    raise RuntimeError('the .blend plays caches outside its own data folder, '\n"
            "                       'which solving would clear: %s' % outside[:3])\n"
            f"pc2 = __import__({_PACKAGE!r} + '.core.pc2', fromlist=['scene_has_solver_cache'])\n"
            "print(pc2.scene_has_solver_cache(bpy.context.scene))\n"))
        if held["output"].strip() == "True":
            self.tool("clear_local_animation")

    def settings(self, project: str, frames: int | None) -> int:
        self.enter("settings")
        arguments = {"project_name": project}
        if frames is not None:
            arguments["frame_count"] = frames
        self.tool("set_scene_parameters", **arguments)
        scene = self.tool("get_scene_parameters")
        frame_count = scene["parameters"]["frame_count"]
        self.report["frame_count"] = frame_count
        self.tool("set_current_frame", frame=scene["effective_start_frame"])
        return frame_count

    def check_start_pose(self) -> None:
        # Reported, not judged: Transfer refuses what it cannot build.
        self.enter("check_start_pose")
        try:
            found = self.tool("check_start_pose", timeout=900.0)
        except StepError as exc:
            # A scene of rods, sand or hair alone has nothing it checks.
            if "to check" not in str(exc):
                raise
            self.report["start_pose"] = {"not_checked": str(exc)}
            return
        keys = ("clean", "crossing_pairs_total", "too_close_pairs_total",
                "off_pattern", "over_strain", "not_checked", "slides")
        self.report["start_pose"] = {k: found[k] for k in keys if k in found}

    def connect(self, root: str, port: int, device: str, gpu_backend: str) -> None:
        self.enter("connect")
        arguments = {"path": root, "port": port, "device": device}
        if gpu_backend:
            arguments["gpu_backend"] = gpu_backend
        self.tool("connect_linux_native", **arguments)

        def status():
            return self.tool("get_connection_info")["connection_status"]

        def connected(key):
            def look():
                now = status()
                if now["error"]:
                    raise StepError(now["error"])
                return bool(now[key]), {"state": now["status"]}
            return look

        self.wait("connect", connected("connected"))
        if not status()["server_running"]:
            self.tool("start_remote_server")
            self.wait("start server", connected("server_running"))

    def _remote(self) -> dict:
        now = self.tool("get_remote_status")
        reason = (now.get("start_refusal") or now.get("prepare_refusal")
                  or now.get("server_error") or now.get("error"))
        if now.get("violations"):
            reason = f"{reason or 'refused'}; violations: {json.dumps(now['violations'])[:2000]}"
        if now["current_status"] in _FAILED:
            reason = reason or now["current_status"]
        if reason:
            raise StepError(f"{reason} (session folder: {now.get('session_folder')})")
        return now

    def transfer(self) -> None:
        self.enter("transfer")
        self.tool("transfer_data", timeout=3600.0)

        def look():
            now = self._remote()
            seen = {"state": now["current_status"], "done": round(now.get("progress") or 0.0, 2)}
            return now["current_status"] in _IDLE and not now["frames_arriving"], seen

        self.wait("transfer", look)

    def run(self, frames: int) -> None:
        self.enter("run")
        self.tool("run_simulation", timeout=3600.0)
        ended_short = []

        def look():
            now = self._remote()
            frame = (now.get("server_response") or {}).get("frame")
            seen = {"state": now["current_status"], "frame": frame, "of": frames}
            if now["current_status"] not in _IDLE or now["frames_arriving"] or frame is None:
                ended_short.clear()
                return False, seen
            # A run of N Blender frames ends on solver frame N - 1.
            if int(frame) >= frames - 1:
                return True, seen
            ended_short.append(self._clock())
            if self._clock() - ended_short[0] > 30.0:
                raise StepError(f"the run ended at frame {frame} of {frames - 1}")
            return False, seen

        self.wait("run", look)

    def fetch(self) -> None:
        self.enter("fetch")
        self.tool("fetch_animation")

        def look():
            now = self.tool("get_fetch_status")
            last = now.get("last_fetch") or {}
            seen = {"state": "fetching", "frame": now["fetched_count"],
                    "of": now["expected_frame_count"]}
            if now["frames_arriving"] or not last:
                return False, seen
            if last.get("level") != "INFO":
                raise StepError(last.get("message") or json.dumps(last))
            if now["unfetched_count"]:
                raise StepError(f"the fetch ended with {now['unfetched_count']} frames unfetched")
            self.report["fetched_frames"] = now["fetched_count"]
            return True, seen

        self.wait("fetch", look)

    def finished_view(self) -> None:
        self.enter("finished_view")
        done = self.tool("add_finished_view", timeout=1800.0)
        self.report["finished_view"] = {k: v for k, v in done.items() if k != "status"}

    def save(self, blend: str) -> None:
        self.enter("save")
        self.tool("run_python_script", timeout=600.0, code=(
            "import bpy\n"
            f"bpy.ops.wm.save_as_mainfile(filepath={blend!r})\n"))
        caches = glob.glob(os.path.join(
            self.out_dir, "data", os.path.splitext(os.path.basename(blend))[0], "*.pc2"))
        if not caches:
            raise StepError(f"no animation cache was written beside {blend}")
        self.report["blend"] = blend
        self.report["caches"] = len(caches)

    def finish(self, error: str = "") -> None:
        failed_at = self.step
        self.leave()
        self.report["ok"] = not error
        self.report["total_seconds"] = round(self._clock() - self._started, 1)
        if error:
            self.report["failed_step"] = failed_at
            self.report["error"] = error
        _write_json(os.path.join(self.out_dir, "report.json"), self.report)


def _write_json(path: str, body: dict) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, indent=1)
    os.replace(path + ".tmp", path)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _arguments(argv):
    parser = argparse.ArgumentParser(
        prog="solve.py", description="Solve an example or a .blend with the add-on.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", help="key of an examples/blender script, e.g. tailor-skirt")
    source.add_argument("--blend", help="a .blend with its groups set up; its data/ folder is copied with it")
    parser.add_argument("--out", required=True, help="output directory, new or empty")
    parser.add_argument("--params", default="", help="JSON object of the example's parameters")
    parser.add_argument("--frames", type=int, help="frame count to solve (default: the scene's)")
    parser.add_argument("--finished", action="store_true", help="add the Finished View (sewn garments)")
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--gpu-backend", choices=("CUDA", "ROCM"), default="")
    parser.add_argument("--solver-root", default=REPO_ROOT, help="directory holding the server build")
    parser.add_argument("--stall", type=float, default=1800.0,
                        help="seconds without any progress that fail a step")
    args = parser.parse_args(argv)
    if args.params and not args.example:
        parser.error("--params goes with --example")
    args.parameters = {}
    if args.params:
        try:
            args.parameters = json.loads(args.params)
        except ValueError as exc:
            parser.error(f"--params is not JSON: {exc}")
        if not isinstance(args.parameters, dict):
            parser.error("--params is a JSON object")
    if args.blend and not os.path.isfile(args.blend):
        parser.error(f"no such .blend: {args.blend}")
    if os.path.isdir(args.out) and os.listdir(args.out):
        parser.error(f"--out is not empty: {args.out}")
    return args


def _copy_blend(source: str, out_dir: str) -> str:
    """Copy a .blend and its caches into *out_dir*, under the same name."""
    name = os.path.basename(source)
    target = os.path.join(out_dir, name)
    shutil.copy2(source, target)
    stem = os.path.splitext(name)[0]
    data = os.path.join(os.path.dirname(os.path.abspath(source)), "data", stem)
    if os.path.isdir(data):
        shutil.copytree(data, os.path.join(out_dir, "data", stem))
    return target


def main(argv=None) -> int:
    args = _arguments(argv)
    if not sys.platform.startswith("linux"):
        print("solve.py drives the Linux native backend; run it on a Linux box", file=sys.stderr)
        return 2

    import blender_harness as bh
    import orchestrator
    from client import mcp_call_tool

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    work = os.path.join(out, "blender")
    os.makedirs(work, exist_ok=True)

    proc = None
    solve = None
    error = ""
    stop = os.path.join(work, "stop")
    try:
        blender = bh.find_blender()
        if not blender:
            raise StepError("Blender binary not found (set PPF_BLENDER_BIN)")
        ok, said = orchestrator.warmup_addon_install()
        if not ok:
            raise StepError(f"the add-on does not load in Blender: {said}")
        if not bh.ensure_display():
            raise StepError("no display, and no Xvfb to start one")
        if args.blend:
            blend = _copy_blend(args.blend, out)
        else:
            blend = os.path.join(out, args.example + ".blend")
        mcp_port, server_port = _free_port(), _free_port()
        spec = bh.BlenderSpec(
            blender_bin=blender,
            workspace=work,
            probe_dir=os.path.join(work, "probe"),
            blend_file=blend if args.blend else "",
            driver_source=_DRIVER.replace("<<PORT>>", str(mcp_port)).replace("<<STOP>>", repr(stop)),
            # The add-on starts its own server here; the rig starts one for it.
            env_extra={"PPF_LINUX_NATIVE_NO_SPAWN": ""},
        )
        proc = bh.spawn(spec)

        def call(name, arguments, timeout):
            reply = mcp_call_tool(mcp_port, name, arguments, timeout=timeout)
            if "error" in reply:
                return {"status": "error", "message": reply["error"].get("message")}
            return reply["result"]["structuredContent"]

        def alive():
            if proc.poll() is None:
                return ""
            return f"Blender exited with status {proc.returncode}; see {spec.stderr_path}"

        solve = Solve(call, out, stall=args.stall, alive=alive)
        _wait_for_server(solve, mcp_port)
        if args.example:
            solve.load_example(args.example, args.parameters, blend)
        else:
            solve.prepare_blend()
        project = "solve-%d-%d" % (os.getpid(), int(time.time()))
        frames = solve.settings(project, args.frames)
        solve.check_start_pose()
        solve.connect(os.path.abspath(args.solver_root), server_port, args.device, args.gpu_backend)
        try:
            solve.transfer()
            solve.run(frames)
            solve.fetch()
            # Saved before the view is added, so a view that is refused does
            # not cost the solve.
            solve.save(blend)
            if args.finished:
                solve.finished_view()
                solve.save(blend)
        finally:
            _stop_server(solve)
    except StepError as exc:
        error = str(exc)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if proc is not None:
            with open(stop, "w", encoding="utf-8"):
                pass
            try:
                proc.wait(timeout=60)
            except Exception:
                pass
            bh.shutdown(proc)

    if solve is None:
        solve = Solve(None, out)
    solve.finish(error)
    print(json.dumps(solve.report, indent=1))
    if error:
        print(f"solve failed at {solve.report['failed_step']}: {error.splitlines()[0][:400]}",
              file=sys.stderr)
        return 1
    return 0


def _wait_for_server(solve: Solve, port: int) -> None:
    from client import is_mcp_reachable

    deadline = time.monotonic() + 180.0
    while not is_mcp_reachable(port):
        gone = solve._alive()
        if gone or time.monotonic() > deadline:
            raise StepError(gone or "Blender's MCP server did not answer within 180 s")
        time.sleep(0.5)


def _stop_server(solve: Solve) -> None:
    """End the server this run started. A failure here is printed, and does
    not replace the reason a step failed."""
    try:
        solve.tool("stop_remote_server")
        deadline = time.monotonic() + 30.0
        while solve.tool("get_connection_info")["connection_status"]["server_running"]:
            if time.monotonic() > deadline:
                raise StepError("still running after 30 s")
            time.sleep(0.5)
    except StepError as exc:
        print(f"note: the solver server was not stopped: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
