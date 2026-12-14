#!/usr/bin/env python3
# File: docs/tools/capture_server_states.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
"""Remake the screenshots that need a live solver server.

    python3 docs/tools/capture_server_states.py --solver <built solver tree>

Run it on a Linux host that has the built solver, Blender, Xvfb, ffmpeg and
Pillow: it connects Linux Native with the CPU build, transfers a small scene,
runs it and fetches it, and shoots the panels at each step into
``docs/blender_addon/images``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
ADDON = ROOT / "blender_addon"


class Blender:
    """One interactive capture session, driven over its MCP port."""

    def __init__(self, scene: str, work: Path, **settings: str) -> None:
        self.work = work
        self.log = work / "blender.log"
        env = dict(os.environ, PPF_CAPTURE_PROJECT="cloth-demo", **settings)
        with open(self.log, "w", encoding="utf-8") as out:
            self.proc = subprocess.Popen(
                ["bash", str(ADDON / "capture.sh"), "-o", str(work), "--interactive",
                 "--pre-python", str(TOOLS / scene)],
                env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        self.port = self._wait(lambda: re.search(
            r"CAPTURE_READY .*mcp_port=(\d+)", self.log.read_text(errors="replace")),
            "Blender to start", 120).group(1)
        self.run(f"exec(open({str(TOOLS / 'server_states_blender.py')!r}).read(), "
                 "bpy.app.driver_namespace)")

    def _tail(self) -> str:
        """The end of Blender's log, which goes away with the work directory."""
        return "\n".join(self.log.read_text(errors="replace").splitlines()[-30:])

    def _wait(self, probe, what: str, seconds: float):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            found = probe()
            if found:
                return found
            if self.proc.poll() is not None:
                sys.exit(f"Blender exited while waiting for {what}:\n{self._tail()}")
            time.sleep(0.5)
        sys.exit(f"timed out waiting for {what}:\n{self._tail()}")

    def run(self, code: str, seconds: float = 120) -> str:
        """Run *code* in Blender and return what it leaves in ``result``.

        The MCP reply times out long before a capture finishes, so the code
        writes its outcome to a file that is polled for."""
        done = self.work / "done.json"
        done.unlink(missing_ok=True)
        wrapped = (
            "import json, traceback\n"
            "out = {}\n"
            "try:\n"
            "    ns = dict(bpy.app.driver_namespace, bpy=bpy)\n"
            f"    exec({code!r}, ns)\n"
            "    out['result'] = ns.get('result')\n"
            "except Exception:\n"
            "    out['error'] = traceback.format_exc()\n"
            f"open({str(done) + '.tmp'!r}, 'w').write(json.dumps(out))\n"
            f"import os; os.replace({str(done) + '.tmp'!r}, {str(done)!r})\n"
        )
        subprocess.run(
            [sys.executable, str(ADDON / "debug" / "main.py"), "--mcp-port", self.port,
             "exec", "-"], input=wrapped, text=True, capture_output=True, timeout=60)
        self._wait(done.is_file, "Blender to run a step", seconds)
        out = json.loads(done.read_text())
        if "error" in out:
            sys.exit(f"step failed in Blender:\n{out['error']}")
        return out.get("result")

    def until(self, expression: str, what: str, seconds: float = 300) -> None:
        self._wait(lambda: self.run(f"result = bool({expression})"), what, seconds)

    def shot(self, panel: str, image: str) -> None:
        raw = self.work / "shot.png"
        box = self.run(f"result = shoot({panel!r}, {str(raw)!r})")
        self.save(raw, box, image)

    def save(self, raw: Path, box: list[int], image: str) -> None:
        from PIL import Image

        cropped = self.work / "crop.png"
        with Image.open(raw) as frame:
            frame.crop(tuple(box)).save(cropped)
        sys.path.insert(0, str(TOOLS))
        import screenshots

        print(f"{screenshots.install(cropped, image)}: {image}", flush=True)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.run("bpy.app.timers.register(lambda: bpy.ops.wm.quit_blender() and None, "
                         "first_interval=0.5)", 30)
                self.proc.wait(timeout=60)
            finally:
                if self.proc.poll() is None:
                    os.killpg(self.proc.pid, 15)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def transfer_and_run(blender: Blender, solver: str, shot=lambda image: None) -> None:
    """Connect to *solver*, run the scene to its end and fetch it."""
    # A saved file, so the paths Blender shows are the same on every run.
    blender.run(f"save({str(blender.work / 'cloth-demo.blend')!r})")
    blender.run(f"connect({solver!r}, {free_port()})")
    blender.until("connected()", "the connection")
    blender.run("start_server()")
    blender.until("bpy.ops.solver.transfer.poll()", "the server")
    # The host keeps a project's data across sessions, so start without it.
    if blender.run("result = bpy.ops.solver.delete_remote_data.poll()"):
        blender.run("bpy.ops.solver.delete_remote_data()")
        blender.until("bpy.ops.solver.transfer.poll() and "
                      "not bpy.ops.solver.delete_remote_data.poll()", "the delete")
    shot("simulating/solver_connected.png")
    blender.run("bpy.ops.solver.transfer()")
    blender.until("bpy.ops.solver.run.poll()", "the transfer", 600)
    shot("simulating/solver_ready.png")
    blender.run("bpy.ops.solver.run()")
    blender.until("bpy.ops.solver.terminate.poll()", "the run to start")
    shot("simulating/solver_running.png")
    blender.until("not bpy.ops.solver.terminate.poll() and "
                  "bpy.ops.solver.fetch_remote_data.poll()", "the run to end", 1800)
    blender.run("bpy.ops.solver.fetch_remote_data()")
    blender.until("bpy.ops.solver.clear_animation.poll() and fetched()", "the fetch", 600)
    blender.run("stop_playback()")
    shot("simulating/solver_fetched.png")


def solver_states(solver: str, work: Path) -> None:
    """The Solver panel at each step, then what a fetch leaves behind."""
    blender = Blender("capture_scene.py", work)
    try:
        transfer_and_run(blender, solver,
                         lambda image: blender.shot("SSH_PT_SolverPanel", image))
        blender.run("bpy.context.scene.frame_set(60)")
        blender.shot("STATISTICS_PT_Statistics", "tour/object_statistics.png")
        raw = blender.work / "shot.png"
        box = blender.run(f"result = shoot_modifier({str(raw)!r})")
        blender.save(raw, box, "simulating/pc2_modifier.png")
    finally:
        blender.close()


def first_simulation_end(solver: str, work: Path) -> None:
    """The last frame of getting_started/first_simulation.md."""
    blender = Blender("capture_scene.py", work)
    try:
        scene = str(TOOLS / "capture_first_sim.py")
        blender.run("import os; os.environ['PPF_CAPTURE_STEP'] = 'groups'; "
                    f"exec(open({scene!r}).read(), {{'bpy': bpy}})")
        transfer_and_run(blender, solver)
        raw = blender.work / "shot.png"
        box = blender.run(f"result = shoot_viewport({str(raw)!r})")
        blender.save(raw, box, "getting_started/first_sim_end.png")
    finally:
        blender.close()


def pin_tutorial_blown(solver: str, work: Path) -> None:
    """Frame 15 of the pin tutorial in workflow/constraints/pins.md."""
    blender = Blender("capture_pins.py", work, PPF_CAPTURE_VIEW="rest",
                      PPF_BLENDER_WINDOW="1200x800")
    try:
        blender.run("set_wind()")
        # Gone before the run: a sidebar hidden just before the shot stays
        # drawn over the viewport, with the solver's path on it.
        blender.run("hide_sidebar()")
        transfer_and_run(blender, solver)
        framing = str(TOOLS / "action_frame.py")
        blender.run("import os; os.environ.update("
                    "PPF_CAPTURE_ANGLE='62,14,6', PPF_CAPTURE_TARGET='0,0,1.2')\n"
                    f"frame_view({framing!r})")
        raw = blender.work / "shot.png"
        box = blender.run(f"result = shoot_viewport({str(raw)!r}, 15)")
        blender.save(raw, box, "pins/pin_example_blown.png")
    finally:
        blender.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--solver", required=True, help="a built Linux Native solver tree")
    parser.add_argument("--only", choices=("panels", "first-sim", "pins"),
                        help="take one group of shots")
    args = parser.parse_args()
    for name, take in (("panels", solver_states), ("first-sim", first_simulation_end),
                       ("pins", pin_tutorial_blown)):
        if args.only in (None, name):
            with tempfile.TemporaryDirectory(prefix="ppf-states.") as tmp:
                take(args.solver, Path(tmp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
