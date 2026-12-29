# File: scenarios/bl_capture_wait_then_transfer.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An example whose collider moves is ready for Transfer as soon as Populate is
# done. Its build() ends with solver.recapture_all_deformations(wait=True), so
# the artist presses Populate, then Transfer, and is never told to capture.
#
# Two small example scripts are added to the catalog: a cloth over a STATIC
# plate that shape keys raise, with and without that last line.
#
#   A. populate_leaves_it_captured: the Populate button builds the example; no
#      capture runs afterwards, the plate has a cache up to its last keyframe,
#      whose last frame is the raised plate, and the timeline is where it was.
#   B. transfer_is_not_refused: the Transfer button is accepted and builds.
#   C. without_it_transfer_is_refused: the script without the line is refused by
#      the same button with the message about the missing capture, so B is the
#      line's doing.
#   D. beside_a_capture_it_is_refused: with a capture running, the call raises
#      the button's own refusal, and the running job has not moved.
#   E. the_other_capture_still_ends: that job then finishes and writes.
#   F. nothing_to_capture_is_refused: in a scene with nothing that deforms.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True

# headless-ok: no window, no GL, no popups; the stages run inside the call.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "capture_wait"
LAST = 9
RISE = 0.05

SCRIPT = '''import bpy


def build(frame_count: int = 4):
    \"\"\"TITLE.

    A cloth over a plate that rises.
    \"\"\"
    import importlib
    solver = importlib.import_module("PKG.ops.api").solver
    solver.clear()

    def grid(name, half, n, z):
        step = 2.0 * half / n
        verts = [(-half + i * step, -half + j * step, z) for j in range(n + 1) for i in range(n + 1)]
        faces = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
                 for j in range(n) for i in range(n)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj
    plate, cloth = grid("NAME Plate", 0.5, 2, 0.0), grid("NAME Cloth", 0.4, 6, 0.1)
    plate.shape_key_add(name="Basis")
    up = plate.shape_key_add(name="Up")
    for point in up.data:
        point.co.z += RISE
    for frame, value in ((1, 0.0), (LAST, 1.0)):
        up.value = value
        up.keyframe_insert("value", frame=frame)
    solver.create_group("Plate", "STATIC").add(plate.name)
    solver.create_group("Cloth", "SHELL").add(cloth.name)
    solver.param.frame_count = frame_count
    CAPTURE


if __name__ == "__main__":
    build()
'''


try:
    dh = DriverHelpers(pkg, result)
    ex = __import__(pkg + ".ui.examples", fromlist=["get_state"])
    cat = __import__(pkg + ".core.example_catalog", fromlist=["read_example"])
    sd = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["is_capture_running"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["get_static_deform_cache"])
    solver = dh.api.solver
    ex._load_catalog(force=True)
    folder = os.path.dirname(os.path.abspath(PROBE_DIR))

    def wait(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def press_transfer():
        try:
            bpy.ops.solver.transfer("EXEC_DEFAULT", at_once=True)
            return ""
        except RuntimeError as exc:
            return str(exc).strip()

    def refusal_of(call):
        try:
            call()
            return ""
        except ValueError as exc:
            return str(exc)

    def populate(stem, title, line):
        path = os.path.join(folder, stem + ".py")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(SCRIPT.replace("TITLE", title).replace("PKG", pkg).replace("NAME", title)
                         .replace("LAST", str(LAST)).replace("RISE", str(RISE)).replace("CAPTURE", line))
        entry = cat.read_example(path)
        ex._CATALOG.append(entry)
        ex._ITEMS.append((entry.key, entry.title, entry.description))
        state = ex.get_state(bpy.context)
        state.example = entry.key
        ex.load_params(state)
        state.target = "NEW"
        done = sorted(bpy.ops.examples.populate())
        dh.groups.get_addon_data(bpy.context.scene).state.project_name = PROJECT
        return done, bpy.data.objects[title + " Plate"]

    def connect():
        dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
        wait(lambda: dh.facade.engine.state.server.name != "UNKNOWN", 30.0)
        wait(lambda: not dh.com.busy(), 30.0)

    # ---- C first: its refused Transfer leaves nothing on the server --------
    done, plate = populate("still_example", "Still", "pass")
    connect()
    raised = press_transfer()
    dh.record("C_without_it_transfer_is_refused",
              done == ["FINISHED"] and pc2.get_static_deform_cache(plate) is None
              and "Still Plate" in raised and "apture" in raised,
              {"populate": done, "raised": raised[-600:]})

    done, plate = populate("ready_example", "Ready", "solver.recapture_all_deformations(wait=True)")
    cache = pc2.get_static_deform_cache(plate)
    dh.record("A_populate_leaves_it_captured",
              done == ["FINISHED"] and not solver.is_capture_running()
              and cache is not None and cache.shape[0] == LAST
              and abs(float((cache[-1] - cache[0]).max()) - RISE) < 1e-5
              and bpy.context.scene.frame_current == 1,
              {"populate": done, "running": solver.is_capture_running(),
               "cache": None if cache is None else list(cache.shape),
               "frame": bpy.context.scene.frame_current})

    wait(lambda: not dh.com.busy(), 30.0)
    raised = press_transfer()
    built = not raised and wait(
        lambda: not dh.com.busy() and dh.facade.engine.state.solver.name == "READY", 60.0)
    dh.record("B_transfer_is_not_refused", built, {"raised": raised[-600:], "error": dh.com.error})

    context = bpy.context
    ok, why = sd.start_capture_for_objects(context, [plate])
    before = sd.capture_progress_snapshot()
    button = sd.capture_refusal("STATIC")
    refused = refusal_of(lambda: solver.recapture_all_deformations(wait=True))
    dh.record("D_beside_a_capture_it_is_refused",
              ok and bool(button) and refused == button
              and sd.is_capture_running() and sd.capture_progress_snapshot() == before,
              {"started": [ok, why], "button": button, "call": refused})
    more = ok
    while more:
        more, aborted, why = sd.advance_capture(context)
    written = sd.finalize_capture(context) if ok else None
    sd.cleanup_capture(context)
    dh.record("E_the_other_capture_still_ends", written == (1, LAST) and not sd.is_capture_running(),
              {"written": written})

    solver.clear()
    refused = refusal_of(lambda: solver.recapture_all_deformations(wait=True))
    dh.record("F_nothing_to_capture_is_refused", refused == "No deformations to capture", {"call": refused})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
