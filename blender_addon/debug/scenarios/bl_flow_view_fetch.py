# File: scenarios/bl_flow_view_fetch.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A fetch of a run with a Fluid Simulator, through the add-on's own reducer,
# runner, worker and frame apply, from a session folder written here (no
# server, no solver).
#
#   A. fetch_all_brings_the_air: every frame's air is in the cache folder
#      beside the vertices.
#   B. a_missing_frame_file_fails_the_fetch: with one frame's air gone from
#      the session the fetch ends with an error that names the file.
#
# headless-ok: nothing is drawn.

from __future__ import annotations

from . import _driver_lib as dl
from . import _fetch_stub_lib as stub_lib
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import tempfile
import time
import traceback

import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    client, fc, ff = imp(".core.client"), imp(".core.fluid_cache"), imp(".core.fluid_frame")
    syn = imp(".debug.synthetic_fluid")
    facade, engine = dh.facade, dh.facade.engine
    FRAMES = 4

    cloth, objs = pinned_cloth_objects(dh, 2)
    dh.save_blend(PROBE_DIR, "flow_view_fetch.blend")
    dh.configure_state(project_name="flow_view_fetch", frame_count=FRAMES + 1)
    root = tempfile.mkdtemp(prefix="fetch_session_", dir=PROBE_DIR)
    write_fetch_session(dh, root, objs, FRAMES, False)
    os.makedirs(os.path.join(root, "session", "bin", "fluid_sim"))
    with open(os.path.join(root, "session", "bin", "fluid_sim", "fluid_sim.toml"), "wb") as f:
        f.write(syn.session_toml(["Air"], 0.05))
    # Every vertex is in the simulator, and the first three are a triangle.
    count = os.path.getsize(os.path.join(root, "session", "output", "vert_1.bin")) // 12
    for name, values, kind in (("fluid_sim/vertex_sim.bin", [0] * count, "<u4"),
                               ("fluid_sim/collision_vertex_sim.bin", [], "<u4"),
                               ("tri.bin", [0, 1, 2], "<u8")):
        with open(os.path.join(root, "session", "bin", *name.split("/")), "wb") as f:
            f.write(np.array(values, dtype=kind).tobytes())
    for n in range(0, FRAMES + 1):
        with open(os.path.join(root, "session", "output", f"fluid_{n}.bin"), "wb") as f:
            f.write(ff.encode([syn.vortex_ring(ff, 0.1 * n, cell=0.05, half_blocks=2)]))
    connect_fetch_stub(dh, root, FRAMES)

    failed = []
    real_dispatch = engine.dispatch

    def dispatch(event):
        # Read here: the next status answer clears the state's error.
        if type(event).__name__ == "FetchFailed":
            failed.append(event.reason)
        return real_dispatch(event)

    engine.dispatch = dispatch

    def fetch():
        fetch_id = facade.communicator.fetch(bpy.context)
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline and not failed:
            facade.tick()
            client.apply_animation()
            if engine.state.completed_fetch == fetch_id:
                break
            time.sleep(0.01)
        return engine.state.completed_fetch == fetch_id

    done = fetch()
    held = fc.listing()
    dh.record("A_fetch_all_brings_the_air",
              done and held.frames == list(range(1, FRAMES + 1))
              and fc.directory().startswith(os.path.dirname(bpy.data.filepath)),
              {"done": done, "failed": list(failed), "frames": held.frames})

    fc.clear_fluid_cache()
    os.remove(os.path.join(root, "session", "output", "fluid_3.bin"))
    state = dh.groups.get_addon_data(bpy.context.scene).state
    state.clear_fetched_frames()
    facade.runner.set_fetched_frames([])
    done = fetch()
    dh.record("B_a_missing_frame_file_fails_the_fetch",
              not done and len(failed) == 1 and "fluid_3.bin" in failed[0],
              {"done": done, "failed": failed})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""

_DRIVER_TEMPLATE = dl.DRIVER_LIB + stub_lib.FETCH_STUB_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
