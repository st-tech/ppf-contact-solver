# File: scenarios/bl_fluid_sim_solve.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# One round trip of the Fluid Simulator through the add-on: two cloths, each
# with a simulator of its own in the same wind, are transferred, solved and
# fetched. There is no gravity, so only the air can move them.
#
#   A. a_weld_across_simulators_is_refused: while the cloths are welded, the
#      encode stops and names both with their simulators; with one simulator
#      for both it goes on.
#   B. every_frame_of_air_is_fetched: each frame's air is read back through the
#      add-on's cache, for both simulators, with the wind around the cloth.
#   C. the_wind_moves_the_cloth: the cloth goes with the wind and its held edge
#      stays, while the one whose simulator has Air Pushes Objects off does not
#      move, though the air goes around it.
#   D. the_surfaces_are_where_blender_has_them: with the air comes the place of
#      what blocks it: the cloth, a collider at rest and one that moves, in
#      each frame. Tracers are followed through the run and none is inside a
#      collider.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import os
import traceback

import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})
FRAME_COUNT = 10
WIND = 4.0

try:
    dh = DriverHelpers(pkg, result)
    solver = dh.api.solver
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    # Cloths of 0.3 m facing X, held by their upper edge. They meet at y = 0.
    def cloth(name, y):
        n = 6
        at = [(0.0, y + 0.05 * i, 0.05 * j) for j in range(n + 1) for i in range(n + 1)]
        face = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
                for j in range(n) for i in range(n)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(at, [], face)
        of = [loop.vertex_index for loop in mesh.loops]
        flat = np.array(at, dtype="f4")[of][:, 1:]
        mesh.uv_layers.new(name="Pattern").uv.foreach_set("vector", flat.ravel())
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.vertex_groups.new(name="held").add(list(range(n * (n + 1), (n + 1) ** 2)), 1.0, "REPLACE")
        group = solver.create_group(name, "SHELL")
        group.add(name)
        group.create_pin(name, "held")
        group.param.shell_density = 0.2
        solver.add_fluid_sim("Air of " + name, cell_size=0.05, max_cells=100000, detail=0.25, wind=(WIND, 0.0, 0.0))
        group.param.fluid_sim = "Air of " + name
        return obj, group

    dh.save_blend(PROBE_DIR, "fluid_sim_solve.blend")
    root = dh.configure_state(project_name="fluid_sim_solve", frame_count=FRAME_COUNT,
                              frame_rate=100, step_size=0.005, gravity=(0.0, 0.0, 0.0))
    pushed, group = cloth("Pushed", 0.0)
    still, other = cloth("Still", -0.3)
    solver.set_fluid_sim("Air of Still", two_way=False)
    # Colliders downwind of the pushed cloth, one of them on its way up.
    for name, y in (("Post", 0.05), ("Lift", 0.25)):
        bpy.ops.mesh.primitive_cube_add(size=0.08, location=(0.45, y, 0.12))
        bpy.context.object.name = name
        block = solver.create_group(name, "STATIC")
        block.add(name)
        block.param.fluid_sim = "Air of Pushed"
    lift = bpy.data.objects["Lift"]
    lift.keyframe_insert("location", frame=1)
    lift.location.z += 0.1
    lift.keyframe_insert("location", frame=FRAME_COUNT)
    bpy.context.view_layer.update()

    # ----- A --------------------------------------------------------
    params = __import__(pkg + ".core.encoder.params", fromlist=["x"])

    def refusal():
        try:
            params._build_param_dict(bpy.context)
        except ValueError as exc:
            return str(exc)
        return ""

    solver.sew_seam("Pushed", [7 * j for j in range(7)], "Still", [7 * j + 6 for j in range(7)],
                    welded=True, weld=False)
    said = refusal()
    other.param.fluid_sim = "Air of Pushed"
    same = refusal()
    other.param.fluid_sim = "Air of Still"
    solver.remove_merge_pair("Pushed", "Still")
    still.location.y = -1.0
    bpy.context.view_layer.update()
    dh.record("A_a_weld_across_simulators_is_refused",
              all(w in said for w in ("'Pushed'", "'Still'", "Air of Pushed", "Air of Still", "welded"))
              and same == "", {"said": said, "same": same})

    # ----- the run --------------------------------------------------
    data, param = dh.encode_payload()
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>,
               project_name=root.state.project_name)
    dh.build_and_wait(data, param, message="fluid_sim_solve:build", timeout=120.0)
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()

    # ----- B --------------------------------------------------------
    cache = __import__(pkg + ".core.fluid_cache", fromlist=["x"])
    names = cache.load_scene().names
    got = cache.listing().frames
    speeds = [[float(a.max_speed) for a in cache.load_frame(n)] for n in got]
    last = cache.load_frame(got[-1])[names.index("Air of Still")]
    # Upwind and downwind of the middle of the still cloth, in solver axes.
    beside = last.sample(np.array([[-0.06, 0.15, 1.15], [0.06, 0.15, 1.15]]), "velocity")
    dh.record("B_every_frame_of_air_is_fetched",
              set(range(1, FRAME_COUNT)) <= set(got) and sorted(names) == ["Air of Pushed", "Air of Still"]
              and all(len(s) == 2 for s in speeds) and min(speeds[-1]) >= 0.99 * WIND
              and float(np.abs(beside[:, 0]).max()) < 0.6 * WIND,
              {"frames": got, "names": names, "speeds": speeds, "beside": beside.tolist(),
               "blocks": [len(a.blocks) for a in cache.load_frame(got[-1])]})

    # ----- C --------------------------------------------------------
    way = {}
    for obj in (pushed, still):
        at = np.asarray(dh.read_pc2(dh.find_pc2_for(obj)), dtype=np.float64)
        way[obj.name] = at[-1] - at[0]
    held = float(np.abs(way["Pushed"][42:]).max())
    dh.record("C_the_wind_moves_the_cloth",
              way["Pushed"][:7, 0].mean() > 0.01 and held < 1e-5 and np.abs(way["Still"]).max() < 1e-5,
              {"free_edge": float(way["Pushed"][:7, 0].mean()), "held": held,
               "still": float(np.abs(way["Still"]).max())})

    # ----- D --------------------------------------------------------
    frame = __import__(pkg + ".core.fluid_frame", fromlist=["x"])
    traces = __import__(pkg + ".core.fluid_traces", fromlist=["x"])
    tracer = __import__(pkg + ".core.fluid_tracer", fromlist=["x"])
    start = __import__(pkg + ".core.encoder", fromlist=["x"]).resolve_start_frame(root.state)
    sims = names.index("Air of Pushed"), names.index("Air of Still")
    folder = cache.directory()
    surfaces = cache.load_surfaces(folder)

    def apart(a, b):
        # How far the corners of each are from the other's, both ways.
        d = np.linalg.norm(np.asarray(a)[:, None] - np.asarray(b)[None], axis=2)
        return float(max(d.min(axis=0).max(), d.min(axis=1).max()))

    def corners(obj):
        world = np.array(obj.matrix_world)
        at = np.array([v.co for v in obj.data.vertices])
        return at @ world[:3, :3].T + world[:3, 3]

    cloths = {o.name: np.asarray(dh.read_pc2(dh.find_pc2_for(o)), dtype=np.float64)
              + np.array(o.location) for o in (pushed, still)}
    gaps = {}
    for n in got:
        bpy.context.scene.frame_set(start + n)
        with open(cache.surface_file(folder, n), "rb") as file:
            at = frame.solver_to_blender_axes(surfaces.points(file.read(), str(n)))
        for sim, want in ((sims[0], np.concatenate([cloths["Pushed"][n], corners(lift)])),
                          (sims[1], cloths["Still"][n])):
            gaps[f"{n}:{sim}"] = apart(at[np.unique(surfaces.of_sim(sim)[0])], want)
    post = frame.solver_to_blender_axes(surfaces.still_points)
    trace = traces.want(folder, cache.signatures(), tuple(
        (k, tracer.Settings(count=300, life=FRAME_COUNT)) for k in sorted(sims)))
    trace.wait()
    inside = alive = 0
    for (n, _), moment in zip(trace.frames, trace.moments):
        bpy.context.scene.frame_set(start + n)
        p = frame.solver_to_blender_axes(moment[sims[0]].place)
        p = p[np.isfinite(p[:, 0])]
        alive += len(p)
        for obj in (lift, bpy.data.objects["Post"]):
            inside += int((np.abs(p - np.array(obj.location)) < 0.04 - 1e-4).all(axis=1).sum())
    size = sum(os.path.getsize(cache.surface_file(folder, n)) for n in got)
    air_size = sum(os.path.getsize(os.path.join(folder, f"fluid_{n}.bin")) for n in got)
    dh.record("D_the_surfaces_are_where_blender_has_them",
              max(gaps.values()) < 1e-4 and apart(post, corners(bpy.data.objects["Post"])) < 1e-6
              and set(surfaces.still_sim) == {sims[0]}
              and not trace.error and len(trace.moments) == len(got) and alive > 200 * len(got)
              and inside == 0 and size < 0.1 * air_size,
              {"gaps": gaps, "post": apart(post, corners(bpy.data.objects["Post"])), "error": trace.error,
               "followed": len(trace.moments), "alive": alive, "inside": inside,
               "surface_bytes": size, "air_bytes": air_size})
    traces.forget()

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (_DRIVER_TEMPLATE
            .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
            .replace("<<SERVER_PORT>>", str(ctx.server_port)))


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
