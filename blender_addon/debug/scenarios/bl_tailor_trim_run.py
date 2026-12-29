# File: scenarios/bl_tailor_trim_run.py
# Code: Claude Code
# Review: Ryoichi Ando
# License: GPL-3.0-or-later
#
# A simulated trimming in the solver: a 20 mm button of 2 g on a strip that
# hangs from its top edge and stands out sideways at first, so that it falls.
#
# Subtests:
#   A. ``made_rigid``: the button joins a PDRD group where Fasten drew it, and
#      turning Simulate off puts it back.
#   B. ``falls_with_the_cloth``: after the run it is still on its place of the
#      cloth, and it has moved as far as that place has.
#   C. ``stays_rigid``: its shape is what it was.
#   D. ``holds_a_second_piece``: chosen vertices, a second piece, its own pull
#      and contact gap.
#   G. ``carries_a_drawn_part``: a drawn part fastened to the button moves with
#      it rigidly.
#   H. ``places_far_from_the_origin``: sewing places are right on a pattern
#      that lies meters from its origin.
#   I. ``keeps_its_seen_place``: a drawn thread laid on the strip keeps that
#      place when it is hung on the button.
#   F. ``start_check``: clean as fastened, and not when pushed into the cloth.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import bmesh
import numpy as np

result.setdefault("errors", [])
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
FRAME_COUNT = 12

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene

    # A strip 10 cm wide and 16 cm long, flat and level, held at y = 0.
    nx, ny = 10, 16
    flat = np.array([(0.01 * i - 0.05, -0.01 * j) for j in range(ny + 1) for i in range(nx + 1)])
    faces = [(j * (nx + 1) + i, (j + 1) * (nx + 1) + i, (j + 1) * (nx + 1) + i + 1, j * (nx + 1) + i + 1)
             for j in range(ny) for i in range(nx)]
    mesh = bpy.data.meshes.new("Strip")
    mesh.from_pydata([(x, y, 0.0) for x, y in flat], [], faces)
    of = [loop.vertex_index for loop in mesh.loops]
    mesh.uv_layers.new(name="Pattern").uv.foreach_set("vector", flat[of].astype("f4").ravel())
    strip = bpy.data.objects.new("Strip", mesh)
    scene.collection.objects.link(strip)
    strip.vertex_groups.new(name="top").add(list(range(nx + 1)), 1.0, "REPLACE")

    # A disc 20 mm across and 3 mm thick, with vertices inside its faces.
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=16, radius1=0.01, radius2=0.01, depth=0.003)
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=1, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    disc = bpy.data.meshes.new("Button")
    bm.to_mesh(disc)
    bm.free()
    button = bpy.data.objects.new("Button", disc)
    scene.collection.objects.link(button)
    bpy.context.view_layer.update()

    solver = dh.api.solver
    dh.save_blend(PROBE_DIR, "trim_run.blend")
    root = dh.configure_state(project_name="trim_run", frame_count=FRAME_COUNT, frame_rate=30)
    root.state.gravity_3d = (0.0, 0.0, -9.8)
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add("Strip")
    cloth.create_pin("Strip", "top")

    def points(obj):
        shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return np.array([(shown.matrix_world @ v.co)[:] for v in shown.data.vertices])

    solver.fasten("Button", "Strip", at=(0.0, -0.12), lift=0.001)
    drawn = points(button)
    done = solver.fasten("Button", "Strip", simulate=True, grams=2.0)
    bpy.context.view_layer.update()
    placed = points(button)
    group = next(g for g in solver.get_groups() if g.name.startswith("Trims"))
    solver.fasten("Button", "Strip", simulate=False)
    back = points(button)
    belt = strip.copy()
    belt.data = strip.data.copy()
    belt.name = "Belt"
    belt.location = (0.3, 0.0, 0.0)
    scene.collection.objects.link(belt)
    cloth.add("Belt")
    two = solver.fasten("Button", "Strip", simulate=True, points=[0, 1], also=[{"piece": "Belt", "vertices": [2, 3]}],
                        stiffness=3.0, gap=0.001)
    second = [two["piece"], two["also"], two["tacks"], two["gap"], two["stiffness"]]
    sent = __import__(pkg + ".mesh_ops.trim_ops", fromlist=["x"]).encoded(scene)
    second.append([len(entry["ind"]) for entry in sent])
    solver.fasten("Button", "Strip", simulate=False)
    cloth.remove("Belt")
    bpy.data.objects.remove(belt)
    # Where the object is: 3 mm over the strip, tilted, never fastened.
    solver.unfasten("Button")
    button.location, button.rotation_euler = (0.01, -0.06, 0.003), (0.05, 0.0, 0.0)
    bpy.context.view_layer.update()
    stood = points(button)
    kept = solver.fasten("Button", "Strip", simulate=True, keep_place=True)
    bpy.context.view_layer.update()
    stayed = float(np.abs(points(button) - stood).max())
    held = __import__(pkg + ".mesh_ops.trim_ops", fromlist=["x"]).held(button)
    under = [float(np.linalg.norm(np.array((x, y)) - points(button)[v][:2])) for v, x, y in held["holds"][0][1]]
    solver.fasten("Button", "Strip", simulate=False)
    off = float(np.abs(points(button) - stood).max())
    dh.record("E_keeps_its_place",
              kept["tacks"] == 4 and stayed < 1e-6 and max(under) < 2e-3 and off < 1e-6,
              {"kept": kept, "stayed": stayed, "under": under, "off": off})
    button.location, button.rotation_euler = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    solver.fasten("Button", "Strip", at=(0.0, -0.12), lift=0.001)
    again = solver.fasten("Button", "Strip", simulate=True, grams=2.0, stiffness=1.0)
    bpy.context.view_layer.update()
    start = points(button)
    dh.record("A_made_rigid",
              done["tacks"] == 4 and abs(done["grams"] - 2.0) < 0.01 and float(np.abs(placed - drawn).max()) < 1e-5
              and float(np.abs(back - drawn).max()) < 1e-5 and float(np.abs(start - drawn).max()) < 1e-5,
              {"done": done, "again": again, "placed": float(np.abs(placed - drawn).max()),
               "back": float(np.abs(back - drawn).max()), "start": float(np.abs(start - drawn).max())})

    dh.record("D_holds_a_second_piece", second == ["Strip", ["Belt"], 4, 0.001, 3.0, [2, 2]], {"second": second})

    # Sewing places on a pattern meters from its origin, on a turned piece
    # about a meter up, where single-precision weights went wrong.
    import math

    turn = math.radians(37.0)
    spots = [(0.01 * i, 0.01 * j) for j in range(5) for i in range(17)]
    far_mesh = bpy.data.meshes.new("Far")
    far_mesh.from_pydata([(x * math.cos(turn) + 0.7, y - 0.3, x * math.sin(turn) + 1.4) for x, y in spots], [],
                         [(j * 17 + i, j * 17 + i + 1, (j + 1) * 17 + i + 1, (j + 1) * 17 + i)
                          for j in range(4) for i in range(16)])
    of = [loop.vertex_index for loop in far_mesh.loops]
    far_mesh.uv_layers.new(name="Pattern").uv.foreach_set(
        "vector", (np.array(spots) + (13.84, 0.0))[of].astype("f4").ravel())
    far = bpy.data.objects.new("Far", far_mesh)
    scene.collection.objects.link(far)
    cloth.add("Far")
    bpy.context.view_layer.update()
    rng = np.random.default_rng(1)
    on = np.c_[rng.uniform(0.0, 0.16, 200), rng.uniform(0.0, 0.04, 200)]
    on[:50, 0] = 0.16
    above = np.c_[on[:, 0] * math.cos(turn) + 0.7 - 0.003 * math.sin(turn), on[:, 1] - 0.3,
                  on[:, 0] * math.sin(turn) + 1.4 + 0.003 * math.cos(turn)]
    trims, tacks_ = (__import__(pkg + ".mesh_ops." + m, fromlist=["x"]) for m in ("trim_ops", "tack_ops"))
    want = on + (13.84, 0.0)
    near = float(np.abs(np.array(trims._near_places(scene, far, above)) - want).max())
    under = float(np.abs(np.array([tacks_.straight_under(scene, far, tuple(p), far) for p in want]) - want).max())
    cloth.remove("Far")
    bpy.data.objects.remove(far)
    dh.record("H_places_far_from_the_origin", near < 2e-5 and under < 2e-5, {"near": near, "under": under})

    # Check Start Pose tests a simulated trimming as the solver does.
    clean = solver.check_start_pose()
    matrix = button.matrix_world.copy()
    button.location.z -= 0.0025
    bpy.context.view_layer.update()
    pushed = solver.check_start_pose()
    button.matrix_world = matrix
    bpy.context.view_layer.update()
    dh.record("F_start_check", clean.get("clean") is True and pushed.get("clean") is False,
              {"clean": clean, "pushed": pushed})

    # A drawn prong, beside the button, follows it.
    prong_mesh = bpy.data.meshes.new("Prong")
    prong_mesh.from_pydata([(0.0, -0.115, 0.006), (0.012, -0.115, 0.006), (0.0, -0.113, 0.009)], [], [(0, 1, 2)])
    prong = bpy.data.objects.new("Prong", prong_mesh)
    scene.collection.objects.link(prong)
    bpy.context.view_layer.update()
    drawn_prong = points(prong)
    carried = solver.fasten("Prong", "Button")
    bpy.context.view_layer.update()
    still = float(np.abs(points(prong) - drawn_prong).max())

    # A drawn thread, laid on the strip from where it was drawn, then hung on
    # the button: it stays where it is seen.
    curve = bpy.data.curves.new("Thread", "CURVE")
    curve.dimensions = "3D"
    spline = curve.splines.new("POLY")
    spline.points.add(2)
    for point, co in zip(spline.points, ((0.3, 0.0, 0.0), (0.31, 0.0, 0.0), (0.31, 0.008, 0.0))):
        point.co = (*co, 1.0)
    curve.bevel_depth = 0.0005
    thread = bpy.data.objects.new("Thread", curve)
    scene.collection.objects.link(thread)

    def seen(obj):
        bpy.context.view_layer.update()
        found = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        world = np.array(found.matrix_world)
        co = np.array([v.co[:] for v in found.to_mesh().vertices])
        found.to_mesh_clear()
        return co @ world[:3, :3].T + world[:3, 3]

    drawn = seen(thread)
    solver.fasten("Thread", "Strip", at=(0.0, -0.12), lift=0.002)
    laid = seen(thread)
    solver.fasten("Thread", "Button")
    hung = seen(thread)
    solver.fasten("Thread", "Button")
    again = seen(thread)

    data, param = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data, param, "trim_run:build")
    dh.run_and_wait(timeout=150.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()

    def cached(obj):
        at = np.asarray(dh.read_pc2(dh.find_pc2_for(obj)), dtype=np.float64)
        m = np.array(obj.matrix_world)
        return at[0] @ m[:3, :3].T + m[:3, 3], at[-1] @ m[:3, :3].T + m[:3, 3], len(at)

    s0, s1, count = cached(strip)
    b0, b1, _count = cached(button)
    under = int(np.argmin(np.linalg.norm(flat - (0.0, -0.12), axis=1)))
    fell = float(s0[under, 2] - s1[under, 2])
    off = [float(np.linalg.norm(b0.mean(axis=0) - s0[under])), float(np.linalg.norm(b1.mean(axis=0) - s1[under]))]
    dh.record("B_falls_with_the_cloth", fell > 0.02 and abs(off[1] - off[0]) < 0.003,
              {"fell": fell, "off": off, "frames": count, "tip": float(s0[-1, 2] - s1[-1, 2]), "moved": float(np.abs(s1 - s0).max()),
              "rows": [float(s1[j * (nx + 1) + 5, 2]) for j in range(0, ny + 1, 4)], "gravity": list(root.state.gravity_3d),
              "pinned": param.count(b"pin") if isinstance(param, bytes) else 0})
    # The prong is where the button's own motion takes it.
    scene.frame_set(1)
    first_b, first_p = points(button), points(prong)
    scene.frame_set(FRAME_COUNT)
    last_b, last_p = points(button), points(prong)
    a, b = first_b - first_b.mean(axis=0), last_b - last_b.mean(axis=0)
    u, _s, vt = np.linalg.svd(a.T @ b)
    turn = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    expected = (first_p - first_b.mean(axis=0)) @ turn.T + last_b.mean(axis=0)
    miss = float(np.abs(last_p - expected).max())
    went = float(np.abs(last_p - first_p).max())
    dh.record("G_carries_a_drawn_part", carried["piece"] == "Button" and still < 1e-6 and miss < 2e-4 and went > 0.02,
              {"still": still, "miss": miss, "went": went})
    moved_to = seen(thread)
    expected = (hung - first_b.mean(axis=0)) @ turn.T + last_b.mean(axis=0)
    result_i = {"moved": float(np.abs(laid - drawn).max()), "jumped": float(np.abs(hung - laid).max()),
                "again": float(np.abs(again - laid).max()), "miss": float(np.abs(moved_to - expected).max())}
    dh.record("I_keeps_its_seen_place", result_i["moved"] > 0.1 and result_i["jumped"] < 2e-4
              and result_i["again"] < 2e-4 and result_i["miss"] < 2e-4, result_i)
    lengths = lambda p: np.linalg.norm(p - p[0], axis=1)
    bent = float(np.abs(lengths(b1) - lengths(b0)).max())
    dh.record("C_stays_rigid", bent < 2e-4, {"bent": bent})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
